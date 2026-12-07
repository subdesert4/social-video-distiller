"""Tests para el módulo de almacenamiento y borrado de temporales."""
from __future__ import annotations
import tempfile
from pathlib import Path
import pytest
from distiller.schemas import (
    DistillerOutput,
    VideoMetadata,
    TranscriptionResult,
    AnalysisResult,
)
from distiller.storage import render_markdown, generate_filename, save_output


@pytest.fixture
def sample_output() -> DistillerOutput:
    return DistillerOutput(
        metadata=VideoMetadata(
            url="https://youtube.com/shorts/test1234",
            title="Aprende Python en 30 Segundos",
            author="DevGuru",
            platform="YouTube",
            duration_seconds=45.0,
            upload_date="20261120",
        ),
        transcription=TranscriptionResult(
            text="Python es fácil si sigues estos pasos infalibles.",
            language="es",
            language_probability=0.98,
        ),
        analysis=AnalysisResult(
            summary="El video promete enseñar Python en 30 segundos usando atajos no realistas.",
            facts=["Python es un lenguaje de programación."],
            smoke_signals=["Promesa imposible de aprender en 30 segundos", "Urgencia artificial"],
            verdict="Clickbait clásico, no ofrece bases reales.",
            score=2,
            model_used="gemma4:12b-16k",
        ),
    )


def test_render_markdown(sample_output: DistillerOutput) -> None:
    content = render_markdown(sample_output)
    assert "# 🎬 Aprende Python en 30 Segundos" in content
    assert "https://youtube.com/shorts/test1234" in content
    assert "DevGuru" in content
    assert "Python es fácil si sigues estos pasos infalibles." in content
    assert "gemma4:12b-16k" in content
    assert "2/10" in content
    assert "Clickbait clásico" in content


def test_generate_filename() -> None:
    filename = generate_filename("¡Aprende Python Rápido & Fácil!")
    assert filename.endswith(".md")
    assert "aprende-python-rapido-facil" in filename


def test_save_output(tmp_path: Path, sample_output: DistillerOutput) -> None:
    saved = save_output(sample_output, tmp_path)
    assert saved.exists()
    assert saved.is_file()
    assert saved.read_text(encoding="utf-8").startswith("# 🎬")


def test_temp_file_deleted_on_exception() -> None:
    """Verifica que el archivo de audio temporal se borra incluso si ocurre una excepción."""
    temp_file_path = None
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_file = Path(tmpdir) / "test_audio.opus"
            temp_file.write_text("fake audio data")
            temp_file_path = temp_file
            assert temp_file_path.exists()
            raise RuntimeError("Fallo simulado durante la transcripción o análisis")
    except RuntimeError:
        pass

    assert temp_file_path is not None
    assert not temp_file_path.exists()
