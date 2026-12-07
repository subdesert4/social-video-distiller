"""Tests de integración para el CLI con mocks y soporte de archivos locales."""
from __future__ import annotations
from pathlib import Path
from typer.testing import CliRunner
from distiller.cli import app
from distiller.schemas import VideoMetadata, TranscriptionResult, AnalysisResult

runner = CliRunner()


def _mock_dl(url: str, out_dir: Path, settings):
    fake_audio = out_dir / "audio.opus"
    fake_audio.write_text("fake audio")
    return VideoMetadata(
        url=url,
        title="Video de Prueba",
        author="Tester",
        platform="YouTube",
        duration_seconds=30.0,
        audio_path=fake_audio,
    )


def _mock_tr(audio_path: Path, settings):
    return TranscriptionResult(
        text="Transcripción simulada exitosa.",
        language="es",
        language_probability=0.95,
    )


def _mock_an(meta, trans, settings):
    return AnalysisResult(
        summary="Resumen simulado",
        facts=["Hecho 1"],
        smoke_signals=["Humo 1"],
        verdict="Aceptable",
        score=7,
        model_used=settings.ollama_model,
    )


def test_cli_single_url(tmp_path: Path, mocker) -> None:
    mocker.patch("distiller.cli.check_ffmpeg")
    mocker.patch("distiller.cli.check_ollama", return_value=True)
    mocker.patch("distiller.cli.download_audio", side_effect=_mock_dl)
    mocker.patch("distiller.cli.transcribe", side_effect=_mock_tr)
    mock_unload = mocker.patch("distiller.cli.unload_model")
    mocker.patch("distiller.cli.analyze", side_effect=_mock_an)

    result = runner.invoke(app, ["https://youtube.com/shorts/abc", "-o", str(tmp_path)])
    assert result.exit_code == 0
    mock_unload.assert_called_once()
    generated_files = list(tmp_path.glob("*.md"))
    assert len(generated_files) == 1


def test_cli_local_file(tmp_path: Path, mocker) -> None:
    mocker.patch("distiller.cli.check_ffmpeg")
    mocker.patch("distiller.cli.check_ollama", return_value=True)
    mocker.patch("distiller.cli.download_audio", side_effect=_mock_dl)
    mocker.patch("distiller.cli.transcribe", side_effect=_mock_tr)
    mocker.patch("distiller.cli.analyze", side_effect=_mock_an)

    fake_video = tmp_path / "sample.mp4"
    fake_video.write_bytes(b"dummy video data")

    result = runner.invoke(app, [str(fake_video), "-o", str(tmp_path), "--skip-analysis"])
    assert result.exit_code == 0
    generated_files = list(tmp_path.glob("*.md"))
    assert len(generated_files) == 1


def test_cli_skip_analysis(tmp_path: Path, mocker) -> None:
    mocker.patch("distiller.cli.check_ffmpeg")
    mocker.patch("distiller.cli.check_ollama", return_value=True)
    mocker.patch("distiller.cli.download_audio", side_effect=_mock_dl)
    mocker.patch("distiller.cli.transcribe", side_effect=_mock_tr)

    result = runner.invoke(
        app,
        ["https://youtube.com/shorts/abc", "-o", str(tmp_path), "--skip-analysis"],
    )
    assert result.exit_code == 0
    generated_files = list(tmp_path.glob("*.md"))
    assert len(generated_files) == 1
    content = generated_files[0].read_text(encoding="utf-8")
    assert "omitido" in content.lower()


def test_cli_batch(tmp_path: Path, mocker) -> None:
    mocker.patch("distiller.cli.check_ffmpeg")
    mocker.patch("distiller.cli.check_ollama", return_value=True)
    mocker.patch("distiller.cli.download_audio", side_effect=_mock_dl)
    mocker.patch("distiller.cli.transcribe", side_effect=_mock_tr)
    mocker.patch("distiller.cli.analyze", side_effect=_mock_an)

    batch_file = tmp_path / "urls.txt"
    batch_file.write_text("https://youtube.com/shorts/1\nhttps://youtube.com/shorts/2\n", encoding="utf-8")

    result = runner.invoke(app, [str(batch_file), "-o", str(tmp_path)])
    assert result.exit_code == 0
    generated_files = list(tmp_path.glob("*.md"))
    assert len(generated_files) == 2


def test_cli_no_ffmpeg(mocker) -> None:
    mocker.patch("distiller.cli.check_ffmpeg", side_effect=RuntimeError("no ffmpeg"))
    result = runner.invoke(app, ["https://youtube.com/shorts/abc"])
    assert result.exit_code == 1
