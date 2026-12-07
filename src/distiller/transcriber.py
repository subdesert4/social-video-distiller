"""Wrapper de faster-whisper con CUDA y detección automática de idioma."""
from __future__ import annotations
import ctypes
import gc
import glob
import logging
import os
import shutil
import sys
from pathlib import Path
from distiller.config import Settings
from distiller.schemas import TranscriptionResult, TranscriptionSegment

logger = logging.getLogger(__name__)
_model_cache: dict[str, object] = {}

# Cargar automáticamente librerías de NVIDIA (cublas, cudnn) del entorno virtual
def _preload_nvidia_libs() -> None:
    venv_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    if venv_site.exists():
        # Añadir al LD_LIBRARY_PATH
        lib_dirs = [str(p) for p in venv_site.glob("*/lib") if p.is_dir()]
        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
        for d in lib_dirs:
            if d not in current_ld:
                current_ld = f"{d}:{current_ld}"
        os.environ["LD_LIBRARY_PATH"] = current_ld

        # Precargar explícitamente libcublas y dependencias en memoria
        for d in lib_dirs:
            for so_file in glob.glob(f"{d}/*.so*"):
                try:
                    ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass 

_preload_nvidia_libs()


def check_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg no encontrado en PATH. Instálalo con: sudo apt install ffmpeg")


def _get_model(settings: Settings):
    from faster_whisper import WhisperModel
    cache_key = f"{settings.whisper_model}_{settings.whisper_device}_{settings.whisper_compute_type}"
    if cache_key not in _model_cache:
        logger.info(
            "Cargando modelo whisper '%s' en %s (%s)...",
            settings.whisper_model,
            settings.whisper_device,
            settings.whisper_compute_type,
        )
        _model_cache[cache_key] = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    return _model_cache[cache_key]


def unload_model() -> None:
    """Libera los modelos de Whisper en caché para desocupar VRAM antes de usar Ollama."""
    if not _model_cache:
        return
    _model_cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    logger.debug("Modelo Whisper descargado de memoria para liberar VRAM.")


def transcribe(audio_path: Path, settings: Settings) -> TranscriptionResult:
    check_ffmpeg()
    model = _get_model(settings)
    logger.info("Transcribiendo: %s", audio_path.name)

    try:
        segments_gen, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )
    except Exception as exc:
        logger.exception("Detalle del error en faster-whisper:")
        raise RuntimeError(f"Error en transcripción: {exc}") from exc

    segments: list[TranscriptionSegment] = []
    full_text_parts: list[str] = []
    for seg in segments_gen:
        segments.append(TranscriptionSegment(start=seg.start, end=seg.end, text=seg.text.strip()))
        full_text_parts.append(seg.text.strip())

    full_text = " ".join(full_text_parts)
    logger.info(
        "Transcripción completa: idioma=%s (prob=%.2f), %d segmentos, %d chars",
        info.language,
        info.language_probability,
        len(segments),
        len(full_text),
    )

    return TranscriptionResult(
        text=full_text,
        language=info.language,
        language_probability=info.language_probability,
        segments=segments,
        duration_seconds=info.duration,
    )