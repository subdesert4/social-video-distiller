"""Módulo para obtención y extracción de audio: soporta URLs (yt-dlp) y archivos locales (ffmpeg)."""
from __future__ import annotations
import logging
import re
import shutil
import subprocess
from pathlib import Path
from yt_dlp import YoutubeDL
from distiller.config import Settings
from distiller.schemas import VideoMetadata

logger = logging.getLogger(__name__)

_PLATFORM_MAP: dict[str, str] = {
    "youtube": "YouTube",
    "instagram": "Instagram",
    "tiktok": "TikTok",
    "facebook": "Facebook",
    "twitter": "X (Twitter)",
    "x.com": "X (Twitter)",
}

MEDIA_EXTENSIONS: set[str] = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma"
}


def _detect_platform(url: str, extractor: str | None = None) -> str:
    lowered = (extractor or url).lower()
    for key, name in _PLATFORM_MAP.items():
        if key in lowered:
            return name
    return "Otra"


def normalize_local_path(source: str) -> Path | None:
    """Convierte rutas de Windows (ej. C:\\... o C:/...) o rutas WSL/Linux a Path si el archivo existe."""
    raw = source.strip().strip("\"'")
    # Detectar formato Windows tipo C:\ o C:/
    match = re.match(r"^([a-zA-Z]):[\\/](.*)", raw)
    if match:
        drive = match.group(1).lower()
        subpath = match.group(2).replace("\\", "/")
        wsl_path = Path(f"/mnt/{drive}/{subpath}")
        if wsl_path.exists():
            return wsl_path

    # Probar como ruta directa (Linux/WSL)
    candidate = Path(raw).expanduser()
    if candidate.exists():
        return candidate.resolve()

    return None


def is_local_media_file(source: str) -> bool:
    """Verifica si la fuente apunta a un archivo multimedia local existente."""
    path = normalize_local_path(source)
    if path and path.is_file():
        return path.suffix.lower() in MEDIA_EXTENSIONS
    return False


def _get_local_media_duration(file_path: Path) -> float:
    """Obtiene la duración en segundos mediante ffprobe."""
    if not shutil.which("ffprobe"):
        return 0.0
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(res.stdout.strip())
    except Exception as exc:
        logger.warning("No se pudo obtener la duración con ffprobe: %s", exc)
        return 0.0


def extract_audio_from_local_file(file_path: Path, output_dir: Path) -> VideoMetadata:
    """Extrae el audio de un archivo multimedia local a formato Opus usando ffmpeg."""
    file_path = file_path.resolve()
    stem = file_path.stem
    output_audio = output_dir / f"{stem}.opus"

    duration = _get_local_media_duration(file_path)

    logger.info("Extrayendo audio de archivo local: %s", file_path)
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(file_path),
        "-vn",
        "-c:a", "libopus",
        "-b:a", "64k",
        str(output_audio),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        logger.error("ffmpeg falló al extraer audio: %s", exc.stderr)
        raise RuntimeError(f"Error procesando audio local con ffmpeg: {exc.stderr}") from exc

    return VideoMetadata(
        url=str(file_path),
        title=stem,
        author="Local",
        platform="Archivo Local",
        duration_seconds=duration,
        upload_date=None,
        description=f"Archivo local: {file_path.name}",
        audio_path=output_audio,
    )


def _build_ydl_opts(output_dir: Path, settings: Settings) -> dict:
    opts: dict = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "noplaylist": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "opus",
            "preferredquality": "64",
        }],
    }
    if settings.cookies_from_browser:
        opts["cookiesfrombrowser"] = (settings.cookies_from_browser,)
    elif settings.cookies_file:
        opts["cookiefile"] = settings.cookies_file
    return opts


def download_audio(source: str, output_dir: Path, settings: Settings) -> VideoMetadata:
    """Descarga audio de URL o extrae de archivo multimedia local."""
    local_path = normalize_local_path(source)
    if local_path and local_path.is_file():
        return extract_audio_from_local_file(local_path, output_dir)

    opts = _build_ydl_opts(output_dir, settings)
    with YoutubeDL(opts) as ydl:
        logger.info("Descargando audio de: %s", source)
        try:
            info = ydl.extract_info(source, download=True)
        except Exception as exc:
            raise RuntimeError(f"Error descargando {source}: {exc}") from exc
        if info is None:
            raise RuntimeError(f"yt-dlp no devolvió info para: {source}")

    audio_files = sorted(output_dir.glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not audio_files:
        raise RuntimeError(f"No se encontró archivo de audio en {output_dir}")

    audio_path = audio_files[0]
    logger.info("Audio descargado: %s (%.1f MB)", audio_path.name, audio_path.stat().st_size / 1_048_576)

    return VideoMetadata(
        url=source,
        title=info.get("title") or "Sin título",
        author=info.get("uploader") or info.get("channel") or "Desconocido",
        platform=_detect_platform(source, info.get("extractor")),
        duration_seconds=float(info.get("duration") or 0.0),
        upload_date=info.get("upload_date"),
        description=info.get("description") or "",
        audio_path=audio_path,
    )
