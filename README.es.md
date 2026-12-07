# 🧪 social-video-distiller

[English](README.md) | [Español](README.es.md)

CLI local para **descargar (o leer en disco), transcribir con GPU y analizar críticamente** videos cortos de redes sociales o archivos multimedia locales.
Detecta **humo, clickbait y desinformación** usando un LLM local vía Ollama y genera reportes en Markdown.

## 📦 Instalación y Configuración

1. **Instalar dependencias:**
   ```bash
   uv sync
   cp .env.example .env
   ```

2. **Requisitos previos:**
   - `ffmpeg` y `ffprobe` instalados en tu PATH (`sudo apt install ffmpeg`).
   - [Ollama](https://ollama.com/) corriendo localmente con un modelo descargado (ej. `ollama pull gemma3:12b`).
   - Drivers NVIDIA CUDA (opcional, para acelerar `faster-whisper` en GPU; si usas CPU, cambia a `WHISPER_DEVICE=cpu` y `WHISPER_COMPUTE_TYPE=int8` en `.env`).

3. **Variables en `.env`:**
   - `OLLAMA_BASE_URL`: Endpoint de Ollama (default `http://localhost:11434`).
   - `OLLAMA_MODEL`: Modelo usado para el análisis (default `gemma3:12b`).
   - `WHISPER_MODEL`: Tamaño del modelo Whisper (default `large-v3`).
   - `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE`: `cuda` + `float16` (o `cpu` + `int8`).
   - `OUTPUT_DIR`: Carpeta donde se guardan los reportes Markdown (default `./output`).

## 🚀 Uso

```bash
# Analizar un video de redes sociales (YouTube Shorts, Instagram Reels, TikTok, etc.)
uv run distiller "https://youtube.com/shorts/abc123"

# Solo transcribir (sin análisis LLM)
uv run distiller "https://youtube.com/shorts/abc123" --skip-analysis

# Procesar un video o audio local (acepta rutas Linux/WSL y Windows)
uv run distiller "C:\Users\tu_usuario\Videos\charla.mp4" --skip-analysis
uv run distiller "/ruta/al/video.mp4"

# Procesar una lista de URLs y/o archivos locales desde un .txt
uv run distiller urls.txt

# Usar cookies del navegador para contenido restringido
uv run distiller "https://instagram.com/reel/xyz" --cookies-from-browser brave

# Ver estadísticas de tokens consumidos y ahorro estimado vs APIs en la nube
uv run distiller stats
```

## 🧪 Tests

```bash
uv run pytest -v
```
