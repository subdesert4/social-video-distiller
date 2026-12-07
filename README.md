# 🧪 social-video-distiller

[English](README.md) | [Español](README.es.md)

Local CLI tool to **download (or read from disk), GPU-transcribe, and critically analyze** short-form social media videos or local media files.
Detects **hype, clickbait, and misinformation** using a local LLM via Ollama and generates clean Markdown reports.

## 📦 Installation & Setup

1. **Install dependencies:**
   ```bash
   uv sync
   cp .env.example .env
   ```

2. **Prerequisites:**
   - `ffmpeg` and `ffprobe` installed in your PATH (`sudo apt install ffmpeg`).
   - [Ollama](https://ollama.com/) running locally with a model pulled (e.g. `ollama pull gemma3:12b`).
   - NVIDIA CUDA drivers (optional, for GPU acceleration with `faster-whisper`; otherwise set `WHISPER_DEVICE=cpu` and `WHISPER_COMPUTE_TYPE=int8` in `.env`).

3. **Configuration (`.env`):**
   - `OLLAMA_BASE_URL`: Ollama endpoint (default `http://localhost:11434`).
   - `OLLAMA_MODEL`: Model used for analysis (default `gemma3:12b`).
   - `WHISPER_MODEL`: Whisper model size (default `large-v3`).
   - `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE`: `cuda` + `float16` (or `cpu` + `int8`).
   - `OUTPUT_DIR`: Directory where Markdown reports are saved (default `./output`).

## 🚀 Usage

```bash
# Analyze a social media video (YouTube Shorts, Instagram Reels, TikTok, etc.)
uv run distiller "https://youtube.com/shorts/abc123"

# Transcribe only (skip LLM analysis)
uv run distiller "https://youtube.com/shorts/abc123" --skip-analysis

# Process a local video or audio file (supports Linux/WSL and Windows paths)
uv run distiller "C:\Users\your_user\Videos\talk.mp4" --skip-analysis
uv run distiller "/path/to/video.mp4"

# Batch process URLs and/or local files from a .txt file
uv run distiller urls.txt

# Use browser cookies for restricted content
uv run distiller "https://instagram.com/reel/xyz" --cookies-from-browser brave

# View local token usage and estimated savings vs cloud APIs
uv run distiller stats
```

## 🧪 Tests

```bash
uv run pytest -v
```
