"""Renderizado de Markdown y guardado seguro del output."""
from __future__ import annotations
import logging
from datetime import datetime
from pathlib import Path
from slugify import slugify
from distiller.schemas import DistillerOutput

logger = logging.getLogger(__name__)

TEMPLATE = """\
# 🎬 {title}

> Procesado por **social-video-distiller** el {date}

---

## 📋 Metadata

| Campo | Valor |
|-------|-------|
| **URL** | {url} |
| **Plataforma** | {platform} |
| **Autor** | {author} |
| **Duración** | {duration} |
| **Fecha subida** | {upload_date} |

---

## 📝 Transcripción

**Idioma detectado:** {language} (confianza: {lang_prob:.0%})

{transcription}

---

## 🔍 Análisis Anti-Humo

**Modelo:** `{model_used}`
**Puntuación:** {score_bar} **{score}/10**

### Resumen
{summary}

### ✅ Hechos verificables
{facts}

### 🚩 Señales de humo / clickbait
{smoke_signals}

### ⚖️ Veredicto
{verdict}

---

<sub>Generado automáticamente — no reemplaza tu propio juicio crítico.</sub>
"""


def _format_duration(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs}s" if mins > 0 else f"{secs}s"


def _score_bar(score: int) -> str:
    return "🟢" * score + "⚫" * (10 - score)


def _bullet_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "_Ninguno detectado._"


def render_markdown(output: DistillerOutput) -> str:
    return TEMPLATE.format(
        title=output.metadata.title,
        date=output.processed_at.strftime("%Y-%m-%d %H:%M"),
        url=output.metadata.url,
        platform=output.metadata.platform,
        author=output.metadata.author,
        duration=_format_duration(output.metadata.duration_seconds),
        upload_date=output.metadata.upload_date or "Desconocida",
        language=output.transcription.language,
        lang_prob=output.transcription.language_probability,
        transcription=output.transcription.text,
        model_used=output.analysis.model_used,
        score=output.analysis.score,
        score_bar=_score_bar(output.analysis.score),
        summary=output.analysis.summary or "_No disponible._",
        facts=_bullet_list(output.analysis.facts),
        smoke_signals=_bullet_list(output.analysis.smoke_signals),
        verdict=output.analysis.verdict or "_No disponible._",
    )


def generate_filename(title: str, date: datetime | None = None) -> str:
    d = date or datetime.now()
    slug = slugify(title, max_length=60, word_boundary=True)
    if not slug:
        slug = "video"
    return f"{d.strftime('%Y-%m-%d')}_{slug}.md"


def save_output(output: DistillerOutput, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = generate_filename(output.metadata.title, output.processed_at)
    target_path = output_dir / filename

    # Evitar sobrescritura colisionada
    counter = 1
    while target_path.exists():
        stem = filename[:-3]
        target_path = output_dir / f"{stem}_{counter}.md"
        counter += 1

    content = render_markdown(output)
    target_path.write_text(content, encoding="utf-8")
    logger.info("Reporte guardado en: %s", target_path)
    return target_path
