"""Cliente Ollama para análisis crítico anti-humo / clickbait."""
from __future__ import annotations
import json
import logging
import re
import httpx
from distiller.config import Settings
from distiller.schemas import AnalysisResult, VideoMetadata, TranscriptionResult
from distiller.usage import record_usage

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Eres un analista crítico experto en detección de desinformación, clickbait y "humo" (contenido vacío que aparenta profundidad). Tu tarea es analizar la transcripción de un video corto de redes sociales y producir un análisis estructurado en formato JSON.

REGLAS:
1. Sé implacablemente objetivo. No halagues ni destruyas gratuitamente.
2. Separa los HECHOS VERIFICABLES de las OPINIONES y AFIRMACIONES SIN SUSTENTO.
3. Detecta técnicas de manipulación: urgencia artificial, apelación a autoridad sin fuente, promesas exageradas, datos inventados, falacias lógicas.
4. Califica de 0 a 10 donde 0 = "puro humo/clickbait" y 10 = "contenido sólido y bien fundamentado".

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{
  "summary": "Resumen de 2-3 oraciones del contenido real del video",
  "facts": ["hecho verificable 1", "hecho verificable 2"],
  "smoke_signals": ["señal de humo/clickbait 1", "señal 2"],
  "verdict": "Veredicto final de 1-2 oraciones",
  "score": 7
}
"""


def _build_user_prompt(metadata: VideoMetadata, transcription: TranscriptionResult) -> str:
    desc = metadata.description[:500] if metadata.description else "N/A"
    return (
        f"Analiza este video:\n\n"
        f"**Plataforma:** {metadata.platform}\n"
        f"**Autor:** {metadata.author}\n"
        f"**Título:** {metadata.title}\n"
        f"**Duración:** {metadata.duration_seconds:.0f}s\n"
        f"**Descripción:** {desc}\n\n"
        f"**Transcripción completa:**\n{transcription.text}\n"
    )


def _parse_response(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    logger.warning("No se pudo parsear JSON de la respuesta del LLM")
    return {}


def check_ollama(settings: Settings) -> bool:
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        model_base = settings.ollama_model.split(":")[0]
        if not any(model_base in m for m in models):
            logger.warning(
                "Modelo '%s' no encontrado. Disponibles: %s",
                settings.ollama_model,
                ", ".join(models) or "(ninguno)",
            )
        return True
    except (httpx.HTTPError, httpx.ConnectError) as exc:
        logger.error("Ollama no disponible en %s: %s", settings.ollama_base_url, exc)
        return False


def analyze(
    metadata: VideoMetadata,
    transcription: TranscriptionResult,
    settings: Settings,
) -> AnalysisResult:
    user_prompt = _build_user_prompt(metadata, transcription)
    payload: dict[str, object] = {
        "model": settings.ollama_model,
        "system": SYSTEM_PROMPT,
        "prompt": user_prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
        },
    }

    think_setting = settings.ollama_think
    if think_setting is None and "gemma4" in settings.ollama_model.lower():
        think_setting = False
    if think_setting is not None:
        payload["think"] = think_setting

    try:
        with httpx.Client(timeout=settings.ollama_timeout) as client:
            resp = client.post(
                f"{settings.ollama_base_url}/api/generate",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_response = data.get("response", "")
            record_usage(
                output_dir=settings.output_dir,
                model=settings.ollama_model,
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                duration_ns=int(data.get("total_duration") or 0),
                source=metadata.title or metadata.url,
            )
    except httpx.HTTPError as exc:
        logger.error("Error llamando a Ollama: %s", exc)
        return AnalysisResult(
            summary="Error en llamada al LLM",
            verdict=f"No se pudo completar el análisis: {exc}",
            score=0,
            model_used=settings.ollama_model,
        )

    parsed = _parse_response(raw_response)
    return AnalysisResult(
        summary=parsed.get("summary", ""),
        facts=parsed.get("facts", []),
        smoke_signals=parsed.get("smoke_signals", []),
        verdict=parsed.get("verdict", ""),
        score=int(parsed.get("score", 5)),
        raw_response=raw_response,
        model_used=settings.ollama_model,
    )
