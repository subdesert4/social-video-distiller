"""Registro local de consumo de tokens de Ollama y cálculo de ahorro estimado vs nube."""
from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

logger = logging.getLogger(__name__)

# Tarifas de referencia por 1M de tokens (USD): (input_per_1m, output_per_1m)
CLOUD_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "GPT-4o": (2.50, 10.00),
    "Claude Sonnet": (3.00, 15.00),
    "Gemini Flash": (0.15, 0.60),
}


class UsageRecord(BaseModel):
    timestamp: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    duration_seconds: float = 0.0
    source: str = ""


def get_usage_log_path(output_dir: Path) -> Path:
    return output_dir / ".distiller_usage.jsonl"


def record_usage(
    output_dir: Path,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    duration_ns: int = 0,
    source: str = "",
) -> None:
    """Guarda un registro de uso de tokens en formato JSONL."""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return

    log_path = get_usage_log_path(output_dir)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = UsageRecord(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            duration_seconds=round(duration_ns / 1_000_000_000, 2) if duration_ns else 0.0,
            source=source,
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
    except OSError as exc:
        logger.warning("No se pudo guardar el registro de uso: %s", exc)


def load_usage_records(output_dir: Path) -> list[UsageRecord]:
    log_path = get_usage_log_path(output_dir)
    if not log_path.exists():
        return []

    records: list[UsageRecord] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(UsageRecord.model_validate_json(line))
        except Exception:
            continue
    return records


def estimate_cloud_cost(prompt_tokens: int, completion_tokens: int, provider: str) -> float:
    in_price, out_price = CLOUD_PRICING_USD_PER_1M[provider]
    return (prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price


def print_usage_stats(output_dir: Path, console: Console) -> None:
    records = load_usage_records(output_dir)
    if not records:
        console.print(
            "[yellow]Aún no hay registros de uso de Ollama.[/yellow]\n"
            f"Se guardarán automáticamente en [dim]{get_usage_log_path(output_dir)}[/dim] "
            "cuando analices un video sin `--skip-analysis`."
        )
        return

    by_model: dict[str, dict[str, int | float]] = {}
    total_prompt = 0
    total_completion = 0

    for rec in records:
        total_prompt += rec.prompt_tokens
        total_completion += rec.completion_tokens
        bucket = by_model.setdefault(
            rec.model,
            {"runs": 0, "prompt": 0, "completion": 0, "total": 0},
        )
        bucket["runs"] += 1
        bucket["prompt"] += rec.prompt_tokens
        bucket["completion"] += rec.completion_tokens
        bucket["total"] += rec.total_tokens

    table = Table(title="📊 Uso Local de Ollama (social-video-distiller)")
    table.add_column("Modelo", style="cyan")
    table.add_column("Análisis", justify="right")
    table.add_column("Input tokens", justify="right")
    table.add_column("Output tokens", justify="right")
    table.add_column("Total tokens", justify="right", style="bold")
    table.add_column("Costo local", justify="right", style="green")

    for model_name, stats in by_model.items():
        table.add_row(
            model_name,
            str(stats["runs"]),
            f"{stats['prompt']:,}",
            f"{stats['completion']:,}",
            f"{stats['total']:,}",
            "$0.00",
        )

    console.print(table)
    console.print(
        f"\n[bold]Total acumulado:[/bold] {len(records)} análisis | "
        f"{total_prompt + total_completion:,} tokens "
        f"({total_prompt:,} in / {total_completion:,} out)"
    )

    savings_table = Table(title="💰 Ahorro Estimado vs APIs en la Nube")
    savings_table.add_column("Referencia Nube", style="magenta")
    savings_table.add_column("Costo Equivalente (USD)", justify="right", style="green")

    for provider in CLOUD_PRICING_USD_PER_1M:
        cost = estimate_cloud_cost(total_prompt, total_completion, provider)
        savings_table.add_row(provider, f"${cost:.4f}")

    console.print(savings_table)
