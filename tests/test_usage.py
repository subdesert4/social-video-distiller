"""Tests para el registro de uso de tokens y cálculo de ahorro."""
from __future__ import annotations
from pathlib import Path
from rich.console import Console
from distiller.usage import (
    estimate_cloud_cost,
    load_usage_records,
    print_usage_stats,
    record_usage,
)


def test_record_and_load_usage(tmp_path: Path) -> None:
    record_usage(
        output_dir=tmp_path,
        model="gemma4:12b-16k",
        prompt_tokens=1000,
        completion_tokens=250,
        duration_ns=2_500_000_000,
        source="Video prueba",
    )
    records = load_usage_records(tmp_path)
    assert len(records) == 1
    assert records[0].model == "gemma4:12b-16k"
    assert records[0].prompt_tokens == 1000
    assert records[0].completion_tokens == 250
    assert records[0].total_tokens == 1250
    assert records[0].duration_seconds == 2.5


def test_record_usage_ignores_zero_tokens(tmp_path: Path) -> None:
    record_usage(output_dir=tmp_path, model="gemma4:12b-16k", prompt_tokens=0, completion_tokens=0)
    assert load_usage_records(tmp_path) == []


def test_estimate_cloud_cost() -> None:
    cost = estimate_cloud_cost(1_000_000, 1_000_000, "GPT-4o")
    assert cost == 12.50


def test_print_usage_stats_with_data(tmp_path: Path) -> None:
    record_usage(
        output_dir=tmp_path,
        model="gemma4:12b-16k",
        prompt_tokens=5000,
        completion_tokens=1000,
        source="Demo",
    )
    console = Console(record=True, width=120)
    print_usage_stats(tmp_path, console)
    output = console.export_text()
    assert "gemma4:12b-16k" in output
    assert "6,000" in output
    assert "GPT-4o" in output
