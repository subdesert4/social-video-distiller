"""Esquemas Pydantic para la pipeline."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field


class TranscriptionSegment(BaseModel):
    start: float
    end: float
    text: str


class VideoMetadata(BaseModel):
    url: str
    title: str = "Sin título"
    author: str = "Desconocido"
    platform: str = "desconocida"
    duration_seconds: float = 0.0
    upload_date: str | None = None
    description: str = ""
    audio_path: Path | None = None


class TranscriptionResult(BaseModel):
    text: str
    language: str = "unknown"
    language_probability: float = 0.0
    segments: list[TranscriptionSegment] = Field(default_factory=list)
    duration_seconds: float = 0.0


class AnalysisResult(BaseModel):
    summary: str = ""
    facts: list[str] = Field(default_factory=list)
    smoke_signals: list[str] = Field(default_factory=list)
    verdict: str = ""
    score: int = Field(default=5, ge=0, le=10)
    raw_response: str = ""
    model_used: str = ""


class DistillerOutput(BaseModel):
    metadata: VideoMetadata
    transcription: TranscriptionResult
    analysis: AnalysisResult
    processed_at: datetime = Field(default_factory=datetime.now)
    output_path: Path | None = None
