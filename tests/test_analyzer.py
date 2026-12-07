"""Tests para el módulo analizador y mock de Ollama."""
from __future__ import annotations
import json
import httpx
import pytest
from pytest_mock import MockerFixture
from distiller.analyzer import analyze, check_ollama, _parse_response
from distiller.config import Settings
from distiller.schemas import VideoMetadata, TranscriptionResult


@pytest.fixture
def dummy_metadata() -> VideoMetadata:
    return VideoMetadata(
        url="https://tiktok.com/@user/video/123",
        title="Gana 1000 dólares diarios con IA",
        author="CryptoMaster",
        platform="TikTok",
        duration_seconds=55.0,
    )


@pytest.fixture
def dummy_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        text="Solo necesitas esta herramienta secreta y te harás rico mañana.",
        language="es",
        language_probability=0.99,
    )


def test_parse_response_clean_json() -> None:
    raw = '{"summary": "Test", "facts": [], "smoke_signals": ["Humo"], "verdict": "Malo", "score": 1}'
    res = _parse_response(raw)
    assert res["score"] == 1
    assert res["summary"] == "Test"


def test_parse_response_markdown_json() -> None:
    raw = 'Aquí tienes:\n```json\n{"summary": "Test", "facts": [], "smoke_signals": [], "verdict": "Ok", "score": 8}\n```'
    res = _parse_response(raw)
    assert res["score"] == 8


def test_analyze_mock_success(
    mocker: MockerFixture,
    dummy_metadata: VideoMetadata,
    dummy_transcription: TranscriptionResult,
) -> None:
    mock_llm_json = {
        "summary": "Promesa de dinero fácil con IA.",
        "facts": [],
        "smoke_signals": ["Falsa promesa de enriquecimiento rápido"],
        "verdict": "Estafa típica de clickbait.",
        "score": 1,
    }

    mock_resp = mocker.MagicMock()
    mock_resp.json.return_value = {"response": json.dumps(mock_llm_json)}
    mock_resp.raise_for_status.return_value = None

    mocker.patch("httpx.Client.post", return_value=mock_resp)

    settings = Settings()
    result = analyze(dummy_metadata, dummy_transcription, settings)

    assert result.score == 1
    assert len(result.smoke_signals) == 1
    assert "Falsa promesa" in result.smoke_signals[0]


def test_check_ollama(mocker: MockerFixture) -> None:
    mock_resp = mocker.MagicMock()
    mock_resp.json.return_value = {"models": [{"name": "gemma4:12b-16k"}]}
    mock_resp.raise_for_status.return_value = None
    mocker.patch("httpx.get", return_value=mock_resp)

    settings = Settings(ollama_model="gemma4:12b-16k")
    assert check_ollama(settings) is True


def test_analyze_gemma4_disables_think_and_uses_timeout(
    mocker: MockerFixture,
    dummy_metadata: VideoMetadata,
    dummy_transcription: TranscriptionResult,
) -> None:
    mock_resp = mocker.MagicMock()
    mock_resp.json.return_value = {"response": '{"summary": "Ok", "facts": [], "smoke_signals": [], "verdict": "Ok", "score": 7}'}
    mock_resp.raise_for_status.return_value = None

    mock_client_cls = mocker.patch("httpx.Client")
    mock_client = mock_client_cls.return_value.__enter__.return_value
    mock_client.post.return_value = mock_resp

    settings = Settings(ollama_model="gemma4:12b-16k", ollama_timeout=420.0)
    result = analyze(dummy_metadata, dummy_transcription, settings)

    assert result.score == 7
    mock_client_cls.assert_called_once_with(timeout=420.0)
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert sent_payload["think"] is False
