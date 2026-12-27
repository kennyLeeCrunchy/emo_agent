"""Speech API contracts without contacting the online service."""

import asyncio
import sys
from types import SimpleNamespace

import pytest
from conftest import owner_client as TestClient

from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent
from backend.fastapi_app import create_app
from backend.memory_service import MemoryService
from backend.security import SecuritySettings


@pytest.fixture
def speech_service(monkeypatch):
    calls = []

    class Communicate:
        def __init__(self, text, **settings):
            calls.append({"text": text, **settings})

        async def stream(self):
            yield {"type": "SentenceBoundary", "text": "你好"}
            yield {"type": "audio", "data": b"first-"}
            yield {"type": "audio", "data": b"second"}

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Communicate))
    return calls, Communicate


def make_client(**security):
    return TestClient(create_app(
        analyzer=object(),
        agent=EmotionCompanionAgent(config=DeepSeekConfig(api_key=None)),
        memory=MemoryService(),
        frontend_dist=None,
        security=SecuritySettings(**security),
    ))


def test_speech_returns_mp3_in_order_with_chinese_female_voice(speech_service):
    calls, _ = speech_service
    response = make_client().post("/api/tts", json={"text": "  你好，我是心伴。  "})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == b"first-second"
    assert calls == [{
        "text": "你好，我是心伴。",
        "voice": "zh-CN-XiaoxiaoNeural",
        "connect_timeout": 10,
        "receive_timeout": 30,
    }]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": " \n\t"}, {"text": None}, {"text": 123}, {"text": []}, {"text": "字" * 12001}])
def test_invalid_text_is_rejected_before_online_synthesis(speech_service, payload):
    calls, _ = speech_service
    assert make_client().post("/api/tts", json=payload).status_code == 422
    assert calls == []


def test_speech_accepts_text_at_length_limit(speech_service):
    response = make_client().post("/api/tts", json={"text": "字" * 12000})
    assert response.status_code == 200


@pytest.mark.parametrize("failure", [RuntimeError("upstream private error"), asyncio.TimeoutError()])
def test_upstream_failure_never_returns_partial_audio(speech_service, monkeypatch, failure):
    _, communicate = speech_service

    async def failing_stream(self):
        yield {"type": "audio", "data": b"incomplete"}
        raise failure

    monkeypatch.setattr(communicate, "stream", failing_stream)
    response = make_client().post("/api/tts", json={"text": "你好"})

    assert response.status_code == (504 if isinstance(failure, asyncio.TimeoutError) else 502)
    assert response.json()["ok"] is False
    assert "private" not in response.text
    assert "incomplete" not in response.text


def test_empty_audio_is_an_error(speech_service, monkeypatch):
    _, communicate = speech_service

    async def empty_stream(self):
        yield {"type": "SentenceBoundary", "text": "你好"}

    monkeypatch.setattr(communicate, "stream", empty_stream)
    response = make_client().post("/api/tts", json={"text": "你好"})
    assert response.status_code == 502
    assert response.json()["error"] == "tts_unavailable"


def test_total_timeout_cancels_stalled_synthesis(speech_service, monkeypatch):
    _, communicate = speech_service
    cancelled = []
    wait_for = asyncio.wait_for

    async def stalled_stream(self):
        try:
            await asyncio.sleep(10)
            yield {"type": "audio", "data": b"late"}
        finally:
            cancelled.append(True)

    async def short_wait(awaitable, timeout):
        assert timeout == 60
        return await wait_for(awaitable, timeout=0.01)

    monkeypatch.setattr(communicate, "stream", stalled_stream)
    monkeypatch.setattr("backend.fastapi_app.asyncio.wait_for", short_wait)
    response = make_client().post("/api/tts", json={"text": "你好"})
    assert response.status_code == 504
    assert cancelled == [True]


def test_missing_dependency_does_not_prevent_backend_startup(monkeypatch):
    monkeypatch.setitem(sys.modules, "edge_tts", None)
    client = make_client()
    assert client.get("/api/health").status_code == 200
    response = client.post("/api/tts", json={"text": "你好"})
    assert response.status_code == 503
    assert response.json()["error"] == "tts_not_installed"


def test_public_speech_requires_auth_and_rate_limits_sentence_requests(speech_service):
    calls, _ = speech_service
    secret = "s" * 64
    client = make_client(public_mode=True, proxy_secret=secret, requests_per_minute=1)
    payload = {"text": "你好"}
    assert client.post("/api/tts", json=payload).status_code == 401
    assert calls == []
    headers = {"X-Emo-Proxy-Secret": secret, "X-Emo-User-Id": "browser-a"}
    assert client.post("/api/tts", json=payload, headers=headers).status_code == 200
    assert client.post("/api/tts", json=payload, headers=headers).status_code == 429
    assert len(calls) == 1


def test_sentence_speech_does_not_consume_the_six_per_minute_chat_limit(speech_service):
    client = make_client(expensive_requests_per_minute=1)
    for _ in range(3):
        assert client.post("/api/tts", json={"text": "一句话。"}).status_code == 200
