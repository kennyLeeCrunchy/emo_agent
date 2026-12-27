"""Streaming must expose progress before completion and never replay side effects."""

import json
from threading import Event

import pytest
from conftest import owner_client as TestClient

from backend.agent_orchestrator import AgentOrchestrator, StreamCancelled
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent, default_post_stream
from backend.fastapi_app import create_app
from backend.memory_service import MemoryService
from backend.security import SecuritySettings


def chunk(text="", finish=None, tools=None):
    return {"choices": [{"delta": {"content": text, "tool_calls": tools or []}, "finish_reason": finish}]}


def orchestrator(stream):
    def no_json(*args, **kwargs):
        raise AssertionError("streaming must not make a second JSON request")

    return AgentOrchestrator(agent=EmotionCompanionAgent(
        config=DeepSeekConfig(api_key="test-key"), post_json=no_json, post_stream=stream,
    ), memory=MemoryService())


def next_event(events):
    return next(frame for frame in events if frame.startswith("event:"))


def test_first_text_arrives_before_generation_finishes_and_memory_saves_once():
    release = Event()

    def upstream(*args, **kwargs):
        yield chunk("先慢慢呼吸。")
        assert release.wait(3)
        yield chunk("我在这里。", "stop")

    agent = orchestrator(upstream)
    events = agent.stream(message="我有些紧张", session_id="s1", user_id="u1", request_id="r1")
    try:
        assert "event: session" in next_event(events)
        assert "先慢慢呼吸。" in next_event(events)
        assert [m["role"] for m in agent.memory.get_messages("u1", "s1")] == ["user"]
        release.set()
        rest = "".join(events)
        assert "event: final" in rest
        assert "先慢慢呼吸。我在这里。" in rest
        saved = agent.memory.get_messages("u1", "s1")
        assert len(saved) == 2
        assert saved[-1]["content"] == "先慢慢呼吸。我在这里。"
    finally:
        release.set()
        events.close()


def test_cancel_closes_upstream_and_does_not_save_a_completed_reply():
    release, closed = Event(), Event()

    def upstream(*args, **kwargs):
        try:
            yield chunk("第一句。")
            assert release.wait(3)
            yield chunk("第二句。", "stop")
        finally:
            closed.set()

    agent = orchestrator(upstream)
    events = agent.stream(message="我很累", session_id="s1", user_id="u1")
    next_event(events)
    assert "第一句" in next_event(events)
    events.close()
    release.set()
    assert closed.wait(3)
    assert [m["role"] for m in agent.memory.get_messages("u1", "s1")] == ["user"]


def test_stream_collects_fragmented_tool_arguments_and_executes_once():
    requests = []

    def upstream(*args, **kwargs):
        requests.append(kwargs["payload"])
        if len(requests) == 1:
            yield chunk(tools=[{"index": 0, "id": "call-1", "function": {"name": "detect_", "arguments": '{"text":'}}])
            yield chunk(finish="tool_calls", tools=[{"index": 0, "function": {"name": "emotion", "arguments": '"焦虑"}'}}])
        else:
            yield chunk("我们慢慢聊。", "stop")

    agent = orchestrator(upstream)
    frames = "".join(agent.stream(message="我有些焦虑", session_id="s1"))
    assert frames.count("event: tool_start") == 1
    assert frames.count("event: tool_result") == 1
    assert frames.index("event: tool_start") < frames.index("event: tool_result") < frames.index("event: delta")
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert requests[1]["messages"][-1]["tool_call_id"] == "call-1"
    assert '"provider": "deepseek"' in frames


def test_stream_continues_length_limited_text_without_duplicating_prefix():
    requests = []

    def upstream(*args, **kwargs):
        requests.append(kwargs["payload"])
        yield chunk("先慢慢" if len(requests) == 1 else "呼吸一下。", "length" if len(requests) == 1 else "stop")

    frames = list(orchestrator(upstream).stream(message="我有些紧张", session_id="s1"))
    deltas = [json.loads(frame.split("data: ", 1)[1])["text"] for frame in frames if frame.startswith("event: delta")]
    assert "".join(deltas) == "先慢慢呼吸一下。"
    assert "tools" not in requests[1]
    final = json.loads(next(frame for frame in frames if frame.startswith("event: final")).split("data: ", 1)[1])
    assert final["response"] == "先慢慢呼吸一下。"


def test_failed_partial_stream_has_error_event_and_no_fallback_or_final(tmp_path):
    def upstream(*args, **kwargs):
        yield chunk("我在听。")
        raise RuntimeError("private upstream failure")

    agent = orchestrator(upstream)
    client = TestClient(create_app(
        orchestrator=agent, agent=agent.agent, memory=agent.memory,
        analyzer=object(), frontend_dist=None, security=SecuritySettings(llm_budget_db=str(tmp_path / "quota.sqlite3")),
    ))
    response = client.post("/api/agent/chat/stream", json={"message": "我很累", "session_id": "s1"})
    assert response.status_code == 200
    assert "我在听。" in response.text
    assert "event: error" in response.text
    assert "event: final" not in response.text
    assert "private" not in response.text


def test_upstream_transport_requests_sse_and_closes_response(monkeypatch):
    calls, closed = [], []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def raise_for_status(self):
            pass

        def iter_lines(self, **kwargs):
            assert kwargs == {"chunk_size": 1, "decode_unicode": True}
            yield ": keepalive"
            yield "data: " + json.dumps(chunk("你好", "stop"))
            yield "data: [DONE]"

    def post(url, **kwargs):
        calls.append(kwargs)
        return Response()

    monkeypatch.setattr("requests.post", post)
    assert list(default_post_stream("url", {}, {"model": "test"}, 30)) == [chunk("你好", "stop")]
    assert calls[0]["stream"] is True
    assert calls[0]["json"]["stream"] is True
    assert closed == [True]


def test_tool_fragment_cancellation_closes_the_transport():
    closed = []

    def upstream(*args, **kwargs):
        try:
            yield chunk(tools=[{"index": 0, "function": {"arguments": "{"}}])
        finally:
            closed.append(True)

    def cancel(text):
        raise StreamCancelled()

    with pytest.raises(StreamCancelled):
        orchestrator(upstream)._post_chat_stream({}, cancel)
    assert closed == [True]


def test_audio_upload_can_stream_analysis_then_reply_without_losing_audio_history(monkeypatch, tmp_path):
    class Analyzer:
        def analyze(self, *args, **kwargs):
            return {"asr_text": "今天有点累。", "fusion_prediction": "sad"}

    requests = []

    def upstream(*args, **kwargs):
        requests.append(kwargs["payload"])
        yield chunk("我听见了。")
        yield chunk("我们慢慢聊。", "stop")

    monkeypatch.setattr("backend.fastapi_app.AUDIO_ROOT", tmp_path)
    agent = orchestrator(upstream)
    client = TestClient(create_app(
        orchestrator=agent, agent=agent.agent, memory=agent.memory,
        analyzer=Analyzer(), frontend_dist=None, security=SecuritySettings(llm_budget_db=str(tmp_path / "quota.sqlite3")),
    ))
    response = client.post("/api/analyze-audio", content=b"test-audio", headers={
        "Content-Type": "audio/wav", "Accept": "text/event-stream",
        "X-User-Id": "u1", "X-Session-Id": "s1", "X-Request-Id": "r1",
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.index("event: analysis") < response.text.index("event: delta")
    assert "我听见了。我们慢慢聊。" in response.text
    saved = agent.memory.get_messages(client.app.state.access.profile["user_id"], "s1")
    assert len(saved) == 2
    assert saved[0]["content"] == "今天有点累。"
    assert saved[0]["audio_url"].startswith("/api/audio/s1/")
    assert saved[-1]["content"] == "我听见了。我们慢慢聊。"
    assert agent.memory.get_session(client.app.state.access.profile["user_id"], "s1")["latest_analysis"]["fusion_prediction"] == "sad"
    assert requests[0]["messages"][-1]["content"].find("今天有点累") >= 0


def test_partial_audio_reply_is_not_replaced_by_a_local_fallback():
    def upstream(*args, **kwargs):
        yield chunk("我在听。")
        raise RuntimeError("disconnected")

    events = orchestrator(upstream).stream(audio_analysis={"asr_text": "我很累"}, session_id="s1")
    frames = []
    with pytest.raises(RuntimeError, match="disconnected"):
        frames.extend(events)
    assert "event: delta" in "".join(frames)
    assert "event: final" not in "".join(frames)


def test_tool_failure_never_replays_an_already_started_tool(monkeypatch):
    def upstream(*args, **kwargs):
        yield chunk(finish="tool_calls", tools=[{"index": 0, "id": "c1", "function": {"name": "detect_emotion", "arguments": "{}"}}])

    agent = orchestrator(upstream)
    calls = []

    def failing_tool(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("tool failed")

    monkeypatch.setattr(agent.tools, "execute", failing_tool)
    with pytest.raises(RuntimeError, match="tool failed"):
        list(agent.stream(message="我很累", session_id="s1"))
    assert calls == [True]
