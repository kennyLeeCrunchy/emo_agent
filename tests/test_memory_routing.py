"""P3.6.1: keep personal recall separate from public search before building context."""
import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from backend.agent_orchestrator import AgentOrchestrator, PREFERENCE_GUIDANCE
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent
from backend.fastapi_app import create_app
from backend.memory_policy import Settings, update_settings
from backend.memory_service import MemoryService
from backend.security import SecuritySettings


@pytest.mark.parametrize("question", [
    "你还记得我喜欢什么吗", "查询我现在的偏好", "我上次说过要去哪里",
    "我的后端语言偏好目前是什么", "回顾我们之前讨论的方案", "你对我了解多少",
    "我今天很焦虑怎么办", "我现在通常用什么写代码", "昨天我提过的编辑器叫什么",
    "以前我们讨论过哪些方案", "目前我通常用什么语言", "我最近通常会用哪个工具",
    "帮我查一下我的偏好", "你还记得咱们约好的事吗", "我通常用什么编辑器",
    "我平时更偏爱哪种风格", "你上次推荐我用什么语言", "不要联网，回顾我的回答习惯",
])
def test_personal_intent_independent_of_punctuation(question):
    for suffix in ("", "？", "?", "？！"):
        assert AgentOrchestrator.text_route(question + suffix) == "chat"


@pytest.mark.parametrize(("question", "expected"), [
    ("我想知道 SQLite 和 Redis 的区别？", "auto"),
    ("Godot 是什么？", "auto"),
    ("什么是个人信息保护法？", "auto"),
    ("哪些品牌的编辑器比较热门？", "auto"),
    ("我想知道今天的天气？", "required"),
    ("昨天我错过了比赛，帮我查一下赛果", "required"),
    ("帮我搜索 Rust 最新版本", "required"),
    ("现在美元汇率是多少？", "required"),
    ("今年世界杯决赛赛程", "required"),
])
def test_public_questions_never_receive_private_history(question, expected):
    calls = []

    def post(url, headers, payload, timeout):
        calls.append((url, payload))
        return {"output_text": "公开结果"}

    with closing(MemoryService()) as memory:
        update_settings(memory.personal, "u", Settings(auto_save=True, cloud_reply=True))
        AgentOrchestrator(memory=memory, agent=EmotionCompanionAgent(config=DeepSeekConfig())).chat(
            "以后先给结论", session_id="s", user_id="u")
        memory.append_message("u", "s", "user", "私有历史标识")
        agent = AgentOrchestrator(agent=EmotionCompanionAgent(
            config=DeepSeekConfig(api_key="stub"), post_json=post), memory=memory)
        result = agent.chat(question, session_id="s", user_id="u")
        assert not result.fallback_reason
        (url, payload), = calls
        assert url.endswith("/responses")
        assert payload["input"] == [{"role": "user", "content": question}]
        assert PREFERENCE_GUIDANCE not in payload["instructions"]
        assert payload["tool_choice"] == ("auto" if expected == "auto" else {"type": "web_search"})
        assert all(token not in json.dumps(payload, ensure_ascii=False)
                   for token in ("私有历史标识", "reply.structure", "先给结论"))


@pytest.mark.parametrize("question", [
    "根据我喜欢的语言，联网查一下最新文档",
    "你记得我的偏好吗？顺便搜索一下附近的书店",
    "我喜欢什么？查一下相关公开资料",
    "今天的天气适合我上次说过的计划吗？",
    "我喜欢的歌手最近有什么演出？",
    "帮我联网搜索我们之前讨论过的项目",
])
def test_mixed_input_does_not_compact_or_send_even_for_stream(question):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external call")

    with closing(MemoryService()) as memory:
        agent = AgentOrchestrator(memory=memory, agent=EmotionCompanionAgent(
            config=DeepSeekConfig(api_key="stub"), post_json=forbidden, post_stream=forbidden))
        for i in range(22):
            memory.append_message("u", "s", "user", f"私人历史 {i}")
        frames = "".join(agent.stream(message=question, user_id="u", session_id="s"))
        assert "没有联网搜索" in frames and "event: done" in frames
        assert "event: tool_start" not in frames and "私人历史" not in frames
        assert not memory.get_session_summary("u", "s")


@pytest.mark.parametrize("stream", [True, False])
def test_budget_matches_actual_route_and_local_clarification_is_free(tmp_path, stream):
    def post(url, headers, payload, timeout):
        assert url.endswith("/chat/completions")
        return {"choices": [{"message": {"content": "已读取"}}]}

    def upstream(url, headers, payload, timeout):
        assert url.endswith("/chat/completions")
        yield {"choices": [{"delta": {"content": "已读取"}, "finish_reason": "stop"}]}

    settings = SecuritySettings(public_mode=True, proxy_secret="s"*64, llm_web_search_cost=4,
                                llm_max_tool_rounds=2, llm_upstream_calls_per_day=2,
                                llm_upstream_calls_per_user_per_day=2, expensive_requests_per_minute=10,
                                llm_budget_db=str(tmp_path / "quota.sqlite3"))
    agent = EmotionCompanionAgent(config=DeepSeekConfig(api_key="stub"), post_json=post, post_stream=upstream)
    with closing(MemoryService()) as memory, TestClient(create_app(
        agent=agent, memory=memory, frontend_dist=None, security=settings
    )) as client:
        path = "/api/agent/chat" + ("/stream" if stream else "")
        headers = {"X-Emo-Proxy-Secret": "s"*64, "X-Emo-User-Id": "visitor"}
        def request(message):
            return client.post(path, headers=headers, json={"message": message})
        assert request("帮我查询天气").status_code == 429
        assert "没有联网搜索" in request("我喜欢的语言有什么最新版本？").text
        assert "已读取" in request("你还记得我喜欢什么吗？").text
        assert request("我喜欢什么？").status_code == 429


def test_natural_question_benchmark_preserves_transport_counts(monkeypatch):
    from benchmarks.p35 import chat

    class StubClient:
        def __init__(self):
            self.config = DeepSeekConfig(api_key="stub")
            self.calls = []

        def post(self, url, headers, payload, timeout):
            assert PREFERENCE_GUIDANCE in payload["messages"][0]["content"]
            self.calls.append({"model": "stub"})
            return {"choices": [{"message": {"content": "没有进行语义评分"}}]}

    monkeypatch.setattr(chat, "Live", StubClient)
    run = chat.probe(live_natural=True)
    assert chat.stats(run)["requests"] == sum(len(p["calls"]) for p in run["pairs"]) == 6
    assert chat.stats(run)["natural_payload_exact"] == 6
    assert all(p["natural"]["answer"] and p["granted"]["answer"] is None for p in run["pairs"])
