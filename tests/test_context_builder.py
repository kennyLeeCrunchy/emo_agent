import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from backend.agent_orchestrator import AgentOrchestrator
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent
from backend.context_builder import ContextBudget, ContextBuilder, estimate_tokens
from backend.fastapi_app import create_app
from backend.memory_service import MemoryService
from backend.personal_memory import Create, Update
from conftest import owner_client

URL = "/api/memory/context"


@pytest.fixture
def memory():
    with closing(MemoryService()) as service:
        yield service


def add(memory, key, text, *, kind="fact", scope="global", user="u", **extra):
    return memory.personal.write(user, Create(kind=kind, scope=scope, slot_key=key, content=text, **extra))


def test_scope_rank_revisions_and_deduplication(memory):
    row = add(memory, "storage", "旧库")
    memory.personal.write("u", Update(content="记忆库使用 SQLite", expected_revision=1), row["item_id"])
    add(memory, "proposal", "未经确认", candidate=True)
    add(memory, "other", "别人的记忆", user="other")
    add(memory, "time", "过期", valid_until="2020-01-01T00:00:00Z")
    add(memory, "p", "项目记录", scope="project/emo")
    add(memory, "email", "无关事件", kind="episode")
    add(memory, "future", "考虑换数据库", assertion_type="tentative")
    add(memory, "city", "上海")
    add(memory, "CITY", "上海")
    result = ContextBuilder(memory).build("u", "记忆库", target="local", budget=ContextBudget(500))
    data = json.loads(result.memory)
    assert [r["value"] for r in data["memories"]] == ["记忆库使用 SQLite", "上海"]
    assert result.references[0] == {"item_id": row["item_id"], "revision": 2, "scope": "global"}
    memory.personal.decide("u", row["item_id"], 2, False)
    assert (
        "SQLite"
        not in ContextBuilder(memory).build("u", "记忆库", target="local", budget=ContextBudget(500)).memory
    )


def test_tentative_is_never_promoted_to_cloud_preference(memory):
    memory.allow_cloud_preferences = True
    add(memory, "location", "考虑上海", kind="preference", assertion_type="tentative")
    b = ContextBuilder(memory)
    assert (
        json.loads(b.build("u", "上海", target="local", budget=ContextBudget(100)).memory)["memories"][0][
            "assertion"
        ]
        == "tentative"
    )
    assert b.build("u", "上海", target="cloud", budget=ContextBudget(100)).memory == ""
    assert memory.search("u", "上海", outbound=True)["preferences"] == []


def test_same_fact_across_budgets_and_destinations(memory):
    add(memory, "language", "中文", kind="preference")
    add(memory, "private", "本地事实")
    builder = ContextBuilder(memory)
    assert builder.build("u", "中文", target="cloud", budget=ContextBudget(512)).memory == ""
    memory.allow_cloud_preferences = True
    local = builder.build("u", "中文", target="local", budget=ContextBudget(80, max_items=1))
    cloud = builder.build("u", "中文", target="cloud", budget=ContextBudget(4096))
    assert local.memory == cloud.memory and local.references == cloud.references
    assert "中文" in cloud.memory and "本地事实" not in cloud.memory


@pytest.mark.parametrize("budget", [0, 1, 35, 100, 2048])
def test_no_partial_records_or_invalid_json(memory, budget):
    add(memory, "short", "可用")
    add(memory, "large", "长" * 3500, kind="preference")
    recent = [{"role": "user", "content": "x" * 3500}, {"role": "assistant", "content": "你好"}]
    r = ContextBuilder(memory).build(
        "u", "", target="local", budget=ContextBudget(budget), recent=recent, summary={"summary": "旧" * 3000}
    )
    assert r.estimated_tokens == estimate_tokens(r.memory) + (estimate_tokens(r.history) if r.history else 0)
    assert r.estimated_tokens <= budget
    if r.memory:
        assert json.loads(r.memory)["memories"][0]["value"] == "可用"
    if budget >= 100:
        assert r.memory and r.history[-1] == recent[-1]
    assert "长" not in r.memory and "旧" not in r.memory


def test_grants_cannot_expand_context(memory):
    app = create_app(memory=memory)
    client = owner_client(app)
    user = client.get("/api/me").json()["user_id"]
    add(memory, "global", "全局秘密", user=user)
    add(memory, "pet", "咖喱狗", user=user, scope="project/emo")
    memory.append_message(user, "s", "user", "私人会话")
    scope = {"scope": "project/emo"}
    grant = client.post("/api/memory/grants", json={**scope, "client_name": "coder"}).json()
    other = TestClient(app, headers={"Authorization": "Bearer " + grant["token"]})
    assert "咖喱狗" in other.post(URL, json=scope).json()["memory"]
    for payload in ({}, dict(scope, session_id="s"), dict(scope, target="cloud")):
        assert other.post(URL, json=payload).status_code == 403
    assert client.post(URL, json=dict(scope, session_id="s")).status_code == 404
    assert client.post(URL, json={"user_id": "someone"}).status_code == 422
    client.delete("/api/memory/grants/" + grant["grant_id"])
    assert other.post(URL, json=scope).status_code == 403


def test_session_uses_only_unsummarized_tail_and_respects_forget(memory):
    c = owner_client(create_app(memory=memory))
    user = c.get("/api/me").json()["user_id"]
    first = memory.append_message(user, "s", "user", "old")
    memory.save_session_summary(user, "s", {"text": "past"}, first["id"], 1, "test", 0)
    memory.append_message(user, "s", "assistant", "recent")
    add(
        memory,
        "temp",
        "temp",
        user=user,
        sources=[{"source_kind": "message", "source_ref": str(first["id"]), "session_id": "s"}],
    )
    preview = c.post(URL, json={"session_id": "s"}).json()
    assert preview["history"] == [{"role": "assistant", "content": "recent"}]
    assert "past" in preview["memory"]
    memory.personal.delete(user, preview["references"][0]["item_id"], 1)
    clean = c.post(URL, json={"session_id": "s"}).json()
    assert clean["history"] == [] and clean["memory"] == ""


def test_real_prompt_and_native_search_are_separate(memory):
    memory.allow_cloud_preferences = True
    add(memory, "tone", "温和并简洁", kind="preference")
    add(memory, "secret", "不出站")
    prompts = []

    def post(url, headers, payload, timeout):
        prompts.append(json.dumps(payload, ensure_ascii=False))
        if url.endswith("/responses"):
            return {"output_text": "搜索结果"}
        return {"choices": [{"message": {"role": "assistant", "content": "好的"}}]}

    agent = AgentOrchestrator(
        memory=memory, agent=EmotionCompanionAgent(config=DeepSeekConfig(api_key="test"), post_json=post)
    )
    agent.chat("我很累", user_id="u", session_id="s")
    agent.chat_from_audio({"asr_text": "语音消息", "fusion_prediction": "happy"}, user_id="u", session_id="s")
    agent.chat("搜索今天的天气", user_id="u", session_id="s")
    assert len(prompts) == 3
    assert all("温和并简洁" in p for p in prompts[:2])
    assert "语音消息" in prompts[1]
    assert "温和并简洁" not in prompts[-1] and "语音消息" not in prompts[-1]
    assert all("不出站" not in p for p in prompts)
