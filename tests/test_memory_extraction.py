import json
import sqlite3
from contextlib import closing

import pytest

from backend import memory_schema
from backend.agent_orchestrator import AgentOrchestrator
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent
from backend.context_builder import ContextBuilder, ContextBudget, estimate_tokens
from backend.fastapi_app import create_app
from backend.memory_policy import Settings, settings, update_settings
from backend.memory_service import MemoryService
from backend.personal_memory import Create, Search
from conftest import owner_client


def configure(m, **changes):
    current, _ = settings(m._connection, "u")
    return update_settings(m.personal, "u", Settings(**{**current.model_dump(), **changes}))


@pytest.fixture
def m():
    with closing(MemoryService()) as memory:
        configure(memory, auto_save=True)
        yield memory


def agent(m, post=None):
    cfg = DeepSeekConfig(api_key="stub" if post else None, summary_retry_delay_seconds=0)
    return AgentOrchestrator(memory=m, agent=EmotionCompanionAgent(config=cfg, post_json=post))


def chat(m, text, sid="s"):
    return agent(m).chat(text, session_id=sid, user_id="u")


def rows(m):
    return m.personal.list("u", Search())


def context(m, target="cloud"):
    return ContextBuilder(m).build("u", "", target=target, budget=ContextBudget(512)).memory


def source(m, text="我平常用 VS Code 编程", sid="s", req="1"):
    return m.append_message("u", sid, "user", text, request_id=req)


def proposal(mid, **changes):
    return {**dict(message_id=mid, quote="VS Code", slot_key="development.preferred_editor",
                   value="VS Code", sensitivity="normal"), **changes}


def test_v2_upgrade_and_restart(tmp_path):
    path = tmp_path / "v2.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(memory_schema.BASE + memory_schema.EXTENSION + memory_schema.IDENTITY +
                         "PRAGMA user_version=2; INSERT INTO sessions(session_id,user_id,created_at,updated_at)"
                         " VALUES('s','u','y','y');")
    with closing(MemoryService(path)) as memory:
        assert memory.get_session("u", "s")
        assert not settings(memory._connection, "u")[0].auto_save
        configure(memory, auto_save=True)
        chat(memory, "以后先给结论")
    with closing(MemoryService(path)) as memory:
        assert rows(memory)[0]["content"] == "先给结论"
        assert settings(memory._connection, "u")[0].auto_save
    assert len(list(tmp_path.glob("*.v2-*.sqlite3"))) == 1


def test_owner_settings_do_not_accept_grant_or_overwrite_newer_policy():
    with closing(MemoryService()) as memory, owner_client(create_app(memory=memory)) as client:
        path = "/api/memory/settings"
        payload = client.get(path).json()
        assert payload == dict(auto_save=False, cloud_reply=False, cloud_development=False, revision=0)
        payload.update(auto_save=True, cloud_reply=True)
        assert client.put(path, json=payload).json()["revision"] == 1
        assert client.put(path, json=payload).status_code == 409
        assert client.put(path, json=dict(payload, user_id="other")).status_code == 422
        token = client.post("/api/memory/grants", json={"client_name": "reader", "scope": "global"}).json()
        auth = {"Authorization": "Bearer " + token["token"]}
        assert client.put(path, json=payload, headers=auth).status_code == 403
        assert client.get(path, headers=auth).status_code == 403
        client.post("/api/agent/chat", json={"message": "以后回答我先给结论"})
        assert client.get("/api/memory/items").json()["items"][0]["decision_by"] == "rule"
        assert client.delete("/api/memory").status_code == 200
        assert not client.get(path).json()["cloud_reply"]


def test_short_turns_version_and_sources(m):
    chat(m, "以后回答我先给结论，不要啰嗦。")
    first, = rows(m)
    assert first["decision_by"] == "rule" and first["assertion_type"] == "explicit"
    assert first["policy_version"] == "p3.6.3"
    chat(m, "以后先给结论", "new")
    assert len(m.personal.sources("u", first["item_id"])) == 2
    chat(m, "这次详细讲")
    chat(m, "以后先讲过程")
    chat(m, "以后回答简单一点")
    assert {r["content"] for r in rows(m)} == {"简洁", "先讲过程"}
    chat(m, "你记错了，以后先给结论")
    versions = m.personal.history("u", first["item_id"])
    assert [r["status"] for r in versions] == ["active", "revoked", "superseded"]
    assert versions[0]["based_on_revision"] == 2
    assert not m.personal.list("other", Search())


@pytest.mark.parametrize("text", [
    "假如我喜欢用 Rust 写后端", "这次只说结论", "朋友说以后先给结论",
    "这个项目用 Rust 写后端", "我考虑用 Rust 写后端", "不要记住我喜欢用 Python 写后端",
])
def test_no_accidental_writes(m, text):
    chat(m, text)
    assert not m.personal.list("u", Search(), "all")


def test_multivalue_deny_and_forget(m):
    chat(m, "我喜欢用 Python 和 Rust 写后端")
    assert rows(m)[0]["content"] == "Python、Rust"
    chat(m, "我现在更喜欢用 Rust 写后端")
    assert rows(m)[0]["content"] == "Rust"
    chat(m, "我根本没说过我喜欢 Rust")
    assert not rows(m)
    chat(m, "忘掉我的后端语言偏好")
    assert not m.personal.list("u", Search(), "all")
    assert m._connection.execute("SELECT count(*) FROM memory_extraction_blocks").fetchone()[0] >= 2
    chat(m, "我喜欢用 Python 写后端")
    assert rows(m)[0]["content"] == "Python"


def test_classified_egress(m):
    chat(m, "以后回答先给结论")
    chat(m, "我喜欢用 Python 写后端")
    assert "先给结论" in context(m, "local") and not context(m)
    m.allow_cloud_preferences = True
    assert not context(m)
    configure(m, cloud_reply=True)
    assert json.loads(context(m)) == {"memories": [{"key": "reply.structure", "value": "先给结论"}]}
    assert m.search("u", "", outbound=True)["preferences"] == json.loads(context(m))["memories"]
    configure(m, cloud_development=True, cloud_reply=False)
    assert "Python" in context(m) and "先给结论" not in context(m)
    m.personal.write("u", Create(kind="preference", slot_key="development.preferred_editor", content="秘密正文"))
    assert "秘密正文" not in context(m)
    configure(m, cloud_development=False)
    assert not m.search("u", "", outbound=True)["preferences"] and not context(m)


def test_disabled_and_imported_history_excluded(m):
    configure(m, auto_save=False)
    old = source(m)
    configure(m, auto_save=True)
    injected = source(m, req=None)
    current = source(m, req="new")
    batch = [old, injected, current]
    revision = m.extraction.prepare("u", "s", batch)
    assert [bool(msg.get("extractable")) for msg in batch] == [False, False, True]
    m.extraction.finish("u", "s", batch, revision, [proposal(old["id"]), proposal(injected["id"])])
    assert not rows(m)


@pytest.mark.parametrize("change", ["edit", "delete", "revoke", "scope", "source"])
def test_late_result_cannot_win(m, change):
    batch = [source(m)]
    revision = m.extraction.prepare("u", "s", batch)
    if change == "edit":
        m.personal.write("u", Create(kind="preference", slot_key="development.preferred_editor", content="Vim"))
    elif change == "delete":
        item = m.personal.write("u", Create(kind="preference", slot_key="development.preferred_editor",
            content="Vim", sources=[dict(source_kind="message", source_ref="1", session_id="s")]))
        m.personal.delete("u", item["item_id"], 1)
    elif change == "revoke":
        configure(m, auto_save=False)
        configure(m, auto_save=True)
    elif change == "source":
        m.delete_session("u", "s")
    m.extraction.finish("u", "s", batch, revision, [proposal(1, **({"scope": "project/x"} if change == "scope" else {}))])
    assert [r["content"] for r in rows(m)] == (["Vim"] if change == "edit" else [])


def test_summary_replay_and_atomic_progress(m, monkeypatch):
    batch = [source(m)]
    rev = m.extraction.prepare("u", "s", batch)
    def run():
        m.extraction.finish("u", "s", batch, rev, [proposal(1)])
    with monkeypatch.context() as mp:
        original = m.personal.write
        def broken(*args, **kwargs):
            original(*args, **kwargs)
            raise sqlite3.OperationalError("interrupted")
        mp.setattr(m.personal, "write", broken)
        run()
    assert not rows(m) and not m._connection.execute("SELECT * FROM memory_extraction_progress").fetchone()
    run()
    run()
    assert m._connection.execute("SELECT last_processed_message_id FROM memory_extraction_progress").fetchone()[0] == 1
    assert len(m.personal.sources("u", rows(m)[0]["item_id"])) == 1


@pytest.mark.parametrize("valid", [True, False])
def test_summary_is_reused_without_extra_request_or_leak(m, valid):
    calls = []
    def post(url, headers, payload, timeout):
        calls.append(payload)
        text = "好的"
        if "response_format" in payload:
            text = json.dumps(dict(conversation_summary="摘要", current_topics=[], important_facts=[],
                decisions_and_commitments=[], unresolved_questions=[], emotional_context={},
                memory_candidates=[proposal(1)] if valid else [{"broken": True}]))
        return {"choices": [{"message": {"content": text}}]}

    source(m)
    for i in range(21):
        m.append_message("u", "s", "assistant", "嗯")
    result = agent(m, post).chat("继续聊聊", session_id="s", user_id="u")
    assert len(calls) == 2 and result.response == "好的"
    assert "memory_candidates" in calls[0]["messages"][0]["content"]
    assert "memory_candidates" not in json.dumps(calls[1])
    state = m.get_session_summary("u", "s")
    assert state and "memory_candidates" not in state["summary"]
    assert bool(rows(m)) is valid
    assert bool(m._connection.execute("SELECT * FROM memory_extraction_progress").fetchone()) is valid


def test_revoked_between_tool_rounds_and_retry(m):
    chat(m, "以后先给结论")
    configure(m, cloud_reply=True)
    calls = []
    def post(url, headers, payload, timeout):
        calls.append(json.dumps(payload, ensure_ascii=False))
        if len(calls) == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "memory_search", "arguments": "{}"}}]}}]}
        if len(calls) == 2:
            configure(m, cloud_reply=False)
            return {"choices": [{"finish_reason": "length", "message": {"content": "先"}}]}
        return {"choices": [{"message": {"content": "这样"}}]}
    agent(m, post).chat("我想继续聊聊", user_id="u", session_id="other")
    assert len(calls) == 3
    assert "先给结论" in calls[0] and "先给结论" in calls[1]
    assert "先给结论" not in calls[2]


def test_stage_intent_separate_and_no_gap_jump(m):
    source(m)
    later = source(m, "我最近考虑当 AI 产品经理", req="2")
    batch = [later]
    rev = m.extraction.prepare("u", "s", batch)
    c = proposal(2, quote="AI 产品经理", value="AI 产品经理", slot_key="career.preferred_role",
                 assertion_type="tentative")
    m.extraction.finish("u", "s", batch, rev, [c])
    r, = rows(m)
    assert r["lifetime"] == "stage" and r["valid_until"] and r["slot_key"].endswith(".tentative")
    assert not context(m)
    assert not m._connection.execute("SELECT * FROM memory_extraction_progress").fetchone()


def test_tool_receipt_and_audio(m):
    chat(m, "帮我生成报告")
    item, = rows(m)
    assert item["assertion_type"] == "observed" and item["kind"] == "episode"
    assert item["occurred_at"] and item["time_precision"] == "instant"
    assert m.personal.sources("u", item["item_id"])[0]["source_kind"] == "tool"
    agent(m).chat_from_audio({"asr_text": "以后回答简单一点", "fusion_prediction": "sad"},
                             session_id="s", user_id="u")
    assert {r["content"] for r in rows(m)} == {"简洁", "生成了会话情绪摘要"}
    agent(m).chat_from_audio({"asr_text": "忘掉我的回答长短"}, session_id="s", user_id="u")
    assert len(rows(m)) == 2


def test_emotion_corrections_keep_sources_but_count_one_event(m):
    m.record_audio_turn("u", "s", {"asr_text": "hello", "fusion_prediction": "sad"}, "ok", request_id="x")
    correction = dict(kind="emotion_event", source="quick_mark", corrects_request_id="x",
                      emotion="平静", content="用户标注")
    assert not m.write_memory("other", "other", correction)["ok"]
    assert m.write_memory("u", "s", correction)["ok"]
    assert m.write_memory("u", "s", dict(correction, source="emotion_diary", emotion="开心"))["ok"]
    assert m.emotion_trend("u")["emotion_counts"] == {"happy": 1}
    assert len(m.search("u", "")["events"]) == 1
    assert m._connection.execute("SELECT count(*) FROM emotion_events").fetchone()[0] == 3
    assert m.write_memory("u", "s", dict(kind="emotion_event", content="独立记录", emotion="happy"))["ok"]
    assert m.emotion_trend("u")["emotion_counts"] == {"happy": 2}
    assert not m.search("u", "", outbound=True)["events"]


def test_removed_manual_slot_is_not_recreated_by_inflight_batch(m):
    item = m.personal.write("u", Create(kind="preference", slot_key="development.preferred_editor", content="Vim"))
    batch = [source(m)]
    token = m.extraction.prepare("u", "s", batch)
    m.personal.delete("u", item["item_id"], 1)
    m.extraction.finish("u", "s", batch, token, [proposal(1)])
    assert not rows(m)


def test_earlier_unprocessed_message_cannot_augment_owner_edit(m):
    batch = [source(m)]
    m.personal.write("u", Create(kind="preference", slot_key="development.preferred_editor", content="VS Code"))
    token = m.extraction.prepare("u", "s", batch)
    m.extraction.finish("u", "s", batch, token, [proposal(1)])
    assert [s["source_kind"] for s in m.personal.sources("u", rows(m)[0]["item_id"])] == ["manual"]


def test_web_and_assistant_messages_cannot_be_evidence(m):
    entry = source(m, "帮我搜索 VS Code 官网")
    m.extraction.on_message("u", "s", entry, web=True)
    assistant = m.append_message("u", "s", "assistant", "我喜欢 VS Code", request_id="2")
    batch = [entry, assistant]
    token = m.extraction.prepare("u", "s", batch)
    assert not any(msg.get("extractable") for msg in batch)
    m.extraction.finish("u", "s", batch, token, [proposal(1), proposal(2)])
    assert not rows(m)


def test_immediate_short_path_single_request_no_tool(m):
    requests = []
    def post(url, headers, payload, timeout):
        requests.append(payload)
        return {"choices": [{"message": {"content": "好的"}}]}
    agent(m, post).chat("以后先给结论", user_id="u")
    assert len(requests) == 1
    assert "memory_write" not in {t["function"]["name"] for t in requests[0]["tools"]}
    assert rows(m)[0]["content"] == "先给结论"


def test_real_pending_candidate_cannot_be_overwritten(m):
    pending = m.personal.write("u", Create(kind="preference", slot_key="reply.structure",
                                         content="先讲过程", candidate=True))
    chat(m, "以后先给结论")
    assert not rows(m)
    assert m.personal.history("u", pending["item_id"]) == [pending]


@pytest.mark.parametrize("change", [
    {"sensitivity": "unknown"}, {"sensitivity": "sensitive"}, {"slot_key": "new.category"},
    {"value": "PyCharm"}, {"quote": "伪造证据"}, {"message_id": 99}, {"decision_by": "user"},
])
def test_invalid_or_untrusted_candidates(m, change):
    batch = [source(m)]
    snapshot = m.extraction.prepare("u", "s", batch)
    m.extraction.finish("u", "s", batch, snapshot, [proposal(1, **change)])
    assert not m.personal.list("u", Search(), "all")


def test_hundred_turn_call_budget():
    """Replay identical input against a deterministic transport, with and without extraction."""
    def replay(enabled):
        calls = {"chat": 0, "summary": 0, "estimated_tokens": 0}

        def post(url, headers, payload, timeout):
            text = "收到"
            if "response_format" in payload:
                calls["summary"] += 1
                summary = dict(conversation_summary="开发习惯", current_topics=[], important_facts=[],
                               decisions_and_commitments=[], unresolved_questions=[], emotional_context={})
                if "memory_candidates" in payload["messages"][0]["content"]:
                    messages = json.loads(payload["messages"][1]["content"])["messages"]
                    summary["memory_candidates"] = [
                        proposal(msg["id"]) for msg in messages
                        if msg.get("extractable") and "VS Code" in msg["content"]
                    ]
                text = json.dumps(summary, ensure_ascii=False)
            else:
                calls["chat"] += 1
            calls["estimated_tokens"] += estimate_tokens(payload) + estimate_tokens(text)
            return {"choices": [{"message": {"content": text}}]}

        with closing(MemoryService()) as memory:
            configure(memory, auto_save=enabled)
            chat_agent = agent(memory, post)
            for turn in range(100):
                text = "我平常用 VS Code 编程" if turn % 20 == 0 else "继续聊聊"
                chat_agent.chat(text, session_id="same", user_id="u")
            assert len(rows(memory)) == int(enabled)
        return calls

    before, after = replay(False), replay(True)
    assert before["chat"] == after["chat"] == 100
    assert before["summary"] == after["summary"] > 0
    print("100-turn replay:", before, after)


def test_unknown_explicit_request_does_not_fall_through_to_legacy_proposal(m):
    chat(m, "请记住我的银行卡号是虚构的示例")
    assert not m.personal.list("u", Search(), "all")


def test_extraction_failure_does_not_disable_summary(m, monkeypatch):
    batch = [source(m)]
    def fail(*args):
        raise sqlite3.OperationalError("unavailable")
    monkeypatch.setattr(m.extraction, "_slots", fail)
    assert m.extraction.prepare("u", "s", batch) is None
    assert "extractable" not in batch[0]
