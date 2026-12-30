"""P3.6.3 integration regressions. All data is synthetic and local."""

from contextlib import closing

import pytest

from backend.agent_orchestrator import AgentOrchestrator
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent
from backend.memory_policy import Settings, immediate, update_settings
from backend.personal_memory import Create, Search, Update
from benchmarks.p35.runner import USER, fresh, local
from benchmarks.p35.updates import CASES, DEV, evaluate


@pytest.mark.parametrize("case", CASES)
def test_two_session_change_tracks_values_versions_and_sources(case):
    result = evaluate(case)
    assert result["passed"], result


@pytest.mark.parametrize("text", [
    "以后先说结论，还是先讲过程呢", "我想试试以后用 Rust 写后端",
    "请把“以后回答精简些就好”翻译成英文", "以后开发后端默认用 GoLand",
    "如果以后都用 Go 写后端", "后端我已经改用 Go 了，以后都用 Rust",
    "我以前用 Python 写后端，现在可能改用 Go", "后端暂时改用 Go",
    "以后回答精简些，但写方案要详细", "以后后端默认用 Go？",
    "后端语言加上 Java 或 Rust", "这次请用中文回答我", "他希望我现在改用 Rust 写后端了",
])
def test_reject_partial_matches(text):
    assert immediate(text) is None


def seed(m, text="我喜欢用 Python 写后端"):
    local(m).chat(text, session_id="seed", user_id=USER)
    item, = m.personal.list(USER, Search())
    return item


def test_wrong_previous_value_never_attaches_as_evidence():
    with closing(fresh()) as m:
        active = seed(m)
        reply = local(m).chat("我的后端语言从 Java 换成了 Rust", user_id=USER)
        assert "保留原记录" in reply.response
        assert [active] == m.personal.history(USER, active["item_id"])
        assert len(m.personal.sources(USER, active["item_id"])) == 1


def test_add_then_remove_original_source_invalidates_combined_version():
    with closing(fresh()) as m:
        item = seed(m)
        agent = local(m)
        agent.chat("我也喜欢用 Rust 写后端", user_id=USER, session_id="second")
        agent.chat("后端语言再加上 Go", user_id=USER, session_id="third")
        assert m.personal.current(USER, item["item_id"])["content"] == "Python、Rust、Go"
        sources = m.personal.sources(USER, item["item_id"])
        assert {s["session_id"] for s in sources if s["revision"] == 3} == {"seed", "second", "third"}
        m.delete_session(USER, "seed")
        assert not m.personal.current(USER, item["item_id"])


def test_multi_value_is_not_a_single_value_precondition():
    with closing(fresh()) as m:
        item = seed(m, "我喜欢用 Python 和 Go 写后端")
        local(m).chat("我的后端语言从 Python 换成了 Rust", user_id=USER)
        assert m.personal.current(USER, item["item_id"]) == item


def test_failed_evidence_copy_rolls_back_new_version():
    with closing(fresh()) as m:
        initial = seed(m)
        m._connection.execute("""
            CREATE TRIGGER reject_inheritance BEFORE INSERT ON memory_sources
            WHEN NEW.revision = 2 AND NEW.session_id = 'seed'
            BEGIN SELECT RAISE(ABORT, 'interrupted'); END
        """)
        result = local(m).chat("后端语言再加上 Go", user_id=USER)
        assert "没有修改" in result.response
        assert m.personal.history(USER, initial["item_id"]) == [initial]
        assert len(m.personal.sources(USER, initial["item_id"])) == 1


def test_new_global_preference_does_not_rewrite_project_or_other_user():
    with closing(fresh()) as m:
        seed(m)
        scoped = m.personal.write(USER, Create(scope="project/demo", kind="preference",
                                               slot_key=DEV, content="C++"))
        other = m.personal.write("other", Create(kind="preference", slot_key=DEV, content="Java"))
        local(m).chat("以后后端默认用 Go", user_id=USER)
        assert m.personal.list(USER, Search())[0]["content"] == "Go"
        assert m.personal.current(USER, scoped["item_id"]) == scoped
        assert m.personal.current("other", other["item_id"]) == other


def test_pending_freeform_and_opt_out_are_preserved():
    with closing(fresh()) as m:
        item = m.personal.write(USER, Create(kind="preference", slot_key=DEV, content="Python，服务端有例外"))
        agent = local(m)
        agent.chat("以后后端默认用 Go", user_id=USER)
        assert m.personal.current(USER, item["item_id"]) == item
        pending = m.personal.write(USER, Update(expected_revision=1, content="Java", candidate=True),
                                   item["item_id"])
        agent.chat("后端语言再加上 Go", user_id=USER)
        assert m.personal.history(USER, item["item_id"]) == [pending, item]
    with closing(fresh()) as m:
        item = seed(m)
        update_settings(m.personal, USER, Settings(auto_save=False, revision=1))
        for message in ("后端语言再加上 Go", "以后后端默认用 Go"):
            local(m).chat(message, user_id=USER)
        assert m.personal.history(USER, item["item_id"]) == [item]


def test_no_prior_means_no_invented_replacement_or_addition():
    with closing(fresh()) as m:
        for message in ("我的后端语言从 Go 换成了 Java", "我也喜欢用 Rust 写后端"):
            local(m).chat(message, user_id=USER)
        assert not m.personal.list(USER, Search(), "all")


def test_voice_does_not_apply_destructive_correction():
    with closing(fresh()) as m:
        original = seed(m)
        local(m).chat_from_audio({"asr_text": "你记错了，我写后端用的是 Rust"}, user_id=USER)
        assert m.personal.current(USER, original["item_id"]) == original


def test_delayed_summary_does_not_restore_previous_preference():
    with closing(fresh()) as m:
        item = seed(m)
        msg = m.append_message(USER, "earlier", "user", "我一般选择 Python 做后端", request_id="old")
        snap = m.extraction.prepare(USER, "earlier", [msg])
        local(m).chat("以后后端默认用 Rust", user_id=USER)
        m.extraction.finish(USER, "earlier", [msg], snap, [
            dict(message_id=msg["id"], quote=msg["content"], slot_key=DEV, value="Python", sensitivity="normal")
        ])
        versions = m.personal.history(USER, item["item_id"])
        assert [v["content"] for v in versions] == ["Rust", "Python"]
        assert versions[0]["based_on_revision"] == 1


def test_repeated_request_and_cloud_context_after_replacement():
    with closing(fresh()) as m:
        item = seed(m)
        update_settings(m.personal, USER, Settings(auto_save=True, cloud_development=True, revision=1))
        calls = []

        def post(url, headers, payload, timeout):
            calls.append((url, payload))
            return {"choices": [{"message": {"content": "收到"}}]}

        agent = AgentOrchestrator(memory=m, agent=EmotionCompanionAgent(
            config=DeepSeekConfig(api_key="stub"), post_json=post))
        for _ in range(2):
            agent.chat("我现在改用 Go 写后端了", session_id="change", user_id=USER, request_id="same")
        assert len(m.personal.history(USER, item["item_id"])) == 2
        assert len(calls) == 2 and all(url.endswith("/chat/completions") for url, _ in calls)
        assert all("response_format" not in payload for _, payload in calls)
        agent.chat("我的后端语言偏好是什么？", session_id="recall", user_id=USER)
        system = calls[-1][1]["messages"][0]["content"]
        assert '"value":"Go"' in system and '"value":"Python"' not in system
        assert m.search(USER, "", outbound=True)["preferences"] == [{"key": DEV, "value": "Go"}]
