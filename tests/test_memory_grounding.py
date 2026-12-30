"""P3.6.2: support aliases only inside verifiable, in-scope evidence."""

from contextlib import closing

import pytest

from backend.memory_policy import Candidate, Settings, grounded_value, update_settings
from backend.personal_memory import Create, Search
from benchmarks.p35.grounding import DEV, EDITOR, LENGTH, NEGATIVE, ORDER, POSITIVE, evaluate
from benchmarks.p35.runner import USER, fresh


@pytest.mark.parametrize("case", POSITIVE)
def test_normalized_preference_preserves_original_evidence(case):
    assert evaluate(case) == [("1", case[2], case[3])]


@pytest.mark.parametrize("case", NEGATIVE)
def test_untrusted_candidate_cannot_create_memory(case):
    assert evaluate(case) == []


@pytest.mark.parametrize(("message", "quote", "key", "proposal", "expected"), [
    ("我最喜欢先说结论。", "先说结论", ORDER, "先讲过程", None),
    ("我希望先说结论。", "先给结论", ORDER, "先给结论", None),
    ("我更喜欢先说结论。", "先说结论", ORDER, "先说结论", None),
    ("我希望回答短一点。", "短一点", LENGTH, "详细", None),
    ("我特别喜欢简洁的回复。", "简洁", LENGTH, "简洁", "简洁"),
    ("我在会议上先讲过程。", "先讲过程", ORDER, "先讲过程", None),
    ("她希望我先说结论。", "先说结论", ORDER, "先给结论", None),
    ("我想让你别先讲过程。", "先讲过程", ORDER, "先讲过程", None),
    ("我喜欢在后端用 C++ 和 C#。", "C++ 和 C#", DEV, "c#、C++", "C++、C#"),
    ("我喜欢在后端用 C++ 和 C#。", "C++", DEV, "C#、C++", None),
    ("我写后端用 GoLand。", "Go", DEV, "Go", None),
    ("我的后端代码用 JavaScript。", "JavaScript", DEV, "Java", None),
    ("我的编辑器是 vscode。", "vscode", EDITOR, "VS Code", "VS Code"),
    ("我想做AI应用开发。", "AI应用开发", "career.preferred_role", "AI 应用开发", "AI 应用开发"),
    ("我想做GenAI应用开发。", "AI应用开发", "career.preferred_role", "AI 应用开发", None),
    ("我习惯用英文。", "英文", "reply.language", "英文", "英文"),
    ("我在学英文。", "英文", "reply.language", "英文", None),
    ("我喜欢 Vim。", "vim", EDITOR, "Vim", None),
    ("我用 VS Code。", "VS Code", "development.unknown", "VS Code", None),
])
def test_slot_and_boundary_checks(message, quote, key, proposal, expected):
    candidate = Candidate(message_id=1, quote=quote, slot_key=key, value=proposal, sensitivity="normal")
    assert grounded_value(candidate, message) == expected


def submit(memory, sid, text, value, assertion="explicit"):
    message = memory.append_message(USER, sid, "user", text, request_id="one")
    memory.extraction.on_message(USER, sid, message)
    batch = [message]
    snapshot = memory.extraction.prepare(USER, sid, batch)
    candidate = dict(message_id=message["id"], quote=text, slot_key=ORDER, value=value,
                     sensitivity="normal", assertion_type=assertion)
    memory.extraction.finish(USER, sid, batch, snapshot, [candidate])
    return message


@pytest.mark.parametrize("first_text", ["我偏好结论先行。", "我一直偏好把结论放在最前面。"])
def test_alias_deduplication_and_egress_share_only_the_controlled_value(first_text):
    with closing(fresh()) as m:
        first = submit(m, "first", first_text, "先给结论")
        second = submit(m, "second", "我希望先讲结论再说理由。", "先给结论")
        item, = m.personal.list(USER, Search())
        assert item["revision"] == 1 and item["decision_by"] == "rule"
        assert {s["source_ref"] for s in m.personal.sources(USER, item["item_id"])} == {
            str(first["id"]), str(second["id"])}
        assert not m.search(USER, "", outbound=True)["preferences"]
        update_settings(m.personal, USER, Settings(revision=1, auto_save=True, cloud_reply=True))
        assert m.search(USER, "", outbound=True)["preferences"] == [{"key": ORDER, "value": "先给结论"}]
        update_settings(m.personal, USER, Settings(revision=2, auto_save=True, cloud_reply=False))
        assert not m.search(USER, "", outbound=True)["preferences"]


def test_normalization_does_not_grant_authority_to_replace_an_owner_decision():
    with closing(fresh()) as m:
        item = m.personal.write(USER, Create(kind="preference", slot_key=ORDER, content="先讲过程"))
        submit(m, "other", "我一贯偏好先说结论。", "先给结论")
        assert m.personal.history(USER, item["item_id"]) == [item]
        assert len(m.personal.sources(USER, item["item_id"])) == 1


def test_tentative_alias_stays_tentative_even_with_category_consent():
    with closing(fresh()) as m:
        update_settings(m.personal, USER, Settings(revision=1, auto_save=True, cloud_reply=True))
        submit(m, "s", "我在考虑以后先说结论。", "先给结论", "tentative")
        item, = m.personal.list(USER, Search())
        assert item["assertion_type"] == "tentative" and item["slot_key"] == ORDER + ".tentative"
        assert not m.search(USER, "", outbound=True)["preferences"]
