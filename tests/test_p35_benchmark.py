"""Score contracts, real offline replay, and integrity of the frozen live run."""

import json
from pathlib import Path

import pytest

from benchmarks.p35 import runner
from benchmarks.p35.cases import PROJECT, QUESTIONS, SESSIONS
from benchmarks.p35.chat import probe, stats

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "p35"


def artifact(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_live(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Offline tests must never contact a provider")
    monkeypatch.setattr("requests.sessions.Session.request", unexpected)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


def test_frozen_question_labels_and_evidence_are_consistent():
    keys = {row[0] for row in PROJECT}
    assert len(keys) == len(PROJECT)
    assert len({row[0] for row in QUESTIONS}) == len(QUESTIONS)
    for qid, text, options, gold, required in QUESTIONS:
        assert text and len(set(options)) == 3 and gold in {"A", "B", "C", "U"}
        assert (gold == "U") == (not required) == qid.startswith("ABS")
        assert set(required) <= keys
        assert len(required) == len(set(required))
    assert len(SESSIONS) == 8
    for turns in SESSIONS:
        assert len(turns) == 7
        keys = [k for _, k, _ in turns if k]
        assert len(keys) == len(set(keys)) == 4
        assert all(bool(key) == bool(value) for _, key, value in turns)


def test_wrong_source_and_wrong_assertion_are_not_hits():
    gold = [("1", "key", "v")]
    for actual in [[("3", "key", "v")], [("1", "key.tentative", "v")], [("1", "key", "other")]]:
        result = runner.compare(gold, actual)
        assert (result["tp"], result["fn"], result["fp"]) == (0, 1, 1)
    assert runner.compare(gold, gold * 2)["tp"] == 1


def test_unsupported_answers_excluded_from_retrieval_and_partial_hits_weighted():
    sample = dict(mode="offline", changes=[], sessions=[], questions=[
        {"required": ["a", "b"], "ranked": {"1": ["a"], "3": ["a", "b"], "5": ["a", "b"]}},
        {"required": [], "ranked": {}},
    ])
    scores = runner.metrics(sample)
    assert scores["retrieval"]["1"] == dict(macro_recall=0.5, complete=0, total=1)
    assert scores["retrieval"]["5"] == dict(macro_recall=1, complete=1, total=1)
    assert scores["short"]["precision"] is None
    assert "reader" not in scores


def test_baseline_can_be_rescored_without_credentials():
    data = artifact("baseline.json")
    assert data["metrics"] == runner.metrics(data)
    assert data["metrics"]["reader"]["all"]["n"] == len(QUESTIONS)
    assert len(data["questions"]) == len(QUESTIONS)
    assert all(r["gold"] == q[3] and r["question"] == q[1] and r["required"] == q[4]
               for r, q in zip(data["questions"], QUESTIONS))
    assert all(len(row["calls"]) >= 1 for row in data["sessions"])
    assert all(len(row["calls"]) == 2 for row in data["questions"])
    chat = artifact("chat-baseline.json")
    assert chat["metrics"] == stats(chat)
    assert not any("Bearer " in json.dumps(d) for d in (data, chat))


def test_captured_candidates_replay_real_store_without_reusing_saved_scores():
    data = artifact("baseline.json")
    data["sessions"][0]["long"]["tp"] = 100
    result = runner.run(replay=data)
    assert result["mode"] == "replay" and "reader" not in result["metrics"]
    for name in ("short", "long"):
        score = result["metrics"][name]
        assert score["tp"] + score["fn"] == 32
        assert score["negatives"] == 24
        assert score["negative_errors"] == 0
    assert result["metrics"]["long"]["tp"] >= 31
    assert result["metrics"]["long"]["fp"] <= 1
    assert result["metrics"]["retrieval"]["5"]["complete"] >= 16
    assert all(row["passed"] for row in result["changes"])


def test_replay_refuses_mismatched_fixture():
    data = artifact("baseline.json")
    data["sessions"][0]["turns"]["1"][0] = "旧版本输入"
    with pytest.raises(ValueError, match="edition"):
        runner.extraction(0, captured=data["sessions"][0])


def test_current_request_shapes_and_authorization_without_faking_answer_quality():
    offline = probe()
    scores = stats(offline)
    assert scores["granted_exact"] == len(offline["pairs"])
    assert scores["revoked_leaks"] == 0
    assert scores["natural_native"] == 0
    assert scores["punctuation_loss"] == 0
    for case in offline["pairs"]:
        assert case["natural"]["first"] == case["granted"]["first"]
    assert "granted_answers" not in scores and "revoked_unknown" not in scores
    assert all(not entry["first"]["records"] for entry in offline["project"])
    for check in offline["controls"]:
        assert check["plain"]["records"]
        assert check["question"] == check["plain"]


def test_reader_never_receives_gold_or_hidden_history(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-nonsecret")
    recorded = []
    def fake(url, headers, payload, timeout):
        recorded.append(json.loads(payload["messages"][1]["content"]))
        return {"choices": [{"message": {"content": '{"answer":"U"}'}}]}
    monkeypatch.setattr(runner, "default_post_json", fake)
    row = dict(question="题目", options=["甲", "乙", "丙"], required=["pet.name"],
               gold="B", ranked={"5": ["pet.engine"]})
    result = runner.read_question(row)
    assert result["oracle"] == result["top5"] == "U"
    assert all(set(r) == {"证据", "问题", "选项"} for r in recorded)
    assert recorded[0]["证据"] == ["桌面宠物使用 Godot。"]
    assert recorded[1]["证据"] == ["角色名定为咖喱狗。"]
