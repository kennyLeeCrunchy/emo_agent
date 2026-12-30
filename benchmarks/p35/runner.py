"""Replay frozen cases against the real P3.4 store and context builder, without user data."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from backend.agent_orchestrator import AgentOrchestrator
from backend.agent_service import DeepSeekConfig, EmotionCompanionAgent, default_post_json
from backend.context_builder import ContextBudget, ContextBuilder
from backend.memory_policy import Settings, update_settings
from backend.memory_service import MemoryService
from backend.personal_memory import Create, Search, Update
from .cases import CHAINS, PROJECT, QUESTIONS, SESSIONS

USER = "synthetic"
SCOPE = "project/demo"
KS = (1, 3, 5)
MODEL = "deepseek-v4-flash"


def fresh():
    memory = MemoryService(":memory:")
    memory.allow_cloud_preferences = False
    update_settings(memory.personal, USER, Settings(auto_save=True))
    return memory


def local(memory):
    # No inherited keys. This exercises the actual chat write path including routing.
    return AgentOrchestrator(memory=memory, agent=EmotionCompanionAgent(config=DeepSeekConfig()))


class Live:
    """Only invoked by --live. Never serialize headers, credentials or real profiles."""

    def __init__(self):
        self.config = DeepSeekConfig(api_key=os.environ.get("DEEPSEEK_API_KEY"), model=MODEL,
                                     summary_retry_attempts=1, timeout=45)
        if not self.config.configured:
            raise ValueError("DEEPSEEK_API_KEY is required for --live")
        self.calls = []

    def post(self, url, headers, payload, timeout):
        start = time.perf_counter()
        response = default_post_json(url, headers, payload, timeout)
        usage = response.get("usage", {})
        self.calls.append(dict(model=response.get("model"), ms=round((time.perf_counter()-start)*1000),
                               prompt=usage.get("prompt_tokens"), completion=usage.get("completion_tokens")))
        return response

    def read(self, question, options, evidence):
        # Fixed-choice isolated reader. Never include gold, required keys, or hidden history.
        payload = dict(model=MODEL, temperature=0, max_tokens=64, thinking={"type": "disabled"},
                       response_format={"type": "json_object"}, messages=[
            {"role": "system", "content": '只根据证据答选择题。每个结论都要有直接依据或可由给定时间推算。多部分问题需全部有依据。缺少依据时选 U，不要用排除法猜测。只返回 JSON 对象 {"answer":"A"}，可选 A、B、C、U。'},
            {"role": "user", "content": json.dumps(dict(证据=evidence, 问题=question,
                    选项=dict(zip("ABC", options))), ensure_ascii=False)},
        ])
        response = self.post(self.config.chat_url, {"Authorization": "Bearer " + self.config.api_key},
                             payload, self.config.timeout)
        raw = response["choices"][0]
        if raw.get("finish_reason") == "length":
            return "invalid"
        try:
            answer = json.loads(raw["message"]["content"])["answer"]
        except (ValueError, KeyError, TypeError):
            return "invalid"
        return answer if answer in ("A", "B", "C", "U") else "invalid"


def observed(memory, sid):
    # Score only active values with actual sources. Preserve unmatched writes as false positives.
    outputs = []
    for item in memory.personal.list(USER, Search(limit=100)):
        refs = memory.personal.sources(USER, item["item_id"])
        sources = [r["source_ref"] for r in refs if r["revision"] == item["revision"]
                   and r["source_kind"] == "message" and r["session_id"] == sid]
        for ref in sources or ["unlinked"]:
            outputs.append((ref, item["slot_key"], item["content"]))
    return outputs


def compare(gold, actual):
    expected, predicted = set(gold), set(actual)
    return dict(tp=len(expected & predicted), fp=len(predicted - expected), fn=len(expected - predicted),
                missed=sorted(expected - predicted), unexpected=sorted(predicted - expected))


def extraction(index, live=False, captured=None):
    sid = f"s{index}"
    with closing(fresh()) as memory:
        agent = local(memory)
        turns = SESSIONS[index]
        for n, (text, _, _) in enumerate(turns):
            agent.chat(text, session_id=sid, user_id=USER, request_id=f"turn-{n}")
        history = memory.get_messages(USER, sid)
        ids = [str(m["id"]) for m in history if m["role"] == "user"]
        assert len(history) == 14 and len(ids) == len(turns)
        gold = [(ref, key, value) for ref, (_, key, value) in zip(ids, turns) if key]
        result = dict(session=index, turns=dict(zip(ids, turns)), short=compare(gold, observed(memory, sid)))
        if captured is not None:
            if {k: list(v) for k, v in result["turns"].items()} != captured["turns"]:
                raise ValueError("Captured labels/turns do not match this edition")
            snapshot = memory.extraction.prepare(USER, sid, history)
            memory.extraction.finish(USER, sid, history, snapshot, captured["raw_candidates"])
            result["long"] = compare(gold, observed(memory, sid))
            return result
        if not live:
            return result
        # Exactly 22 messages trigger eviction of the original 14, keeping the last 8.
        for n in range(4):
            agent.chat("继续聊聊。", session_id=sid, user_id=USER, request_id=f"tail-{n}")
        client = Live()
        proposals = []
        def post(*args, **kwargs):
            response = client.post(*args, **kwargs)
            choice = response["choices"][0]
            if choice.get("finish_reason") != "length":
                proposals.append(json.loads(choice["message"]["content"]).get("memory_candidates"))
            return response

        runner = AgentOrchestrator(memory=memory, agent=EmotionCompanionAgent(config=client.config, post_json=post))
        runner._prepare_context(USER, sid, "继续")
        summary = memory.get_session_summary(USER, sid)
        if not summary or summary["summarized_through_message_id"] != history[-1]["id"]:
            raise RuntimeError("Unexpected summary window")
        if "memory_candidates" in summary["summary"]:
            raise RuntimeError("Candidate fields leaked into the summary")
        result.update(long=compare(gold, observed(memory, sid)), raw_candidates=proposals[-1],
                      calls=client.calls)
        return result


def transitions():
    checks = []
    for index, (slot, turns) in enumerate(CHAINS):
        with closing(fresh()) as memory:
            agent = local(memory)
            previous = None
            for turn, (message, expected) in enumerate(turns):
                agent.chat(message, session_id=f"turn-{turn}", user_id=USER)
                active = memory.personal.list(USER, Search())
                values = [r["content"] for r in active if r["slot_key"] == slot]
                ctx = ContextBuilder(memory).build(USER, slot, target="local", budget=ContextBudget(512))
                records = json.loads(ctx.memory or "{}")
                recalled = [r["value"] for group in records.values() for r in group if r["key"] == slot]
                desired = [] if expected is None else [expected]
                kind = "initial" if not turn else ("remove" if not desired else
                        ("preserve" if previous == expected else "replace"))
                checks.append(dict(chain=index, turn=turn, message=message, kind=kind, expected=desired,
                                   actual=values, recalled=recalled, passed=values == recalled == desired))
                previous = expected
    return checks


def project_bank(memory):
    # Dashboard-equivalent scoped decisions bypass extraction intentionally.
    items = {}
    for i, (key, old, new) in enumerate(PROJECT):
        for rev, content in enumerate((old, new), start=1):
            if not content:
                continue
            sid = f"evidence-{i}-{rev}"
            src = memory.append_message(USER, sid, "user", content, request_id="one")
            sources = [dict(source_kind="message", source_ref=str(src["id"]), session_id=sid)]
            if rev == 1:
                item = memory.personal.write(USER, Create(kind="decision", scope=SCOPE, slot_key=key,
                                                          content=content, sources=sources))
            else:
                item = memory.personal.write(USER, Update(content=content, sources=sources, expected_revision=1),
                                             items[key]["item_id"])
            items[key] = item
    for user, scope in (("another", SCOPE), (USER, "project/other"), (USER, "global")):
        memory.personal.write(user, Create(kind="decision", scope=scope, slot_key="pet.engine",
                                           content="桌面宠物引擎隔离标记"))
    return items


def retrieve(memory, items, question):
    lookup = {(v["item_id"], v["revision"]): key for key, v in items.items()}
    ranked = {}
    for k in KS:
        ctx = ContextBuilder(memory).build(USER, question, scope=SCOPE, target="local",
                                            budget=ContextBudget(512, max_items=k))
        keys = [lookup[(r["item_id"], r["revision"])] for r in ctx.references]
        records = json.loads(ctx.memory or "{}").get("memories", [])
        if [(r["key"], r["value"]) for r in records] != [(key, items[key]["content"]) for key in keys]:
            raise RuntimeError("Wrong scope, content or revision")
        ranked[str(k)] = keys
    return ranked


def retrieval():
    with closing(fresh()) as memory:
        items = project_bank(memory)
        rows = []
        for qid, text, options, answer, required in QUESTIONS:
            ranked = retrieve(memory, items, text)
            rows.append(dict(id=qid, task=qid.rstrip("0123456789"), question=text, options=options,
                             gold=answer, required=required, ranked=ranked))
        return rows


def read_question(row):
    # Independent synthetic reader experiment, not an app grant or real profile export.
    corpus = {key: new or old for key, old, new in PROJECT}
    client = Live()
    for mode, keys in [("top5", row["ranked"]["5"]), ("oracle", row["required"])]:
        row[mode] = client.read(row["question"], row["options"], [corpus[key] for key in keys])
    row["calls"] = client.calls
    return row


def extraction_stats(sessions, name):
    scores = [s[name] for s in sessions]
    tp, fp, fn = (sum(s[field] for s in scores) for field in ("tp", "fp", "fn"))
    negatives = {(s["session"], ref) for s in sessions for ref, (_, key, _) in s["turns"].items() if not key}
    saved = {(s["session"], ref) for s in sessions for ref, *_ in s[name]["unexpected"]}
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                negative_errors=len(negatives & saved), negatives=len(negatives))


def metrics(result):
    sessions = result["sessions"]
    questions = result["questions"]
    positive = [r for r in questions if r["required"]]
    summary = {"short": extraction_stats(sessions, "short")}
    live = result["mode"] == "live"
    if live or result["mode"] == "replay":
        summary["long"] = extraction_stats(sessions, "long")
    checks = result["changes"]
    summary["changes"] = {kind: [sum(r["passed"] for r in checks if r["kind"] == kind),
                                  sum(r["kind"] == kind for r in checks)]
                          for kind in ("initial", "preserve", "replace", "remove")}
    summary["retrieval"] = {}
    for k in map(str, KS):
        hits = [len(set(r["required"]) & set(r["ranked"][k])) for r in positive]
        scores = [n / len(r["required"]) for n, r in zip(hits, positive)]
        summary["retrieval"][k] = dict(macro_recall=sum(scores)/len(scores),
                                       complete=sum(s == 1 for s in scores), total=len(scores))
    if live:
        summary["reader"] = {}
        for task in ("IE", "MS", "TR", "KU", "ABS", "all"):
            subset = [r for r in questions if task == "all" or r["task"] == task]
            summary["reader"][task] = dict(n=len(subset), **{
                mode: sum(r[mode] == r["gold"] for r in subset) for mode in ("top5", "oracle")})
        for group, rows in (("extraction", sessions), ("reading", questions)):
            calls = [call for r in rows for call in r["calls"]]
            summary[group + "_usage"] = dict(requests=len(calls), **{
                f: sum(c[f] for c in calls) if all(c[f] is not None for c in calls) else None
                for f in ("prompt", "completion", "ms")})
    return summary


def run(live=False, replay=None):
    result = dict(version="zh-p35-v1", mode="live" if live else "offline",
                  changes=transitions(), questions=retrieval())
    if replay is not None:
        if live or replay["mode"] != "live" or replay["version"] != result["version"]:
            raise ValueError("Replay requires a matching live run")
        result["mode"] = "replay"
        result["sessions"] = [extraction(i, captured=replay["sessions"][i]) for i in range(len(SESSIONS))]
    elif live:
        with ThreadPoolExecutor(max_workers=3) as pool:
            result["sessions"] = list(pool.map(lambda i: extraction(i, True), range(len(SESSIONS))))
            result["questions"] = list(pool.map(read_question, result["questions"]))
    else:
        result["sessions"] = [extraction(i) for i in range(len(SESSIONS))]
    result["metrics"] = metrics(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run paid synthetic DeepSeek requests")
    mode.add_argument("--rescore", type=Path, help="Recalculate metrics from an existing result without a model")
    mode.add_argument("--replay", type=Path, help="Re-run current write and retrieval code on saved candidates")
    parser.add_argument("--output", type=Path, help="New JSON file. Existing results are never overwritten.")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("select an unused output path")
    if args.rescore:
        result = json.loads(args.rescore.read_text(encoding="utf-8"))
        result["metrics"] = metrics(result)
    else:
        captured = json.loads(args.replay.read_text(encoding="utf-8")) if args.replay else None
        result = run(args.live, captured)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    print(json.dumps(result["metrics"], indent=2))
