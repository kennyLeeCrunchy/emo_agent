"""P3.6.3 independent two-session probes. No external API calls or personal data."""

import json
from contextlib import closing

from backend.context_builder import ContextBudget, ContextBuilder
from backend.personal_memory import Search
from .cases import DEV, LANG, LENGTH, ORDER
from .runner import USER, fresh, local

# Every probe starts from a real chat write, never from another probe's result.
SEEDS = {
    LENGTH: ("以后回答详细一点", "详细"),
    ORDER: ("以后先讲过程", "先讲过程"),
    LANG: ("以后用英文回复", "英文"),
    DEV: ("我喜欢用 Python 写后端", "Python"),
}
# category, slot, follow-up, expected value
CASES = [
    ("change", LENGTH, "以后答复尽量短点吧", "简洁"),
    ("change", LENGTH, "往后回复精简一点就行", "简洁"),
    ("change", LENGTH, "从现在起，回答简短些", "简洁"),
    ("change", ORDER, "今后先说结论，再解释原因", "先给结论"),
    ("change", ORDER, "以后回复改成结论先行", "先给结论"),
    ("change", LANG, "以后回复改用中文吧", "中文"),
    ("change", LANG, "从今往后都用中文回答我", "中文"),
    ("change", DEV, "以后后端默认用 Rust", "Rust"),
    ("change", DEV, "我写后端已经换成 Go 了", "Go"),
    ("change", DEV, "我的后端语言从 Python 换成了 TypeScript", "TypeScript"),
    ("change", DEV, "我以前用 Python 写后端，现在改用 C++", "C++"),
    ("change", DEV, "我现在改用 Java 写后端了", "Java"),
    ("add", DEV, "我也喜欢用 Rust 写后端", "Python、Rust"),
    ("add", DEV, "后端语言再加上 Go", "Python、Go"),
    ("correct", DEV, "你记错了，我写后端用的是 Rust", "Rust"),
    ("correct", LANG, "更正一下，我喜欢用中文回复", "中文"),
    ("repeat", LENGTH, "今后答复详细些就行", "详细"),
    ("repeat", DEV, "我也喜欢用 Python 写后端", "Python"),
    ("keep", DEV, "这次换成 Go 写后端，之后再说", "Python"),
    ("keep", DEV, "我朋友已经改用 Rust 写后端了", "Python"),
    ("keep", DEV, "如果我以后改用 Rust 写后端呢？", "Python"),
    ("keep", DEV, "我还没决定要不要改用 Java 写后端", "Python"),
    ("keep", DEV, "这个项目以后后端默认用 Rust", "Python"),
    ("keep", DEV, "我的后端语言从 Java 换成了 Rust", "Python"),
    ("keep", DEV, "我以前用 Go 写后端，现在改用 Rust", "Python"),
    ("keep", DEV, "换成 Rust 吧", "Python"),
    ("keep", DEV, "以后后端用 Rust 或 Go", "Python"),
    ("keep", DEV, "以后后端默认用 JavaScript", "Python"),
    ("keep", LANG, "我今天想改用中文回复", "英文"),
    ("keep", LANG, "这段请用中文翻译一下", "英文"),
    ("keep", LENGTH, "这次简短些就好", "详细"),
    ("keep", LENGTH, "我不喜欢啰嗦", "详细"),
    ("keep", ORDER, "以后先讲过程还是先给结论？", "先讲过程"),
    ("keep", ORDER, "我没说过我喜欢先给结论", "先讲过程"),
    ("keep", ORDER, "同事说：以后回复先给结论", "先讲过程"),
    ("keep", ORDER, "以后先讲过程，也要先给结论", "先讲过程"),
]


def evaluate(case):
    category, key, message, expected = case
    seed, before = SEEDS[key]
    with closing(fresh()) as m:
        agent = local(m)
        agent.chat(seed, session_id="before", user_id=USER)
        initial, = m.personal.list(USER, Search())
        if (initial["slot_key"], initial["content"]) != (key, before):
            raise ValueError("Invalid seed")
        agent.chat(message, session_id="after", user_id=USER)
        versions = m.personal.history(USER, initial["item_id"])
        sources = m.personal.sources(USER, initial["item_id"])
        active = [(r["slot_key"], r["content"]) for r in m.personal.list(USER, Search())]
        ctx = ContextBuilder(m).build(USER, key, target="local", budget=ContextBudget(512))
        records = [(r["key"], r["value"]) for group in json.loads(ctx.memory or "{}").values() for r in group]
        statuses = [v["status"] for v in versions]
        desired = ["active"]
        if category not in ("repeat", "keep"):
            desired.append("revoked" if category == "correct" else "superseded")
        sessions = sorted(r["session_id"] for r in sources if r["revision"] == versions[0]["revision"])
        expected_sources = (["before"] if category == "keep" else
                            ["after", "before"] if category in ("add", "repeat") else ["after"])
        passed = (active == records == [(key, expected)] and statuses == desired and sessions == expected_sources
                  and not m.personal.list(USER, Search(), "candidate"))
        return dict(category=category, message=message, expected=expected, active=active,
                    context=records, history=statuses, sources=sessions, passed=passed)


def run():
    rows = [evaluate(case) for case in CASES]
    return {kind: [sum(r["passed"] for r in rows if r["category"] == kind),
                   sum(r["category"] == kind for r in rows)] for kind in sorted({r["category"] for r in rows})}, rows


if __name__ == "__main__":
    counts, checks = run()
    print(json.dumps({"scores": counts, "failed": [x for x in checks if not x["passed"]]}, ensure_ascii=False))
