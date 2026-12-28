"""Construct a bounded, auditable memory block without invoking a model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate_tokens(value: Any) -> int:
    """Approximate UTF-8 cost, not provider billing or tokenizer output."""
    text = value if isinstance(value, str) else compact(value)
    return (len(text.encode("utf-8")) + 2) // 3


@dataclass(frozen=True)
class ContextBudget:
    tokens: int
    max_items: int = 10
    history_limit: int = 20


@dataclass(frozen=True)
class Context:
    memory: str
    history: list[dict[str, str]]
    references: list[dict]
    estimated_tokens: int


def _terms(text: str) -> set[str]:
    terms = set()
    for word in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text.casefold()):
        if word.isascii() or len(word) < 3:
            terms.add(word)
        else:
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


class ContextBuilder:
    def __init__(self, memory):
        self.memory = memory

    def _ranked(self, user, scope, question, target):
        if target not in ("local", "cloud"):
            raise ValueError("Unknown context destination")
        cloud = target == "cloud"
        if cloud and scope != "global":
            return []

        terms = _terms(question[:500])
        ranked = []
        priority = {"preference": 3, "decision": 2, "fact": 1, "episode": 0}
        for row in self.memory.context_candidates(user, scope, cloud=cloud):
            tentative = row["assertion_type"] == "tentative"
            overlap = terms & _terms(row["slot_key"] + " " + row["content"])
            if not overlap and (tentative or row["kind"] == "episode"):
                continue
            ranked.append(((len(overlap), not tentative, priority[row["kind"]]), row))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [row for _, row in ranked]

    def build(
        self,
        user: str,
        question: str,
        *,
        target: Literal["local", "cloud"],
        budget: ContextBudget,
        scope: str = "global",
        summary=None,
        recent=(),
    ) -> Context:
        """Budget only the optional context. Inputs are trusted server data.

        The caller reserves system, tools, current input and reply independently.
        The API never accepts a summary or history from the requesting client.
        """
        if min(budget.tokens, budget.max_items, budget.history_limit) < 0:
            raise ValueError("Negative context budget")
        payload = {}
        history = []
        references = []
        if scope != "global" and (summary or recent):
            raise ValueError("Session history requires a global scope")

        def cost():
            return (estimate_tokens(payload) if payload else 0) + (estimate_tokens(history) if history else 0)

        # Keep a contiguous tail. Never cut a message or JSON record in half.
        for msg in reversed(recent[-budget.history_limit :] if budget.history_limit else []):
            if msg["role"] not in ("assistant", "user"):
                continue
            history.insert(0, {"role": msg["role"], "content": msg["content"]})
            if cost() > budget.tokens:
                history.pop(0)
                break
        if summary:
            payload["rolling_session_summary"] = summary
            if cost() > budget.tokens:
                payload.clear()

        seen = set()
        for row in self._ranked(user, scope, question, target):
            if len(references) >= budget.max_items:
                break
            identity = (
                row["kind"],
                row["slot_key"].casefold(),
                row["assertion_type"],
                row["content"].strip(),
                row["occurred_at"],
            )
            if identity in seen:
                continue
            record = {"key": row["slot_key"], "value": row["content"]}
            if (
                row["kind"] == "preference"
                and row["decision_by"] == "user"
                and row["assertion_type"] != "tentative"
            ):
                group = "confirmed_long_term_preferences"
            else:
                group = "memories"
                if target == "local":
                    record.update(kind=row["kind"], assertion=row["assertion_type"])
                if target == "local" and row["occurred_at"]:
                    record["occurred_at"] = row["occurred_at"]
            payload.setdefault(group, []).append(record)
            if cost() > budget.tokens:
                payload[group].pop()
                if not payload[group]:
                    del payload[group]
                continue
            seen.add(identity)
            references.append({"item_id": row["item_id"], "revision": row["revision"], "scope": scope})
        return Context(compact(payload) if payload else "", history, references, cost())
