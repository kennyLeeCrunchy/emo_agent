"""Local extraction and merging. No model calls or long-lived write locks."""

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from backend.memory_policy import Candidate, VALUES, canonical, grounded_value, immediate, settings
from backend.personal_memory import AUTOMATIC_POLICY_VERSION, Create, Evidence, ObservedEvent, Problem, Update, now

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Snapshot:
    revision: int
    slots: dict


class Extraction:
    def __init__(self, store):
        self.store = store
        self.db = store.db

    def _cursor(self, user, sid, cutoff):
        row = self.db.execute(
            """SELECT max(?,coalesce(p.last_processed_message_id,0),coalesce(b.through_message_id,0))
               FROM sessions s LEFT JOIN memory_extraction_progress p USING(user_id,session_id)
               LEFT JOIN memory_barriers b USING(session_id) WHERE s.user_id=? AND s.session_id=?""",
            (cutoff, user, sid),
        ).fetchone()
        return row[0] if row else None

    def _eligible(self, user, sid, start, end):
        return {r["id"]: r for r in self.db.execute(
            """SELECT id,content,created_at FROM messages m WHERE m.session_id=? AND m.role='user'
               AND m.request_id IS NOT NULL AND m.id>? AND m.id<=?
               AND NOT EXISTS (SELECT 1 FROM memory_extraction_blocks b WHERE user_id=?
               AND b.session_id=m.session_id AND source_kind='message' AND source_ref=cast(m.id AS TEXT))""",
            (sid, start, end, user),
        )}

    def _slots(self, user):
        return {(row[0], row[1]): tuple(row[2:]) for row in self.db.execute(
            """SELECT i.kind,i.slot_key,i.item_id,max(v.revision),v.status
               FROM memory_items i JOIN memory_versions v USING(user_id,item_id)
               WHERE i.user_id=? AND i.scope='global' AND i.kind IN ('preference','fact')
               GROUP BY i.item_id""", (user,)
        ) if row[1].removesuffix(".tentative") in VALUES}

    def prepare(self, user, sid, messages):
        """Capture only the eligible IDs, never permit seed history as evidence."""
        try:
            with self.store.lock:
                policy, cutoff = settings(self.db, user)
                if not policy.auto_save:
                    return None
                start = self._cursor(user, sid, cutoff)
                if start is None:
                    return None
                ids = self._eligible(user, sid, max(start, messages[0]["id"] - 1), messages[-1]["id"])
                snapshot = Snapshot(policy.revision, self._slots(user))
                for message in messages:
                    if message["id"] in ids and not immediate(message["content"]):
                        message["extractable"] = True
                return snapshot
        except sqlite3.Error:
            log.warning("Memory extraction unavailable, continuing with summary only")
            return None

    def finish(self, user, sid, messages, snapshot, raw):
        """Malformed candidates do not poison a valid summary or skip a failed range."""
        if snapshot is None or not isinstance(raw, list) or len(raw) > 8:
            return
        try:
            proposals = [Candidate.model_validate(item) for item in raw]
            with self.store.transaction():
                policy, cutoff = settings(self.db, user)
                if not policy.auto_save or policy.revision != snapshot.revision:
                    return
                current = self._slots(user)
                start = self._cursor(user, sid, cutoff)
                end = messages[-1]["id"]
                if start is None or start >= end:
                    return
                eligible = self._eligible(user, sid, start, end)
                batch = {m["id"]: m for m in messages}
                seen = set()
                for c in sorted(proposals, key=lambda c: c.message_id):
                    src = eligible.get(c.message_id)
                    m = batch.get(c.message_id)
                    if not src or not m or not m.get("extractable") or src["content"] != m["content"]:
                        continue
                    value = grounded_value(c, src["content"])
                    if value is None or immediate(src["content"]):
                        continue
                    key = ("fact" if c.slot_key == "career.current_goal" else "preference",
                           c.slot_key + (".tentative" if c.assertion_type == "tentative" else ""))
                    if current.get(key) != snapshot.slots.get(key):
                        continue
                    if (c.message_id, c.slot_key) in seen:
                        raise ValueError("ambiguous duplicate")
                    seen.add((c.message_id, c.slot_key))
                    self._merge(user, sid, src, "save", c.slot_key, value,
                                tentative=c.assertion_type == "tentative", direct=False)
                # A later successful window may not jump an earlier unprocessed message.
                if eligible.keys() <= batch.keys():
                    self.db.execute(
                        "INSERT OR REPLACE INTO memory_extraction_progress VALUES (?,?,?,?,?)",
                        (user, sid, end, AUTOMATIC_POLICY_VERSION, now()),
                    )
        except (ValueError, Problem, sqlite3.Error):
            log.warning("Memory extraction batch skipped", exc_info=False)

    def on_message(self, user, sid, message, *, web=False, voice=False):
        if not message:
            return None
        change = immediate(message["content"])
        if not web and not change:
            return None
        try:
            with self.store.transaction():
                policy, cutoff = settings(self.db, user)
                if not policy.auto_save and (not change or change.action in ("save", "add")):
                    return None
                start = self._cursor(user, sid, cutoff)
                mid = message["id"]
                if start is None or mid <= start:
                    return None
                if web:
                    self.db.execute(
                        """INSERT OR IGNORE INTO memory_extraction_blocks
                           VALUES (?,?,'message',?,'global','web',?)""", (user, sid, str(mid), now())
                    )
                    return None
                src = self._eligible(user, sid, mid - 1, mid).get(mid)
                if not src or src["content"] != message["content"]:
                    return "skipped"
                if voice and (change.action != "save" or change.previous):
                    return "clarify"
                return self._merge(user, sid, src, change.action, change.key, change.value,
                                   previous=change.previous, direct=True)
        except (ValueError, Problem, sqlite3.Error):
            log.warning("Immediate memory update skipped")
            return "skipped"

    def _merge(self, user, sid, src, action, key, value, *, direct, tentative=False, previous=None):
        mid = src["id"]
        kind = "fact" if key == "career.current_goal" else "preference"
        stage = tentative or kind == "fact"
        if tentative:
            key += ".tentative"
        prior = self.db.execute(
            """SELECT i.item_id,coalesce(c.through_message_id,0) cutoff,
               (SELECT max(cast(source_ref AS INTEGER)) FROM memory_sources s
                WHERE s.item_id=i.item_id AND s.user_id=i.user_id AND source_kind='message') last_id
               FROM memory_items i LEFT JOIN memory_slot_cutoffs c USING(user_id,item_id)
               WHERE i.user_id=? AND i.scope='global' AND i.kind=? AND i.slot_key=?""",
            (user, kind, key),
        ).fetchone()
        source = Evidence(source_kind="message", session_id=sid, source_ref=str(mid))
        data = dict(content=value, sources=[source], assertion_type="tentative" if tentative else "explicit",
                    lifetime="long", valid_until=None, valid_from=None, end_condition=None)
        if stage:
            expiry = datetime.fromisoformat(src["created_at"]) + timedelta(days=30)
            if expiry.isoformat() <= now():
                return "skipped"
            data.update(lifetime="stage", valid_until=expiry)
        if not prior:
            if action != "save" or previous is not None:
                return "clarify"
            self.store.write(user, Create(kind=kind, slot_key=key, **data), producer="rule")
            return "saved"

        item = prior["item_id"]
        latest = self.store.history(user, item)[0]
        if mid <= max(prior["cutoff"], prior["last_id"] or 0) or latest["status"] == "candidate":
            return "skipped"
        active = self.store.current(user, item)
        if action == "forget":
            self.store.delete(user, item, latest["revision"])
            return "forgotten"
        if not active:
            return "clarify"
        if previous is not None and active["content"] != previous:
            return "mismatch"
        if direct and action in ("save", "add") and not canonical(key, active["content"]):
            # A free-form owner entry may contain exceptions the closed vocabulary cannot represent.
            return "clarify"
        if action == "add":
            current = canonical(key, active["content"])
            if current is None or active["lifetime"] != "long" or active["valid_until"]:
                return "clarify"
            value = current if value in current.split("、") else canonical(key, current + "、" + value)
            data["content"] = value
        if action == "deny":
            if active["content"] != value:
                return "clarify"
            self.store.decide(user, item, active["revision"], False)
            return "revoked"
        update = Update(**data, expected_revision=latest["revision"], correction=action == "correct")
        if active["content"] == value:
            self.store._evidence(user, item, active["revision"], update, "rule")
            return "saved"
        # Ambiguous summary-only conflicts cannot replace an established decision.
        if not direct or (active["assertion_type"] == "tentative" and not tentative):
            return "skipped"
        written = self.store.write(user, update, item, producer="rule")
        if action == "add":
            # The new statement only establishes the added language. Retain the
            # evidence for the rest of the set in the same outer transaction.
            self.db.execute(
                """INSERT INTO memory_sources
                   (user_id,item_id,revision,source_id,source_kind,source_ref,session_id,
                    source_version,producer,captured_at)
                   SELECT user_id,item_id,?,source_id,source_kind,source_ref,session_id,
                          source_version,producer,captured_at
                   FROM memory_sources WHERE user_id=? AND item_id=? AND revision=?""",
                (written["revision"], user, item, active["revision"]),
            )
        return "saved"

    def on_report(self, user, sid, call_id):
        """Only a local, completed report has a verifiable receipt. UI actions are requests."""
        with self.store.transaction():
            if not settings(self.db, user)[0].auto_save:
                return
            receipt = self.db.execute(
                """SELECT t.created_at FROM tool_calls t JOIN sessions s USING(session_id)
                   WHERE t.id=? AND s.user_id=? AND t.session_id=? AND t.name='report_generation'
                   AND NOT EXISTS (SELECT 1 FROM memory_extraction_blocks
                       WHERE user_id=? AND session_id=? AND source_kind='tool' AND source_ref=?)""",
                (call_id, user, sid, user, sid, str(call_id)),
            ).fetchone()
            if receipt and not self.db.execute(
                "SELECT 1 FROM memory_items WHERE user_id=? AND scope='global' AND kind='episode' AND slot_key=?",
                (user, f"report.{call_id}"),
            ).fetchone():
                event = self.store.write(user, ObservedEvent(
                    kind="episode", slot_key=f"report.{call_id}", content="生成了会话情绪摘要",
                    sources=[Evidence(source_kind="tool", session_id=sid, source_ref=str(call_id))],
                ), producer="rule")
                self.db.execute(
                    """UPDATE memory_versions SET occurred_at=?,time_precision='instant'
                       WHERE user_id=? AND item_id=? AND revision=?""",
                    (receipt[0], user, event["item_id"], event["revision"]),
                )
