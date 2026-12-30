"""Personal memory domain. All mutations share the existing SQLite writer lock."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


AUTOMATIC_POLICY_VERSION = "p3.6.3"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Problem(Exception):
    def __init__(self, code: int, reason: str):
        self.code, self.reason = code, reason
        super().__init__(reason)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Evidence(Input):
    source_kind: Literal["message", "tool", "emotion_event"]
    source_ref: str = Field(pattern=r"^[1-9][0-9]{0,18}$")
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class Write(Input):
    content: str = Field(min_length=1, max_length=4000)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    candidate: bool = False
    sensitivity: Literal["normal"] = "normal"
    assertion_type: Literal["explicit", "tentative", "confirmed"] = "explicit"
    lifetime: Literal["stage", "long"] = "long"
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    end_condition: str | None = Field(default=None, min_length=1, max_length=128)
    sources: list[Evidence] = Field(default_factory=list, max_length=16)

    @field_validator("valid_from", "valid_until")
    @classmethod
    def utc(cls, value):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("timezone required")
        return value.astimezone(timezone.utc).replace(microsecond=0)

    @model_validator(mode="after")
    def valid(self):
        if self.lifetime == "stage" and not (self.valid_until or self.end_condition):
            raise ValueError("stage requires an end")
        if self.valid_until and self.valid_from and self.valid_until <= self.valid_from:
            raise ValueError("invalid time window")
        return self


class Create(Write):
    scope: str = Field(default="global", pattern=r"^(global|project/[\w.-]{1,128})$")
    kind: Literal["preference", "decision", "fact", "episode"]
    slot_key: str = Field(min_length=1, max_length=160)


class Update(Write):
    expected_revision: int = Field(ge=1)
    correction: bool = False


class ObservedEvent(Create):
    assertion_type: Literal["observed"] = "observed"


class Decision(Input):
    expected_revision: int = Field(ge=1)


class Search(Input):
    scope: str = Field(default="global", pattern=r"^(global|project/[\w.-]{1,128})$")
    query: str = Field(default="", max_length=200)
    kind: Literal["preference", "decision", "fact", "episode"] | None = None
    limit: int = Field(default=30, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


SELECT = """SELECT i.kind,i.scope,i.slot_key,v.* FROM memory_items i
            JOIN memory_versions v USING(user_id,item_id) WHERE i.user_id=?"""
ELIGIBLE = """
    AND (v.valid_from IS NULL OR julianday(v.valid_from)<=julianday('now'))
    AND (v.valid_until IS NULL OR julianday(v.valid_until)>julianday('now'))
    AND EXISTS (SELECT 1 FROM memory_sources s WHERE s.user_id=v.user_id
        AND s.item_id=v.item_id AND s.revision=v.revision)
    AND NOT EXISTS (SELECT 1 FROM memory_sources s WHERE s.user_id=v.user_id
        AND s.item_id=v.item_id AND s.revision=v.revision AND (
        s.source_kind='file' OR
        (s.session_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM sessions t
            WHERE t.session_id=s.session_id AND t.user_id=s.user_id)) OR
        (s.source_kind='message' AND NOT EXISTS (SELECT 1 FROM messages m
            WHERE m.id=s.source_ref AND m.session_id=s.session_id)) OR
        (s.source_kind='tool' AND NOT EXISTS (SELECT 1 FROM tool_calls t
            WHERE t.id=s.source_ref AND t.session_id=s.session_id)) OR
        (s.source_kind='emotion_event' AND NOT EXISTS (SELECT 1 FROM emotion_events e
            WHERE e.id=s.source_ref AND e.user_id=s.user_id)) OR
        (s.source_kind='legacy_preference' AND NOT EXISTS (SELECT 1 FROM preferences p
            WHERE p.id=s.source_ref AND p.user_id=s.user_id))))"""


LIVE = " AND v.status='active'" + ELIGIBLE


class PersonalMemory:
    def __init__(self, db, lock):
        self.db, self.lock = db, lock

    @contextmanager
    def transaction(self):
        with self.lock:
            if not self.db.in_transaction:
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    yield
                return
            # An extraction batch owns the outer commit, including its progress.
            self.db.execute("SAVEPOINT memory_change")
            try:
                yield
            except BaseException:
                self.db.execute("ROLLBACK TO memory_change")
                raise
            finally:
                self.db.execute("RELEASE memory_change")

    def list(self, user, search: Search, status="active"):
        sql = SELECT + " AND i.scope=?"
        args = [user, search.scope]
        if status == "active":
            sql += LIVE
        elif status != "all":
            sql += " AND v.status=?"
            args.append(status)
        if search.kind:
            sql += " AND i.kind=?"
            args.append(search.kind)
        if search.query:
            sql += " AND (instr(lower(v.content),lower(?)) OR instr(lower(i.slot_key),lower(?)))"
            args.extend([search.query, search.query])
        sql += " ORDER BY v.created_at DESC,v.rowid DESC LIMIT ? OFFSET ?"
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, [*args, search.limit, search.offset])]

    def context_candidates(self, user, scope, *, cloud):
        # One SQLite snapshot, even if another connection updates a slot mid-read.
        sql = SELECT + " AND i.scope=?" + LIVE
        if cloud:
            sql += " AND i.kind='preference' AND v.assertion_type<>'tentative'"
        with self.lock:
            return [
                dict(row)
                for row in self.db.execute(sql + " ORDER BY v.created_at DESC,v.rowid DESC", (user, scope))
            ]

    def current(self, user, item):
        with self.lock:
            row = self.db.execute(SELECT + " AND i.item_id=?" + LIVE, (user, item)).fetchone()
            return dict(row) if row else None

    def history(self, user, item):
        with self.lock:
            rows = self.db.execute(SELECT + " AND i.item_id=? ORDER BY v.revision DESC", (user, item))
            result = [dict(row) for row in rows]
            if not result:
                raise Problem(404, "memory_not_found")
            return result

    def sources(self, user, item):
        with self.lock:
            self.history(user, item)
            return [
                dict(row)
                for row in self.db.execute(
                    "SELECT * FROM memory_sources WHERE user_id=? AND item_id=? ORDER BY revision DESC",
                    (user, item),
                )
            ]

    def legacy_preferences(self, user):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    """SELECT id,preference_key,preference_value,
                source,confirmed,updated_at FROM preferences p WHERE user_id=? AND NOT EXISTS
                (SELECT 1 FROM memory_sources s WHERE s.user_id=p.user_id
                 AND s.source_kind='legacy_preference' AND s.source_ref=cast(p.id as text))""",
                    (user,),
                )
            ]

    def import_preference(self, user, old_id):
        with self.lock:
            row = next((r for r in self.legacy_preferences(user) if r["id"] == old_id), None)
            if not row:
                raise Problem(404, "preference_not_found")
            return self.write(
                user,
                Create(
                    kind="preference",
                    slot_key=row["preference_key"],
                    content=row["preference_value"],
                    candidate=True,
                ),
                producer="legacy",
                legacy_id=old_id,
            )

    def _end(self, user, item, status):
        self.db.execute(
            """UPDATE memory_versions SET status=?,ended_at=?
            WHERE user_id=? AND item_id=? AND status='active'""",
            (status, now(), user, item),
        )

    def _evidence(self, user, item, revision, data, producer, legacy_id=None):
        refs = [(s.source_kind, s.source_ref, s.session_id) for s in data.sources]
        if legacy_id is not None:
            refs.append(("legacy_preference", str(legacy_id), None))
        if not refs:
            refs.append(("manual", uuid.uuid4().hex, None))
        for kind, ref, session in refs:
            self.db.execute(
                """INSERT INTO memory_sources
                (user_id,item_id,revision,source_id,source_kind,source_ref,session_id,producer,captured_at)
                VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(user_id,item_id,revision,source_kind,source_ref)
                DO NOTHING""",
                (user, item, revision, uuid.uuid4().hex, kind, ref, session, producer, now()),
            )

    def write(self, user, data: Create | Update, item=None, *, producer="user", legacy_id=None):
        fingerprint = hashlib.sha256(
            json.dumps([item, data.model_dump(mode="json")], sort_keys=True).encode()
        ).hexdigest()
        try:
            with self.transaction():
                if data.request_id:
                    prior = self.db.execute(
                        "SELECT * FROM memory_requests WHERE user_id=? AND request_id=?",
                        (user, data.request_id),
                    ).fetchone()
                    if prior:
                        if prior["fingerprint"] != fingerprint:
                            raise Problem(409, "request_id_conflict")
                        return dict(
                            self.db.execute(
                                SELECT + " AND i.item_id=? AND revision=?",
                                (user, prior["item_id"], prior["revision"]),
                            ).fetchone()
                        )
                if isinstance(data, Create):
                    existing = self.db.execute(
                        """SELECT item_id FROM memory_items
                        WHERE user_id=? AND scope=? AND kind=? AND slot_key=?""",
                        (user, data.scope, data.kind, data.slot_key),
                    ).fetchone()
                    if existing:
                        item = existing[0]
                        if producer in ("user", "legacy"):
                            raise Problem(409, "slot_exists")
                    else:
                        item = uuid.uuid4().hex
                        self.db.execute(
                            "INSERT INTO memory_items VALUES (?,?,?,?,?,?)",
                            (user, item, data.scope, data.kind, data.slot_key, now()),
                        )
                    rows = self.history(user, item) if existing else []
                else:
                    rows = self.history(user, item)
                    latest = rows[0]
                    if latest["revision"] != data.expected_revision and not (
                        latest["status"] == "rejected"
                        and any(
                            v["status"] == "active" and v["revision"] == data.expected_revision for v in rows
                        )
                    ):
                        raise Problem(409, "revision_conflict")
                active = next((v for v in rows if v["status"] == "active"), None)
                if rows and not active and not data.candidate:
                    raise Problem(409, "reconfirmation_required")
                if active and active["content"] == data.content and producer == "compat":
                    return active
                if rows and producer == "compat":
                    raise Problem(409, "use_versioned_update")
                if rows and rows[0]["status"] == "candidate":
                    raise Problem(409, "resolve_candidate_first")
                if isinstance(data, Update) and active:
                    retained = {
                        key: active[key]
                        for key in (
                            "assertion_type",
                            "lifetime",
                            "valid_from",
                            "valid_until",
                            "end_condition",
                        )
                        if key not in data.model_fields_set
                    }
                    try:
                        data = Update.model_validate({**data.model_dump(), **retained})
                    except ValueError as exc:
                        raise Problem(422, "invalid_update") from exc
                if data.candidate and isinstance(data, Update) and data.correction:
                    raise Problem(422, "correction_requires_decision")
                if active and data.assertion_type == "tentative" and active["assertion_type"] != "tentative":
                    raise Problem(409, "separate_tentative_slot_required")
                rev = rows[0]["revision"] + 1 if rows else 1
                stamp = now()
                if not data.candidate:
                    if data.valid_from and data.valid_from.isoformat() > stamp:
                        raise Problem(422, "future_requires_candidate")
                    if getattr(data, "correction", False):
                        self._invalidate(user, item)
                    self._end(user, item, "revoked" if getattr(data, "correction", False) else "superseded")
                self.db.execute(
                    """INSERT INTO memory_versions
                    (user_id,item_id,revision,status,content,based_on_revision,sensitivity,
                     assertion_type,lifetime,end_condition,decision_by,policy_version,created_at,
                     decided_at,valid_from,valid_until,time_precision)
                    VALUES (?,?,?,?,?,?,'normal',?,?,?,?,?,?,?,?,?,'unknown')""",
                    (
                        user,
                        item,
                        rev,
                        "candidate" if data.candidate else "active",
                        data.content,
                        active["revision"] if active else None,
                        data.assertion_type,
                        data.lifetime,
                        data.end_condition,
                        "pending" if data.candidate else ("rule" if producer == "rule" else "user"),
                        AUTOMATIC_POLICY_VERSION if producer == "rule" else "p3.2",
                        stamp,
                        None if data.candidate else stamp,
                        data.valid_from.isoformat() if data.valid_from else None,
                        data.valid_until.isoformat() if data.valid_until else None,
                    ),
                )
                self._evidence(user, item, rev, data, producer, legacy_id)
                if data.request_id:
                    self.db.execute(
                        "INSERT INTO memory_requests VALUES (?,?,?,?,?)",
                        (user, data.request_id, fingerprint, item, rev),
                    )
                return self.history(user, item)[0]
        except sqlite3.IntegrityError as exc:
            raise Problem(422, "invalid_memory_or_source") from exc

    def decide(self, user, item, revision, confirm):
        with self.transaction():
            versions = self.history(user, item)
            latest = versions[0]
            if not confirm and latest["status"] == "rejected":
                latest = next(
                    (v for v in versions if v["revision"] == revision and v["status"] == "active"), latest
                )
            if latest["revision"] != revision:
                raise Problem(409, "revision_conflict")
            status = latest["status"]
            if confirm and status == "active" or not confirm and status in ("rejected", "revoked"):
                return latest
            if confirm:
                base = next((v["revision"] for v in versions if v["status"] == "active"), None)
                if status != "candidate" or base != latest["based_on_revision"]:
                    raise Problem(409, "stale_candidate")
                if (latest["valid_from"] or "") > now() or (latest["valid_until"] or "z") <= now():
                    raise Problem(409, "outside_validity")
                if not self.db.execute(
                    SELECT + ELIGIBLE + " AND v.status='candidate'" + " AND i.item_id=?", (user, item)
                ).fetchone():
                    raise Problem(409, "invalid_candidate_source")
                self._end(user, item, "superseded")
                self.db.execute(
                    """UPDATE memory_versions SET status='active',decision_by='user',
                    decided_at=? WHERE user_id=? AND item_id=? AND revision=?""",
                    (now(), user, item, revision),
                )
            elif status == "candidate":
                self._invalidate(user, item, revision)
                self.db.execute(
                    """UPDATE memory_versions SET status='rejected',content=NULL,
                    ended_at=? WHERE user_id=? AND item_id=? AND revision=?""",
                    (now(), user, item, revision),
                )
            elif status == "active":
                self._end(user, item, "revoked")
                self._invalidate(user, item)
            else:
                raise Problem(409, "invalid_transition")
            return self.history(user, item)[0]

    def _invalidate(self, user, item, revision=None):
        # Drop derived context, keep the transcript visible to its owner.
        for s in self.sources(user, item):
            if revision is not None and s["revision"] != revision:
                continue
            sid = s["session_id"]
            if s["source_kind"] == "emotion_event":
                self.db.execute(
                    """INSERT OR IGNORE INTO excluded_events SELECT id FROM emotion_events
                    WHERE user_id=? AND id=?""",
                    (user, s["source_ref"]),
                )
            if not sid:
                continue
            if s["source_kind"] in ("message", "tool") and self.db.execute(
                "SELECT 1 FROM sessions WHERE session_id=? AND user_id=?", (sid, user)
            ).fetchone():
                self.db.execute(
                    """INSERT OR IGNORE INTO memory_extraction_blocks
                       SELECT user_id,?,?,?,scope,'invalidated',? FROM memory_items
                       WHERE user_id=? AND item_id=?""",
                    (sid, s["source_kind"], s["source_ref"], now(), user, item),
                )
            if s["source_kind"] == "message":
                msg = self.db.execute(
                    "SELECT request_id FROM messages WHERE id=? AND session_id=?", (s["source_ref"], sid)
                ).fetchone()
                if msg and msg[0]:
                    keys = [
                        f"audio:{sid}:{request}"[:180] for request in (msg[0], msg[0].removesuffix(":audio"))
                    ]
                    self.db.execute(
                        """INSERT OR IGNORE INTO excluded_events SELECT id FROM emotion_events
                        WHERE user_id=? AND session_id=? AND source='audio_analysis' AND dedupe_key IN (?,?)""",
                        (user, sid, *keys),
                    )
            self.db.execute(
                """INSERT OR REPLACE INTO memory_barriers
                SELECT session_id,MAX(id) FROM messages WHERE session_id=? GROUP BY session_id""",
                (sid,),
            )
            self.db.execute("DELETE FROM session_summaries WHERE user_id=? AND session_id=?", (user, sid))
            self.db.execute(
                """UPDATE sessions SET latest_analysis_json='{}',current_emotion=NULL,
                current_confidence=NULL WHERE user_id=? AND session_id=?""",
                (user, sid),
            )

    def delete(self, user, item, revision, remove_sources=False):
        audio = []
        with self.transaction():
            rows = self.history(user, item)
            if rows[0]["revision"] != revision and not (
                rows[0]["status"] == "rejected"
                and any(r["revision"] == revision and r["status"] == "active" for r in rows)
            ):
                raise Problem(409, "revision_conflict")
            self._invalidate(user, item)
            for s in self.sources(user, item):
                kind, ref, sid = s["source_kind"], s["source_ref"], s["session_id"]
                if kind == "legacy_preference":
                    self.db.execute("DELETE FROM preferences WHERE user_id=? AND id=?", (user, ref))
                elif remove_sources:
                    if kind == "message":
                        row = self.db.execute(
                            "SELECT audio_url FROM messages WHERE session_id=? AND id=?", (sid, ref)
                        ).fetchone()
                        if row and row[0]:
                            audio.append((sid, row[0]))
                        self.db.execute("DELETE FROM messages WHERE session_id=? AND id=?", (sid, ref))
                        self.db.execute("UPDATE sessions SET title='新会话' WHERE session_id=?", (sid,))
                    elif kind == "tool":
                        self.db.execute("DELETE FROM tool_calls WHERE session_id=? AND id=?", (sid, ref))
                    elif kind == "emotion_event":
                        self.db.execute("DELETE FROM emotion_events WHERE user_id=? AND id=?", (user, ref))
            self.db.execute("DELETE FROM memory_items WHERE user_id=? AND item_id=?", (user, item))
        return audio
