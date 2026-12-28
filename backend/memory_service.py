"""SQLite-backed short- and long-term memory for the local companion app."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from backend.memory_schema import initialize_memory
from backend.memory_extraction import Extraction
from backend.memory_policy import cloud_allowed, settings
from backend.personal_memory import PersonalMemory, Create, Evidence, Problem, Search


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEMORY_DB = PROJECT_ROOT / "backend" / "data" / "emo_agent_memory.sqlite3"
ALLOWED_ROLES = {"user", "assistant"}
ALLOWED_MEMORY_KINDS = {"emotion_event", "trigger", "preference", "summary"}
EMOTION_ALIASES = {
    "愤怒": "angry", "害怕": "fearful", "开心": "happy", "平静": "neutral",
    "轻松": "playfulness", "悲伤": "sad", "难过": "sad", "惊讶": "surprise",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


def _clip(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def _evidence_text(value: Any) -> str:
    if isinstance(value, str):
        return _clip(value, 240)
    if isinstance(value, dict):
        for key in ("keyword", "text", "reason", "value"):
            if value.get(key):
                return _clip(value[key], 240)
    return ""


class MemoryService:
    """Keep session context and durable, structured emotion memories in SQLite."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.allow_cloud_preferences = os.getenv("EMO_AGENT_CLOUD_PREFERENCES") == "1"
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.database, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        try:
            initialize_memory(self._connection)
            self.personal = PersonalMemory(self._connection, self._lock)
            self.extraction = Extraction(self.personal)
        except Exception:
            self._connection.close()
            raise

    @classmethod
    def from_env(cls) -> "MemoryService":
        configured = os.environ.get("EMO_AGENT_MEMORY_DB")
        if configured:
            return cls(Path(configured).expanduser())
        if os.environ.get("EMO_AGENT_DESKTOP") == "1":
            from backend.profile_migration import desktop_database
            return cls(desktop_database(DEFAULT_MEMORY_DB))
        return cls(DEFAULT_MEMORY_DB)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _identity(value: Any, default: str) -> str:
        clean = _clip(value, 128)
        return clean or default

    def ensure_session(
        self,
        user_id: str = "local-user",
        session_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        user_id = self._identity(user_id, "local-user")
        session_id = self._identity(session_id, uuid.uuid4().hex)
        if not re.fullmatch(r"[\w.-]+", session_id) or session_id.endswith("."):
            raise ValueError("Invalid session id")
        now = _now()
        with self._lock:
            existing = self._connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if existing and existing["user_id"] != user_id:
                raise ValueError("session does not belong to this user")
            if not existing:
                self._connection.execute(
                    """INSERT INTO sessions
                       (session_id, user_id, title, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (session_id, user_id, _clip(title, 80) or "新会话", now, now),
                )
                self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._session_dict(row)

    def get_session(self, user_id: str, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                (self._identity(session_id, ""), self._identity(user_id, "local-user")),
            ).fetchone()
        return self._session_dict(row) if row else None

    def list_sessions(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        user_id = self._identity(user_id, "local-user")
        limit = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._connection.execute(
                """SELECT s.*,
                          (SELECT content FROM messages m
                           WHERE m.session_id = s.session_id
                           ORDER BY m.id DESC LIMIT 1) AS preview,
                          (SELECT COUNT(*) FROM messages m
                           WHERE m.session_id = s.session_id) AS message_count
                   FROM sessions s
                   WHERE s.user_id = ?
                   ORDER BY s.updated_at DESC LIMIT ?""",
                (user_id, limit),
            ).fetchall()
        result = []
        for row in rows:
            item = self._session_dict(row)
            item["preview"] = _clip(row["preview"], 120)
            item["message_count"] = int(row["message_count"] or 0)
            result.append(item)
        return result

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with self.personal.transaction():
            user_id = self._identity(user_id, "local-user")
            session_id = self._identity(session_id, "")
            self._connection.execute("""DELETE FROM memory_items WHERE user_id=? AND item_id IN
                (SELECT item_id FROM memory_sources WHERE user_id=? GROUP BY item_id
                 HAVING min(session_id IS ?) AND count(*)>0)""", (user_id,user_id,session_id))
            self._connection.execute("""UPDATE memory_versions SET status='revoked',ended_at=?
                WHERE user_id=? AND status IN ('active','candidate') AND (item_id,revision) IN
                (SELECT item_id,revision FROM memory_sources WHERE user_id=? AND session_id=?)""",
                (_now(),user_id,user_id,session_id))
            self._connection.execute(
                "DELETE FROM emotion_events WHERE session_id = ? AND user_id = ?",
                (self._identity(session_id, ""), self._identity(user_id, "local-user")),
            )
            cursor = self._connection.execute(
                "DELETE FROM sessions WHERE session_id = ? AND user_id = ?",
                (self._identity(session_id, ""), self._identity(user_id, "local-user")),
            )
        return cursor.rowcount > 0

    def delete_user_memory(self, user_id: str) -> dict[str, int]:
        user_id = self._identity(user_id, "local-user")
        with self.personal.transaction():
            preference_count = self._connection.execute(
                "SELECT count(*) FROM memory_items WHERE user_id=? AND kind='preference'", (user_id,)
            ).fetchone()[0]
            self._connection.execute("DELETE FROM memory_grants WHERE user_id=?", (user_id,))
            self._connection.execute("DELETE FROM memory_settings WHERE user_id=?", (user_id,))
            self._connection.execute("DELETE FROM memory_items WHERE user_id = ?", (user_id,))
            event_count = self._connection.execute(
                "DELETE FROM emotion_events WHERE user_id = ?", (user_id,)
            ).rowcount
            self._connection.execute("DELETE FROM preferences WHERE user_id = ?", (user_id,))
            session_count = self._connection.execute(
                "DELETE FROM sessions WHERE user_id = ?", (user_id,)
            ).rowcount
        return {
            "sessions": session_count,
            "events": event_count,
            "preferences": preference_count,
        }

    def append_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        *,
        emotion: str | None = None,
        request_id: str | None = None,
        audio_url: str | None = None,
    ) -> dict[str, Any] | None:
        if role not in ALLOWED_ROLES:
            raise ValueError("role must be user or assistant")
        content = _clip(content, 12000)
        if not content:
            return None
        session = self.ensure_session(user_id, session_id)
        request_id = _clip(request_id, 128) or None
        emotion = _clip(emotion, 40) or None
        audio_url = _clip(audio_url, 512) or None
        now = _now()
        with self._lock:
            try:
                cursor = self._connection.execute(
                    """INSERT INTO messages
                       (session_id, request_id, role, content, emotion, audio_url, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (session["session_id"], request_id, role, content, emotion, audio_url, now),
                )
            except sqlite3.IntegrityError:
                self._connection.rollback()
                return None
            if role == "user" and session["title"] == "新会话":
                self._connection.execute(
                    "UPDATE sessions SET title = ? WHERE session_id = ?",
                    (_clip(content.replace("\n", " "), 28), session["session_id"]),
                )
            self._connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session["session_id"]),
            )
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return self._message_dict(row)

    def seed_history(
        self,
        user_id: str,
        session_id: str,
        history: Iterable[dict[str, str]],
    ) -> None:
        if self.get_messages(user_id, session_id, limit=1):
            return
        for item in list(history)[-20:]:
            role = item.get("role")
            if role in ALLOWED_ROLES:
                self.append_message(user_id, session_id, role, item.get("content") or "")

    def get_messages(self, user_id: str, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        session = self.get_session(user_id, session_id)
        if not session:
            return []
        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM (
                       SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?
                   ) ORDER BY id""",
                (session_id, limit),
            ).fetchall()
        return [self._message_dict(row) for row in rows]

    def get_history(self, user_id: str, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        return [
            {"role": item["role"], "content": item["content"]}
            for item in self.get_messages(user_id, session_id, limit=limit)
        ]

    def recent_context(self, user_id: str, session_id: str, watermark: int) -> list[dict[str, str]]:
        """Latest unsummarized turns after both compaction and forget barriers."""
        with self._lock:
            rows = self._connection.execute(
                """SELECT role,content FROM messages m JOIN sessions s USING(session_id)
                   LEFT JOIN memory_barriers b USING(session_id)
                   WHERE s.user_id=? AND m.session_id=? AND m.id>max(?,coalesce(b.through_message_id,0))
                   ORDER BY m.id DESC LIMIT 20""", (user_id,session_id,watermark)
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def get_messages_after(
        self,
        user_id: str,
        session_id: str,
        after_message_id: int = 0,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        if not self.get_session(user_id, session_id):
            return []
        limit = max(1, min(int(limit), 2000))
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM messages
                   WHERE session_id = ? AND id > max(?,coalesce((SELECT through_message_id FROM memory_barriers b WHERE b.session_id=messages.session_id),0))
                   ORDER BY id LIMIT ?""",
                (session_id, max(0, int(after_message_id)), limit),
            ).fetchall()
        return [self._message_dict(row) for row in rows]

    def get_session_summary(self, user_id: str, session_id: str) -> dict[str, Any] | None:
        if not self.get_session(user_id, session_id):
            return None
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM session_summaries WHERE session_id = ? AND user_id = ?",
                (session_id, self._identity(user_id, "local-user")),
            ).fetchone()
        if not row:
            return None
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "summary": _loads(row["summary_json"], {}),
            "summarized_through_message_id": row["summarized_through_message_id"],
            "source_message_count": row["source_message_count"],
            "summary_version": row["summary_version"],
            "model": row["model"],
            "cooldown_until": row["cooldown_until"],
            "updated_at": row["updated_at"],
        }

    def save_session_summary(
        self,
        user_id: str,
        session_id: str,
        summary: dict[str, Any],
        summarized_through_message_id: int,
        source_message_count: int,
        model: str,
        expected_version: int,
    ) -> bool:
        user_id = self._identity(user_id, "local-user")
        if not self.get_session(user_id, session_id):
            return False
        now = _now()
        with self._lock:
            if self._connection.execute(
                "SELECT 1 FROM memory_barriers WHERE session_id=? AND through_message_id>=?",
                (session_id, summarized_through_message_id),
            ).fetchone():
                return False
            row = self._connection.execute(
                "SELECT summary_version FROM session_summaries WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            current_version = int(row["summary_version"]) if row else 0
            if current_version != int(expected_version):
                return False
            self._connection.execute(
                """INSERT INTO session_summaries
                   (session_id, user_id, summary_json, summarized_through_message_id,
                    source_message_count, summary_version, model, cooldown_until, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       summary_json = excluded.summary_json,
                       summarized_through_message_id = excluded.summarized_through_message_id,
                       source_message_count = excluded.source_message_count,
                       summary_version = excluded.summary_version,
                       model = excluded.model,
                       cooldown_until = NULL,
                       updated_at = excluded.updated_at
                   WHERE session_summaries.user_id = excluded.user_id""",
                (
                    session_id,
                    user_id,
                    _json(summary),
                    int(summarized_through_message_id),
                    int(source_message_count),
                    current_version + 1,
                    _clip(model, 120),
                    now,
                    now,
                ),
            )
            self._connection.commit()
        return True

    def set_summary_cooldown(self, user_id: str, session_id: str, cooldown_until: str) -> None:
        user_id = self._identity(user_id, "local-user")
        self.ensure_session(user_id, session_id)
        now = _now()
        with self._lock:
            self._connection.execute(
                """INSERT INTO session_summaries
                   (session_id, user_id, cooldown_until, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       cooldown_until = excluded.cooldown_until,
                       updated_at = excluded.updated_at
                   WHERE session_summaries.user_id = excluded.user_id""",
                (session_id, user_id, cooldown_until, now, now),
            )
            self._connection.commit()

    def update_session_analysis(
        self,
        user_id: str,
        session_id: str,
        analysis: dict[str, Any] | None,
        *,
        source: str,
        dedupe_key: str | None = None,
        record_event: bool = True,
    ) -> dict[str, Any] | None:
        analysis = analysis or {}
        emotion = _clip(analysis.get("fusion_prediction"), 40)
        if not emotion:
            return None
        confidence = analysis.get("fusion_confidence")
        confidence = float(confidence) if isinstance(confidence, (int, float)) else None
        keywords = [text for text in (_evidence_text(item) for item in analysis.get("keywords") or []) if text][:12]
        reasons = [text for text in (_evidence_text(item) for item in analysis.get("possible_reasons") or []) if text][:8]
        transcript = _clip(analysis.get("asr_text"), 1000)
        summary = transcript or (reasons[0] if reasons else f"一次真实语音分析的主要情绪为 {emotion}")
        session = self.ensure_session(user_id, session_id)
        user_id = session["user_id"]
        session_id = session["session_id"]
        now = _now()
        safe_analysis = {
            "asr_text": transcript,
            "fusion_prediction": emotion,
            "fusion_confidence": confidence,
            "keywords": keywords,
            "possible_reasons": reasons,
            "emotion_curve": (analysis.get("emotion_curve") or [])[-40:],
            "emotion_change_points": (analysis.get("emotion_change_points") or [])[-20:],
        }
        with self._lock:
            self._connection.execute(
                """UPDATE sessions
                   SET current_emotion = ?, current_confidence = ?,
                       latest_analysis_json = ?, updated_at = ?
                   WHERE session_id = ? AND user_id = ?""",
                (emotion, confidence, _json(safe_analysis), now, session_id, user_id),
            )
            if not record_event:
                self._connection.commit()
                return None
            try:
                cursor = self._connection.execute(
                    """INSERT INTO emotion_events
                       (user_id, session_id, source, emotion, confidence, summary,
                        triggers_json, dedupe_key, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        user_id,
                        session_id,
                        _clip(source, 60) or "audio_analysis",
                        emotion,
                        confidence,
                        summary,
                        _json(keywords),
                        _clip(dedupe_key, 180) or None,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                self._connection.commit()
                return None
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM emotion_events WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return self._event_dict(row)

    def record_audio_turn(
        self,
        user_id: str,
        session_id: str | None,
        analysis: dict[str, Any],
        assistant_response: str,
        *,
        request_id: str | None = None,
    ) -> str:
        session = self.ensure_session(user_id, session_id)
        session_id = session["session_id"]
        request_id = _clip(request_id, 128) or uuid.uuid4().hex
        emotion = _clip(analysis.get("fusion_prediction"), 40) or None
        transcript = _clip(analysis.get("asr_text"), 12000) or "我上传了一段语音。"
        self.append_message(user_id, session_id, "user", transcript, emotion=emotion, request_id=f"{request_id}:audio")
        self.append_message(
            user_id,
            session_id,
            "assistant",
            assistant_response,
            emotion=emotion,
            request_id=f"{request_id}:audio",
        )
        self.update_session_analysis(
            user_id,
            session_id,
            analysis,
            source="audio_analysis",
            dedupe_key=f"audio:{session_id}:{request_id}",
        )
        return session_id

    def record_tool_calls(
        self,
        user_id: str,
        session_id: str,
        request_id: str,
        calls: Iterable[dict[str, Any]],
    ) -> None:
        self.ensure_session(user_id, session_id)
        now = _now()
        reports = []
        with self._lock:
            for call in calls:
                cursor = self._connection.execute(
                    """INSERT INTO tool_calls
                       (session_id, request_id, name, arguments_json, result_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        session_id,
                        _clip(request_id, 128) or None,
                        _clip(call.get("name"), 80) or "unknown",
                        _json(call.get("arguments") or {}),
                        _json(call.get("result") or {}),
                        now,
                    ),
                )
                if call.get("name") == "report_generation" and (call.get("result") or {}).get("title"):
                    reports.append(cursor.lastrowid)
            self._connection.commit()
        for call_id in reports:
            try:
                self.extraction.on_report(user_id, session_id, call_id)
            except (Problem, sqlite3.Error):
                logging.getLogger(__name__).warning("Report receipt not added to memory")

    def write_memory(
        self,
        user_id: str,
        session_id: str | None,
        payload: dict[str, Any],
        *, proposal: bool = False, message_id: int | None = None,
    ) -> dict[str, Any]:
        user_id = self._identity(user_id, "local-user")
        kind = _clip(payload.get("kind"), 40)
        if kind not in ALLOWED_MEMORY_KINDS:
            return {"ok": False, "available": True, "error": "invalid_memory_kind"}
        if session_id:
            self.ensure_session(user_id, session_id)
        if kind == "preference":
            if payload.get("confirmed") is not True:
                return {"ok": False, "available": True, "error": "preference_requires_confirmation"}
            key = _clip(payload.get("key"), 80)
            value = _clip(payload.get("value") or payload.get("content"), 500)
            if not key or not value:
                return {"ok": False, "available": True, "error": "preference_key_and_value_required"}
            sources = [Evidence(source_kind="message", source_ref=str(message_id),
                                session_id=session_id)] if message_id else []
            try:
                entry = self.personal.write(user_id, Create(kind="preference", slot_key=key,
                    content=value, candidate=proposal, sources=sources), producer="agent" if proposal else "compat")
            except Problem as exc:
                return {"ok":False,"available":True,"error":exc.reason}
            if proposal:
                return {"ok":True,"available":True,"kind":kind,"status":entry["status"]}
            return {"ok": True, "available": True, "kind": kind, "key": key, "value": value}

        content = _clip(payload.get("content") or payload.get("summary"), 1000)
        if not content:
            return {"ok": False, "available": True, "error": "memory_content_required"}
        triggers = payload.get("triggers") or ([content] if kind == "trigger" else [])
        triggers = [_clip(item, 240) for item in triggers if _clip(item, 240)][:12]
        confidence = payload.get("confidence")
        confidence = float(confidence) if isinstance(confidence, (int, float)) else None
        now = _now()
        with self.personal.transaction():
            original = None
            if "corrects_request_id" in payload:
                ref = payload["corrects_request_id"]
                if (proposal or kind != "emotion_event" or not session_id or not isinstance(ref, str)
                        or not ref or len(f"audio:{session_id}:{ref}") > 180
                        or payload.get("source") not in ("quick_mark", "emotion_diary")
                        or not payload.get("emotion")):
                    return {"ok": False, "error": "invalid_correction"}
                original = self._connection.execute(
                    """SELECT id FROM emotion_events WHERE user_id=? AND session_id=? AND source='audio_analysis'
                       AND dedupe_key=? AND id NOT IN (SELECT event_id FROM excluded_events)""",
                    (user_id, session_id, f"audio:{session_id}:{ref}"),
                ).fetchone()
                if not original:
                    return {"ok": False, "error": "invalid_correction"}
            cursor = self._connection.execute(
                """INSERT INTO emotion_events
                   (user_id, session_id, source, emotion, confidence, summary, triggers_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id,
                    session_id,
                    _clip(payload.get("source"), 60) or "memory_write_tool",
                    _clip(payload.get("emotion"), 40) or None,
                    confidence,
                    content,
                    _json(triggers),
                    now,
                ),
            )
            if original:
                self._connection.execute("INSERT INTO emotion_corrections VALUES (?,?)",
                                         (cursor.lastrowid, original[0]))
        return {"ok": True, "available": True, "kind": kind, "event_id": cursor.lastrowid}

    def context_candidates(self, user, scope, *, cloud):
        with self._lock:
            rows = self.personal.context_candidates(user, scope, cloud=cloud)
            if not cloud:
                return rows
            policy, _ = settings(self._connection, user)
            return [r for r in rows if cloud_allowed(r, policy, self.allow_cloud_preferences)]

    def search(self, user_id: str, query: str, limit: int = 8, *, outbound: bool = False) -> dict[str, Any]:
        user_id = self._identity(user_id, "local-user")
        query = _clip(query, 200)
        limit = max(1, min(int(limit), 20))
        pattern = f"%{query}%"
        with self._lock:
            if outbound:
                event_rows = []
            elif query:
                event_rows = self._connection.execute(
                    """SELECT * FROM current_emotion_events
                       WHERE user_id = ? AND (summary LIKE ? OR triggers_json LIKE ? OR emotion LIKE ?)
                       ORDER BY created_at DESC LIMIT ?""",
                    (user_id, pattern, pattern, pattern, limit),
                ).fetchall()
            else:
                event_rows = self._connection.execute(
                    "SELECT * FROM current_emotion_events WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            if outbound:
                preference_rows = [row for row in self.context_candidates(user_id, "global", cloud=True)
                                   if query.casefold() in (row["slot_key"] + row["content"]).casefold()][:limit]
            else:
                preference_rows = self.personal.list(user_id, Search(kind="preference",query=query,limit=limit))
        events = [] if outbound else [self._event_dict(row) for row in event_rows]
        preferences = [
            ({"key": row["slot_key"], "value": row["content"]} if outbound else self._preference_dict(row))
            for row in preference_rows if row["assertion_type"] != "tentative"
        ]
        return {
            "available": True,
            "query": query,
            "events": events,
            "preferences": preferences,
            "result_count": len(events) + len(preferences),
        }

    def emotion_trend(self, user_id: str, range_value: Any = "month") -> dict[str, Any]:
        user_id = self._identity(user_id, "local-user")
        days = self._range_days(range_value)
        threshold = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM current_emotion_events
                   WHERE user_id = ? AND created_at >= ? AND emotion IS NOT NULL
                   ORDER BY created_at""",
                (user_id, threshold),
            ).fetchall()
        events = [self._event_dict(row) for row in rows]
        for event in events:
            event["emotion"] = EMOTION_ALIASES.get(event["emotion"], event["emotion"])
        emotion_counts = Counter(item["emotion"] for item in events if item.get("emotion"))
        trigger_counts = Counter(
            trigger for item in events for trigger in item.get("triggers", []) if trigger
        )
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in events:
            buckets[item["created_at"][:10]].append(item)
        points = []
        for day, items in sorted(buckets.items()):
            counts = Counter(item["emotion"] for item in items if item.get("emotion"))
            confidences = [item["confidence"] for item in items if isinstance(item.get("confidence"), (int, float))]
            points.append({
                "date": day,
                "dominant_emotion": counts.most_common(1)[0][0] if counts else None,
                "count": len(items),
                "average_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
            })
        return {
            "available": bool(events),
            "scope": "memory_trend",
            "range_days": days,
            "event_count": len(events),
            "dominant_emotion": emotion_counts.most_common(1)[0][0] if emotion_counts else None,
            "emotion_counts": dict(emotion_counts),
            "common_triggers": [
                {"text": text, "count": count} for text, count in trigger_counts.most_common(8)
            ],
            "points": points,
            "note": "长期趋势来自用户本地保存的结构化事件，不用于医疗或心理诊断。",
        }

    def summary(self, user_id: str, session_id: str | None = None) -> dict[str, Any]:
        user_id = self._identity(user_id, "local-user")
        session = self.get_session(user_id, session_id) if session_id else None
        rolling_summary = self.get_session_summary(user_id, session_id) if session_id else None
        preferences = self.search(user_id, "", limit=20)["preferences"]
        return {
            "user_id": user_id,
            "short_term": {
                "session": session,
                "recent_messages": self.get_messages(user_id, session_id, limit=20) if session_id else [],
                "rolling_summary": rolling_summary,
            },
            "long_term": {
                "trend": self.emotion_trend(user_id, "month"),
                "preferences": preferences,
            },
            "safety_note": "记忆用于本地个性化陪伴，不用于医疗或心理诊断。",
        }

    @staticmethod
    def _range_days(value: Any) -> int:
        mapping = {"week": 7, "month": 30, "quarter": 90, "year": 365}
        if str(value) in mapping:
            return mapping[str(value)]
        try:
            return max(1, min(int(value), 3650))
        except (TypeError, ValueError):
            return 30

    @staticmethod
    def _session_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "title": row["title"],
            "current_emotion": row["current_emotion"],
            "current_confidence": row["current_confidence"],
            "latest_analysis": _loads(row["latest_analysis_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "emotion": row["emotion"],
            "audio_url": row["audio_url"] if "audio_url" in row.keys() else None,
            "created_at": row["created_at"],
        }

    @staticmethod
    def _event_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "source": row["source"],
            "emotion": row["emotion"],
            "confidence": row["confidence"],
            "summary": row["summary"],
            "triggers": _loads(row["triggers_json"], []),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _preference_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "key": row["slot_key"],
            "value": row["content"],
            "source": row["decision_by"],
            "confirmed": row["decision_by"] == "user",
            "updated_at": row["decided_at"],
        }
