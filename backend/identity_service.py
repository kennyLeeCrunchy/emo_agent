"""Local binding is durable. App credentials expire with the process."""

import hashlib
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from backend.personal_memory import Problem, now


def local_profile(memory, legacy_owner=None):
    db = memory._connection
    with memory.personal.transaction():
        row = db.execute("SELECT * FROM users WHERE local_owner=1").fetchone()
        if row:
            return dict(row)
        # Never infer legacy ownership from a browser-supplied id or first visit.
        existing = {
            r[0]
            for r in db.execute(
                """SELECT user_id FROM sessions UNION
            SELECT user_id FROM preferences UNION SELECT user_id FROM emotion_events UNION
            SELECT user_id FROM memory_items"""
            )
            if not r[0].startswith("site-")
        }
        user = str(uuid.uuid4())
        if len(existing) > 1:
            raise RuntimeError("Multiple local identities require manual separation")
        if existing:
            selection = legacy_owner or os.environ.get("EMO_AGENT_BIND_LEGACY_USER", "")
            if selection not in existing or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", selection):
                raise RuntimeError(
                    "Verify the old profile and set EMO_AGENT_BIND_LEGACY_USER before first use"
                )
            user = selection
        db.execute(
            "INSERT INTO users(user_id,local_owner,created_at,updated_at) VALUES (?,1,?,?)",
            (user, now(), now()),
        )
        return dict(db.execute("SELECT * FROM users WHERE user_id=?", (user,)).fetchone())


class Access:
    def __init__(self, memory, public):
        self.memory = memory
        self.public = public
        self.profile = None if public else local_profile(memory)
        self.token = os.environ.get("EMO_AGENT_LOCAL_TOKEN") or secrets.token_urlsafe(32)
        if not public and not re.fullmatch(r"[\w-]{32,256}", self.token, re.ASCII):
            raise RuntimeError("Invalid EMO_AGENT_LOCAL_TOKEN")

    def authorize(self, request):
        value = request.headers.get("authorization", "")
        if not value.startswith("Bearer ") or not value.isascii():
            raise Problem(401, "credential_required")
        token = value[7:]
        if secrets.compare_digest(token, self.token):
            return self.profile["user_id"]
        if (request.method, request.url.path) not in {
            ("GET", "/api/memory/items"),
            ("POST", "/api/memory/search"),
            ("POST", "/api/memory/context"),
        }:
            raise Problem(403, "owner_required")
        request.state.grant = hashlib.sha256(token.encode()).hexdigest()
        return self.profile["user_id"]

    def grant(self, name, scope, hours):
        token = secrets.token_urlsafe(32)
        grant_id = uuid.uuid4().hex
        expiry = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat(timespec="seconds")
        with self.memory.personal.transaction():
            self.memory._connection.execute(
                "INSERT INTO memory_grants VALUES (?,?,?,?,?,?)",
                (
                    grant_id,
                    self.profile["user_id"],
                    name,
                    scope,
                    hashlib.sha256(token.encode()).hexdigest(),
                    expiry,
                ),
            )
        return dict(grant_id=grant_id, token=token, expires_at=expiry, scope=scope)
