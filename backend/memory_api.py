"""Owner management and narrowly scoped, read-only agent access."""

import re
from contextlib import contextmanager
from urllib.parse import urlsplit
from typing import Literal
from fastapi import Request, Query
from fastapi.responses import JSONResponse
from pydantic import Field

from backend.context_builder import ContextBudget, ContextBuilder
from backend.memory_policy import Settings, settings, update_settings
from backend.personal_memory import Create, Decision, Input, Problem, Search, Update, now


class ContextRequest(Input):
    scope: str = Field(default="global", pattern=r"^(global|project/[\w.-]{1,128})$")
    question: str = Field(default="", max_length=2000)
    target: Literal["local", "cloud"] = "local"
    budget_tokens: int = Field(default=512, ge=1, le=8192)
    max_items: int = Field(default=10, ge=1, le=32)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class Grant(Input):
    client_name: str = Field(min_length=1, max_length=80)
    scope: str = Field(pattern=r"^(global|project/[\w.-]{1,128})$")
    hours: int = Field(default=24, ge=1, le=720)


def register(app, memory, access, audio_root):
    store = memory.personal
    db = memory._connection

    @app.exception_handler(Problem)
    async def problem(request: Request, exc: Problem):
        return JSONResponse({"ok": False, "error": exc.reason}, status_code=exc.code)

    @app.get("/api/me")
    def me(request: Request):
        return access.profile or {"user_id": request.state.user}

    @contextmanager
    def authorized_read(request, scope, status="active"):
        digest = getattr(request.state, "grant", None)
        user = request.state.user
        with memory._lock, db:
            db.execute("BEGIN")
            if digest and (
                status != "active"
                or not db.execute(
                    """SELECT 1 FROM memory_grants
                   WHERE user_id=? AND scope=? AND token_digest=? AND expires_at>?""",
                    (user, scope, digest, now()),
                ).fetchone()
            ):
                raise Problem(403, "scope_denied")
            yield user, bool(digest)

    def read(request, search, status):
        with authorized_read(request, search.scope, status) as (user, delegated):
            items = store.list(user, search, status)
            if delegated:
                allowed = ("item_id", "scope", "kind", "content", "assertion_type", "revision", "valid_until")
                items = [{k: r[k] for k in allowed} for r in items]
            return {"items": items}

    @app.post("/api/memory/context")
    def context(request: Request, payload: ContextRequest):
        with authorized_read(request, payload.scope) as (user, delegated):
            if delegated and (payload.session_id or payload.target != "local"):
                raise Problem(403, "scope_denied")
            summary, recent = None, []
            if payload.session_id:
                if payload.scope != "global" or not memory.get_session(user, payload.session_id):
                    raise Problem(404, "session_not_found")
                state = memory.get_session_summary(user, payload.session_id) or {}
                summary = state.get("summary")
                recent = memory.recent_context(
                    user, payload.session_id, state.get("summarized_through_message_id", 0)
                )
            return ContextBuilder(memory).build(
                user,
                payload.question,
                scope=payload.scope,
                target=payload.target,
                budget=ContextBudget(payload.budget_tokens, payload.max_items),
                summary=summary,
                recent=recent,
            )

    @app.get("/api/memory/items")
    def items(
        request: Request,
        scope: str = Query("global", pattern=r"^(global|project/[\w.-]{1,128})$"),
        query: str = Query("", max_length=200),
        kind: Literal["preference", "decision", "fact", "episode"] | None = None,
        limit: int = Query(30, ge=1, le=100),
        offset: int = Query(0, ge=0),
        status: Literal[
            "active", "candidate", "superseded", "rejected", "revoked", "expired", "all"
        ] = "active",
    ):
        return read(request, Search(scope=scope, query=query, kind=kind, limit=limit, offset=offset), status)

    @app.post("/api/memory/search")
    def search_items(request: Request, search: Search):
        return read(request, search, "active")

    @app.post("/api/memory/items")
    def create(request: Request, payload: Create):
        return store.write(request.state.user, payload)

    @app.get("/api/memory/items/{item}")
    def detail(request: Request, item: str):
        history = store.history(request.state.user, item)
        return {"latest": history[0], "active": store.current(request.state.user, item)}

    @app.get("/api/memory/items/{item}/history")
    def history(request: Request, item: str):
        return {"versions": store.history(request.state.user, item)}

    @app.get("/api/memory/items/{item}/sources")
    def sources(request: Request, item: str):
        return {"sources": store.sources(request.state.user, item)}

    @app.patch("/api/memory/items/{item}")
    def update(request: Request, item: str, payload: Update):
        return store.write(request.state.user, payload, item)

    @app.post("/api/memory/items/{item}/confirm")
    def confirm(request: Request, item: str, payload: Decision):
        return store.decide(request.state.user, item, payload.expected_revision, True)

    @app.post("/api/memory/items/{item}/revoke")
    def revoke(request: Request, item: str, payload: Decision):
        return store.decide(request.state.user, item, payload.expected_revision, False)

    @app.delete("/api/memory/items/{item}")
    def delete(
        request: Request, item: str, expected_revision: int = Query(ge=1), remove_sources: bool = False
    ):
        user = request.state.user
        recordings = store.delete(user, item, expected_revision, remove_sources)
        failed = 0
        for sid, url in recordings:
            name = urlsplit(url).path.rsplit("/", 1)[-1]
            if not re.fullmatch(r"[\w-][\w.-]*", sid) or not re.fullmatch(r"[\w-]+\.[a-z0-9]+", name):
                failed += 1
                continue
            try:
                (audio_root / user / sid / name).unlink(missing_ok=True)
            except OSError:
                failed += 1
        return {"ok": True, "audio_cleanup_failed": failed}

    @app.get("/api/memory/legacy-preferences")
    def legacy_preferences(request: Request):
        return {"items": store.legacy_preferences(request.state.user)}

    @app.post("/api/memory/legacy-preferences/{old_id}/import")
    def import_preference(request: Request, old_id: int):
        return store.import_preference(request.state.user, old_id)

    if access.public:
        return

    @app.get("/api/memory/settings")
    def read_settings(request: Request):
        with memory._lock:
            return settings(db, request.state.user)[0]

    @app.put("/api/memory/settings")
    def save_settings(request: Request, payload: Settings):
        return update_settings(store, request.state.user, payload)

    @app.post("/api/memory/grants")
    def grant(payload: Grant):
        return access.grant(payload.client_name, payload.scope, payload.hours)

    @app.get("/api/memory/grants")
    def grants():
        with memory._lock:
            return {
                "grants": [
                    dict(r)
                    for r in db.execute(
                        """SELECT grant_id,client_name,scope,expires_at
                FROM memory_grants WHERE user_id=? AND expires_at>?""",
                        (access.profile["user_id"], now()),
                    )
                ]
            }

    @app.delete("/api/memory/grants/{grant_id}")
    def revoke_grant(grant_id: str):
        with store.transaction():
            db.execute(
                "DELETE FROM memory_grants WHERE user_id=? AND grant_id=?",
                (access.profile["user_id"], grant_id),
            )
        return {"ok": True}
