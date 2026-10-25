"""Temporary stub backend for frontend integration testing without torch.

Uses the real MemoryService + AgentOrchestrator behind the same API contract
as fastapi_app.py. Without DEEPSEEK_API_KEY the orchestrator answers via its
deterministic local template path, which still executes and reports tool
calls — enough to exercise the SSE contract and UI tool wiring.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend.agent_orchestrator import AgentOrchestrator
from backend.agent_service import EmotionCompanionAgent
from backend.memory_service import MemoryService

memory = MemoryService()
agent = EmotionCompanionAgent()
orchestrator = AgentOrchestrator(agent=agent, memory=memory)
app = FastAPI(title="Emo Agent Memory Stub")


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "deepseek": {"configured": agent.config.configured},
        "memory": {"configured": True, "backend": "sqlite"},
        "public_security": {"enabled": False, "upload_limit_bytes": 20 * 1024 * 1024},
    }


@app.get("/api/sessions")
def list_sessions(user_id: str = "local-user") -> dict:
    return {"ok": True, "sessions": memory.list_sessions(user_id)}


@app.get("/api/memory/summary")
def memory_summary(user_id: str = "local-user", session_id: str | None = None) -> dict:
    return {"ok": True, **memory.summary(user_id, session_id)}


@app.post("/api/memory/events")
def memory_event(payload: dict = Body(...)) -> JSONResponse:
    user_id = str(payload.get("user_id") or "local-user")
    session_id = payload.get("session_id")
    if session_id:
        memory.ensure_session(user_id, session_id)
    result = memory.write_memory(user_id, session_id, payload)
    return JSONResponse(status_code=200 if result.get("ok") else 422, content=result)


@app.delete("/api/memory")
def delete_memory(user_id: str = "local-user") -> dict:
    return {"ok": True, "deleted": memory.delete_user_memory(user_id)}


@app.get("/api/emotion/curve")
def emotion_curve(scope: str, user_id: str = "local-user", range: str = "month") -> dict:
    if scope == "memory":
        return {"ok": True, **memory.emotion_trend(user_id, range)}
    return JSONResponse(status_code=422, content={"ok": False, "error": "invalid_curve_scope"})


@app.post("/api/agent/chat")
def agent_chat(payload: dict = Body(...)) -> dict:
    result = orchestrator.chat(
        message=str(payload.get("message") or ""),
        session_id=payload.get("session_id"),
        user_id=str(payload.get("user_id") or "local-user"),
        request_id=payload.get("request_id"),
        history=payload.get("history") or [],
        latest_analysis=payload.get("latest_analysis") or {},
    )
    return result.to_dict()


@app.post("/api/agent/chat/stream")
def agent_chat_stream(payload: dict = Body(...)) -> StreamingResponse:
    message = str(payload.get("message") or "").strip()
    if not message:
        return JSONResponse(status_code=422, content={"ok": False, "error": "invalid_request"})
    result = orchestrator.chat(
        message=message,
        session_id=payload.get("session_id"),
        user_id=str(payload.get("user_id") or "local-user"),
        request_id=payload.get("request_id"),
        history=payload.get("history") or [],
        latest_analysis=payload.get("latest_analysis") or {},
    )
    return StreamingResponse(
        orchestrator.stream_result(result),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
