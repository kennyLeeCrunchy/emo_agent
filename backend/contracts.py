"""Versioned wire models. Additional fields remain compatible with older clients."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

PROTOCOL_VERSION = "1.0"

class WireModel(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

class HistoryItem(WireModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(WireModel):
    message: str = ""
    user_id: str | None = None
    session_id: str | None = None
    request_id: str | None = None
    history: list[HistoryItem] | None = None
    latest_analysis: dict[str, Any] | None = None

class ToolCall(WireModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)

class ChatResponse(WireModel):
    ok: bool
    response: str
    provider: str
    session_id: str
    tool_calls: list[ToolCall]
    request_id: str | None = None
    fallback_reason: str | None = None
    search_required: bool = False

class SessionEvent(WireModel):
    session_id: str
    provider: str | None = None

class DeltaEvent(WireModel):
    text: str

class ToolStartEvent(WireModel):
    name: str
    arguments: dict[str, Any]

class ToolResultEvent(WireModel):
    name: str
    result: dict[str, Any]

class DoneEvent(WireModel):
    ok: Literal[True]

class ErrorEvent(WireModel):
    message: str

class AnalysisEvent(WireModel):
    ok: Literal[True]
    analysis: dict[str, Any]

EVENT_MODELS = {
    "session": SessionEvent, "delta": DeltaEvent, "tool_start": ToolStartEvent,
    "tool_result": ToolResultEvent, "final": ChatResponse, "done": DoneEvent,
    "error": ErrorEvent, "analysis": AnalysisEvent,
}

def validate_event(event: str, data: dict[str, Any]) -> dict[str, Any]:
    return EVENT_MODELS[event].model_validate(data).model_dump(exclude_unset=True)
