import pytest
from pydantic import ValidationError
from backend.contracts import validate_event
from backend.agent_orchestrator import ChatResult

def test_chat_contract_preserves_existing_wire_shape():
    result = ChatResult(response="hello", provider="local", session_id="s").to_dict()
    assert validate_event("final", result) == result
    assert validate_event("delta", {"text": "hi", "future_field": True})["future_field"] is True

@pytest.mark.parametrize("event,data", [("delta", {"text": 1}), ("done", {"ok": False}), ("final", {"ok": True}), ("tool_result", {"name": "memory"})])
def test_malformed_events_fail_before_emission(event, data):
    with pytest.raises(ValidationError):
        validate_event(event, data)


def test_optional_legacy_chat_context_accepts_null_without_coercing_message():
    from backend.contracts import ChatRequest
    request = ChatRequest.model_validate({"message": "hello", "history": None, "latest_analysis": None})
    assert request.history is None
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"message": 123})
