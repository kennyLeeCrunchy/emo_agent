"""Keep application imports and audio fixtures away from the owner's profile."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_sandbox = tempfile.TemporaryDirectory(prefix="emo-pytest-")
os.environ["EMO_AGENT_MEMORY_DB"] = ":memory:"
os.environ["EMO_AGENT_LLM_BUDGET_DB"] = str(Path(_sandbox.name) / "quota.sqlite3")
for key in (
    "EMO_AGENT_LOCAL_TOKEN",
    "EMO_AGENT_CLOUD_PREFERENCES",
    "EMO_AGENT_BIND_LEGACY_USER",
    "EMO_AGENT_PUBLIC_MODE",
    "DEEPSEEK_API_KEY",
):
    os.environ.pop(key, None)


@pytest.fixture(autouse=True)
def isolated_audio(monkeypatch, tmp_path):
    module = sys.modules.get("backend.fastapi_app")
    if module is not None:
        monkeypatch.setattr(module, "AUDIO_ROOT", tmp_path / "audio")


def owner_client(app):
    return TestClient(app, headers={"Authorization": "Bearer " + app.state.access.token})
