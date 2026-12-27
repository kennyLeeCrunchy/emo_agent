import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.fastapi_app import create_app
from backend.identity_service import local_profile
from backend.memory_service import MemoryService
from backend.personal_memory import Create, Update, Problem, Search
from backend.profile_migration import migrate, desktop_database
from conftest import owner_client

ITEMS = "/api/memory/items"
GRANTS = "/api/memory/grants"
DATA = dict(scope="project/emo", kind="decision", slot_key="engine", content="Godot", request_id="one")


@pytest.fixture
def api(tmp_path):
    with closing(MemoryService(tmp_path / "memory.db")) as m:
        app = create_app(memory=m)
        with owner_client(app) as client:
            yield client, m, app.state.access.profile["user_id"]


def test_stable_identity(tmp_path):
    path = tmp_path / "shared.sqlite3"

    def start(_):
        with closing(MemoryService(path)) as m:
            return UUID(local_profile(m)["user_id"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(start, range(8)))) == 1


def test_identity_and_grants(api):
    c, m, user = api
    outsider = TestClient(c.app)
    for path in (ITEMS, "/api/me", "/api/memory/summary", "/api/sessions"):
        assert outsider.get(path, headers={"X-User-Id": user}).status_code == 401
    assert c.get("/api/me?user_id=other").json()["user_id"] == user
    assert c.post(ITEMS, json=dict(DATA, user_id="other")).status_code == 422
    item = c.post(ITEMS, json=DATA).json()["item_id"]
    token = c.post(GRANTS, json=dict(client_name="coding", scope="project/emo")).json()
    outsider.headers["authorization"] = "Bearer " + token["token"]
    assert outsider.get(ITEMS).status_code == 403
    read = outsider.get(ITEMS + "?scope=project/emo").json()["items"]
    assert len(read) == 1 and "user_id" not in read[0] and read[0]["content"] == "Godot"
    assert outsider.post("/api/memory/search", json={"scope": "project/emo"}).json()["items"] == read
    assert outsider.get(ITEMS + "?status=all&scope=project/emo").status_code == 403
    assert outsider.get(ITEMS + "/" + item + "/sources").status_code == 403
    assert outsider.post(ITEMS, json=DATA).status_code == 403
    assert outsider.get("/api/memory/summary").status_code == 403
    assert c.delete(GRANTS + "/" + token["grant_id"]).status_code == 200
    assert outsider.get(ITEMS + "?scope=project/emo").status_code == 403


def test_versioned_crud(api):
    c, m, user = api
    first = c.post(ITEMS, json=DATA).json()
    assert c.post(ITEMS, json=DATA).json() == first
    assert c.post(ITEMS, json=dict(DATA, content="conflict")).status_code == 409
    path = ITEMS + "/" + first["item_id"]
    payload = dict(content="new", expected_revision=1, candidate=True)
    assert c.patch(path, json=payload).json()["revision"] == 2
    assert c.get(path).json()["active"]["content"] == "Godot"
    assert c.patch(path, json=payload).status_code == 409
    for _ in range(2):
        assert c.post(path + "/confirm", json=dict(expected_revision=2)).json()["status"] == "active"
    assert c.patch(path, json=dict(content="fixed", expected_revision=2, correction=True)).status_code == 200
    assert [r["status"] for r in c.get(path + "/history").json()["versions"]] == [
        "active",
        "revoked",
        "superseded",
    ]
    assert len(c.get(path + "/sources").json()["sources"]) == 3
    assert c.post(path + "/revoke", json=dict(expected_revision=3)).status_code == 200
    assert c.get(path).json()["active"] is None
    assert c.delete(path + "?expected_revision=1").status_code == 409
    assert c.delete(path + "?expected_revision=3").status_code == 200
    assert c.get(path).status_code == 404
    assert not m._connection.execute("select * from memory_requests").fetchall()


@pytest.mark.parametrize("remove", [False, True])
def test_forget_blocks_context(api, remove):
    c, m, user = api
    msg = m.append_message(user, "s", "user", "do not recall")
    src = dict(source_kind="message", session_id="s", source_ref=str(msg["id"]))
    assert c.post(ITEMS, json=dict(DATA, sources=[dict(src, session_id="bad")])).status_code == 422
    item = c.post(ITEMS, json=dict(DATA, sources=[src])).json()["item_id"]
    assert c.delete(f"{ITEMS}/{item}?expected_revision=1&remove_sources={remove}").status_code == 200
    assert bool(m.get_messages(user, "s")) is not remove
    assert not m.get_messages_after(user, "s", 0)
    m.append_message(user, "s", "user", "fresh")
    assert [x["content"] for x in m.get_messages_after(user, "s", 0)] == ["fresh"]


def test_scoped_recall_and_cleanup(api):
    c, m, user = api
    assert c.post(ITEMS, json=dict(DATA, sensitivity="sensitive")).status_code == 422
    assert c.post(ITEMS, json=dict(DATA, lifetime="stage")).status_code == 422
    m.append_message(user, "a", "user", "one")
    m.append_message(user, "b", "user", "two")
    refs = [dict(source_kind="message", session_id=x, source_ref=str(i)) for i, x in enumerate("ab", 1)]
    item = m.personal.write(user, Create(**DATA, sources=refs))["item_id"]
    assert not m.personal.list("someone", Search(scope="project/emo"))
    assert not m.personal.list(user, Search())
    m.delete_session(user, "a")
    assert not m.personal.current(user, item)
    m.delete_user_memory(user)
    assert not m._connection.execute("select * from memory_items").fetchall()


def test_concurrent_changes(api):
    _, m, user = api
    item = m.personal.write(user, Create(**DATA))["item_id"]

    def update(index):
        with closing(MemoryService(m.database)) as other:
            try:
                return other.personal.write(user, Update(content=str(index), expected_revision=1), item)[
                    "revision"
                ]
            except Problem as exc:
                return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(update, range(2))) == [2, 409]


def test_explicit_desktop_import(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = tmp_path / "old.db"
    dest = tmp_path / "EmoAgent" / "data"
    with closing(MemoryService(path)) as m:
        m.append_message("old", "s", "user", "hi", audio_url="/api/audio/s/a.wav")
        with pytest.raises(RuntimeError):
            local_profile(m)
    with pytest.raises(RuntimeError):
        desktop_database(path)
    with pytest.raises(ValueError):
        migrate(path, dest, "other")
    with pytest.raises(FileNotFoundError):
        migrate(path, dest, "old")
    assert not dest.exists()
    clip = tmp_path / "audio" / "old" / "s" / "a.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"audio")
    migrate(path, dest, "old")
    with closing(MemoryService(desktop_database(path))) as m:
        assert local_profile(m)["user_id"] == "old"
        assert m.get_messages("old", "s")[0]["content"] == "hi"
    assert (dest / "audio" / "old" / "s" / "a.wav").read_bytes() == b"audio"
    with pytest.raises(ValueError):
        migrate(path, dest, "old")


def test_v1_upgrade_and_verified_legacy_import(tmp_path, monkeypatch):
    from backend import memory_schema

    path = tmp_path / "v1.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(memory_schema.BASE + memory_schema.EXTENSION + "PRAGMA user_version=1;")
        db.execute("INSERT INTO preferences VALUES (NULL,'old','style','short','tool',1,'t','t')")
        db.commit()
    monkeypatch.setenv("EMO_AGENT_BIND_LEGACY_USER", "old")
    with closing(MemoryService(path)) as m:
        c = owner_client(create_app(memory=m))
        assert m._connection.execute("pragma user_version").fetchone()[0] == 2
        assert len(list(tmp_path.glob("*.v1-*.sqlite3"))) == 1
        assert not m.search("old", "")["preferences"]
        base = "/api/memory/legacy-preferences"
        (old,) = c.get(base).json()["items"]
        row = c.post(base + f"/{old['id']}/import").json()
        assert row["status"] == "candidate"
        assert not c.get(base).json()["items"]
        assert not m.search("old", "")["preferences"]
        url = ITEMS + "/" + row["item_id"]
        assert c.post(url + "/confirm", json={"expected_revision": 1}).status_code == 200
        assert m.search("old", "")["preferences"][0]["value"] == "short"
        assert not m.search("old", "", outbound=True)["preferences"]
        assert c.delete(url + "?expected_revision=1").status_code == 200
        assert not c.get(base).json()["items"]


def test_deleted_audio_evidence_not_recalled(api):
    c, m, user = api
    m.record_audio_turn(
        user, "s", {"fusion_prediction": "sad", "asr_text": "private"}, "reply", request_id="r"
    )
    msgs = m.get_messages(user, "s")
    assert m.save_session_summary(user, "s", {"summary": "private"}, msgs[-1]["id"], 2, "local", 0)
    assert m.search(user, "")["events"]
    src = {"source_kind": "message", "source_ref": str(msgs[0]["id"]), "session_id": "s"}
    item = c.post(ITEMS, json=dict(DATA, sources=[src])).json()["item_id"]
    assert c.delete(ITEMS + "/" + item + "?expected_revision=1").status_code == 200
    assert not m.get_session_summary(user, "s")
    assert not m.save_session_summary(user, "s", {"summary": "private"}, msgs[-1]["id"], 2, "local", 0)
    assert not m.search(user, "")["events"]
    assert not m.emotion_trend(user)["event_count"]
    assert not m.get_messages_after(user, "s", 0)
    assert len(m.get_messages(user, "s")) == 2


def test_access_expires_and_restarts(api):
    c, m, user = api
    token = c.post(GRANTS, json={"client_name": "agent", "scope": "global"}).json()
    header = {"Authorization": "Bearer " + token["token"]}
    with m._connection:
        m._connection.execute("UPDATE memory_grants SET expires_at='2000-01-01'")
    assert c.get(ITEMS, headers=header).status_code == 403
    app = create_app(memory=m)
    assert app.state.access.profile["user_id"] == user
    assert TestClient(app).get(ITEMS, headers=c.headers).status_code == 403


def test_reject_proposal_then_edit_active(api):
    c, m, user = api
    item = c.post(ITEMS, json=DATA).json()["item_id"]
    path = ITEMS + "/" + item
    assert c.patch(path, json={"expected_revision": 1, "content": "no", "candidate": True}).status_code == 200
    assert c.post(path + "/revoke", json={"expected_revision": 2}).json()["status"] == "rejected"
    assert c.patch(path, json={"expected_revision": 1, "content": "ok"}).json()["revision"] == 3
    assert c.post(path + "/revoke", json={"expected_revision": 3}).status_code == 200
    assert c.patch(path, json={"expected_revision": 3, "content": "stale"}).status_code == 409


def test_chat_preference_has_message_source(api):
    c, m, user = api
    response = c.post("/api/agent/chat", json={"message": "以后请回答简洁一点", "user_id": "victim"})
    assert response.status_code == 200
    (item,) = c.get(ITEMS + "?status=candidate").json()["items"]
    assert item["user_id"] == user
    (src,) = m.personal.sources(user, item["item_id"])
    assert src["source_kind"] == "message"
    assert not m.search(user, "")["preferences"]
    m.delete_session(user, src["session_id"])
    assert c.get(ITEMS + "/" + item["item_id"]).status_code == 404


def test_scope_and_time_filter_before_limit(api):
    c, m, user = api
    c.post(ITEMS, json=DATA)
    c.post(ITEMS, json=dict(DATA, request_id="expired", slot_key="old", valid_until="2000-01-01T00:00:00Z"))
    assert c.get(ITEMS + "?scope=project/emo&limit=1").json()["items"][0]["content"] == "Godot"
    assert len(c.get(ITEMS + "?scope=project/emo").json()["items"]) == 1
    assert len(c.get(ITEMS + "?scope=project/emo&status=all").json()["items"]) == 2


def test_legacy_write_cannot_bypass_revision(api):
    c, m, user = api
    payload = dict(kind="preference", confirmed=True, key="style", value="short")
    for _ in range(2):
        assert c.post("/api/memory/events", json=payload).status_code == 200
    assert c.post("/api/memory/events", json=dict(payload, value="long")).status_code == 409
    assert m.search(user, "")["preferences"][0]["value"] == "short"


def test_patch_retains_time_and_certainty(api):
    c, m, user = api
    item = c.post(
        ITEMS,
        json=dict(DATA, lifetime="stage", valid_until="2099-01-01T00:00:00Z", assertion_type="tentative"),
    ).json()
    path = ITEMS + "/" + item["item_id"]
    updated = c.patch(path, json={"expected_revision": 1, "content": "perhaps"}).json()
    assert updated["lifetime"] == "stage" and updated["valid_until"] == item["valid_until"]
    assert updated["assertion_type"] == "tentative"


def test_no_implicit_profile_merge(tmp_path, monkeypatch):
    with closing(MemoryService(tmp_path / "multi.db")) as memory:
        memory.ensure_session("first", "s1")
        memory.ensure_session("second", "s2")
        monkeypatch.setenv("EMO_AGENT_BIND_LEGACY_USER", "first")
        with pytest.raises(RuntimeError):
            local_profile(memory)


def test_remove_audio_source_deletes_file(api):
    from pathlib import Path

    c, m, user = api
    clip = Path(m.database).parent / "audio" / user / "s" / "clip.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"voice")
    msg = m.append_message(user, "s", "user", "source", audio_url="/api/audio/s/clip.wav")
    ref = dict(source_kind="message", source_ref=str(msg["id"]), session_id="s")
    row = c.post(ITEMS, json=dict(DATA, sources=[ref])).json()
    assert c.get("/api/audio/s/clip.wav").content == b"voice"
    result = c.delete(ITEMS + "/" + row["item_id"] + "?expected_revision=1&remove_sources=true")
    assert result.json()["audio_cleanup_failed"] == 0 and not clip.exists()
