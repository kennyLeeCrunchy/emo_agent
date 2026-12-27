import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from backend import memory_schema as schema
from backend.memory_service import MemoryService

NOW = "2026-12-26T10:00:00+00:00"


def legacy(path, audio=True):
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(schema.BASE if audio else schema.BASE.replace("audio_url TEXT,", ""))
        for user in ("a", "b"):
            db.execute("INSERT INTO sessions(session_id,user_id,created_at,updated_at) VALUES (?,?,?,?)",
                       (user, user, NOW, NOW))
            db.execute("INSERT INTO messages(session_id,role,content,created_at) VALUES (?,'user','hello',?)",
                       (user, NOW))
            db.execute("INSERT INTO tool_calls(session_id,name,arguments_json,result_json,created_at) VALUES (?,'x','{}','{}',?)",
                       (user, NOW))
            db.execute("INSERT INTO preferences VALUES (NULL,?,'lang','zh','manual',1,?,?)", (user, NOW, NOW))
            db.execute("INSERT INTO emotion_events(user_id,session_id,source,summary,created_at) VALUES (?,?,'audio_analysis','test',?)",
                       (user, user, NOW))
            db.execute("INSERT INTO session_summaries(session_id,user_id,created_at,updated_at) VALUES (?,?,?,?)",
                       (user, user, NOW, NOW))
        if audio:
            db.execute("UPDATE messages SET audio_url='audio/test.wav'")
        db.commit()


@pytest.mark.parametrize("audio", [True, False])
def test_upgrade_preserves_legacy_and_backups(tmp_path, audio):
    path = tmp_path / "test.sqlite3"
    legacy(path, audio)
    for _ in range(3):
        with closing(MemoryService(path)) as service:
            db = service._connection
            assert db.execute("PRAGMA user_version").fetchone()[0] == 2
            assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert schema._counts(db) == (2,) * 6
            assert service.get_messages("a", "a")[0]["audio_url"] == ("audio/test.wav" if audio else None)
            assert service.search("b", "lang")["preferences"] == []
            assert db.execute("SELECT count(*) FROM memory_items").fetchone()[0] == 0
    backup, = tmp_path.glob("*.v0-*.sqlite3")
    with closing(sqlite3.connect(backup)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert schema._counts(db) == (2,) * 6
        assert ("audio_url" in schema._schema(db)["messages"]) == audio


def test_concurrent_initialization(tmp_path):
    path = tmp_path / "new.sqlite3"
    gate = Barrier(4)

    def start(_):
        gate.wait()
        with closing(MemoryService(path)) as service:
            return service._connection.execute("PRAGMA user_version").fetchone()[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(start, range(4))) == [2] * 4
    assert not list(tmp_path.glob("*.v0-*.sqlite3"))


def test_failure_rolls_back_column_and_tables(tmp_path, monkeypatch):
    path = tmp_path / "db"
    legacy(path, False)
    monkeypatch.setattr(schema, "EXTENSION", schema.EXTENSION + "\nCREATE TABLE messages(x);")
    with pytest.raises(sqlite3.OperationalError):
        MemoryService(path)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert "audio_url" not in schema._schema(db)["messages"]
        assert "memory_items" not in schema._schema(db)
        assert schema._counts(db) == (2,) * 6


@pytest.mark.parametrize("change", [
    "PRAGMA user_version=3",
    "DROP TABLE preferences",
    "ALTER TABLE sessions ADD COLUMN extra TEXT",
    "DROP INDEX idx_tools_session_id",
    "UPDATE session_summaries SET user_id='x'",
    "UPDATE emotion_events SET user_id='x'",
    "UPDATE messages SET session_id='missing'",
])
def test_reject_unknown_or_corrupt_legacy(tmp_path, change):
    path = tmp_path / "db"
    legacy(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute(change)
        db.commit()
    with pytest.raises(ValueError):
        MemoryService(path)


def test_v1_drift(tmp_path):
    path = tmp_path / "db"
    MemoryService(path).close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("DROP INDEX memory_active")
    with pytest.raises(ValueError):
        MemoryService(path)


def version(db, **changes):
    values = dict(user_id="a", item_id="i", revision=1, status="active", content="example",
                  sensitivity="normal", assertion_type="explicit", lifetime="long",
                  decision_by="rule", policy_version="v1", created_at=NOW, time_precision="unknown")
    values.update(changes)
    db.execute(f"INSERT INTO memory_versions ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
               tuple(values.values()))


@pytest.fixture
def memory():
    with closing(MemoryService()) as service:
        db = service._connection
        for user in ("a", "b"):
            db.execute("INSERT INTO memory_items VALUES (?, 'i', 'project/x', 'fact', 'key', ?)", (user, NOW))
        yield service


@pytest.mark.parametrize("bad", [
    dict(content=None), dict(content=" "), dict(revision=0), dict(revision=1.2),
    dict(user_id="other"), dict(decision_by="pending"), dict(lifetime="stage"),
    dict(sensitivity="sensitive", consent_ref="fake", decision_by="user"),
    dict(sensitivity="unknown", status="candidate"), dict(assertion_type="inferred"),
    dict(valid_until=NOW, valid_from=NOW), dict(valid_until="invalid"),
    dict(based_on_revision=1), dict(revision=2, based_on_revision=1),
])
def test_invalid_versions(memory, bad):
    with pytest.raises(sqlite3.IntegrityError):
        version(memory._connection, **bad)


def test_history_evidence_and_clear(memory):
    db = memory._connection
    memory.append_message("a", "a", "user", "hello")
    version(db)
    version(db, revision=2, based_on_revision=1, status="candidate", decision_by="pending")
    for status in ("active", "candidate"):
        with pytest.raises(sqlite3.IntegrityError):
            version(db, revision=3, status=status)
    source = "INSERT INTO memory_sources VALUES (?, 'i', 1, ?, 'message', '1', ?, NULL, 'user', ?)"
    db.execute(source, ("a", "s", "a", NOW))
    for params in [("a", "other", "a", NOW), ("b", "s", "b", NOW)]:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(source, params)
    version(db, user_id="b")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(source, ("b", "s", None, NOW))
    db.commit()
    memory.delete_user_memory("a")
    assert db.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 0
    assert [row[0] for row in db.execute("SELECT user_id FROM memory_versions")] == ["b"]


@pytest.mark.parametrize("kind", ["message", "tool", "emotion_event", "legacy_preference"])
def test_evidence_must_match_original_owner(tmp_path, kind):
    path = tmp_path / "legacy.db"
    legacy(path)
    with closing(MemoryService(path)) as service:
        db = service._connection
        db.execute("INSERT INTO memory_items VALUES ('a','i','global','fact','k',?)", (NOW,))
        version(db)
        insert = "INSERT INTO memory_sources VALUES ('a','i',1,'s',?,?,?,NULL,'user',?)"
        session = None if kind == "legacy_preference" else "a"
        for claimed in (session, "b"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(insert, (kind, "2", claimed, NOW))
        db.execute(insert, (kind, "1", session, NOW))
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE memory_sources SET source_ref='2'")
