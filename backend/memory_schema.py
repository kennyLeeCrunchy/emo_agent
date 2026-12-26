"""Versioned storage for MemoryService. No extraction or legacy data promotion."""

import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

BASE = Path(__file__).with_name("memory_v0.sql").read_text(encoding="utf-8")
EXTENSION = Path(__file__).with_name("memory_v1.sql").read_text(encoding="utf-8")
LEGACY = ("sessions", "messages", "tool_calls", "emotion_events", "preferences", "session_summaries")


def _schema(db):
    # Compare frozen definitions, including CHECK clauses and partial index predicates.
    return {
        name: re.sub(r"\s+", " ", sql).replace(" ,", ",").strip()
        for name, sql in db.execute(
            "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
        )
    }


def _expected():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(BASE)
        legacy = _schema(db)
        db.executescript(EXTENSION)
        current = _schema(db)
    return legacy, current


V0, V1 = _expected()
OLD_MESSAGES = V0["messages"].replace("audio_url TEXT, ", "")
APPENDED_AUDIO = OLD_MESSAGES.removesuffix(" )") + ", audio_url TEXT)"


def _check_schema(actual, version):
    if actual.get("messages") == APPENDED_AUDIO:
        actual["messages"] = V0["messages"]
    missing_audio = version == 0 and actual.get("messages") == OLD_MESSAGES
    if missing_audio:
        actual["messages"] = V0["messages"]
    if actual != (V1 if version else V0):
        raise ValueError(f"Unrecognized memory database schema v{version}")
    return missing_audio


def _check_data(db):
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Memory foreign key violation")
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("Memory integrity check failed")
    for table in ("emotion_events", "session_summaries"):
        if db.execute(f"""SELECT 1 FROM {table} x JOIN sessions s USING(session_id)
                           WHERE x.user_id <> s.user_id LIMIT 1""").fetchone():
            raise ValueError(f"Cross-user session reference in {table}")


def _snapshot(path):
    # A second reader sees the committed v0 while BEGIN IMMEDIATE excludes writers.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".v0-",
                                     suffix=".sqlite3", delete=False) as file:
        backup = Path(file.name)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as reader, \
                closing(sqlite3.connect(backup)) as dest:
            reader.backup(dest)
            _check_data(dest)
    except Exception:
        backup.unlink(missing_ok=True)
        raise


def _counts(db):
    return tuple(db.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in LEGACY)


def _apply(db, script):
    # executescript() would commit the caller's migration before executing DDL.
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    if statement.strip():
        raise ValueError("Incomplete memory migration")


def initialize_memory(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA foreign_keys = ON")
    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("SQLite foreign keys are required")
    filename = db.execute("PRAGMA database_list").fetchone()[2]
    with db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise ValueError(f"Unsupported memory schema version {version}")
        actual = _schema(db)
        if version == 1:
            _check_schema(actual, version)
        else:
            if not actual:
                _apply(db, BASE)
                actual = _schema(db)
            missing_audio = _check_schema(actual, version)
            _check_data(db)
            before = _counts(db)
            if filename and any(before):
                _snapshot(Path(filename))
            if missing_audio:
                db.execute("ALTER TABLE messages ADD COLUMN audio_url TEXT")
            _apply(db, EXTENSION)
            _check_schema(_schema(db), 1)
            _check_data(db)
            if before != _counts(db):
                raise ValueError("Memory migration changed legacy row counts")
            db.execute("PRAGMA user_version = 1")
    if filename:
        db.execute("PRAGMA journal_mode = WAL")
