"""Versioned storage for MemoryService. No extraction or legacy data promotion."""

import re
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

BASE = Path(__file__).with_name("memory_v0.sql").read_text(encoding="utf-8")
EXTENSION = Path(__file__).with_name("memory_v1.sql").read_text(encoding="utf-8")
IDENTITY = Path(__file__).with_name("memory_v2.sql").read_text(encoding="utf-8")
EXTRACTION = Path(__file__).with_name("memory_v3.sql").read_text(encoding="utf-8")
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
        db.executescript(IDENTITY)
        identity = _schema(db)
        db.executescript(EXTRACTION)
        extraction = _schema(db)
    return legacy, current, identity, extraction


V0, V1, V2, V3 = _expected()
OLD_MESSAGES = V0["messages"].replace("audio_url TEXT, ", "")
APPENDED_AUDIO = OLD_MESSAGES.removesuffix(" )") + ", audio_url TEXT)"


def _check_schema(actual, version):
    if actual.get("messages") == APPENDED_AUDIO:
        actual["messages"] = V0["messages"]
    missing_audio = version == 0 and actual.get("messages") == OLD_MESSAGES
    if missing_audio:
        actual["messages"] = V0["messages"]
    if actual != (V0, V1, V2, V3)[version]:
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


def _snapshot(path, version):
    # A second reader sees the committed v0 while BEGIN IMMEDIATE excludes writers.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + f".v{version}-",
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
        if version not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported memory schema version {version}")
        actual = _schema(db)
        if version == 3:
            _check_schema(actual, version)
        else:
            if not actual and version == 0:
                _apply(db, BASE)
                actual = _schema(db)
            missing_audio = _check_schema(actual, version)
            _check_data(db)
            before = _counts(db)
            if filename and (version == 2 or any(before) or (version and db.execute("SELECT 1 FROM memory_items LIMIT 1").fetchone())):
                _snapshot(Path(filename), version)
            if missing_audio:
                db.execute("ALTER TABLE messages ADD COLUMN audio_url TEXT")
            if version == 0:
                _apply(db, EXTENSION)
            if version < 2:
                _apply(db, IDENTITY)
            _apply(db, EXTRACTION)
            _check_schema(_schema(db), 3)
            _check_data(db)
            if before != _counts(db):
                raise ValueError("Memory migration changed legacy row counts")
            db.execute("PRAGMA user_version = 3")
    if filename:
        # A concurrent first launch can hold a shared lock while another connection
        # upgrades to WAL. SQLite may reject that upgrade without its busy timeout.
        deadline = time.monotonic() + 5
        while True:
            try:
                if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    db.execute("PRAGMA journal_mode = WAL").fetchone()
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.025)
