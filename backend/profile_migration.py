"""Offline, explicit adoption of an existing profile into the desktop directory."""

import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


def _has_profile(db):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables:
        return False
    if "sessions" not in tables:
        raise ValueError("Unexpected profile database")
    return any(
        db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone()
        for name in ("users", "sessions", "preferences", "emotion_events", "memory_items")
        if name in tables
    )


def desktop_database(legacy: Path) -> Path:
    base = Path(os.environ["LOCALAPPDATA"]) / "EmoAgent"
    target = base / "data" / "memory.sqlite3"
    if legacy.exists():
        with closing(sqlite3.connect(legacy.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            if _has_profile(source) and not (target.is_file() and (target.parent / ".imported").is_file()):
                raise RuntimeError(
                    "Old profile detected. Stop the backend and run python -m backend.profile_migration"
                )
    return target


def migrate(legacy: Path, destination: Path, owner: str):
    """Run only with old clients stopped. Never merge or overwrite an existing directory."""
    from backend.memory_service import MemoryService

    if destination.exists() or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", owner) or owner.startswith("site-"):
        raise ValueError("Choose a verified local owner and an unused destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix="profile-"))
    try:
        target = staging / "memory.sqlite3"
        with closing(sqlite3.connect(legacy.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(target)) as copy:
                source.backup(copy)
        with closing(MemoryService(target)) as service:
            db = service._connection
            ids = {
                row[0]
                for row in db.execute(
                    """SELECT user_id FROM users UNION
                SELECT user_id FROM sessions UNION SELECT user_id FROM emotion_events UNION
                SELECT user_id FROM preferences UNION SELECT user_id FROM memory_items"""
                )
            }
            if ids != {owner}:
                raise ValueError("Profile ownership mismatch or multiple identities")
            from backend.identity_service import local_profile

            if local_profile(service, legacy_owner=owner)["user_id"] != owner:
                raise ValueError("Identity mismatch")
            with db:
                db.execute("DELETE FROM memory_grants")
                db.execute("DELETE FROM memory_settings")
            if (
                db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                or db.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise ValueError("Invalid profile")
            from urllib.parse import urlsplit

            for (url,) in db.execute("SELECT audio_url FROM messages WHERE audio_url IS NOT NULL"):
                parts = urlsplit(url).path.split("/")
                if (
                    len(parts) != 5
                    or parts[:3] != ["", "api", "audio"]
                    or not re.fullmatch(r"[\w-]+", parts[3])
                    or not re.fullmatch(r"[\w-]+\.[A-Za-z0-9]+", parts[4])
                ):
                    raise ValueError("Invalid audio URL")
                base = legacy.parent / "audio" / owner
                original = base / parts[3] / parts[4]
                if (
                    original.resolve().parent.parent != base.resolve()
                    or not original.resolve().is_relative_to(legacy.parent.resolve())
                ):
                    raise ValueError("Invalid audio path")
                saved = staging / "audio" / owner / parts[3] / parts[4]
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, saved)
        (staging / ".imported").touch()
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    import argparse
    from backend.memory_service import DEFAULT_MEMORY_DB

    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    migrate(DEFAULT_MEMORY_DB, Path(os.environ["LOCALAPPDATA"]) / "EmoAgent" / "data", args.owner)
