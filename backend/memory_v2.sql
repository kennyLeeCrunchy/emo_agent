CREATE TABLE users (
    user_id TEXT PRIMARY KEY NOT NULL CHECK(length(trim(user_id)) > 0),
    local_owner INTEGER NOT NULL DEFAULT 0 CHECK(local_owner IN (0,1)),
    display_name TEXT,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    locale TEXT NOT NULL DEFAULT 'zh-CN',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX one_local_owner ON users(local_owner) WHERE local_owner=1;

CREATE TABLE memory_grants (
    grant_id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    client_name TEXT NOT NULL,
    scope TEXT NOT NULL,
    token_digest TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL
);
CREATE INDEX grants_by_user ON memory_grants(user_id);

CREATE TABLE memory_requests (
    user_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    item_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    PRIMARY KEY(user_id, request_id),
    FOREIGN KEY(user_id,item_id,revision) REFERENCES memory_versions ON DELETE CASCADE
);

-- Preserve the transcript for the owner while excluding its old context from future prompts.
CREATE TABLE memory_barriers (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    through_message_id INTEGER NOT NULL
);

CREATE TABLE excluded_events (
    event_id INTEGER PRIMARY KEY REFERENCES emotion_events(id) ON DELETE CASCADE
);
