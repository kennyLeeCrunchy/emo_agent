CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '新会话',
    current_emotion TEXT,
    current_confidence REAL,
    latest_analysis_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_sessions_user_updated
    ON sessions(user_id, updated_at DESC);

CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    request_id TEXT,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    emotion TEXT,
    audio_url TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_messages_session_id
    ON messages(session_id, id);
CREATE UNIQUE INDEX idx_messages_request_role
    ON messages(session_id, request_id, role) WHERE request_id IS NOT NULL;

CREATE TABLE tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    request_id TEXT,
    name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_tools_session_id
    ON tool_calls(session_id, id);

CREATE TABLE emotion_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    session_id TEXT REFERENCES sessions(session_id) ON DELETE SET NULL,
    source TEXT NOT NULL,
    emotion TEXT,
    confidence REAL,
    summary TEXT NOT NULL,
    triggers_json TEXT NOT NULL DEFAULT '[]',
    dedupe_key TEXT UNIQUE,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_events_user_created
    ON emotion_events(user_id, created_at DESC);

CREATE TABLE preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    preference_key TEXT NOT NULL,
    preference_value TEXT NOT NULL,
    source TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, preference_key)
);

CREATE TABLE session_summaries (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}',
    summarized_through_message_id INTEGER NOT NULL DEFAULT 0,
    source_message_count INTEGER NOT NULL DEFAULT 0,
    summary_version INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    cooldown_until TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_session_summaries_user_updated
    ON session_summaries(user_id, updated_at DESC);
