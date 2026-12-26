CREATE TABLE memory_items (
    user_id TEXT NOT NULL CHECK (length(trim(user_id)) > 0),
    item_id TEXT NOT NULL CHECK (length(trim(item_id)) > 0),
    scope TEXT NOT NULL CHECK (scope = 'global' OR
        (scope GLOB 'project/?*' AND length(trim(substr(scope, 9))) > 0)),
    kind TEXT NOT NULL CHECK (kind IN ('fact','preference','decision','episode')),
    slot_key TEXT NOT NULL CHECK (length(trim(slot_key)) > 0),
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, item_id),
    UNIQUE (user_id, scope, kind, slot_key)
);

CREATE TABLE memory_versions (
    user_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (typeof(revision) = 'integer' AND revision > 0),
    status TEXT NOT NULL CHECK (status IN
        ('candidate','active','superseded','rejected','revoked','expired')),
    content TEXT,
    based_on_revision INTEGER CHECK (based_on_revision < revision),
    sensitivity TEXT NOT NULL CHECK (sensitivity IN ('normal','sensitive','unknown')),
    assertion_type TEXT NOT NULL CHECK (assertion_type IN
        ('explicit','confirmed','observed','tentative')),
    lifetime TEXT NOT NULL CHECK (lifetime IN ('stage','long')),
    end_condition TEXT,
    decision_by TEXT NOT NULL CHECK (decision_by IN ('pending','user','rule')),
    consent_ref TEXT,
    policy_version TEXT NOT NULL CHECK (length(trim(policy_version)) > 0),
    created_at TEXT NOT NULL,
    decided_at TEXT,
    ended_at TEXT,
    valid_from TEXT CHECK (valid_from IS NULL OR julianday(valid_from) IS NOT NULL),
    valid_until TEXT CHECK (valid_until IS NULL OR julianday(valid_until) IS NOT NULL),
    occurred_at TEXT,
    time_precision TEXT NOT NULL CHECK (time_precision IN ('instant','day','unknown')),
    change_reason TEXT,
    PRIMARY KEY (user_id, item_id, revision),
    FOREIGN KEY (user_id, item_id) REFERENCES memory_items ON DELETE CASCADE,
    FOREIGN KEY (user_id, item_id, based_on_revision) REFERENCES memory_versions,
    CHECK (status NOT IN ('candidate','active','superseded') OR
        length(trim(coalesce(content,''), char(9,10,13,32))) > 0),
    CHECK (status <> 'active' OR decision_by IN ('user','rule')),
    CHECK (lifetime <> 'stage' OR valid_until IS NOT NULL OR
        length(trim(coalesce(end_condition,''))) > 0),
    CHECK (valid_until IS NULL OR valid_from IS NULL OR julianday(valid_until) > julianday(valid_from)),
    CHECK ((time_precision = 'unknown' AND occurred_at IS NULL) OR
        (julianday(occurred_at) IS NOT NULL AND
        ((time_precision = 'day' AND length(occurred_at) = 10) OR
         (time_precision = 'instant' AND length(occurred_at) > 10)))),
    -- No consent verifier in P3.1. Even a caller-provided reference cannot authorize storage.
    CHECK (sensitivity = 'normal' AND consent_ref IS NULL)
);
CREATE UNIQUE INDEX memory_active ON memory_versions(user_id, item_id) WHERE status = 'active';
CREATE UNIQUE INDEX memory_candidate ON memory_versions(user_id, item_id) WHERE status = 'candidate';
CREATE INDEX memory_by_status ON memory_versions(user_id, status, item_id);

CREATE TABLE memory_sources (
    user_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    source_id TEXT NOT NULL CHECK (length(trim(source_id)) > 0),
    source_kind TEXT NOT NULL CHECK (source_kind IN
        ('manual','message','tool','emotion_event','legacy_preference','file')),
    source_ref TEXT NOT NULL CHECK (length(trim(source_ref)) > 0),
    session_id TEXT,
    source_version TEXT,
    producer TEXT NOT NULL CHECK (length(trim(producer)) > 0),
    captured_at TEXT NOT NULL,
    PRIMARY KEY (user_id, item_id, revision, source_id),
    FOREIGN KEY (user_id, item_id, revision) REFERENCES memory_versions ON DELETE CASCADE,
    UNIQUE (user_id, item_id, revision, source_kind, source_ref),
    CHECK (source_kind NOT IN ('message','tool') OR length(trim(coalesce(session_id,''))) > 0)
);
CREATE INDEX memory_by_source ON memory_sources(user_id, source_kind, source_ref);
CREATE INDEX memory_by_session ON memory_sources(user_id, session_id);

-- Evidence is append-only. A correction creates a new version and new evidence.
CREATE TRIGGER memory_source_immutable BEFORE UPDATE ON memory_sources
BEGIN
    SELECT RAISE(ABORT, 'Memory evidence cannot be rewritten');
END;

CREATE TRIGGER memory_source_owner BEFORE INSERT ON memory_sources
WHEN (NEW.session_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM sessions WHERE session_id = NEW.session_id AND user_id = NEW.user_id))
    OR (NEW.source_kind = 'message' AND NOT EXISTS (
        SELECT 1 FROM messages WHERE id = NEW.source_ref AND session_id = NEW.session_id))
    OR (NEW.source_kind = 'tool' AND NOT EXISTS (
        SELECT 1 FROM tool_calls WHERE id = NEW.source_ref AND session_id = NEW.session_id))
    OR (NEW.source_kind = 'emotion_event' AND NOT EXISTS (
        SELECT 1 FROM emotion_events WHERE id = NEW.source_ref AND user_id = NEW.user_id
        AND session_id IS NEW.session_id))
    OR (NEW.source_kind = 'legacy_preference' AND NOT EXISTS (
        SELECT 1 FROM preferences WHERE id = NEW.source_ref AND user_id = NEW.user_id))
BEGIN
    SELECT RAISE(ABORT, 'Invalid memory source or owner');
END;
