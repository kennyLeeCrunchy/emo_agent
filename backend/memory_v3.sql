-- No settings row means no extraction and no category grants.
CREATE TABLE memory_settings (
    user_id TEXT PRIMARY KEY NOT NULL,
    auto_save INTEGER NOT NULL CHECK(auto_save IN (0,1)),
    cloud_reply INTEGER NOT NULL CHECK(cloud_reply IN (0,1)),
    cloud_development INTEGER NOT NULL CHECK(cloud_development IN (0,1)),
    enabled_after INTEGER NOT NULL,
    revision INTEGER NOT NULL
);

CREATE TABLE memory_extraction_progress (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    last_processed_message_id INTEGER NOT NULL,
    policy_version TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(user_id, session_id)
);

-- No FK to the forgotten item. Only retain opaque evidence identifiers.
CREATE TABLE memory_extraction_blocks (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    source_kind TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    scope TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(user_id, session_id, source_kind, source_ref, scope)
);

-- A decision in the dashboard wins over any earlier, still unprocessed messages.
CREATE TABLE memory_slot_cutoffs (
    user_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    through_message_id INTEGER NOT NULL,
    PRIMARY KEY(user_id, item_id),
    FOREIGN KEY(user_id,item_id) REFERENCES memory_items ON DELETE CASCADE
);
CREATE TRIGGER memory_owner_cutoff AFTER INSERT ON memory_versions
WHEN NEW.decision_by='user'
BEGIN
    INSERT OR REPLACE INTO memory_slot_cutoffs
    VALUES (NEW.user_id,NEW.item_id,coalesce((SELECT max(id) FROM messages),0));
END;
CREATE TRIGGER memory_confirm_cutoff AFTER UPDATE OF decision_by ON memory_versions
WHEN NEW.decision_by='user'
BEGIN
    INSERT OR REPLACE INTO memory_slot_cutoffs
    VALUES (NEW.user_id,NEW.item_id,coalesce((SELECT max(id) FROM messages),0));
END;

-- A correction is a new piece of evidence about the same recording.
CREATE TABLE emotion_corrections (
    event_id INTEGER PRIMARY KEY REFERENCES emotion_events(id) ON DELETE CASCADE,
    original_id INTEGER NOT NULL REFERENCES emotion_events(id) ON DELETE CASCADE,
    CHECK(event_id > original_id)
);
CREATE INDEX corrections_by_original ON emotion_corrections(original_id,event_id);
CREATE VIEW current_emotion_events AS
    SELECT e.* FROM emotion_events e
    LEFT JOIN emotion_corrections c ON c.event_id=e.id
    WHERE e.id NOT IN (SELECT event_id FROM excluded_events)
      AND coalesce(c.original_id,e.id) NOT IN (SELECT event_id FROM excluded_events)
      AND NOT EXISTS (
          SELECT 1 FROM emotion_corrections newer
          WHERE newer.original_id=coalesce(c.original_id,e.id) AND newer.event_id>e.id
      );
