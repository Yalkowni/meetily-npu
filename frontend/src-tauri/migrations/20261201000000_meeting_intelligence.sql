-- Action items extracted from a meeting's summary, with their checked state.
CREATE TABLE IF NOT EXISTS action_items (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    owner TEXT,
    due TEXT,
    done INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_action_items_meeting ON action_items(meeting_id);

-- "Ask your meetings": passages of transcripts and summaries with their embeddings.
CREATE TABLE IF NOT EXISTS search_chunks (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    kind TEXT NOT NULL,            -- 'transcript' or 'summary'
    start_time REAL,               -- seconds into the recording (transcript passages)
    speaker TEXT,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,       -- little-endian f32, L2-normalized
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_search_chunks_meeting ON search_chunks(meeting_id);

-- What was indexed per meeting, to re-index only when a meeting changes.
CREATE TABLE IF NOT EXISTS search_index_state (
    meeting_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    model TEXT NOT NULL,
    indexed_at TEXT NOT NULL,
    FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
);
