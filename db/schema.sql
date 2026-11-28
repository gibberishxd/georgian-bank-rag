-- Applied by `python -m app.ingest` (init.sql only runs on an empty volume).
-- Every statement is IF NOT EXISTS, so running it again changes nothing.
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per chunk. Shared by all embedding models.
CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,       -- hash of doc + section + content
    doc_id      TEXT NOT NULL,          -- file name, e.g. deposit_term
    position    INT  NOT NULL,          -- order inside the document
    title       TEXT NOT NULL,
    url         TEXT NOT NULL,
    category    TEXT NOT NULL,
    section     TEXT NOT NULL,
    content     TEXT NOT NULL,          -- shown to the user and the LLM
    embed_text  TEXT NOT NULL,          -- what was embedded (title + section + content)
    from_image  BOOLEAN NOT NULL DEFAULT false,
    image_url   TEXT                    -- source picture of a transcribed table row
);

-- One table per embedding model, because each model makes vectors of a
-- different length and a pgvector column has one fixed length.
-- ON DELETE CASCADE: when a chunk disappears, its vectors go with it.
CREATE TABLE IF NOT EXISTS emb_bge_m3 (
    chunk_id  TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding vector(1024) NOT NULL
);
CREATE TABLE IF NOT EXISTS emb_e5_large (
    chunk_id  TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding vector(1024) NOT NULL
);
CREATE TABLE IF NOT EXISTS emb_nomic (
    chunk_id  TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding vector(768) NOT NULL
);
-- No vector index (HNSW/IVFFlat) yet: with a few hundred rows an exact
-- full scan takes milliseconds and never misses a result.
