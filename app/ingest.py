"""Chunk data/raw/*.md, store the chunks, and embed them.

    python -m app.ingest                      # all three models
    python -m app.ingest --models bge-m3 nomic

Safe to re-run:
- chunk ids are hashes of their content, so unchanged chunks are skipped;
- chunks that no longer exist in data/raw are deleted (their vectors too);
- only chunks that have no vector yet for a model are embedded.
"""
import argparse
import time

from psycopg import sql

from app.chunking import chunk_folder
from app.db import apply_schema, connect
from app.embeddings import MODELS, get_embedder

BATCH = 32


def sync_chunks(conn, chunks) -> None:
    before = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    for c in chunks:
        conn.execute(
            """INSERT INTO chunks (id, doc_id, position, title, url, category,
                                   section, content, embed_text, from_image, image_url)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET position = EXCLUDED.position""",
            (c.id, c.doc_id, c.position, c.title, c.url, c.category,
             c.section, c.content, c.embed_text, c.from_image, c.image_url))
    removed = conn.execute("DELETE FROM chunks WHERE NOT (id = ANY(%s))",
                           ([c.id for c in chunks],)).rowcount
    after = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    conn.commit()
    print(f"chunks: {after} in DB ({after - before + removed} new, {removed} removed)")


def embed_missing(conn, embedder) -> None:
    table = sql.Identifier(embedder.table)   # safe quoting of a table name
    todo = conn.execute(sql.SQL(
        """SELECT c.id, c.embed_text FROM chunks c
           LEFT JOIN {t} e ON e.chunk_id = c.id
           WHERE e.chunk_id IS NULL ORDER BY c.id""").format(t=table)).fetchall()
    start = time.perf_counter()
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        vectors = embedder.embed_documents([text for _, text in batch])
        with conn.cursor() as cur:
            cur.executemany(
                sql.SQL("INSERT INTO {t} (chunk_id, embedding) VALUES (%s, %s) "
                        "ON CONFLICT DO NOTHING").format(t=table),
                [(cid, v) for (cid, _), v in zip(batch, vectors)])
        conn.commit()
    print(f"{embedder.name}: embedded {len(todo)} chunks "
          f"in {time.perf_counter() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    chunks = chunk_folder()
    print(f"chunked data/raw: {len(chunks)} chunks "
          f"({sum(c.from_image for c in chunks)} from transcribed images)")
    with connect() as conn:
        apply_schema(conn)
        sync_chunks(conn, chunks)
        for name in args.models:
            embed_missing(conn, get_embedder(name))


if __name__ == "__main__":
    main()
