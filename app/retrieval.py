"""Find the chunks closest in meaning to a question."""
from dataclasses import dataclass

from psycopg import sql

from app.db import connect
from app.embeddings import get_embedder


@dataclass
class Hit:
    chunk_id: str
    score: float       # cosine similarity: 1 = same direction, 0 = unrelated
    title: str
    section: str
    url: str
    content: str
    from_image: bool


def search(question: str, model: str, k: int = 5) -> list[Hit]:
    embedder = get_embedder(model)
    qvec = embedder.embed_query(question)
    query = sql.SQL(
        """SELECT c.id, 1 - (e.embedding <=> %(q)s) AS score,
                  c.title, c.section, c.url, c.content, c.from_image
           FROM {t} e JOIN chunks c ON c.id = e.chunk_id
           ORDER BY e.embedding <=> %(q)s   -- <=> is cosine distance
           LIMIT %(k)s""").format(t=sql.Identifier(embedder.table))
    with connect() as conn:
        rows = conn.execute(query, {"q": qvec, "k": k}).fetchall()
    return [Hit(*row) for row in rows]
