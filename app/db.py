from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import DB_URL

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DB_URL, connect_timeout=3)
    register_vector(conn)  # lets psycopg send/receive numpy arrays as vectors
    return conn


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
