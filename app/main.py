import os

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

load_dotenv()  # copy values from .env into os.environ

# Defaults fit running on the Mac; inside Docker we'll set DB_HOST=db, DB_PORT=5432.
DB_URL = (
    f"postgresql://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
    f"@{os.getenv('DB_HOST', 'localhost')}:{os.getenv('DB_PORT', '5434')}"
    f"/{os.environ['POSTGRES_DB']}"
)

app = FastAPI(title="Georgian Bank FAQ bot — UNOFFICIAL DEMO, not a Credo Bank service")


@app.get("/health")
def health():
    try:
        with psycopg.connect(DB_URL, connect_timeout=3) as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError:
        # Don't echo the driver error: it can contain host/user details.
        raise HTTPException(status_code=503, detail="database unreachable")
    return {"status": "ok", "pgvector": row[0] if row else None}
