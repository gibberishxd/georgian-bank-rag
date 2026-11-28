from typing import Literal

import httpx
import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.answer import answer_question
from app.config import EMBED_MODEL, LLM_MODEL, TOP_K
from app.db import connect

app = FastAPI(title="Georgian Bank FAQ bot — UNOFFICIAL DEMO, not a Credo Bank service")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    llm: Literal["qwen3:14b", "gemma4:12b"] = LLM_MODEL
    k: int = Field(default=TOP_K, ge=1, le=10)


@app.get("/health")
def health():
    try:
        with connect() as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError:
        # Don't echo the driver error: it can contain host/user details.
        raise HTTPException(status_code=503, detail="database unreachable")
    return {"status": "ok", "pgvector": row[0] if row else None}


@app.post("/ask")
def ask(req: AskRequest):
    # Plain `def`: the work below is blocking, so FastAPI runs it in a thread pool.
    try:
        return answer_question(req.question, req.llm, EMBED_MODEL, req.k)
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="database unreachable")
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="LLM server (Ollama) unreachable")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="LLM took too long")
