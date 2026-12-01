import logging
from pathlib import Path
from typing import Literal

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.answer import answer_question
from app.config import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, TOP_K
from app.db import connect
from app.embeddings import MODELS
from app.pii import mask_pii
from app.retrieval import search
from app.voice import synthesize, transcribe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bankrag")

app = FastAPI(title="Georgian Bank FAQ bot — UNOFFICIAL DEMO, not a Credo Bank service")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    llm: Literal["qwen3:14b", "gemma4:12b"] = LLM_MODEL
    k: int = Field(default=TOP_K, ge=1, le=10)


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    model: Literal["bge-m3", "e5-large", "nomic"] = EMBED_MODEL
    k: int = Field(default=TOP_K, ge=1, le=10)


@app.get("/", include_in_schema=False)
def ui():
    """One static page; all logic is in its <script>, which calls the endpoints below."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    status = {"db": "ok", "ollama": "ok"}
    try:
        with connect() as conn:
            conn.execute("SELECT 1")
    except psycopg.OperationalError:
        # Don't echo the driver error: it can contain host/user details.
        status["db"] = "unreachable"
    try:
        httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3).raise_for_status()
    except httpx.HTTPError:
        status["ollama"] = "unreachable"
    if "unreachable" in status.values():
        raise HTTPException(status_code=503, detail=status)
    return status


@app.post("/search")
def search_endpoint(req: SearchRequest):
    """Retrieval only, no LLM: which chunks would the bot read for this question?"""
    question, pii_found = mask_pii(req.question)
    try:
        hits = search(question, req.model, req.k)
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="database unreachable")
    return {"question_used": question, "pii_masked": pii_found, "model": req.model,
            "hits": [{"n": i, "score": round(h.score, 3), "title": h.title,
                      "section": h.section, "url": h.url, "content": h.content,
                      "from_image": h.from_image}
                     for i, h in enumerate(hits, start=1)]}


@app.post("/ask")
def ask(req: AskRequest):
    # Plain `def`: the work below is blocking, so FastAPI runs it in a thread pool.
    try:
        result = answer_question(req.question, req.llm, EMBED_MODEL, req.k)
    except psycopg.OperationalError:
        raise HTTPException(status_code=503, detail="database unreachable")
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="LLM server (Ollama) unreachable")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="LLM took too long")
    # Log the MASKED question only: logs are often kept longer and seen by more people.
    log.info("ask llm=%s blocked=%s dont_know=%s pii=%s ms=%s q=%r",
             req.llm, result["blocked"], result["dont_know"], result["pii_masked"],
             result["timing_ms"], result["question_used"][:200])
    return result


MAX_AUDIO_BYTES = 5 * 1024 * 1024   # ~1-5 minutes of compressed speech


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.post("/transcribe")
def transcribe_endpoint(audio: UploadFile):
    """Georgian speech -> text. The user checks/edits the text before asking:
    Whisper makes mistakes in Georgian, and a wrong word changes the answer."""
    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="audio file too large (max 5 MB)")
    try:
        text = transcribe(data)
    except ValueError:   # PyAV's decoding errors (av.error.FFmpegError) are ValueErrors
        raise HTTPException(status_code=400, detail="could not read the audio file")
    return {"text": text}   # not logged: it may contain personal data


@app.post("/speak")
def speak_endpoint(req: SpeakRequest):
    """Text -> Georgian speech (WAV)."""
    return Response(content=synthesize(req.text), media_type="audio/wav")


assert set(MODELS) == {"bge-m3", "e5-large", "nomic"}, "update SearchRequest.model"
