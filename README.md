# Georgian Bank FAQ Bot (RAG) — unofficial demo

> **Unofficial demo. Not affiliated with, endorsed by, or connected to Credo Bank.**
> It answers questions in Georgian from a small snapshot of Credo Bank's *public*
> product pages (collected 2026-11-26). It is a portfolio project, not a bank
> service. Rates and conditions may be out of date: always check credobank.ge.

A retrieval-augmented generation (RAG) chatbot that runs fully locally and for free:
Hugging Face / Ollama embedding models, PostgreSQL + pgvector for vector search,
local LLMs through Ollama, and a FastAPI endpoint that answers **only** from the
retrieved text, cites its sources, and says it doesn't know otherwise.

**Status:** pipeline built and smoke-tested (see [Findings](#findings-so-far)).
The evaluation (retrieval hit rate, answer correctness, hallucinations) is the
next step and has **not** been done yet, so no model is declared "best".

## Architecture

```
 OFFLINE: python -m app.ingest
 data/raw/*.md ──► chunking.py ──► chunks table ──► embeddings.py ──► emb_bge_m3    (1024 dims)
 (23 pages)        headings, FAQ   (242 chunks)     3 models,         emb_e5_large  (1024 dims)
                   items, table                     own prefixes      emb_nomic     ( 768 dims)
                   rows

 ONLINE: POST /ask {"question": "..."}
 question ──► embed (same model + query prefix) ──► top-k cosine search in pgvector
          ──► prompt: numbered sources + rules ──► Ollama (qwen3:14b | gemma4:12b)
          ──► answer in Georgian with [n] citations, or the fixed "don't know" sentence
          ──► JSON: answer, cited source URLs, retrieved chunks + scores, timings, tokens
```

| Part | File | Notes |
|---|---|---|
| Chunking | `app/chunking.py` | Split at headings / FAQ questions; each transcribed table row is its own chunk |
| Storage | `db/schema.sql`, `app/db.py` | One shared `chunks` table, one vector table per model (different sizes) |
| Ingestion | `app/ingest.py` | Re-runnable: content-hash ids, deletes stale chunks, embeds only what's missing |
| Embeddings | `app/embeddings.py` | `bge-m3`, `e5-large` (Hugging Face, local), `nomic` (Ollama) behind one interface |
| Retrieval | `app/retrieval.py`, `app/search.py` | Cosine distance (`<=>`), CLI shows scores and sources |
| Answering | `app/answer.py`, `app/main.py` | Grounding prompt, citation check, `POST /ask` |
| Config | `app/config.py`, `.env` | `EMBED_MODEL`, `EMBED_DEVICE`, `LLM_MODEL`, `TOP_K`, `OLLAMA_URL` |

## Setup

Requirements: Docker Desktop, Python 3.12+, [Ollama](https://ollama.com) running natively
(not in Docker: on a Mac, containers cannot use the Apple GPU). About 15 GB of disk.

```bash
cp .env.example .env                 # then set a real POSTGRES_PASSWORD
docker compose up -d                 # Postgres 17 + pgvector on 127.0.0.1:5434
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull qwen3:14b && ollama pull gemma4:12b

python -m app.ingest                 # chunk + embed with all 3 models (downloads ~4.5 GB first time)
python -m app.search "რა არის ვადიანი ანაბრის მინიმალური შენატანი?" --all-models
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Ask a question (or use the interactive docs at http://127.0.0.1:8000/docs):

```bash
curl -s 127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "რა არის ვადიანი ანაბრის მინიმალური შენატანი?", "llm": "gemma4:12b"}'
```

Tests: `python -m pytest -q` (11 tests, no database or model needed).

`data/raw/` is produced by a Playwright scraper (`scripts/collect.py`) and is not yet
committed; see [Limitations](#limitations).

## Findings so far

Measured on an Apple **M1, 16 GB RAM**. These come from smoke tests (3 retrieval and 4
answer questions, written only to check that the pipeline runs), **not from an
evaluation**; treat them as observations, not results.

**Data**
- 23 Georgian product pages → **242 chunks**, of which **77 are rate-table rows**. The
  deposit rate tables were published as **images**; they were transcribed with a vision
  model and are awaiting a manual spot-check.
- On 8 "landing-layout" pages the scraper saved **FAQ questions without their answers**
  (answers load only on click). The bot cannot answer those questions.
- CSS-uppercased Georgian came out as Mtavruli (different Unicode letters) and is
  normalized to Mkhedruli in the scraper.

**Embeddings**
- All chunks fit every model's input limit (longest: 286 tokens for e5, limit 512).
- **nomic-embed-text has an English tokenizer**: it splits Georgian into single letters
  and maps some letters (e.g. შ) to `[UNK]`. bge-m3/e5 (XLM-R tokenizer) split
  "რა არის ვადიანი ანაბრის მინიმალური შენატანი?" into 15 tokens; nomic needs 32, one of them unknown.
- Cosine scores are **not comparable across models**: e5 gives 0.83 to an irrelevant
  chunk and 0.87 to the right one; bge-m3 0.57 vs 0.70. A score threshold for
  "don't know" would need per-model calibration.

**Answering (qwen3:14b vs gemma4:12b, same 4 throwaway questions, bge-m3 retrieval)**

| | qwen3:14b | gemma4:12b |
|---|---|---|
| Simple fact (min. deposit 100) | correct, cited | correct, cited |
| Table row (12-month GEL rate 10.05%) | correct, cited | correct, cited |
| Not in data (gold loan) | said "don't know" | said "don't know" |
| FAQ question saved without answer | vague, partly off-topic answer instead of "don't know" | same |
| LLM time per answer | 52–121 s | 20–46 s |
| Prompt tokens for the same prompt | **1.7–2.1× more** (e.g. 4,958) | (e.g. 2,362) |

- Running the embedding model on the Apple GPU next to a loaded 14B LLM crashed with an
  out-of-memory error; embeddings now run on CPU by default (123 ms per query).
- `num_ctx` is 8192 because one prompt (5 Georgian chunks) already took 4,958 tokens.

## Limitations

- **No evaluation yet.** Hit rate, correctness and hallucination rate are unmeasured.
- Headings are detected heuristically from plain text (the scraper did not keep HTML
  tags), so some button texts ("მოითხოვე სესხი") are taken as headings.
- Data is a one-day snapshot of ~23 pages; help pages (tariffs, complaints) are missing.
- "Don't know" is detected only when the model uses the exact fixed sentence.
- Slow on a 16 GB M1: 20–120 s per answer. Only one LLM fits in memory at a time.
- No authentication, rate limiting, PII masking or prompt-injection testing yet.
- The API is not containerized yet; Docker Compose runs only the database.
- Model versions: bge-m3 `5617a9f` (weights from safetensors revision `9a0624b`),
  multilingual-e5-large `3d7cfbd`, Ollama 0.40.15 with nomic-embed-text `0a109f4`,
  qwen3:14b `bdbd181`, gemma4:12b `c7597fc`. Not pinned in code yet.

## Next steps

Evaluation set and script (hit rate@k, correctness, hallucinations) → choose the
embedding model → data cleaning and re-collecting landing-page FAQ answers →
PII masking and prompt-injection tests → Gemini free tier comparison → speech (Whisper).
Possible later: a simple UI, reranking, a calibrated "don't know" threshold, an HNSW
index, containerizing the API, deployment.
