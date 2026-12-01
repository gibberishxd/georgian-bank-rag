# REVIEW.md — autonomous run, 2026-11-29

Branch: `step2-rag-pipeline` (8 commits on top of `93fd4b0`, not pushed).
`scripts/collect.py` and `data/raw/` were left **uncommitted and unchanged**.

## 1. What was built

| Commit | What |
|---|---|
| `a86e98d` | `app/chunking.py`: heading/FAQ-aware chunker, one chunk per table row, comment stripped + `from_image` flag; 6 tests |
| `baaba14` | `db/schema.sql` (shared `chunks` + one vector table per model), `app/config.py`, `app/db.py` |
| `c80716b` | `app/embeddings.py`: bge-m3, e5-large (Hugging Face), nomic (Ollama) behind one `Embedder` interface with prefixes and size check; 2 tests; pinned deps |
| `6659140` | `app/ingest.py`: re-runnable ingestion |
| `145275b` | `app/retrieval.py` + `app/search.py` CLI |
| `6f796a1` | Embeddings on CPU by default (fixes a GPU out-of-memory crash) |
| `7a92b0e` | `app/answer.py` + `POST /ask`; 3 tests |
| (this commit) | README.md, LEARN.md, REVIEW.md |

## 2. How to run

```bash
docker compose up -d                       # DB on 127.0.0.1:5434
source .venv/bin/activate
python -m app.ingest                       # safe to re-run; --models bge-m3 to limit
python -m app.search "კითხვა" --all-models -k 5
uvicorn app.main:app --host 127.0.0.1 --port 8000     # then http://127.0.0.1:8000/docs
python -m pytest -q
```
Switch models with `.env`: `EMBED_MODEL=e5-large`, `LLM_MODEL=gemma4:12b` (or `"llm"` in the request).

## 3. What I ran and what happened

| Ran | Result |
|---|---|
| Chunker on all 23 files | 242 chunks, 77 from transcribed images; text chunks 38–989 chars (median 268) |
| `app.ingest` (bge-m3 + nomic), then e5 | all 242 embedded per model (22 s, 25 s, 21 s on GPU). First run took 6.5 min in total: one-time model download (bge-m3 fetched an extra safetensors copy) |
| `app.ingest` again | `0 new, 0 removed`, `embedded 0` for every model: **re-run is safe** |
| DB check | 242 rows per table, vector sizes 1024 / 1024 / 768 |
| Token lengths | max 286 tokens (bge-m3/e5), 488 (nomic): nothing truncated |
| `app.search`, 3 throwaway questions × 3 models | see README "Findings" (bge-m3/e5 found the right chunks for 2 in-data questions; nomic didn't) |
| `/ask` with qwen3:14b, 1st try | ❌ **crashed**: `torch.OutOfMemoryError (MPS)`: bge-m3 on GPU + qwen3 (10 GB) on a 16 GB M1; 124 s for the one answer that worked (swapping) |
| Fix: `EMBED_DEVICE=cpu`, rerun | ✅ no crash; 4/4 requests returned |
| `/ask` 4 throwaway questions, qwen3:14b | 3 OK (2 correct + cited, 1 correct "don't know"); 1 ⚠️ vague non-answer instead of "don't know"; 52–121 s each; small grammar slip "ანაბარის" |
| same, gemma4:12b | same 3 OK + same ⚠️; 20–46 s each; ~half the prompt tokens |
| 422 / 503 checks | 1-char question → 422; `llm: gpt-4` → 422; Ollama unreachable → 503 `LLM server (Ollama) unreachable` |
| Source de-duplication | re-ran the question that had 2 identical URLs → 1 entry |
| `pytest` | 11 passed |
| CPU timing bge-m3 | load 6 s, 242 chunks 31 s, one query 123 ms |

The smoke questions were throwaway checks (kept outside the repo), **not** evaluation data.

## 4. Decisions and alternatives

| Decision | Why | Alternatives |
|---|---|---|
| Heuristic headings (`?` lines, short title-like lines) | scraper kept plain text only; `collect.py` must not change in this run | re-scrape with `##` headings (best, your call), fixed-size chunks |
| One chunk per table row | rows are self-contained (product, payout, term, currencies) | 3–5 rows per chunk (fewer chunks, less precise) |
| `title — section` prepended to embedded text | short chunks like "100 ერთეული" need context | embed content only |
| One vector table per model | fixed `vector(n)` size; each model independent | one table with 3 columns; untyped `vector` (no index possible) |
| Content-hash chunk ids | idempotent re-runs, automatic stale-chunk cleanup | delete-all-and-reload (simpler, re-embeds everything) |
| No ANN index | 242 rows: exact scan is fast and exact | HNSW when data grows |
| e5-**large** (not base) | same size as bge-m3 (1024) → fairer comparison | e5-base (768, faster) |
| Prompt rules in English, answer in Georgian | instruction-following is most reliable in English | Georgian system prompt (worth an A/B in eval) |
| `temperature 0`, `think false`, `num_ctx 8192` | repeatable; qwen3 thinking cost +17 s; prompts reached 4,958 tokens | defaults |
| No score threshold for "don't know" | scores aren't comparable across models; needs calibration | threshold per model from your eval |
| Embeddings on CPU | GPU OOM next to the LLM | MPS when no LLM is loaded |
| Plain `def` endpoints, `httpx` for Ollama | blocking libraries; simple to explain | async stack, `ollama` Python package |

## 5. Conflicts with the earlier plan (safer option taken)

1. **"Small steps, quiz after each step"** → replaced for this run by your instruction; quizzes are in LEARN.md.
2. Earlier plan: **`/search` endpoint** in step 3. This run asked for a **CLI**, so there is no `/search` endpoint.
3. Earlier plan: compare Ollama **with Gemini**. Not in this run's scope and needs an API key → not done.
4. Earlier I suggested starting step 2 **after** you spot-check and clean the data. This run builds on the
   **uncleaned** data. Results will shift after cleaning; ingestion is re-runnable for exactly that reason.
5. `playwright` is installed in `.venv` but **not** added to `requirements.txt`, because `collect.py` is uncommitted.
   Add `playwright==1.65.2` when you commit the scraper.

## 6. Unverified / known gaps

- **No evaluation.** No hit rate, correctness or hallucination numbers. No model is "better" yet.
- `/ask` was only run with `EMBED_MODEL=bge-m3`; e5 and nomic were only exercised through `app.search`.
- The heading heuristic was inspected on 3 of 23 documents (deposit_term, loan_consumer, loan_mortgage), not all.
- **Landing-layout pages (8) have FAQ questions without answers** in `data/raw`; fix in `collect.py` (click the accordions).
- "Don't know" is detected only for the exact sentence; a paraphrased refusal counts as an answer.
- Retrieval took 2–3 s inside `/ask` while an LLM was loaded, vs 123 ms for a standalone query embedding. Cause not investigated (CPU contention? DB connection per request?).
- No prompt-injection, PII or load testing. `/health` doesn't check Ollama.
- Hugging Face model revisions aren't pinned in code (versions listed in README).
- Docker Compose still runs only the DB; the API isn't containerized.
- Transcribed rates (incl. the 9.73% row) still need your spot-check.

## 7. What to review first

1. `app/answer.py`: the prompt and the checks. This decides hallucination behaviour.
2. `app/chunking.py`, `is_heading` and `merge_short`: the heuristics most likely to surprise you.
   Look at a few more documents' chunks with:
   `python -c "from pathlib import Path; from app.chunking import chunk_document; [print(c.position, c.section, '|', c.content[:80]) for c in chunk_document(Path('data/raw/card_credit.md'))]"`
3. `app/ingest.py`, `sync_chunks`: re-run safety (insert / delete stale / embed missing).
4. `app/embeddings.py`: prefixes per model.
5. `db/schema.sql`

## 8. Left for you

**Evaluation** (don't let me write it): 5–10 questions with expected answers and expected source
pages. Hints: include an exact table-row question, a near-duplicate product (term vs growing deposit,
personal vs business savings), a not-in-data question, a landing-page FAQ question whose answer is
missing, and an English or mixed-language question. Measure hit rate@5 per embedding model first
(no LLM needed: `app.retrieval.search`), then answer correctness / "don't know" / hallucination per LLM.

**Tests to write yourself** (hints only):
1. *Ingestion is idempotent*: needs the DB. Run `sync_chunks` twice with the same small list of
   `Chunk` objects; assert the row count is unchanged. Then pass the list minus one chunk and assert
   its row is gone **and** its vector row too (cascade). Use a separate test database or clean up after.
2. *`/ask` rejects bad input*: `from fastapi.testclient import TestClient`; post `{"question": ""}` and
   `{"question": "ok?", "llm": "gpt-4"}`, assert 422. No DB or LLM needed. Why?
3. *"Don't know" path*: use pytest's `monkeypatch` to replace `app.answer.search` (return 2 fake `Hit`s)
   and `app.answer.call_llm` (return `(DONT_KNOW, {})`). Assert `dont_know` is True and `sources` is empty.
4. *Invalid citation warning*: same mocks, but the LLM returns `"... [7]."` with 2 hits. Which warning
   should appear, and what should `sources` be?
5. *Long section splits on line boundaries*: build a page with 30 lines of 60 characters under one
   heading; assert several chunks, each ≤ `MAX_CHARS`, and that every original line appears whole in exactly one chunk.

**Data**: spot-check tables, clean button text, re-collect landing-page FAQ answers, then `python -m app.ingest`.
**Model choice**: after your evaluation.

## 9. Ten likely interview questions about this code

1. **Walk me through what happens when someone calls `/ask`.**
   Validate input → embed the question (same model + query prefix) → cosine top-k in pgvector →
   numbered-source prompt to Ollama → parse `[n]` citations, detect the "don't know" sentence → return
   the answer, cited URLs, retrieved chunks with scores, timings, tokens.
2. **How did you chunk the documents and why?** By structure (headings, FAQ questions, one row per
   table line), with metadata on every chunk. The data is structured; fixed-size chunks would cut tables.
3. **Why pgvector instead of a vector database?** One system, SQL, transactions; text and vectors
   together; enough for thousands to millions of rows. A dedicated vector DB pays off at a much bigger scale.
4. **The models have different dimensions. How do you handle that?** A table per model with a fixed
   `vector(n)` size, plus a size check in code before insert.
5. **How do you prevent hallucinations?** Only retrieved sources in the prompt, a mandatory citation per
   fact, a fixed "don't know" sentence, temperature 0, code-side citation checks, and an evaluation
   (next) to measure the hallucination rate. It reduces, not eliminates, the risk.
6. **What are query/passage prefixes?** Labels some embedding models were trained with; omitting them
   silently lowers retrieval quality. Handled inside the `Embedder`, so callers can't forget them.
7. **Is your ingestion safe to run twice?** Yes: content-hash ids, `ON CONFLICT`, stale-chunk deletion
   with cascade, embedding only missing vectors. Verified: second run 0 new / 0 embedded.
8. **What problems did you hit with Georgian?** Mtavruli vs Mkhedruli Unicode; English tokenizers
   splitting Georgian into letters/`[UNK]`; 1.7–2.1× token differences between LLMs for the same prompt;
   rate tables published as images.
9. **What broke and how did you debug it?** `/ask` crashed with an MPS out-of-memory error. I read the
   traceback, checked `ollama ps` and memory pressure (9% free), saw unified memory shared with a 10 GB LLM,
   moved embeddings to CPU (measured 123 ms/query) and re-ran the same requests.
10. **How would you take this to production at a bank?** Evaluation in CI as a quality gate; PII masking
    before the LLM; auth and rate limiting; logging without personal data; the LLM on dedicated GPUs or
    Vertex AI; HNSW index, connection pool, containerized API; monitoring of latency, "don't know" rate
    and user feedback; a scheduled data refresh with re-ingestion.

## 10. Not built (possible next steps)

Simple UI, agents/tools, reranking, hybrid BM25 + vector search, calibrated "don't know" threshold,
HNSW index, connection pool, containerized API, deployment (GCP/Vertex AI), Gemini comparison,
PII masking, prompt-injection tests, speech (Whisper STT, Georgian TTS), LoRA fine-tuning.

---

# Run 2 (2026-12-01, branch `step3-full-app`) — partial, stopped at usage limit

Built and run: PII masking + injection guard (`app/pii.py`, `app/guard.py`, 8 parametrized tests → 19 pass),
`POST /search`, `/health` checks DB + Ollama, masked request log, voice (`/transcribe` Whisper large-v3,
`/speak` Piper `ka_GE-natia`), web UI at `/`. Checked with curl and a headless Chromium (fake mic): no console errors.

Observed (honest):
- Whisper **large-v3-turbo** = garbage for Georgian; large-v3 OK on clean synthetic speech, 12–38 s per clip on M1.
  Fake-mic transcript in the browser was poor ("ბადიანი ანავრის მინიმალ ურიშენად").
- MMS-TTS has no Georgian; Piper voice is **GPL-3.0** (dataset: RHVoice).
- gemma4 answered "nominal 10.05% and effective 10.05%" for the 12-month row: check the effective rate in the data.
- Retrieval took 4.8 s once inside `/ask` (138 ms another time): still not investigated.
- Injection guard is keywords only; PII card check can mask a random Luhn-valid 13–19 digit number.

Not done yet: token-cost script (Georgian vs English), injection-check script, README/LEARN updates, WER on real recordings (yours, hint: WER = (substitutions+deletions+insertions)/reference words).
