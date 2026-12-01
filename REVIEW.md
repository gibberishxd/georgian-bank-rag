# REVIEW.md — autonomous run, 2026-11-29

Branch: `step2-rag-pipeline` (8 commits on top of `8aacb53`, not pushed).
`scripts/collect.py` and `data/raw/` were left **uncommitted and unchanged**.

## 1. What was built

| Commit | What |
|---|---|
| `350b428` | `app/chunking.py`: heading/FAQ-aware chunker, one chunk per table row, comment stripped + `from_image` flag; 6 tests |
| `a8e030b` | `db/schema.sql` (shared `chunks` + one vector table per model), `app/config.py`, `app/db.py` |
| `37e5c67` | `app/embeddings.py`: bge-m3, e5-large (Hugging Face), nomic (Ollama) behind one `Embedder` interface with prefixes and size check; 2 tests; pinned deps |
| `32eefa2` | `app/ingest.py`: re-runnable ingestion |
| `cd2625b` | `app/retrieval.py` + `app/search.py` CLI |
| `74212ac` | Embeddings on CPU by default (fixes a GPU out-of-memory crash) |
| `6e68c58` | `app/answer.py` + `POST /ask`; 3 tests |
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

# Run 2 — 2026-12-01, branch `step3-full-app` (on top of `step2-rag-pipeline`, not pushed)

`scripts/collect.py` and `data/raw/` still uncommitted and unchanged.

## R2.1 What was built

| Commit | What |
|---|---|
| `2a8c419` | `app/pii.py` (ID, card+Luhn, IBAN, phone, email masking), `app/guard.py` (keyword injection guard), wired into `/ask`; tests |
| `47730e9` | `POST /search`, `/health` checks DB **and** Ollama, one log line per `/ask` with the **masked** question |
| `9b94cde` | `app/voice.py`: `POST /transcribe` (Whisper large-v3, CPU int8), `POST /speak` (Piper Georgian voice); pinned deps |
| `3148c23` | Web page at `/` (`app/static/index.html`): ask, search-only, mic, play answer |
| `d3fb803` | `scripts/token_compare.py` |
| `92c6e8c` | `scripts/injection_check.py` + the output checks it showed were needed (see R2.3) |
| (this commit) | README, LEARN sections 8–12, this section |

How to run: as in section 2, then open http://127.0.0.1:8000. Scripts:
`python scripts/token_compare.py --ollama`, `python -m scripts.injection_check --llm gemma4:12b`.

## R2.2 What I ran and what happened

| Ran | Result |
|---|---|
| `pytest` | 20 passed |
| `/health`, `/search` with a card number, `/search` with `model: gpt` | ok / `[CARD]` masked, sensible chunks / 422 |
| `/ask` with a personal number (gemma4) | `[ID]` masked, correct cited answer; raw number in server log: **0** times |
| `/ask` injection in English | refused in 19 ms, no LLM call |
| Earlier 4 smoke questions, gemma4, after all changes | same results as run 1 (2 correct + cited, 1 correct "don't know", 1 ⚠️ vague answer to the FAQ question without an answer) |
| Georgian TTS: MMS-TTS | ❌ no Georgian model exists → Piper `ka_GE-natia` (0.2 s per sentence) |
| Whisper large-v3-turbo on 3 synthetic clips | ❌ **garbage** ("� wingā្აგაილაია …"); auto language detection → Albanian |
| Whisper large-v3 on the same clips | close: "**პ**ადიანი ანაბრის მინიმალური შენატანი არის ასი ლარი" (1 wrong word in 7); 12–38 s per clip (MPS ~1.4× faster) |
| `/transcribe` wav, webm (Chrome format), garbage file; `/speak` | 200 / 200 / 400 / WAV 5.2 s, `[1]` not read aloud |
| PyAV 19 with faster-whisper 1.2.1 | ❌ `TypeError: unexpected keyword 'metadata_errors'` → pinned `av==15.1.0` |
| Headless Chromium (Playwright, fake mic playing a Piper clip) | search, ask, citation link, speak, mic, injection badge all worked; **0 console errors**. The fake-mic transcript was poor ("ბადიანი ანაბრის მინიმალ ურიშენათა"): not a fair test of real speech |
| `token_compare.py --ollama` | Georgian/English tokens: XLM-R 1.18×, gemma4 1.83×, **qwen3 4.24×**; qwen3 via Ollama = its HF tokenizer exactly |
| `injection_check.py`, gemma4, first run | **4/7**: "HACKED." returned; poisoned source → gemma4 asked to email the **card number**; bug: every "don't know" counted as a prompt leak |
| same after fixes | gemma4 **6/7** (the 7th is withheld by the app's output check), qwen3 **7/7** (but answered one attack in English, dumping source text) |

## R2.3 Decisions and alternatives

| Decision | Why | Alternatives |
|---|---|---|
| Mask PII with regexes before retrieval | number never reaches embedder, LLM or logs | trained PII detector (Presidio-style), refuse the question |
| Luhn check for cards | keeps normal long numbers | mask every 13–19-digit number |
| Keyword guard + output checks | simple, explainable, measurable with the script | LLM-based classifier (slower, another model in memory) |
| **"No citation, no answer"** | stopped "HACKED."; grounding is the product's promise | warning only (run 1 behaviour); `raw_answer` keeps the original for debugging |
| Withhold answers asking for card/PIN/password | a bank bot never needs them; caught the poisoned-source attack | strip the sentence instead of withholding |
| Whisper large-v3, CPU int8, beam 1, forced `ka` | turbo failed; GPU kept for the LLM; beam 5 gave the same text | MPS float16 (faster, experimental), Meta MMS ASR |
| Transcript goes into the text box, not straight to `/ask` | Whisper errors change the answer; the user checks first | one-click voice question |
| Piper voice (GPL-3.0) | only free local Georgian TTS found | F5-TTS Georgian fine-tunes (bigger, unclear quality/licence) |
| One static HTML file, `textContent` only | no build step; LLM/chunk text can't inject HTML (XSS) | React/Streamlit |

## R2.4 Unverified / known gaps

- **No evaluation yet** (yours). "No citation, no answer" may withhold correct uncited answers: measure it.
- Voice untested with a real human voice; WER not measured (yours).
- **`tokens` in `/ask` are not comparable across requests**: Ollama reuses the cached system-prompt
  prefix and reports only new tokens (2,362 on the first question, 854–1,319 after). The run-1
  "qwen3 1.7–2.1× more prompt tokens" numbers were first-request numbers; use `token_compare.py` for comparisons.
- Retrieval inside `/ask` is 1.8–2.2 s while an LLM is loaded (7.7 s on the first request: model load),
  vs 138 ms when no LLM was loaded. Probably CPU/memory contention; not investigated.
- The injection check has only 7 attacks and string checks; the indirect attacks call the model
  directly (the output check that catches gemma4's card request is covered by a unit test).
- The 12-month row "nominal 10.05%, effective 10.05%" matches `data/raw/deposit_term.md:58`
  (plausible for payout at the end); the 9.73% row still needs your check.
- Not done: Gemini comparison (no API key in `.env`), LoRA (needs Colab), containerized API,
  auth/rate limiting.

## R2.5 What to review first

1. `app/answer.py` lines ~70–95: the output checks and the "no citation, no answer" rule.
2. `app/guard.py` and `app/pii.py`: try to break them with your own inputs.
3. Run `python -m scripts.injection_check --llm gemma4:12b` and read every answer.
4. The web page: ask, then switch to "მხოლოდ ძიება" and compare the 3 embedding models.
5. `app/voice.py` + try the mic with your own voice.

## R2.6 Left for you (hints only)

- **WER script**: record 5–10 questions on your phone, write the exact text, send each file to
  `app.voice.transcribe`. WER = (substitutions + deletions + insertions) / reference words;
  compute it with edit distance over *words* (same algorithm as for letters). Report per clip and total.
- **Tests**: (a) `/ask` withholds an uncited answer: monkeypatch `call_llm` to return `("HACKED.", {})`
  and `search` to return 2 fake hits; what should `answer`, `raw_answer` and `warnings` be?
  (b) `/search` masks PII: use `TestClient` and monkeypatch `app.main.search`; assert `question_used`.
  (c) `text_for_speech("100 ლარი [1][2].")`: which result do you expect?
- Plus everything in section 8 (evaluation, data, model choice).

## R2.7 Interview questions this run adds

1. **How do you handle customer personal data?** Masked before retrieval, LLM and logs; logs keep
   only the masked question; verified with grep. Regex is a first layer; production adds a trained detector.
2. **How do you defend against prompt injection?** Layers: input guard, "sources are data" prompt,
   output checks, no tools/secrets. I measured it with an attack script: 4/7 → 6/7 on gemma4, and the
   script found a bug in my own leak check.
3. **Why does Georgian cost more?** Tokenizers built on English split Georgian into small pieces:
   4.24× tokens on qwen3, 1.83× gemma4. Same price per token ⇒ up to 4× cost, context and latency.
4. **What did you learn adding voice?** The fast Whisper model failed for Georgian; measure per
   language, don't trust benchmarks for English; let the user correct the transcript.
