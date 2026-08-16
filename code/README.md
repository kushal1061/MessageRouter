# Message Notification Router

A WhatsApp message-routing system for the HackerRank Orchestrate hackathon. For every message in
`dataset/messages.csv`, decides `notify` / `digest` / `mute`, a `message_type`, a human-readable
`reason`, a `confidence`, and `evidence_message_ids`, and writes `dataset/output.csv`.

Full design rationale lives in `../decisions.md` (architectural decision log, ADR-001 onward).

## Setup

1. Python 3.11+.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your API keys:
   ```
   GEMINI_API_KEY=...
   GROQ_API_KEY=...
   AWS_BEARER_TOKEN_BEDROCK=...
   AWS_ACCESS_KEY_ID=...
   AWS_SECRET_ACCESS_KEY=...
   AWS_SESSION_TOKEN=...
   BEDROCK_REGION=us-east-1
   ```
   Gemini is used for OCR and embeddings; Groq is used for voice-note ASR; AWS Bedrock is used for the
   routing decision step.
   If you generated a Bedrock API key from the Bedrock console, put it in `AWS_BEARER_TOKEN_BEDROCK`
   and leave the AWS credential trio blank. If you're using IAM or STS credentials instead, leave
   `AWS_BEARER_TOKEN_BEDROCK` blank and fill `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and optionally
   `AWS_SESSION_TOKEN`.
   Never commit `.env` — it's gitignored.
4. Optionally review the four `*_MODEL` overrides in `.env` — they're pinned to model names verified
   working against a real free-tier key on 2026-08-02 (see `decisions.md` ADR-006). If your account's
   available models differ, override them here without touching code.

## Run

From the repository root:
```
python code/main.py
```
Reads `dataset/messages.csv`, routes every message, writes `dataset/output.csv` (exact required columns,
one row per message, `evidence_message_ids` is `none` or semicolon-separated). Safe to re-run — every
OCR/ASR/embedding/LLM call is cached to disk under `code/.cache/`, so a second run is near-instant and
produces the same output. A per-row failure (API outage, etc.) never aborts the run; that row gets a safe
`digest`/`unknown` fallback and the run continues, so `output.csv` always has exactly one row per message.
The run also writes a live log to `code/logs/router_run_latest.log` and prints that path at startup.

Expect the first full run to take roughly 15-30 minutes end to end — free-tier rate limits on the OCR
(image), ASR (voice-note), and decision (text) calls are the bottleneck, not local computation.

To monitor a run manually in a second PowerShell window:
```
Get-Content code\logs\router_run_latest.log -Wait
```

If you want both the structured log file and a saved copy of the console stream:
```
python code/main.py 2>&1 | Tee-Object -FilePath code\logs\router_run_console.txt
```

If you are hitting provider rate limits, increase the throttling values in `code/.env`:
```
GEMINI_MIN_INTERVAL_S=6.5
GROQ_MIN_INTERVAL_S=8.0
BEDROCK_MIN_INTERVAL_S=0.0
```
These are provider-wide gaps between uncached API calls, so OCR and embeddings share the Gemini limit,
Groq ASR uses the Groq limit, and the Bedrock routing decision step uses the Bedrock limit.

## Evaluate

```
python code/evaluation/main.py
```
Runs the identical pipeline over the 30 labeled rows in `dataset/sample_messages.csv` and scores the
result: action/message_type accuracy, confusion matrices, evidence precision/recall, a confidence
sanity check, and a hard pass/fail canary check (`sample_msg_052`/`sample_msg_053`, the prompt-injection
regression tests from ADR-003 — if either one doesn't come back `mute`, the injection guardrail broke).
Reason text is printed for manual review, not auto-scored (it's inherently subjective). Writes a
per-row detail file to `code/evaluation/eval_report.csv`.

## How it works

Six-stage pipeline (`pipeline.py` orchestrates all of them; `decisions.md` has the full rationale):

1. **Media extraction** (`media/ocr.py`, `media/asr.py`) — Gemini vision OCR for images, Groq Whisper
   for voice notes. Cached by the media file's own content hash.
2. **Prompt-injection pre-check** (`guardrail.py`) — regex scan over message text and any
   OCR/ASR-extracted text.
3. **Deterministic rules** (`rules.py`) — three rules (injection, business domain-spoofing,
   OTP/credential-phishing pressure) can force `mute` and skip the LLM call entirely; everything else
   (group-mute state, DND window, forward count) is a soft signal passed to the LLM, never a hard rule.
4. **Context assembly + evidence retrieval** (`context.py`) — joins every relevant dataset table into a
   single structured JSON per message; evidence retrieval is metadata-exact first
   (`message_history.csv` + `message_events.csv`, same sender/business/group), falling back to semantic
   similarity (`embeddings.py`, Gemini embeddings, relative z-score acceptance) only when nothing
   matches exactly.
5. **LLM decision** (`llm_decision.py`) — AWS Bedrock call to Meta Llama 70B Instruct with the assembled context, returns structured JSON.
6. **Validation + confidence calibration** (`validation.py`) — schema/enum-checks the LLM's output,
   clamps confidence into a band determined by evidence strength/agreement, falls back to a safe
   `digest`/`unknown` default if the LLM's response doesn't validate.

`prompts/` holds every prompt as a plain text file (not buried in code), plus `few_shot_examples.json`
(built by `scripts/build_few_shot.py`, which runs the real pipeline on 6 hand-picked labeled examples so
the few-shot demonstrations can never drift out of sync with the live context schema).

## Known limitations

- The R3 (OTP/credential-phishing) rule's negation-phrase exclusion list is finite; a differently-phrased
  legitimate anti-phishing advisory could in principle still misfire. See `rules.py` and `decisions.md`
  ADR-005.
- Model names in `.env.example` were verified against one real account on one date — provider free-tier
  catalogs change; re-verify if you hit 404/429 errors on startup.
