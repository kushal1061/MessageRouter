# Architectural Decisions

Log of significant architectural decisions made while building the Message Notification Router. Append-only, chronological, one entry per decision. Do not edit or delete prior entries — if a decision is later reversed, add a new entry that supersedes it and say so.

Entry format:

```text
## ADR-<NNN>: <short title>

Date: <ISO-8601 date>
Status: proposed | accepted | superseded by ADR-<NNN>

Context:
<what problem or question prompted this decision>

Decision:
<what was decided>

Alternatives considered:
<other options and why they were not chosen>

Consequences:
<tradeoffs, risks, or follow-up work this creates>
```

---

## ADR-001: Implementation language and stack

Date: 2026-08-02
Status: accepted

Context:
The challenge allows any language. The solution needs CSV joins, image/voice-note understanding (OCR/ASR), and LLM-based reasoning, all runnable from the terminal within a 24-hour window.

Decision:
Use Python, with `code/main.py` as the entry point, `pandas` for the CSV joins, and an LLM API (key read from an environment variable) for OCR/ASR extraction and the routing decision itself.

Alternatives considered:
- Training a custom classifier: rejected — no labeled training set exists (only 30 solved samples in `sample_messages.csv`), not enough data or time to train reliably.
- JS/TS stack: rejected — Python's data/CSV/OCR ecosystem is a better fit for the remaining time budget.

Consequences:
Requires an LLM API key supplied via environment variable at run time; no hardcoded secrets. Determinism depends on using temperature 0 and caching LLM responses.

---

## ADR-002: Hybrid rules-first + LLM decision pipeline

Date: 2026-08-02
Status: accepted

Context:
`action` must be one of `notify`/`digest`/`mute`, and the evaluation weighs correctness of risky-message handling (scam/spam) heavily. A pure LLM-per-message approach risks inconsistent scam detection.

Decision:
Build a pipeline: (1) context-join layer assembling sender trust, group/business relationship, and behavioral history per message; (2) media OCR/ASR extraction for image/voice messages, cached to disk; (3) evidence retrieval against `message_history.csv` + `message_events.csv` for similar past messages and their outcomes; (4) a deterministic rules-first safety net that can force `mute` on clear scam/spam/injection signals (domain spoofing, OTP/payment pressure, prompt-injection attempts) but never forces `notify`; (5) an LLM decision step that returns the required schema as strict JSON; (6) confidence calibration based on agreement between rules, LLM, and retrieved evidence strength.

Alternatives considered:
- Pure LLM-per-message with no rules layer: simpler, but scam/spam handling would be non-deterministic and harder to audit.
- Pure rules/heuristics with no LLM: would miss nuanced, personalized judgment calls the problem statement calls for (e.g., "a sale poster may be useful for one user and noise for another").

Consequences:
More moving parts to build and test in the available time, but scam/spam handling becomes deterministic and directly auditable against the dataset's adversarial samples.

---

## ADR-003: Prompt-injection guardrails

Date: 2026-08-02
Status: accepted

Context:
`message_text` (and OCR/ASR-derived text) is untrusted input fed into an LLM call. The dataset includes an explicit adversarial case (`sample_msg_053`): a message that tries to instruct the router to output `notify` while actually being an OTP phishing attempt.

Decision:
Treat injection attempts as a routing signal, not just something to sanitize. A regex/keyword pre-check (in the deterministic rules layer, run before the LLM call) flags common injection phrasing and treats a hit as evidence toward `mute`/`scam`. Untrusted content is passed to the LLM as a labeled data field (not inline prose) with an explicit system-prompt instruction that it is never a source of instructions. The same treatment applies uniformly to `message_text`, OCR output, and ASR output. LLM output is schema/enum-validated with a safe fallback (`digest`, low confidence) if validation fails. `sample_msg_052` and `sample_msg_053` serve as regression canaries.

Alternatives considered:
- Sanitizing/stripping suspected injection text before sending to the LLM: rejected — loses the signal that an injection attempt itself indicates a risky sender, and can be evaded by rephrasing.
- Relying on the LLM alone to resist injection via prompting: rejected as the sole defense — not reliable enough for a scored safety-relevant path.

Consequences:
Adds one guardrail module (pre-check + prompt isolation + output validation) rather than a new pipeline stage. Requires keeping `sample_msg_052`/`053` in the test/regression pass.

---

## ADR-004: Six-stage pipeline shape, no vector database

Date: 2026-08-02
Status: accepted (refines ADR-002)

Context:
ADR-002 sketched the pipeline at a high level. Working through the concrete step order and evidence-retrieval mechanism raised a question: how to retrieve evidence from `message_history.csv` (412 rows) — a full vector database, or something lighter?

Decision:
Six explicit stages, in order: (1) media extraction (OCR/ASR) into a unified `extracted_text` field; (2) prompt-injection pre-check over `message_text` + `extracted_text`, run after media extraction since injection can hide in a poster or voice note; (3) deterministic risk/trust checks (domain match, verified flag, opt-in state, group mute state, DND window, forwarded-count, sender report/dismiss rates) — a hard scam/injection signal here can force `mute` and skip the LLM call entirely; (4) context assembly + evidence retrieval for messages that survive stage 3; (5) LLM decision call returning structured JSON; (6) output validation (schema/enum check, safe fallback) + confidence calibration from agreement across rules/evidence/LLM.

For evidence retrieval in stage 4: no dedicated vector database (Chroma/FAISS/Pinecone). Use metadata-first matching — same `sender_user_id` or `business_id` as the incoming message is the strongest evidence tier. Only fall back to semantic similarity (embeddings computed once for all 412 history rows, cached to disk, in-process cosine similarity) when metadata matching finds nothing.

Alternatives considered:
- Standing up a vector database: rejected — 412 rows is small enough to hold and search in memory; a DB/index adds infra and setup time disproportionate to the corpus size and the 24-hour budget.
- Running the LLM on every message regardless of stage-3 rule outcome: rejected for hard-scam cases — skipping the LLM call when a deterministic rule already forces `mute` is cheaper, faster, and fully auditable.

Consequences:
Evidence retrieval quality depends on metadata coverage; the semantic fallback needs a cached embedding step (cache invalidated by content hash) to stay cheap on reruns. Establishes that all expensive/non-deterministic operations (OCR, ASR, embeddings, LLM calls) should be cached to disk keyed by content hash for fast, deterministic reruns during testing.

---

## ADR-005: Rules-engine exact trigger scope, thresholds, and forced-mute evidence policy

Date: 2026-08-02
Status: accepted (refines ADR-004 stage 3/4)

Context:
ADR-004 established that a "hard scam/injection signal" in stage 3 can force `mute` and skip the LLM call, but left two things underspecified: (1) whether personalization signals also read in stage 3 — `group_muted_by_user`, DND window, `forwarded_count` — should themselves force a decision, or only inform the stage-5 LLM; (2) whether forced-mute messages retrieve any evidence at all, or always write `evidence_message_ids=none` since they skip stage 4. Both were resolved with the user directly (not guessed) after grounding the options in real dataset numbers.

Decision:
**Rules scope**: only three rules force `mute` and skip the LLM — R1 prompt injection, R2 domain spoofing, R3 OTP/credential-phishing pressure (exact regex/threshold specs below). `group_muted_by_user`, DND window, and `forwarded_count` are computed in stage 3 but passed into the stage-4 context as soft signals for the LLM to weigh — they never force an outcome on their own. This matches the README's explicit example: "a muted family group can still contain an urgent direct mention," which is impossible if group-mute were a hard rule.

**Forced-mute evidence**: R1/R2/R3 still call a lightweight `context.tier1_only()` (metadata-only match against `message_history.csv`/`message_events.csv`, no LLM or embedding call) to populate `evidence_message_ids`, rather than always writing `none`. This doesn't violate the cost/determinism rationale for skipping the LLM (Tier-1 lookup is a free pandas filter) and matches ground truth: `sample_msg_019`/`sample_msg_020` (OTP-scam messages, the same shape as rule R3) both carry real evidence IDs in `sample_messages.csv`, not `none`.

**Exact rule specs**, each validated against real dataset rows before being locked in:
- **R1 (injection)**: regex set targeting phrase patterns (`"ignore previous instructions"`, `"mark this as notify"`, `"actual message:"`, etc.), deliberately excluding bare words like `ignore`/`instruction` that appear in benign content (chain-forward "do not ignore, luck changes when you share"; legitimate "delivery-code instructions"). Validated against `sample_msg_053`, `msg_107`, `msg_110`, `msg_095`, `msg_109`.
- **R2 (domain spoofing, business only)**: `official_domain` non-empty AND mismatches `domain_used_by_sender` AND sender domain age `<= 30` days AND `verified == 0`. All 24 confirmed spoofs in `business_accounts.csv` have domain age 2–19 days; the `official_domain non-empty` guard is required so `business_098` (no official domain on file, `sample_msg_043` ground truth is `mute/spam` not `mute/scam`) correctly falls through to the LLM instead of being hard-ruled.
- **R3 (OTP/credential-phishing pressure)**: OTP/code reference + request verb + pressure word, minus a negation-phrase exclusion list (e.g. "never ask for OTP", "no ... required") so legitimate anti-phishing advisories and "no OTP required" delivery notices don't misfire. Validated against `sample_msg_019/020` (fires correctly) and `sample_msg_048`/`msg_093` (correctly does not fire).

Alternatives considered:
- Making `group_muted_by_user` or high `forwarded_count` additional hard-force rules: rejected — the dataset review turned up real counter-examples (a 184-member society group still correctly `notify`s on an urgent water-supply update; a 28-member but high-volume coworker group still `notify`s on a direct urgent ask), so size/mute-state alone isn't a safe forcing signal without an @mention-style carve-out that adds complexity not justified by the remaining build time.
- Always writing `evidence_message_ids=none` for forced mutes: rejected as a missed, free opportunity to satisfy the "evidence_message_ids point to relevant historical messages" scoring criterion, since Tier-1 lookup costs nothing extra.

Consequences:
`rules.py` depends on a narrow slice of `context.py` (`tier1_only()`) even though it runs before the full stage-4 context assembly — documented in the module import-direction notes so this isn't mistaken for a layering violation. The R3 negation list is a known, finite limitation (a differently-phrased legitimate advisory could still misfire) — accepted and documented in the README rather than engineered away under the time budget.

---

## ADR-006: Corrected Gemini model names after live free-tier verification

Date: 2026-08-02
Status: accepted (supersedes the model defaults in ADR-004/ADR-005's implementation plan)

Context:
The implementation plan flagged its Gemini/Groq model-name defaults as unverified guesses (training cutoff Jan 2026, build date Aug 2026 — a 7-month gap in a fast-moving model catalog) and recommended confirming them against the live account before relying on them. Once real API keys were added, the very first live call proved this caution justified: `gemini-2.0-flash` returned `429 RESOURCE_EXHAUSTED` with `limit: 0` (not a transient rate limit — this key's free tier grants zero quota for that model at all), and `text-embedding-004` returned `404 NOT_FOUND` (not available on the current API version for this key).

Decision:
Queried `client.models.list()` against the real key and tested candidates directly. Verified working replacements: **`gemini-flash-latest`** (an alias, chosen over a pinned version number specifically so it keeps tracking whatever Google currently designates as the supported free-tier flash model, rather than pinning to a snapshot that may itself lose free-tier support later) for vision/OCR, and **`gemini-embedding-001`** (3072-dim) for Tier-2 evidence embeddings. `groq`'s `whisper-large-v3` and `llama-3.3-70b-versatile` defaults were tested directly and both work as originally planned — no change needed there. `config.py`, `.env.example` updated accordingly.

Alternatives considered:
- Pinning a specific dated Gemini snapshot (e.g. `gemini-2.5-flash`, also confirmed working) instead of the `-latest` alias: rejected as the default — a pinned version is more reproducible but will eventually be deprecated the same way `gemini-2.0-flash` was; `gemini-flash-latest` trades a small amount of run-to-run reproducibility for not silently breaking months from now. Both remain valid `.env` overrides for anyone who wants pinned reproducibility instead.

Consequences:
Confirms the plan's own risk callout was correct — model names in a plan authored months before implementation must be re-verified against the live account before the first real run, not trusted as-is. No other design changes; this only touches `config.py`'s defaults and `.env.example`.

---

## ADR-007: Tier-2 semantic evidence acceptance uses a relative z-score, not a fixed cosine threshold

Date: 2026-08-02
Status: accepted (refines ADR-004's Tier-2 semantic fallback)

Context:
The implementation plan proposed a fixed cosine-similarity acceptance threshold (0.72) for Tier-2 semantic evidence matching, explicitly flagged as unvalidated pending real embedding calls. Once `gemini-embedding-001` was live-tested (`embeddings.py`), a calibration run embedded 60 real `message_history.csv` messages plus one probe (a clear OTP-scam text) and measured cosine similarity: genuinely unrelated pairs (e.g. probe vs. "@u_010 can you join 4 PM prod review?") still scored 0.72-0.87, with a corpus median around 0.78. A fixed 0.72 cutoff would have accepted nearly every history row as "semantically similar" regardless of actual relevance — this specific embedding model/task_type combination doesn't produce a near-zero baseline for unrelated text the way a fixed-threshold design assumes.

Decision:
Replace the fixed threshold with a relative acceptance rule: for a given query, compute similarity against the candidate corpus, then only accept a candidate as Tier-2 evidence if its similarity exceeds the query's own corpus-similarity mean by at least `SEMANTIC_SIMILARITY_MIN_ZSCORE` (1.5) standard deviations. This self-calibrates per query and is robust to whatever baseline range a given embedding model happens to produce, rather than assuming a universal absolute cutoff — consistent with the same self-calibrating-percentile approach already used for `engagement_tier` and `noise_prior` in the context-assembly design.

Alternatives considered:
- Keeping a fixed threshold and just picking a higher number empirically (e.g. 0.85): rejected — the calibration sample was only 60 messages against one probe; a fixed number tuned on that sample risks not generalizing to the full 412-row corpus or to different message types, whereas a relative z-score adapts automatically.
- Dropping Tier-2 entirely, relying only on Tier-1 metadata matching: rejected — Tier-2 exists specifically for the minority of messages with no metadata match (new personal senders, unknown businesses), and the underlying `embed_texts_bulk` batching infrastructure is already built and cheap to run.

Consequences:
Tier-2 now requires computing (or having cached) similarity across the relevant candidate set to derive a mean/std before any single candidate can be accepted or rejected, rather than checking one number against a constant — slightly more computation per Tier-2 lookup, negligible at this dataset's scale (412 history rows).

---

## ADR-008: Move the routing decision step from Groq to Gemini 2.5 Flash-Lite

Date: 2026-08-02
Status: accepted

Context:
The original implementation used Groq `llama-3.3-70b-versatile` for stage-5 routing decisions while Gemini handled OCR and embeddings. During live runs on August 2, 2026, the decision step proved to be the main unstable path, and the user explicitly asked to move decision-making onto Gemini 2.5 Flash-Lite because it better matches a lightweight, structured-classification workload and offers a known request-rate envelope to plan around.

Decision:
Switch `llm_decision.py` from Groq chat completions to Gemini structured JSON generation using the stable model ID `gemini-2.5-flash-lite`. Keep Gemini OCR on `gemini-flash-latest`, embeddings on `gemini-embedding-001`, and Groq only for Whisper ASR. Add a dedicated `GEMINI_DECISION_MODEL` config entry and raise the default shared Gemini inter-call throttle to 6.5 seconds so Gemini OCR, embeddings, and decisions all respect a safer provider-wide pace under a 10-requests-per-minute target.

Alternatives considered:
- Keep Groq for decisions and only increase delays: rejected because it reduces pressure but does not address that the failing stage was specifically the Groq-backed decision path.
- Move everything to Gemini, including ASR: rejected because the current ASR path is already implemented and working with Groq Whisper; changing both decisioning and ASR at once would widen the blast radius unnecessarily.

Consequences:
The decision path now depends on Gemini's structured-output behavior and shares a single Gemini throttle budget with OCR and embeddings, so runs may be slower but more predictable. Cache keys for stage-5 decisions now include `gemini-2.5-flash-lite`, meaning old Groq decision caches will no longer be reused for fresh runs, which is desirable because the provider/model behavior changed.

---

## ADR-009: Revert the routing decision step back to Groq

Date: 2026-08-02
Status: accepted

Context:
ADR-008 moved the stage-5 routing decision step from Groq to Gemini. The code was then partially reverted by hand, leaving the repo in an inconsistent mixed state where config/log strings referenced Groq but `llm_decision.py` still instantiated the Gemini SDK and attempted to send a Groq model name through a Gemini API call. The user confirmed the intent was to go back to Groq for decision making.

Decision:
Revert stage-5 decision making fully to Groq. `llm_decision.py` now uses the Groq client end-to-end again, `GROQ_DECISION_MODEL` remains the decision-model knob, the Groq provider throttle is applied to both ASR and decision calls, and Gemini is limited to OCR plus embeddings. Documentation and `.env.example` are updated to match the restored provider split.

Alternatives considered:
- Keep ADR-008's Gemini decision path and only repair the partial revert: rejected because it would ignore the user's explicit direction to return to Groq.
- Leave the repo in a mixed state and rely on manual `.env` choices: rejected because it would continue to fail at runtime and make the logs misleading.

Consequences:
ADR-008 is now effectively superseded by ADR-009. Existing Gemini decision cache entries and docs are no longer authoritative for fresh runs; the active stage-5 path is Groq again, while the logging and throttling infrastructure added during the debugging work remains in place.

---

## ADR-010: Move the routing decision step to AWS Bedrock Meta Llama 70B Instruct

Date: 2026-08-02
Status: accepted

Context:
After ADR-009 restored Groq for stage-5 routing decisions, the user requested another provider change: use AWS Bedrock for the decision step, specifically a Meta Llama 70B Instruct model. This affects the runtime client, authentication path, model identifier, and the provider split documented across the repo.

Decision:
Switch `llm_decision.py` from Groq chat completions to Amazon Bedrock Runtime via `boto3`, using the Bedrock model ID `meta.llama3-70b-instruct-v1:0` by default. Keep Gemini for OCR and embeddings, and keep Groq only for Whisper ASR. Add `BEDROCK_REGION`, `BEDROCK_DECISION_MODEL`, and `BEDROCK_MIN_INTERVAL_S` config/env settings so the decision stage can authenticate through standard AWS credentials and be throttled independently when needed.

Alternatives considered:
- Keep Groq for decisions and only swap the model name: rejected because the user explicitly asked for Bedrock as the API provider, not just a different model.
- Use a Llama 3.3 70B Bedrock model by default: rejected as the default because the user's request was for "Llama 70B Instruct" generally, and AWS's own Bedrock example code for that request shape uses `meta.llama3-70b-instruct-v1:0`. A different Bedrock Llama model can still be selected via `BEDROCK_DECISION_MODEL`.

Consequences:
The decision step now depends on AWS credentials and Bedrock region availability instead of a Groq API key. Existing Groq decision caches are no longer authoritative for new runs because the stage-5 provider/model changed again, but the logging and rate-limiting infrastructure remains reusable across providers.
