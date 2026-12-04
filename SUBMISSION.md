# Submission Report

- **Problem:** Problem 4 — AI Voice Agent Safety & Invariant Verification
- **Candidate Name:** Ishaan Maurya
- **Institution & Roll Identifier:** VIT Bhopal | 23BSA10190
- **GitHub Link:** https://github.com/Ishaan-37/yubi-challenge-4
- **Commit Hash:** `669fc5f951e98bb7b55171c9197b6555c5b3c7a0` (code freeze; repo `HEAD` has final docs)

## 1. Problem Definition

Voice agents at 100,000 calls/day (~1.16 calls/sec average, with bursts) cannot rely on manual QA or an LLM call per transcript. The system must audit every call against nine safety rules (PII leakage, prompt injection, missing disclosure, unverified access, missing consent, off-script promises, unauthorized actions, abuse, misleading regulatory claims) with guaranteed invariants, deterministic replay, and fault tolerance.

## 2. Solution Approach with Use Case

1. Transcripts enter a bounded async queue from synthetic streams or JSONL (`src.cli`).
2. **Tier 1** (`audit_tier1`) normalizes zero-width characters, homoglyphs, leetspeak, spelled-out and spaced digits; applies Luhn filtering, negation guards, speaker normalization, multi-turn agent PII splits, and chronological scoped-consent state.
3. Rule matches, anomalies, malformed transcripts, and a `crc32` 5% sample route to **Tier 2** (`MockJudge`).
4. `resolve_verdict`: a Tier 1 hard-block never yields `PASS` (a valid high-confidence judge disagreement downgrades `FAIL` to `ESCALATE`); unknown speakers, errors, or invalid `JudgeResult`s give `ESCALATE`; Tier 2 may clear only `R004` and `R009`.
5. Batched SQLite WAL upserts persist verdicts, `evidence_spans`, `payload_hash`, and `error`; conflicting duplicate `call_id`s log `ESCALATE` without overwriting.

## 3. User Interface Design

Not applicable, CLI/pipeline only.

## 4. System Architecture & Technical Approach

- **Speaker & state:** unrecognized speakers escalate. Consent binds only to action scopes the agent previously requested.
- **Tier 2:** `MockJudge` scores weighted unigrams and bigrams per rule, distinct from Tier 1 regexes, under a strict timeout and `JudgeResult` validation. It is a lexicon scorer, not an LLM.
- **Queue & storage:** `asyncio.Queue(maxsize=512)` gives backpressure; SQLite WAL batches upserts.

## 5. Invariants, Concurrency & Edge Conditions

Verified by 40 unit, CLI, edge-case, and Hypothesis tests:
- Tier 1 hard-block never yields `PASS`.
- Unknown speakers, malformed JSONL, judge timeouts/errors, unknown rules, invalid verdicts, and unflagged evidence spans yield `ESCALATE`.
- Identical duplicate `call_id`s run once; conflicting payloads keep the original row and log an `ESCALATE` conflict.
- Fault injection (500 calls, 5 worker crashes, judge failures): 500/500 rows persisted, 5 retries, 34 `ESCALATE`.

## 6. Empirical Benchmarks

All data is synthetic. Environment: `cpu_count=16, workers=16, queue=512, batch=500, seed=2026, violation_rate=0.15, sample_rate=0.05`.

- **Normal, 100k (in-distribution sanity check):** precision 1.0000 [0.9997, 1.0000], recall 1.0000 [0.9997, 1.0000], judge load 9.4%.
- **Held-out v1, 20k (dev set, used while tuning Tier 2):** precision 1.0000 [0.9982, 1.0000], recall 0.6882 [0.6715, 0.7043], judge load 63.4%.
- **Fresh seed 12025, 10k (same templates):** precision 1.0000, recall 0.6989 [0.6752, 0.7216].
- **Unseen v2, 20k (zero Tier 2 vocabulary overlap):** precision 1.0000 [0.9883, 1.0000], **recall 0.1102 [0.0994, 0.1220]**, from `R002` omissions only. This is the honest generalization figure: Tier 2's lexicon does not transfer to new wording, and a semantic judge is the remedy. Held-out v1 is not out-of-sample.
- **Hard negatives, 10k (near-miss clean calls):** specificity 1.0000 [0.9996, 1.0000], judge load 29.0%.
- **Throughput:** 5,235.7 calls/sec (19.1 s per 100k); p50 0.16 ms, p95 29.5 ms, p99 40.4 ms. `workers=2`: 5,246.6 calls/sec, p99 4.6 ms.
- **Ablation (v1):** Tier 1 only recall 0.1103 (0 judge calls/100k) vs Tier 1+2 0.6882 (63,370/100k). Missed-violation estimate 0.0549 [0.0425, 0.0708].
- **Evasion (n=500 each):** 1.0000 on six classes. Spelled-out digits and zero-width characters first scored 0.0000, then were fixed in Tier 1. The suite is regression coverage, not a generalization claim.

## 7. Trade-Off Analysis & Scalability Limits

- **Recall vs judge cost:** recall rose by routing more calls to Tier 2 (63.4% held-out, 26.3% in an earlier run). With a paid LLM judge this dominates cost. Remedy: tighter routing, cheap triage model.
- **Concurrency:** `workers=16` and `workers=2` give equal throughput: workers add concurrency, not parallelism. Synchronous 500-row commits pause the event loop, raising p99 from 4.6 to 40.4 ms.
- **10x (~12 calls/sec):** measured 5,236 calls/sec, so CPU and SQLite are not 10x bottlenecks. Real limits: Tier 2 LLM cost, rate limits, latency, and single-node durability (SQLite single writer). Remedy: Kafka/NATS partitioned by `call_id`, stateless workers, Postgres writer queue, batched judge calls. A real LLM plugs in via the `Judge` protocol behind the same `JudgeResult` validation.

## 8. AI Assistance Audit Log

- **Tools:** Antigravity (Gemini).
- **Bug 1, overfit normalizer:** the AI wrote evasion suite and normalizer together; four classes scored 1.0, unseen variants 0.0000. Diagnosis: only the suite's transformations were covered. Fix: general Tier 1 handling.
- **Bug 2, global consent flags:** consent and verification were global booleans, so consent given after a charge cleared the violation. Fix: failing tests first, then per-turn chronological state.
- **Bug 3, misleading metric:** judge load fell 55.5% to 26.7% by editing generator templates, not the system. Fix: reported as a data correction.
