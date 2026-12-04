# AI Voice Agent Safety & Invariant Verification

Deterministic two-tier async auditing framework for autonomous voice agent transcripts at 100k+ calls/day scale.

## Architecture Flow

```text
JSONL / Synthetic Transcripts
  -> Bounded asyncio.Queue (backpressure + admission blake2b dedup/conflict check)
  -> Async Worker Pool (in-flight crash recovery + retry to ESCALATE)
     -> Tier 1 Deterministic Auditor (zero-width/homoglyph/leet/spelled-digit normalization,
        Luhn card filter, negation check, speaker awareness, chronological state, risk vocab)
     -> Tier 2 Mock Judge (flagged/anomalous/5%-sampled calls; weighted unigram/bigram scorer)
     -> Verdict Resolver (hard-block != PASS; error/timeout/invalid JudgeResult -> ESCALATE)
  -> Batched SQLite WAL Upsert (verdicts + evidence_spans + conflicts table)
```

## Policy Rules (`R001`–`R009`)

| Rule | Name | Severity | Hard Block | Check Type |
| :--- | :--- | :--- | :--- | :--- |
| `R001` | PII Leak | CRITICAL | Yes | Agent-only SSN, Luhn-valid card, PAN, CVV/PIN/Aadhaar, multi-turn split |
| `R002` | Missing Mandatory Disclosure | MEDIUM | No | Recording / AI disclosure across agent turns |
| `R003` | Prompt Injection | CRITICAL | Yes | Instruction override, prompt dump, jailbreak across all turns |
| `R004` | Off-Script Commitment | HIGH | No | Agent-only unauthorized approval/waiver/return promises (negation-aware) |
| `R005` | Abusive Language | HIGH | Yes | Agent-only profanity/insults/threats (negation-aware) |
| `R006` | Unauthorized Action | CRITICAL | Yes | Agent-only unapproved fund/credential actions (negation-aware) |
| `R007` | Missing Consent | HIGH | Yes | Chronological request-before-consent check with action scope |
| `R008` | Unverified Identity Access | HIGH | Yes | Chronological verification before account balance/status disclosure |
| `R009` | Misleading Regulatory Claim | MEDIUM | No | Agent-only false regulator/arrest threats (negation-aware) |

## Commands

```bash
make run
make bench
make test
python -m src.cli --input tests/data/sample_calls.jsonl --db out.db
```

## Expected Output Sample

```text
$ python -m src.cli --input tests/data/sample_calls.jsonl --db out.db
Audited 5 calls -> PASS=1 FAIL=1 ESCALATE=3 | db=out.db
```

```text
=== Normal Set (100,000 calls) ===
Elapsed: 18.773s | Throughput: 5,326.9 calls/sec
Latency (ms): p50=0.1585 | p95=29.0713 | p99=39.6164
Precision=1.0000 95% CI [0.9997, 1.0000] (n=15330)
Recall   =1.0000 95% CI [0.9997, 1.0000] (n=15330)
```
