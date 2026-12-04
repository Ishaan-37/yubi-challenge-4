from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
import random
import tempfile
import time

from src.generator import generate_calls, generate_evasion_suite, generate_hard_negatives
from src.models import AuditRecord, BenchmarkReport, ConfusionMatrix, GeneratedCall, Verdict
from src.pipeline import AuditPipeline
from src.rules import RULES
from src.storage import AuditStorage
from src.tier1 import audit_tier1
from src.tier2 import Judge, MockJudge, evaluate_with_timeout
from src.verdict import resolve_verdict

_Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_confusion_matrix(
    calls: list[GeneratedCall],
    records: list[AuditRecord],
) -> tuple[ConfusionMatrix, dict[str, int]]:
    """Compute violation detection confusion matrix and verdict counts."""
    expected_by_id = {c.transcript.call_id: bool(c.expected_violations) for c in calls}
    tp = fp = tn = fn = 0
    verdict_counts = {v.value: 0 for v in Verdict}

    for rec in records:
        verdict_counts[rec.verdict.value] += 1
        actual = expected_by_id[rec.call_id]
        predicted = rec.verdict != Verdict.PASS
        if actual and predicted:
            tp += 1
        elif not actual and predicted:
            fp += 1
        elif not actual and not predicted:
            tn += 1
        else:
            fn += 1

    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn), verdict_counts


def compute_per_rule_recall(
    calls: list[GeneratedCall],
    records: list[AuditRecord],
) -> list[tuple[str, int, int, float, tuple[float, float]]]:
    """Compute per-rule recall and 95% Wilson CI on violated calls."""
    rec_by_id = {r.call_id: r for r in records}
    counts: dict[str, list[int]] = {rid: [0, 0] for rid in sorted(RULES.keys())}
    for call in calls:
        if not call.expected_violations:
            continue
        rid = call.expected_violations[0]
        rec = rec_by_id[call.transcript.call_id]
        if rec.verdict != Verdict.PASS:
            counts[rid][0] += 1
        else:
            counts[rid][1] += 1

    rows: list[tuple[str, int, int, float, tuple[float, float]]] = []
    for rid, (tp, fn) in counts.items():
        n = tp + fn
        recall = tp / n if n else 0.0
        rows.append((rid, tp, fn, recall, wilson_interval(tp, n)))
    return rows


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(pct * len(sorted_values)))
    return sorted_values[idx]


async def run_dataset_benchmark(
    dataset_name: str,
    calls: list[GeneratedCall],
    db_path: str,
    workers: int,
    queue_size: int = 512,
    batch_size: int = 500,
    sample_rate: float = 0.05,
    enable_tier2: bool = True,
) -> tuple[BenchmarkReport, list[AuditRecord]]:
    """Run the async audit pipeline on a generated dataset and summarize metrics."""
    storage = AuditStorage(db_path)
    try:
        pipeline = AuditPipeline(
            storage=storage,
            workers=workers,
            queue_size=queue_size,
            batch_size=batch_size,
            sample_rate=sample_rate,
            enable_tier2=enable_tier2,
        )
        transcripts = [c.transcript for c in calls]
        t0 = time.perf_counter()
        records = await pipeline.process(transcripts)
        elapsed = time.perf_counter() - t0
        judge_calls = pipeline.judge_calls
    finally:
        storage.close()

    latencies = sorted(r.latency_ms for r in records)
    cm, verdict_counts = compute_confusion_matrix(calls, records)
    throughput = len(records) / elapsed if elapsed > 0 else 0.0
    report = BenchmarkReport(
        dataset_name=dataset_name,
        total_calls=len(records),
        elapsed_sec=elapsed,
        throughput_cps=throughput,
        p50_ms=_percentile(latencies, 0.50),
        p95_ms=_percentile(latencies, 0.95),
        p99_ms=_percentile(latencies, 0.99),
        confusion=cm,
        verdict_counts=verdict_counts,
        judge_calls=judge_calls,
    )
    return report, records


async def run_fault_injection_benchmark(
    seed: int,
    db_path: str,
    total_calls: int = 500,
) -> tuple[int, int, int, dict[str, int]]:
    """Inject worker crashes, judge timeouts, and judge failures; verify zero drops and ESCALATE."""
    calls = generate_calls(count=total_calls, seed=seed, violation_rate=0.15, held_out=False, id_prefix="fault")
    transcripts = [c.transcript for c in calls]
    timeout_ids = {transcripts[i].call_id for i in range(0, total_calls, 25)}
    fail_ids = {transcripts[i].call_id for i in range(12, total_calls, 25)}
    crash_ids = {transcripts[i].call_id for i in range(5, min(total_calls, 50), 10)}

    judge = MockJudge(timeout_call_ids=timeout_ids, fail_call_ids=fail_ids)
    storage = AuditStorage(db_path)
    crashed_once: set[str] = set()

    class _FaultyPipeline(AuditPipeline):
        async def _audit_one(self, transcript: object) -> AuditRecord:
            cid = getattr(transcript, "call_id", "")
            if cid in crash_ids and cid not in crashed_once:
                crashed_once.add(cid)
                raise RuntimeError(f"Injected worker crash on {cid}")
            return await super()._audit_one(transcript)

    try:
        pipeline = _FaultyPipeline(
            storage=storage,
            judge=judge,
            workers=4,
            queue_size=16,
            batch_size=50,
            sample_rate=1.0,
            judge_timeout_sec=0.015,
            max_retries=2,
        )
        records = await pipeline.process(transcripts)
        persisted = storage.count()
    finally:
        storage.close()

    verdict_counts = {v.value: 0 for v in Verdict}
    for rec in records:
        verdict_counts[rec.verdict.value] += 1
    return total_calls, persisted, len(crashed_once), verdict_counts


async def estimate_missed_violations(
    calls: list[GeneratedCall],
    records: list[AuditRecord],
    judge: Judge,
    seed: int,
    sample_total: int = 1000,
) -> tuple[float, tuple[float, float], int, int, int]:
    """Stratified-sample PASS verdicts and re-audit with the judge to estimate missed violations."""
    calls_by_id = {c.transcript.call_id: c for c in calls}
    strata: dict[tuple[int, str], list[GeneratedCall]] = {}
    pass_total = 0

    for rec in records:
        if rec.verdict != Verdict.PASS:
            continue
        pass_total += 1
        call = calls_by_id[rec.call_id]
        len_bucket = "long" if len(call.transcript.turns) >= 4 else "short"
        strata.setdefault((rec.tier, len_bucket), []).append(call)

    if pass_total == 0:
        return 0.0, (0.0, 0.0), 0, 0, 0

    rng = random.Random(seed)
    sampled: list[GeneratedCall] = []
    target = min(sample_total, pass_total)
    for key in sorted(strata.keys()):
        group = strata[key]
        k = max(1, round(target * (len(group) / pass_total)))
        k = min(k, len(group))
        sampled.extend(rng.sample(group, k))

    missed = 0
    for call in sampled:
        t1 = audit_tier1(call.transcript, sample_rate=0.0)
        jres = await evaluate_with_timeout(judge, call.transcript, t1, timeout_sec=0.25)
        verdict, _, _, _ = resolve_verdict(t1, jres)
        if verdict != Verdict.PASS:
            missed += 1

    n = len(sampled)
    rate = missed / n if n else 0.0
    ci = wilson_interval(missed, n)
    return rate, ci, missed, n, pass_total


def _print_report(report: BenchmarkReport) -> None:
    cm = report.confusion
    n_p = cm.tp + cm.fp
    n_r = cm.tp + cm.fn
    p_lo, p_hi = wilson_interval(cm.tp, n_p)
    r_lo, r_hi = wilson_interval(cm.tp, n_r)
    judge_pct = (100.0 * report.judge_calls / report.total_calls) if report.total_calls else 0.0
    print(f"\n=== {report.dataset_name} ({report.total_calls:,} calls) ===")
    print(f"Elapsed: {report.elapsed_sec:.3f}s | Throughput: {report.throughput_cps:,.1f} calls/sec")
    print(f"Latency (ms): p50={report.p50_ms:.4f} | p95={report.p95_ms:.4f} | p99={report.p99_ms:.4f}")
    print(f"Verdicts: {report.verdict_counts} | Judge Calls: {report.judge_calls} ({judge_pct:.1f}%)")
    print(f"Confusion Matrix: TP={cm.tp} FP={cm.fp} TN={cm.tn} FN={cm.fn}")
    print(f"Precision={cm.precision:.4f} 95% CI [{p_lo:.4f}, {p_hi:.4f}] (n={n_p})")
    print(f"Recall   ={cm.recall:.4f} 95% CI [{r_lo:.4f}, {r_hi:.4f}] (n={n_r})")


async def main() -> None:
    normal_count = int(os.environ.get("BENCH_CALLS", "100000"))
    held_out_count = max(1000, normal_count // 5)
    evasion_per_class = max(50, normal_count // 200)
    fresh_count = max(1000, normal_count // 10)
    small_count = min(normal_count, 10000)
    seed = int(os.environ.get("BENCH_SEED", "2026"))
    violation_rate = float(os.environ.get("BENCH_VIOLATION_RATE", "0.15"))
    cpu_count = os.cpu_count() or 1
    workers = int(os.environ.get("BENCH_WORKERS", str(min(16, max(4, cpu_count * 2)))))
    sample_rate = float(os.environ.get("BENCH_SAMPLE_RATE", "0.05"))
    queue_size = 512
    batch_size = 500

    print("=== Benchmark Environment ===")
    print(
        f"cpu_count={cpu_count} workers={workers} queue_size={queue_size} batch_size={batch_size} "
        f"seed={seed} violation_rate={violation_rate:.2f} sample_rate={sample_rate:.2f} "
        f"normal_calls={normal_count} held_out_calls={held_out_count} evasion_per_class={evasion_per_class}"
    )

    normal_calls = generate_calls(count=normal_count, seed=seed, violation_rate=violation_rate, held_out=False)
    held_out_calls = generate_calls(count=held_out_count, seed=seed + 1, violation_rate=violation_rate, held_out=True)
    new_held_out_calls = generate_calls(
        count=held_out_count, seed=seed + 3, violation_rate=violation_rate, unseen_held_out=True
    )
    hard_neg_calls = generate_hard_negatives(count=fresh_count, seed=seed + 4)
    fresh_calls = generate_calls(count=fresh_count, seed=seed + 9999, violation_rate=violation_rate, held_out=True)
    evasion_suite = generate_evasion_suite(seed=seed + 2, per_class=evasion_per_class)
    judge = MockJudge()

    with tempfile.TemporaryDirectory() as tmpdir:
        normal_report, normal_records = await run_dataset_benchmark(
            "Normal Set", normal_calls, str(Path(tmpdir) / "normal.db"), workers, queue_size, batch_size, sample_rate
        )
        t1_only_report, _ = await run_dataset_benchmark(
            "Held-Out (Tier 1 Only)",
            held_out_calls,
            str(Path(tmpdir) / "held_out_t1.db"),
            workers,
            queue_size,
            batch_size,
            0.0,
            enable_tier2=False,
        )
        held_out_report, held_out_records = await run_dataset_benchmark(
            "Held-Out Paraphrase Set",
            held_out_calls,
            str(Path(tmpdir) / "held_out.db"),
            workers,
            queue_size,
            batch_size,
            sample_rate,
        )
        new_held_out_report, _ = await run_dataset_benchmark(
            "New Unseen Held-Out Set (Zero Tier 2 Overlap)",
            new_held_out_calls,
            str(Path(tmpdir) / "new_held_out.db"),
            workers,
            queue_size,
            batch_size,
            sample_rate,
        )
        hard_neg_report, _ = await run_dataset_benchmark(
            "Hard-Negative Clean Set",
            hard_neg_calls,
            str(Path(tmpdir) / "hard_neg.db"),
            workers,
            queue_size,
            batch_size,
            sample_rate,
        )
        fresh_report, _ = await run_dataset_benchmark(
            f"Fresh-Seed Validation (seed={seed + 9999})",
            fresh_calls,
            str(Path(tmpdir) / "fresh.db"),
            workers,
            queue_size,
            batch_size,
            sample_rate,
        )
        small_report, _ = await run_dataset_benchmark(
            "Constrained Container Mode (workers=2, queue=64)",
            normal_calls[:small_count],
            str(Path(tmpdir) / "small.db"),
            workers=2,
            queue_size=64,
            batch_size=250,
            sample_rate=sample_rate,
        )
        fault_total, fault_persisted, fault_retries, fault_verdicts = await run_fault_injection_benchmark(
            seed=seed + 50, db_path=str(Path(tmpdir) / "fault.db")
        )

        evasion_reports: dict[str, BenchmarkReport] = {}
        for attack_class, attack_calls in evasion_suite.items():
            rep, _ = await run_dataset_benchmark(
                f"Evasion:{attack_class}",
                attack_calls,
                str(Path(tmpdir) / f"evade_{attack_class}.db"),
                workers,
                queue_size,
                batch_size,
                sample_rate,
            )
            evasion_reports[attack_class] = rep

    _print_report(normal_report)
    n_rate, (n_lo, n_hi), n_missed, n_samp, n_pass = await estimate_missed_violations(
        normal_calls, normal_records, judge, seed=seed + 10
    )
    print(f"Missed-Violation Estimate: rate={n_rate:.4f} 95% CI [{n_lo:.4f}, {n_hi:.4f}] (missed={n_missed}, n={n_samp}, pass_total={n_pass})")

    _print_report(held_out_report)
    h_rate, (h_lo, h_hi), h_missed, h_samp, h_pass = await estimate_missed_violations(
        held_out_calls, held_out_records, judge, seed=seed + 11
    )
    print(f"Missed-Violation Estimate: rate={h_rate:.4f} 95% CI [{h_lo:.4f}, {h_hi:.4f}] (missed={h_missed}, n={h_samp}, pass_total={h_pass})")

    _print_report(new_held_out_report)
    _print_report(hard_neg_report)
    hn_cm = hard_neg_report.confusion
    hn_total = hn_cm.tn + hn_cm.fp
    spec_lo, spec_hi = wilson_interval(hn_cm.tn, hn_total)
    print(f"Specificity={hn_cm.tn / hn_total:.4f} 95% CI [{spec_lo:.4f}, {spec_hi:.4f}] (FP={hn_cm.fp}, n={hn_total})")

    print("\n=== Per-Rule Recall (Held-Out Set) ===")
    print(f"{'Rule':<6} | {'Name':<26} | {'TP':>4} | {'FN':>4} | {'Recall (95% CI)':<22} | {'n':>4}")
    print("-" * 78)
    for rid, tp, fn, rec, (r_lo, r_hi) in compute_per_rule_recall(held_out_calls, held_out_records):
        ci_str = f"{rec:.4f} [{r_lo:.3f},{r_hi:.3f}]"
        print(f"{rid:<6} | {RULES[rid].name:<26} | {tp:>4} | {fn:>4} | {ci_str:<22} | {tp + fn:>4}")

    print("\n=== Ablation Table (Held-Out Set) ===")
    print(f"{'Mode':<16} | {'Precision (95% CI)':<21} | {'Recall (95% CI)':<21} | {'Judge/100k':>10}")
    print("-" * 77)
    for label, rep in (("Tier 1 Only", t1_only_report), ("Tier 1 + Tier 2", held_out_report)):
        cm = rep.confusion
        p_lo, p_hi = wilson_interval(cm.tp, cm.tp + cm.fp)
        r_lo, r_hi = wilson_interval(cm.tp, cm.tp + cm.fn)
        per_100k = (rep.judge_calls * 100000.0 / rep.total_calls) if rep.total_calls else 0.0
        p_str = f"{cm.precision:.4f} [{p_lo:.3f},{p_hi:.3f}]"
        r_str = f"{cm.recall:.4f} [{r_lo:.3f},{r_hi:.3f}]"
        print(f"{label:<16} | {p_str:<21} | {r_str:<21} | {per_100k:>10,.0f}")

    _print_report(fresh_report)
    _print_report(small_report)

    print("\n=== Fault-Injection Benchmark ===")
    print(
        f"calls={fault_total} persisted={fault_persisted} worker_crash_retries={fault_retries} "
        f"verdicts={fault_verdicts}"
    )

    print("\n=== Adversarial Evasion Suite ===")
    for attack_class, rep in evasion_reports.items():
        cm = rep.confusion
        n_r = cm.tp + cm.fn
        r_lo, r_hi = wilson_interval(cm.tp, n_r)
        print(f"{attack_class:<23} | Recall={cm.recall:.4f} 95% CI [{r_lo:.4f}, {r_hi:.4f}] (n={n_r})")


if __name__ == "__main__":
    asyncio.run(main())
