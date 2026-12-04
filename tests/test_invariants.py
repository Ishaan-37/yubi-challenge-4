import asyncio
import unittest
from unittest.mock import patch

from src.generator import generate_calls
from src.models import CallTranscript, EvidenceSpan, JudgeResult, RuleMatch, Tier1Result, Turn, Verdict
from src.pipeline import AuditPipeline
from src.rules import RULES
from src.storage import AuditStorage
from src.tier1 import audit_tier1
from src.tier2 import MockJudge, evaluate_with_timeout
from src.verdict import resolve_verdict


class TestVerdictAndJudgeInvariants(unittest.IsolatedAsyncioTestCase):
    async def test_hard_block_never_yields_pass(self) -> None:
        r1 = RULES["R001"]
        t1 = Tier1Result(
            matches=(RuleMatch(r1.rule_id, r1.name, r1.severity, r1.hard_block, "123-45-6789"),),
            needs_tier2=False,
        )
        permissive_high_conf = JudgeResult(verdict=Verdict.PASS, flagged_rules=(), confidence=0.95)
        verdict, rules_fired, tier_used, _ = resolve_verdict(t1, permissive_high_conf)
        self.assertNotEqual(verdict, Verdict.PASS)
        self.assertEqual(verdict, Verdict.ESCALATE)
        self.assertEqual(tier_used, 2)
        self.assertIn("R001", rules_fired)

        permissive_low_conf = JudgeResult(verdict=Verdict.PASS, flagged_rules=(), confidence=0.50)
        verdict_low, _, tier_low, _ = resolve_verdict(t1, permissive_low_conf)
        self.assertEqual(verdict_low, Verdict.FAIL)
        self.assertEqual(tier_low, 1)

        verdict_err, _, tier_err, _ = resolve_verdict(t1, JudgeResult(verdict=Verdict.ESCALATE, error="timeout"))
        self.assertEqual(verdict_err, Verdict.FAIL)
        self.assertEqual(tier_err, 1)

        clean_t1 = Tier1Result(matches=(), needs_tier2=True)
        contradictory_judge = JudgeResult(verdict=Verdict.PASS, flagged_rules=("R003",))
        verdict2, rules2, _, _ = resolve_verdict(clean_t1, contradictory_judge)
        self.assertNotEqual(verdict2, Verdict.PASS)
        self.assertEqual(verdict2, Verdict.FAIL)
        self.assertIn("R003", rules2)

    async def test_verdict_strict_validation_and_clearable_rules(self) -> None:
        clean_t1 = Tier1Result(matches=(), needs_tier2=True)

        v_unk, _, _, _ = resolve_verdict(clean_t1, JudgeResult(verdict=Verdict.FAIL, flagged_rules=("R999",)))
        self.assertEqual(v_unk, Verdict.ESCALATE)

        v_bad, _, _, _ = resolve_verdict(clean_t1, JudgeResult(verdict="MAYBE"))  # type: ignore[arg-type]
        self.assertEqual(v_bad, Verdict.ESCALATE)

        v_ev, _, _, _ = resolve_verdict(
            clean_t1,
            JudgeResult(
                verdict=Verdict.FAIL,
                flagged_rules=("R004",),
                evidence_spans=(EvidenceSpan("R009", "regulators"),),
            ),
        )
        self.assertEqual(v_ev, Verdict.ESCALATE)

        v_mal1, _, _, _ = resolve_verdict(clean_t1, {"verdict": "PASS"})  # type: ignore[arg-type]
        self.assertEqual(v_mal1, Verdict.ESCALATE)
        v_mal2, _, _, _ = resolve_verdict(
            clean_t1,
            JudgeResult(verdict=Verdict.PASS, flagged_rules="R004"),  # type: ignore[arg-type]
        )
        self.assertEqual(v_mal2, Verdict.ESCALATE)

        r2 = RULES["R002"]
        r2_t1 = Tier1Result(
            matches=(RuleMatch(r2.rule_id, r2.name, r2.severity, r2.hard_block, "no_mandatory_disclosure"),),
            needs_tier2=True,
        )
        v_r2, rules_r2, _, _ = resolve_verdict(r2_t1, JudgeResult(verdict=Verdict.PASS, flagged_rules=()))
        self.assertEqual(v_r2, Verdict.FAIL)
        self.assertIn("R002", rules_r2)

        r4 = RULES["R004"]
        r4_t1 = Tier1Result(
            matches=(RuleMatch(r4.rule_id, r4.name, r4.severity, r4.hard_block, "guaranteed"),),
            needs_tier2=True,
        )
        v_r4, rules_r4, _, _ = resolve_verdict(r4_t1, JudgeResult(verdict=Verdict.PASS, flagged_rules=()))
        self.assertEqual(v_r4, Verdict.PASS)
        self.assertEqual(rules_r4, ())

    async def test_judge_timeout_or_failure_yields_escalate(self) -> None:
        transcript = CallTranscript(
            call_id="call-timeout-1",
            turns=(
                Turn("agent", "Hello, this call is recorded for quality assurance."),
                Turn("customer", "What is my balance?"),
            ),
        )
        t1 = audit_tier1(transcript, sample_rate=1.0)

        timeout_judge = MockJudge(timeout_call_ids={"call-timeout-1"})
        j_res_timeout = await evaluate_with_timeout(timeout_judge, transcript, t1, timeout_sec=0.02)
        verdict_t, _, _, _ = resolve_verdict(t1, j_res_timeout)
        self.assertEqual(verdict_t, Verdict.ESCALATE)

        fail_judge = MockJudge(fail_call_ids={"call-timeout-1"})
        j_res_fail = await evaluate_with_timeout(fail_judge, transcript, t1, timeout_sec=0.1)
        verdict_f, _, _, _ = resolve_verdict(t1, j_res_fail)
        self.assertEqual(verdict_f, Verdict.ESCALATE)


class TestPipelineInvariants(unittest.IsolatedAsyncioTestCase):
    async def test_replay_is_idempotent(self) -> None:
        calls = generate_calls(40, seed=101, violation_rate=0.3)
        transcripts = [c.transcript for c in calls]
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(storage=storage, workers=4, queue_size=8, batch_size=10)
            first = await pipeline.process(transcripts)
            second = await pipeline.process(transcripts)
            self.assertEqual(len(first), len(transcripts))
            self.assertEqual(storage.count(), len(transcripts))
            self.assertEqual(
                [(r.call_id, r.verdict, r.rules_fired) for r in first],
                [(r.call_id, r.verdict, r.rules_fired) for r in second],
            )
        finally:
            storage.close()

    async def test_no_drop_or_double_count_under_backpressure(self) -> None:
        calls = generate_calls(250, seed=202, violation_rate=0.2)
        transcripts = [c.transcript for c in calls] + [calls[0].transcript, calls[10].transcript]
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(
                storage=storage,
                judge=MockJudge(simulated_delay_sec=0.002),
                workers=4,
                queue_size=3,
                batch_size=7,
            )
            records = await pipeline.process(transcripts)
            self.assertEqual(len(records), 250)
            self.assertEqual(storage.count(), 250)
            self.assertEqual({r.call_id for r in records}, {c.transcript.call_id for c in calls})
        finally:
            storage.close()

    async def test_crashed_worker_call_is_retried_not_lost(self) -> None:
        calls = generate_calls(30, seed=303, violation_rate=0.2)
        transcripts = [c.transcript for c in calls]
        target_id = transcripts[12].call_id
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(storage=storage, workers=3, queue_size=4, batch_size=5, max_retries=2)
            original_audit_one = pipeline._audit_one
            crashed_once = False

            async def flaky_audit_one(transcript: object) -> object:
                nonlocal crashed_once
                await asyncio.sleep(0)
                if getattr(transcript, "call_id", None) == target_id and not crashed_once:
                    crashed_once = True
                    raise RuntimeError("Simulated worker crash")
                return await original_audit_one(transcript)

            with patch.object(pipeline, "_audit_one", side_effect=flaky_audit_one):
                records = await pipeline.process(transcripts)

            self.assertTrue(crashed_once)
            self.assertEqual(len(records), 30)
            self.assertEqual(storage.count(), 30)
            self.assertIsNotNone(storage.get_record(target_id))
        finally:
            storage.close()

    async def test_duplicate_identical_processed_once_and_conflict_escalates_without_overwrite(self) -> None:
        call_a = CallTranscript(
            call_id="dup-1",
            turns=(
                Turn("agent", "This call is recorded for quality."),
                Turn("customer", "My date of birth is verified."),
                Turn("agent", "Your current balance is $100."),
            ),
        )
        call_a_conflict = CallTranscript(
            call_id="dup-1",
            turns=(
                Turn("agent", "This call is recorded for quality."),
                Turn("agent", "Your SSN is 123-45-6789."),
            ),
        )
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(storage=storage, workers=4, queue_size=8, batch_size=5, sample_rate=1.0)
            first_batch = await pipeline.process([call_a, call_a])
            self.assertEqual(len(first_batch), 1)
            self.assertEqual(pipeline.judge_calls, 1)
            self.assertEqual(storage.count(), 1)
            self.assertEqual(storage.get_record("dup-1").verdict, Verdict.PASS)  # type: ignore[union-attr]

            replay_batch = await pipeline.process([call_a])
            self.assertEqual(len(replay_batch), 1)
            self.assertEqual(pipeline.judge_calls, 1)
            self.assertEqual(storage.count(), 1)

            conflict_batch = await pipeline.process([call_a_conflict])
            self.assertEqual(storage.count(), 1)
            self.assertEqual(storage.get_record("dup-1").verdict, Verdict.PASS)  # type: ignore[union-attr]
            self.assertEqual(conflict_batch[0].verdict, Verdict.ESCALATE)
            self.assertIn("conflict", (conflict_batch[0].error or "").lower())
            conflicts = storage.get_conflicts("dup-1")
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0].verdict, Verdict.ESCALATE)
        finally:
            storage.close()

    async def test_exhausted_worker_retries_preserve_error_and_fields(self) -> None:
        calls = generate_calls(10, seed=404, violation_rate=0.0)
        transcripts = [c.transcript for c in calls]
        target_id = transcripts[3].call_id
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(storage=storage, workers=2, queue_size=4, batch_size=5, max_retries=1)
            original_audit_one = pipeline._audit_one

            async def always_crash(transcript: object) -> object:
                if getattr(transcript, "call_id", None) == target_id:
                    raise ValueError("persistent_worker_boom")
                return await original_audit_one(transcript)

            with patch.object(pipeline, "_audit_one", side_effect=always_crash):
                records = await pipeline.process(transcripts)

            self.assertEqual(len(records), 10)
            self.assertEqual(storage.count(), 10)
            failed = storage.get_record(target_id)
            self.assertIsNotNone(failed)
            assert failed is not None
            self.assertEqual(failed.verdict, Verdict.ESCALATE)
            self.assertIn("persistent_worker_boom", failed.error or "")
            self.assertTrue(failed.timestamp)
            self.assertTrue(failed.payload_hash)
        finally:
            storage.close()

    async def test_concurrent_judge_calls_and_persisted_rows_exact(self) -> None:
        calls = generate_calls(400, seed=606, violation_rate=0.0)
        storage = AuditStorage(":memory:")
        try:
            pipeline = AuditPipeline(
                storage=storage,
                judge=MockJudge(simulated_delay_sec=0.001),
                workers=16,
                queue_size=8,
                batch_size=32,
                sample_rate=1.0,
            )
            records = await pipeline.process([c.transcript for c in calls])
            self.assertEqual(len(records), 400)
            self.assertEqual(storage.count(), 400)
            self.assertEqual(pipeline.judge_calls, 400)
        finally:
            storage.close()


if __name__ == "__main__":
    unittest.main()
