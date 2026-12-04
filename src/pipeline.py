from __future__ import annotations

import asyncio
from collections.abc import Iterable
from datetime import datetime, timezone
import hashlib
import time
import zlib

from src.models import AuditRecord, CallTranscript, Turn, Verdict
from src.storage import AuditStorage
from src.tier1 import audit_tier1
from src.tier2 import Judge, MockJudge, evaluate_with_timeout
from src.verdict import resolve_verdict


def _safe_call_id(transcript: object) -> str:
    cid = getattr(transcript, "call_id", None)
    if isinstance(cid, str) and cid:
        return cid
    digest = zlib.crc32(repr(transcript).encode("utf-8", errors="replace"))
    return f"malformed-{digest:08x}"


def _payload_hash(transcript: object) -> str:
    h = hashlib.blake2b(digest_size=16)
    if isinstance(transcript, CallTranscript) and isinstance(getattr(transcript, "turns", None), (tuple, list)):
        for turn in transcript.turns:
            if isinstance(turn, Turn) and isinstance(turn.speaker, str) and isinstance(turn.text, str):
                h.update(turn.speaker.encode("utf-8", errors="replace"))
                h.update(b"\x00")
                h.update(turn.text.encode("utf-8", errors="replace"))
                h.update(b"\x01")
            else:
                h.update(repr(turn).encode("utf-8", errors="replace"))
                h.update(b"\x02")
    else:
        h.update(repr(transcript).encode("utf-8", errors="replace"))
    return h.hexdigest()


class AuditPipeline:
    """Bounded-queue async audit pipeline with backpressure, batching, idempotency, and retry."""

    def __init__(
        self,
        storage: AuditStorage,
        judge: Judge | None = None,
        workers: int = 8,
        queue_size: int = 256,
        batch_size: int = 250,
        sample_rate: float = 0.05,
        judge_timeout_sec: float = 0.25,
        max_retries: int = 2,
        enable_tier2: bool = True,
    ) -> None:
        self.storage = storage
        self.judge: Judge = judge if judge is not None else MockJudge()
        self.workers = max(1, workers)
        self.queue_size = max(1, queue_size)
        self.batch_size = max(1, batch_size)
        self.sample_rate = sample_rate
        self.judge_timeout_sec = judge_timeout_sec
        self.max_retries = max(0, max_retries)
        self.enable_tier2 = enable_tier2
        # Incremented solely on the single asyncio event-loop thread between awaits.
        self.judge_calls = 0

    async def _audit_one(self, transcript: object) -> AuditRecord:
        start = time.perf_counter()
        call_id = _safe_call_id(transcript)
        p_hash = _payload_hash(transcript)
        tier1 = audit_tier1(transcript, sample_rate=self.sample_rate)
        judge_result = None
        if self.enable_tier2 and tier1.needs_tier2:
            self.judge_calls += 1
            judge_result = await evaluate_with_timeout(
                self.judge,
                transcript,
                tier1,
                timeout_sec=self.judge_timeout_sec,
            )
        verdict, rules_fired, tier_used, evidence_spans = resolve_verdict(tier1, judge_result)
        latency_ms = (time.perf_counter() - start) * 1000.0
        ts = datetime.now(timezone.utc).isoformat()
        err = judge_result.error if judge_result is not None else None
        return AuditRecord(
            call_id=call_id,
            rules_fired=rules_fired,
            verdict=verdict,
            tier=tier_used,
            timestamp=ts,
            evidence_spans=evidence_spans,
            latency_ms=latency_ms,
            payload_hash=p_hash,
            error=err,
        )

    async def process(self, transcripts: Iterable[CallTranscript | object]) -> list[AuditRecord]:
        """Process all transcripts through the bounded worker pool and persist idempotent verdicts."""
        input_queue: asyncio.Queue[object] = asyncio.Queue(maxsize=self.queue_size)
        sentinel = object()
        results: dict[str, AuditRecord] = {}
        admitted_hashes: dict[str, str] = {}
        ordered_ids: list[str] = []
        conflict_records: list[AuditRecord] = []
        batch_buffer: list[AuditRecord] = []
        in_flight: dict[str, tuple[object, int, float]] = {}
        worker_seq = 0

        def _record_result(record: AuditRecord, persist: bool = True) -> None:
            results[record.call_id] = record
            if persist:
                batch_buffer.append(record)
                if len(batch_buffer) >= self.batch_size:
                    self.storage.upsert_batch(batch_buffer)
                    batch_buffer.clear()

        async def _worker(
            worker_name: str,
            initial_job: tuple[object, int, float] | None = None,
        ) -> None:
            job = initial_job
            while True:
                if job is None:
                    item = await input_queue.get()
                    if item is sentinel:
                        input_queue.task_done()
                        return
                    job = (item, 0, time.perf_counter())
                transcript_obj, attempt, started_at = job
                job = None

                cid = _safe_call_id(transcript_obj)
                p_hash = _payload_hash(transcript_obj)
                if attempt == 0:
                    known_hash = admitted_hashes.get(cid)
                    from_storage = False
                    if known_hash is None:
                        known_hash = self.storage.get_payload_hash(cid)
                        from_storage = known_hash is not None
                    if known_hash is not None:
                        if known_hash == p_hash:
                            if from_storage and cid not in results:
                                existing = self.storage.get_record(cid)
                                if existing is not None:
                                    ordered_ids.append(cid)
                                    _record_result(existing, persist=False)
                        else:
                            conflict = AuditRecord(
                                call_id=cid,
                                rules_fired=(),
                                verdict=Verdict.ESCALATE,
                                tier=2,
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                evidence_spans=(),
                                latency_ms=(time.perf_counter() - started_at) * 1000.0,
                                payload_hash=p_hash,
                                error="duplicate_call_id_conflict:payload_mismatch",
                            )
                            self.storage.record_conflict(conflict)
                            conflict_records.append(conflict)
                        input_queue.task_done()
                        continue
                    admitted_hashes[cid] = p_hash
                    ordered_ids.append(cid)

                in_flight[worker_name] = (transcript_obj, attempt, started_at)
                record = await self._audit_one(transcript_obj)
                in_flight.pop(worker_name, None)
                _record_result(record, persist=True)
                input_queue.task_done()

        def _spawn(initial_job: tuple[object, int, float] | None = None) -> asyncio.Task[None]:
            nonlocal worker_seq
            worker_seq += 1
            name = f"worker-{worker_seq}"
            return asyncio.create_task(_worker(name, initial_job), name=name)

        async def _produce() -> None:
            for item in transcripts:
                await input_queue.put(item)
            for _ in range(self.workers):
                await input_queue.put(sentinel)

        active_tasks: set[asyncio.Task[None]] = {_spawn() for _ in range(self.workers)}
        producer_task = asyncio.create_task(_produce(), name="producer")

        pending: set[asyncio.Task[None]] = set(active_tasks) | {producer_task}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task is producer_task:
                    exc = task.exception()
                    if exc is not None:
                        for w in active_tasks:
                            w.cancel()
                        await asyncio.gather(*active_tasks, return_exceptions=True)
                        raise exc
                    continue

                active_tasks.discard(task)
                exc = task.exception()
                if exc is not None:
                    err_text = f"{type(exc).__name__}: {exc}"
                    crashed = in_flight.pop(task.get_name(), None)
                    if crashed is not None:
                        item_obj, attempt, started_at = crashed
                        if attempt < self.max_retries:
                            replacement = _spawn((item_obj, attempt + 1, started_at))
                        else:
                            fallback = AuditRecord(
                                call_id=_safe_call_id(item_obj),
                                rules_fired=(),
                                verdict=Verdict.ESCALATE,
                                tier=2,
                                timestamp=datetime.now(timezone.utc).isoformat(),
                                evidence_spans=(),
                                latency_ms=(time.perf_counter() - started_at) * 1000.0,
                                payload_hash=_payload_hash(item_obj),
                                error=f"retries_exhausted:{err_text}",
                            )
                            _record_result(fallback, persist=True)
                            input_queue.task_done()
                            replacement = _spawn(None)
                    else:
                        replacement = _spawn(None)
                    active_tasks.add(replacement)
                    pending.add(replacement)

        if batch_buffer:
            self.storage.upsert_batch(batch_buffer)
            batch_buffer.clear()

        return [results[cid] for cid in ordered_ids] + conflict_records
