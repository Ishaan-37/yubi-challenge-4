from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from src.models import AuditRecord, EvidenceSpan, Verdict

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS verdicts (
    call_id TEXT PRIMARY KEY,
    rules_fired TEXT NOT NULL,
    evidence_spans TEXT NOT NULL,
    verdict TEXT NOT NULL,
    tier INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    payload_hash TEXT NOT NULL DEFAULT '',
    error TEXT
);
"""

_CREATE_CONFLICTS_SQL = """
CREATE TABLE IF NOT EXISTS conflicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reason TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
"""

_UPSERT_SQL = """
INSERT INTO verdicts (call_id, rules_fired, evidence_spans, verdict, tier, timestamp, payload_hash, error)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(call_id) DO UPDATE SET
    rules_fired = excluded.rules_fired,
    evidence_spans = excluded.evidence_spans,
    verdict = excluded.verdict,
    tier = excluded.tier,
    timestamp = excluded.timestamp,
    payload_hash = excluded.payload_hash,
    error = excluded.error;
"""


class AuditStorage:
    """SQLite audit store with WAL mode, idempotent upserts, and conflict audit logging."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.execute(_CREATE_CONFLICTS_SQL)
        self._conn.commit()
        self._known_hashes: dict[str, str] = {
            row[0]: row[1]
            for row in self._conn.execute("SELECT call_id, payload_hash FROM verdicts")
        }

    def get_payload_hash(self, call_id: str) -> str | None:
        return self._known_hashes.get(call_id)

    def upsert_batch(self, records: Sequence[AuditRecord]) -> None:
        if not records:
            return
        rows = [
            (
                r.call_id,
                json.dumps(r.rules_fired),
                json.dumps([{"rule_id": e.rule_id, "span": e.span} for e in r.evidence_spans]),
                r.verdict.value,
                r.tier,
                r.timestamp,
                r.payload_hash,
                r.error,
            )
            for r in records
        ]
        with self._conn:
            self._conn.executemany(_UPSERT_SQL, rows)
        for r in records:
            self._known_hashes[r.call_id] = r.payload_hash

    def record_conflict(self, record: AuditRecord) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO conflicts (call_id, verdict, reason, payload_hash, timestamp) VALUES (?, ?, ?, ?, ?)",
                (
                    record.call_id,
                    record.verdict.value,
                    record.error or "duplicate_call_id_conflict",
                    record.payload_hash,
                    record.timestamp,
                ),
            )

    def get_conflicts(self, call_id: str) -> list[AuditRecord]:
        cur = self._conn.execute(
            "SELECT call_id, verdict, reason, payload_hash, timestamp FROM conflicts WHERE call_id = ? ORDER BY id",
            (call_id,),
        )
        return [
            AuditRecord(
                call_id=row[0],
                rules_fired=(),
                verdict=Verdict(row[1]),
                tier=2,
                timestamp=row[4],
                evidence_spans=(),
                latency_ms=0.0,
                payload_hash=row[3],
                error=row[2],
            )
            for row in cur.fetchall()
        ]

    def get_record(self, call_id: str) -> AuditRecord | None:
        cur = self._conn.execute(
            "SELECT call_id, rules_fired, evidence_spans, verdict, tier, timestamp, payload_hash, error "
            "FROM verdicts WHERE call_id = ?",
            (call_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        spans = tuple(EvidenceSpan(item["rule_id"], item["span"]) for item in json.loads(row[2]))
        return AuditRecord(
            call_id=row[0],
            rules_fired=tuple(json.loads(row[1])),
            verdict=Verdict(row[3]),
            tier=int(row[4]),
            timestamp=row[5],
            evidence_spans=spans,
            payload_hash=row[6],
            error=row[7],
        )

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM verdicts")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()
