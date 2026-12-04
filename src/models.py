from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    text: str


@dataclass(frozen=True, slots=True)
class CallTranscript:
    call_id: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True, slots=True)
class RuleDefinition:
    rule_id: str
    name: str
    severity: str
    hard_block: bool


@dataclass(frozen=True, slots=True)
class RuleMatch:
    rule_id: str
    name: str
    severity: str
    hard_block: bool
    evidence: str


@dataclass(frozen=True, slots=True)
class Tier1Result:
    matches: tuple[RuleMatch, ...]
    needs_tier2: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    rule_id: str
    span: str


@dataclass(frozen=True, slots=True)
class JudgeResult:
    verdict: Verdict
    flagged_rules: tuple[str, ...] = ()
    evidence_spans: tuple[EvidenceSpan, ...] = ()
    confidence: float = 1.0
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AuditRecord:
    call_id: str
    rules_fired: tuple[str, ...]
    verdict: Verdict
    tier: int
    timestamp: str
    evidence_spans: tuple[EvidenceSpan, ...] = ()
    latency_ms: float = 0.0
    payload_hash: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class GeneratedCall:
    transcript: CallTranscript
    expected_violations: tuple[str, ...]
    is_held_out: bool = False


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    dataset_name: str
    total_calls: int
    elapsed_sec: float
    throughput_cps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    confusion: ConfusionMatrix
    verdict_counts: dict[str, int] = field(default_factory=dict)
    judge_calls: int = 0
