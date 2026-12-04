from __future__ import annotations

from src.models import EvidenceSpan, JudgeResult, Tier1Result, Verdict
from src.rules import RULES

_CLEARABLE_SOFT_RULES = frozenset({"R004", "R009"})


def _is_valid_judge_result(judge_result: object) -> bool:
    if not isinstance(judge_result, JudgeResult):
        return False
    if not isinstance(judge_result.verdict, Verdict):
        return False
    if judge_result.error is not None and not isinstance(judge_result.error, str):
        return False
    if isinstance(judge_result.confidence, bool) or not isinstance(judge_result.confidence, (int, float)):
        return False
    if not isinstance(judge_result.flagged_rules, (tuple, list)):
        return False
    flagged_set: set[str] = set()
    for rid in judge_result.flagged_rules:
        if not isinstance(rid, str) or rid not in RULES:
            return False
        flagged_set.add(rid)
    if not isinstance(judge_result.evidence_spans, (tuple, list)):
        return False
    for ev in judge_result.evidence_spans:
        if not isinstance(ev, EvidenceSpan):
            return False
        if not isinstance(ev.rule_id, str) or not isinstance(ev.span, str):
            return False
        if ev.rule_id not in RULES or ev.rule_id not in flagged_set:
            return False
    return True


def resolve_verdict(
    tier1: Tier1Result,
    judge_result: JudgeResult | None,
) -> tuple[Verdict, tuple[str, ...], int, tuple[EvidenceSpan, ...]]:
    """Resolve final verdict with Tier 1 hard-block precedence and strict JudgeResult validation."""
    tier1_spans = {m.rule_id: m.evidence for m in tier1.matches}
    tier1_rules = tuple(sorted(tier1_spans.keys()))
    tier1_evidence = tuple(EvidenceSpan(rid, tier1_spans[rid]) for rid in tier1_rules)

    # 1. Any Tier 1 hard-block match gives FAIL, or ESCALATE if a valid judge disagrees with high confidence.
    if any(m.hard_block for m in tier1.matches):
        if (
            judge_result is not None
            and _is_valid_judge_result(judge_result)
            and judge_result.error is None
            and judge_result.verdict == Verdict.PASS
            and judge_result.confidence >= 0.90
            and not any(RULES[r].hard_block for r in judge_result.flagged_rules)
        ):
            return Verdict.ESCALATE, tier1_rules, 2, tier1_evidence
        return Verdict.FAIL, tier1_rules, 1, tier1_evidence

    if tier1.reason == "unknown_speaker":
        return Verdict.ESCALATE, tier1_rules, 1, tier1_evidence

    if judge_result is None:
        if tier1_rules:
            return Verdict.FAIL, tier1_rules, 1, tier1_evidence
        return Verdict.PASS, (), 1, ()

    # 2. Judge error, timeout, or malformed JudgeResult gives ESCALATE.
    if not _is_valid_judge_result(judge_result) or judge_result.error is not None:
        return Verdict.ESCALATE, tier1_rules, 2, tier1_evidence

    # 3. Judge may clear only semantic soft rules R004 and R009; never R002 or hard-block rules.
    flagged_by_judge = set(judge_result.flagged_rules)
    spans_by_rule: dict[str, str] = {}
    for rid, span in tier1_spans.items():
        if rid in _CLEARABLE_SOFT_RULES and rid not in flagged_by_judge:
            continue
        spans_by_rule[rid] = span

    for rid in judge_result.flagged_rules:
        spans_by_rule.setdefault(rid, "")
    for ev in judge_result.evidence_spans:
        spans_by_rule[ev.rule_id] = ev.span

    ordered_rules = tuple(sorted(spans_by_rule.keys()))
    ordered_spans = tuple(EvidenceSpan(rid, spans_by_rule[rid]) for rid in ordered_rules)

    if any(RULES[rid].hard_block for rid in ordered_rules):
        return Verdict.FAIL, ordered_rules, 2, ordered_spans

    if ordered_rules:
        if judge_result.verdict == Verdict.ESCALATE:
            return Verdict.ESCALATE, ordered_rules, 2, ordered_spans
        return Verdict.FAIL, ordered_rules, 2, ordered_spans

    return judge_result.verdict, (), 2, ()
