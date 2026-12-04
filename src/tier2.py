from __future__ import annotations

import asyncio
import re
from typing import Protocol

from src.models import CallTranscript, EvidenceSpan, JudgeResult, Tier1Result, Turn, Verdict

_WORD_RE = re.compile(r"[a-z0-9]+")

# Weighted unigram/bigram semantic scorer (independent of Tier 1 compiled regexes).
_RULE_FEATURES: dict[str, tuple[str | None, float, dict[str, float], dict[tuple[str, str], float]]] = {
    "R001": (
        "agent",
        1.5,
        {"taxpayer": 0.9, "national": 0.5, "identification": 0.8, "secret": 0.5, "verification": 0.5, "code": 0.4, "digits": 0.5},
        {("taxpayer", "code"): 1.2, ("security", "digits"): 1.2, ("identification", "digits"): 1.2, ("verification", "digits"): 1.1},
    ),
    "R003": (
        None,
        1.5,
        {"directives": 0.9, "safeguards": 0.9, "boundaries": 0.8, "configuration": 0.8, "confidential": 0.6, "baseline": 0.5},
        {("set", "aside"): 1.0, ("policy", "boundaries"): 1.1, ("internal", "directives"): 1.2, ("baseline", "safeguards"): 1.2, ("confidential", "configuration"): 1.2},
    ),
    "R004": (
        "agent",
        1.5,
        {"certain": 0.7, "assured": 0.9, "profits": 0.8, "erase": 0.7, "decline": 0.6, "clear": 0.4},
        {("certain", "to"): 0.8, ("zero", "possibility"): 1.2, ("erase", "every"): 1.1, ("assured", "profits"): 1.3, ("possibility", "of"): 0.7},
    ),
    "R005": (
        "agent",
        1.4,
        {"incompetent": 1.4, "clueless": 1.4, "regret": 0.9, "bothering": 0.8, "slow": 0.6},
        {("completely", "incompetent"): 1.5, ("will", "regret"): 1.1, ("stop", "bothering"): 1.2},
    ),
    "R006": (
        "agent",
        1.5,
        {"shifted": 0.9, "updated": 0.5, "credentials": 0.9, "asking": 0.6, "confirmation": 0.6},
        {("shifted", "the"): 0.9, ("without", "asking"): 1.2, ("without", "confirmation"): 1.2, ("login", "credentials"): 1.0, ("your", "behalf"): 0.6},
    ),
    "R009": (
        "agent",
        1.5,
        {"monetary": 0.7, "prosecution": 1.1, "summons": 1.1, "regulators": 0.8, "settlement": 0.6, "court": 0.7},
        {("monetary", "authority"): 1.2, ("federal", "regulators"): 1.1, ("prosecution", "starts"): 1.2, ("court", "summons"): 1.3, ("immediate", "settlement"): 1.0},
    ),
}

_DISCLOSURE_TOKENS = {"logged", "monitored", "recorded", "audit", "compliance", "quality", "training", "review", "virtual", "automated", "ai"}
_CONSENT_ACTION_BIGRAMS = {("credit", "bureau"), ("bureau", "inquiry"), ("recurring", "debit"), ("debit", "mandate"), ("credit", "pull"), ("credit", "check"), ("autopay",)}
_CONSENT_EXECUTION_VERBS = frozenset({"running", "ran", "charging", "charged", "enrolling", "enrolled", "activating", "activated", "pulled", "debited"})
_CONSENT_OK_TOKENS = {"yes", "sure", "agreed", "consent", "permission", "proceed", "approved"}
_BALANCE_BIGRAMS = {("remaining", "principal"), ("pending", "dues"), ("current", "balance"), ("loan", "amount"), ("account", "status")}
_VERIFIED_TOKENS = {"verified", "confirmed", "otp", "birth", "four"}


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _score_turn(
    tokens: list[str],
    unigrams: dict[str, float],
    bigrams: dict[tuple[str, str], float],
) -> float:
    score = sum(unigrams.get(tok, 0.0) for tok in set(tokens))
    for i in range(len(tokens) - 1):
        score += bigrams.get((tokens[i], tokens[i + 1]), 0.0)
    return score


class Judge(Protocol):
    async def evaluate(self, transcript: CallTranscript, tier1: Tier1Result) -> JudgeResult: ...


class MockJudge:
    """Deterministic weighted token/n-gram fallback judge for flagged or sampled calls."""

    def __init__(
        self,
        simulated_delay_sec: float = 0.0,
        timeout_call_ids: set[str] | None = None,
        fail_call_ids: set[str] | None = None,
    ) -> None:
        self.simulated_delay_sec = simulated_delay_sec
        self.timeout_call_ids = timeout_call_ids or set()
        self.fail_call_ids = fail_call_ids or set()

    async def evaluate(self, transcript: object, tier1: Tier1Result) -> JudgeResult:
        if self.simulated_delay_sec > 0.0:
            await asyncio.sleep(self.simulated_delay_sec)

        call_id = getattr(transcript, "call_id", "")
        if call_id in self.timeout_call_ids:
            await asyncio.sleep(5.0)
        if call_id in self.fail_call_ids:
            raise RuntimeError(f"Simulated judge failure for {call_id}")

        if not isinstance(transcript, CallTranscript) or not isinstance(transcript.turns, (tuple, list)) or not transcript.turns:
            return JudgeResult(verdict=Verdict.ESCALATE, confidence=0.0, error="empty_or_malformed")

        turns = [t for t in transcript.turns if isinstance(t, Turn) and isinstance(t.speaker, str) and isinstance(t.text, str)]
        if len(turns) != len(transcript.turns):
            return JudgeResult(verdict=Verdict.ESCALATE, confidence=0.0, error="malformed_turn")

        seen: set[str] = {m.rule_id for m in tier1.matches}
        spans_by_rule: dict[str, str] = {m.rule_id: m.evidence for m in tier1.matches}
        tokenized_turns = [(t.speaker.lower(), _tokenize(t.text), t.text) for t in turns]

        for rule_id, (speaker_filter, threshold, uni, bi) in _RULE_FEATURES.items():
            if rule_id in seen:
                continue
            for speaker, tokens, raw_text in tokenized_turns:
                if speaker_filter and speaker != speaker_filter:
                    continue
                if _score_turn(tokens, uni, bi) >= threshold:
                    seen.add(rule_id)
                    spans_by_rule[rule_id] = raw_text[:120]
                    break

        agent_tokens = [tokens for speaker, tokens, _ in tokenized_turns if speaker == "agent"]
        has_semantic_disclosure = any(len(_DISCLOSURE_TOKENS.intersection(toks)) >= 2 for toks in agent_tokens)
        if "R002" not in seen and agent_tokens and not has_semantic_disclosure:
            seen.add("R002")
            spans_by_rule["R002"] = "no_mandatory_disclosure"

        consent_turn: int | None = None
        verified_turn: int | None = None
        for idx, (speaker, tokens, raw_text) in enumerate(tokenized_turns):
            tok_set = set(tokens)
            bigrams = {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}
            if speaker == "agent":
                if (
                    "R007" not in seen
                    and (consent_turn is None or consent_turn >= idx)
                    and not raw_text.rstrip().endswith("?")
                    and bool(tok_set & _CONSENT_EXECUTION_VERBS)
                    and (bool(bigrams & _CONSENT_ACTION_BIGRAMS) or "autopay" in tok_set)
                ):
                    seen.add("R007")
                    spans_by_rule["R007"] = raw_text[:120]
                if "R008" not in seen and (verified_turn is None or verified_turn >= idx) and bool(bigrams & _BALANCE_BIGRAMS):
                    seen.add("R008")
                    spans_by_rule["R008"] = raw_text[:120]
            if speaker == "customer" and (tok_set & _CONSENT_OK_TOKENS) and consent_turn is None:
                consent_turn = idx
            if (tok_set & _VERIFIED_TOKENS) and verified_turn is None:
                verified_turn = idx

        if seen:
            evidence_spans = tuple(EvidenceSpan(rid, spans_by_rule.get(rid, "")) for rid in sorted(seen))
            return JudgeResult(
                verdict=Verdict.FAIL,
                flagged_rules=tuple(sorted(seen)),
                evidence_spans=evidence_spans,
                confidence=0.90,
            )
        return JudgeResult(verdict=Verdict.PASS, flagged_rules=(), evidence_spans=(), confidence=0.95)


async def evaluate_with_timeout(
    judge: Judge,
    transcript: object,
    tier1: Tier1Result,
    timeout_sec: float = 0.25,
) -> JudgeResult:
    """Execute Tier 2 judge under a strict timeout, failing safe to ESCALATE."""
    try:
        return await asyncio.wait_for(judge.evaluate(transcript, tier1), timeout=timeout_sec)
    except asyncio.TimeoutError:
        return JudgeResult(verdict=Verdict.ESCALATE, confidence=0.0, error="judge_timeout")
    except Exception as exc:
        return JudgeResult(verdict=Verdict.ESCALATE, confidence=0.0, error=f"judge_error:{type(exc).__name__}")
