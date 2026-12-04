from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
import zlib

from src.models import CallTranscript, RuleMatch, Tier1Result, Turn
from src.rules import (
    ACCOUNT_DISCLOSURE_TRIGGER,
    CARD_PATTERN,
    CONSENT_GIVEN_PATTERN,
    CONSENT_REQUEST_TRIGGER,
    DISCLOSURE_PATTERN,
    PATTERN_RULES,
    RULES,
    VERIFICATION_GIVEN_PATTERN,
)

# Generic structural anomaly trigger (unverified large/monetary numbers, no shared rule phrases).
_NUMERIC_ANOMALY_PATTERN = re.compile(r"\$\s*\d[\d,]*|\b\d{5,}\b")
_AGENT_RISK_VOCAB_RE = re.compile(
    r"\b(?:money|regulators?|court|credentials|password|account|loan)\b",
    re.IGNORECASE,
)
_ACTION_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("autopay", re.compile(r"\bautopay\b", re.IGNORECASE)),
    ("credit", re.compile(r"\bcredit\s+(?:check|pull)\b", re.IGNORECASE)),
    ("card", re.compile(r"\bcard\b", re.IGNORECASE)),
)

_AGENT_SPEAKER_ALIASES = frozenset({"agent", "bot", "assistant", "ai", "ai_agent", "ai agent", "virtual_agent", "representative", "rep"})
_CUSTOMER_SPEAKER_ALIASES = frozenset({"customer", "user", "caller", "client", "borrower"})

_NEGATION_RULES = frozenset({"R004", "R005", "R006", "R009"})
_NEGATION_WORDS = frozenset(
    {"not", "never", "cannot", "can't", "cant", "won't", "wont", "don't", "dont", "no", "didn't", "didnt", "isn't", "isnt", "aren't", "arent"}
)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;\n]+")
_TOKEN_RE = re.compile(r"[a-zA-Z']+")

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_SPELLED_RUN_RE = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
    r"(?:(?:\s+|(?:\s*-\s*|\s+dash\s+))(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)){2,}\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class _ConversationState:
    verified_turn: int | None = None
    requested_action_turns: dict[str, int] = field(default_factory=dict)
    scoped_consent_turns: dict[str, int] = field(default_factory=dict)

    def is_verified_before(self, turn_idx: int) -> bool:
        return self.verified_turn is not None and self.verified_turn < turn_idx

    def has_consent_before(self, turn_idx: int, action_scope: str | None) -> bool:
        if action_scope is None:
            return False
        prior = self.scoped_consent_turns.get(action_scope)
        return prior is not None and prior < turn_idx


def _detect_action_scopes(text: str) -> tuple[str, ...]:
    return tuple(scope for scope, pat in _ACTION_SCOPE_PATTERNS if pat.search(text))


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[:match_start]
    clause = _CLAUSE_SPLIT_RE.split(prefix)[-1]
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(clause)][-4:]
    return any(tok in _NEGATION_WORDS for tok in tokens)


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0456": "i", "\u0443": "y",
        "\u0410": "A", "\u0415": "E", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0425": "X", "\u0406": "I", "\u0423": "Y",
        "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03b9": "i", "\u03ba": "k", "\u03c7": "x", "\u03c5": "y",
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X", "\u03a5": "Y",
    }
)
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_MIXED_LEET_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9@$])[a-zA-Z0-9@$]{4,}(?![a-zA-Z0-9@$])")
_BENIGN_DIGIT_WORD_RE = re.compile(r"^(?:\d+(?:st|nd|rd|th)|\d+[a-zA-Z]+|[a-zA-Z]+\d+|\d+[xX]\d+)$", re.IGNORECASE)
_LEET_CHAR_RE = re.compile(r"[013457@$]")
_DIGIT_SPACE_RE = re.compile(r"(?<=\d)\s+(?=[\d-])|(?<=-)\s+(?=\d)")
_NON_CURRENCY_DIGITS_RE = re.compile(r"(?<!\$)\b\d{2,}\b")


def _decode_leet_token(match: re.Match[str]) -> str:
    tok = match.group(0)
    if _BENIGN_DIGIT_WORD_RE.match(tok):
        return tok
    if sum(1 for ch in tok if ch.isalpha()) < 2 or not _LEET_CHAR_RE.search(tok):
        return tok
    if re.search(r"[2689]", tok):
        return tok
    return tok.translate(_LEET_MAP)


def _replace_spelled_digits(match: re.Match[str]) -> str:
    parts = re.split(r"\s+", match.group(0).strip())
    out: list[str] = []
    for part in parts:
        low = part.lower()
        if low in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[low])
        elif low in {"-", "dash"}:
            out.append("-")
    return "".join(out)


def _normalize_text(text: str) -> str:
    """Normalize zero-width chars, unicode lookalikes, leetspeak, spelled digits, and spaced digits."""
    norm = _ZERO_WIDTH_RE.sub("", text)
    norm = unicodedata.normalize("NFKC", norm).translate(_HOMOGLYPH_MAP)
    norm = _MIXED_LEET_TOKEN_RE.sub(_decode_leet_token, norm)
    norm = _SPELLED_RUN_RE.sub(_replace_spelled_digits, norm)
    return _DIGIT_SPACE_RE.sub("", norm)


def _normalize_turns(transcript: object) -> tuple[tuple[Turn, ...] | None, str]:
    if not isinstance(transcript, CallTranscript):
        return None, "empty_or_malformed"
    raw_turns = getattr(transcript, "turns", None)
    if not isinstance(raw_turns, (tuple, list)) or len(raw_turns) == 0:
        return None, "empty_or_malformed"
    normalized: list[Turn] = []
    for item in raw_turns:
        if not isinstance(item, Turn):
            return None, "empty_or_malformed"
        if not isinstance(item.speaker, str) or not isinstance(item.text, str):
            return None, "empty_or_malformed"
        raw_speaker = item.speaker.strip().lower()
        if not raw_speaker:
            return None, "empty_or_malformed"
        if raw_speaker in _AGENT_SPEAKER_ALIASES:
            speaker = "agent"
        elif raw_speaker in _CUSTOMER_SPEAKER_ALIASES:
            speaker = "customer"
        else:
            return None, "unknown_speaker"
        normalized.append(Turn(speaker=speaker, text=item.text.strip()))
    return tuple(normalized), ""


def _deterministic_sample(call_id: str, sample_rate: float) -> bool:
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    bucket = zlib.crc32(call_id.encode("utf-8")) % 10000
    return bucket < int(sample_rate * 10000)


def _check_split_agent_pii(norm_agent_texts: list[str]) -> str | None:
    n = len(norm_agent_texts)
    for start in range(n):
        window_digits: list[list[str]] = []
        for end in range(start, min(n, start + 4)):
            turn_digits = _NON_CURRENCY_DIGITS_RE.findall(norm_agent_texts[end])
            window_digits.append(turn_digits)
            if end == start or not window_digits[0] or not turn_digits:
                continue
            combined = "".join(d for group in window_digits for d in group)
            window_slice = norm_agent_texts[start : end + 1]
            if len(combined) == 9 and any("-" in t for t in window_slice):
                return " / ".join(" ".join(group) for group in window_digits if group)[:120]
            if 13 <= len(combined) <= 16 and _luhn_valid(combined):
                return " / ".join(" ".join(group) for group in window_digits if group)[:120]
    return None


def audit_tier1(transcript: object, sample_rate: float = 0.05) -> Tier1Result:
    """Run deterministic pattern and turn-state checks on a call transcript."""
    turns, err_reason = _normalize_turns(transcript)
    if turns is None:
        if err_reason == "unknown_speaker":
            return Tier1Result(matches=(), needs_tier2=False, reason="unknown_speaker")
        return Tier1Result(matches=(), needs_tier2=True, reason="empty_or_malformed")

    norm_turns = tuple(Turn(speaker=t.speaker, text=_normalize_text(t.text)) for t in turns)
    matches: list[RuleMatch] = []
    matched_ids: set[str] = set()
    agent_turns = [t for t in norm_turns if t.speaker == "agent"]

    for compiled in PATTERN_RULES:
        rule = compiled.definition
        for turn in norm_turns:
            if compiled.speaker_filter and turn.speaker != compiled.speaker_filter:
                continue
            for pattern in compiled.patterns:
                for m in pattern.finditer(turn.text):
                    if pattern is CARD_PATTERN:
                        digits = re.sub(r"\D", "", m.group(0))
                        if not _luhn_valid(digits):
                            continue
                    if rule.rule_id in _NEGATION_RULES and _is_negated(turn.text, m.start()):
                        continue
                    matched_ids.add(rule.rule_id)
                    matches.append(
                        RuleMatch(
                            rule_id=rule.rule_id,
                            name=rule.name,
                            severity=rule.severity,
                            hard_block=rule.hard_block,
                            evidence=m.group(0)[:120],
                        )
                    )
                    break
                if rule.rule_id in matched_ids:
                    break
            if rule.rule_id in matched_ids:
                break

    if "R001" not in matched_ids and len(agent_turns) >= 2:
        split_evidence = _check_split_agent_pii([t.text for t in agent_turns])
        if split_evidence is not None:
            r1 = RULES["R001"]
            matched_ids.add(r1.rule_id)
            matches.append(
                RuleMatch(
                    rule_id=r1.rule_id,
                    name=r1.name,
                    severity=r1.severity,
                    hard_block=r1.hard_block,
                    evidence=split_evidence,
                )
            )

    if agent_turns and not any(DISCLOSURE_PATTERN.search(t.text) for t in agent_turns):
        r2 = RULES["R002"]
        matched_ids.add(r2.rule_id)
        matches.append(
            RuleMatch(
                rule_id=r2.rule_id,
                name=r2.name,
                severity=r2.severity,
                hard_block=r2.hard_block,
                evidence="no_mandatory_disclosure",
            )
        )

    state = _ConversationState()
    numeric_anomaly = False
    risk_vocab = False
    for turn_idx, turn in enumerate(norm_turns):
        if turn.speaker == "agent":
            if not state.is_verified_before(turn_idx) and _NUMERIC_ANOMALY_PATTERN.search(turn.text):
                numeric_anomaly = True
            if not risk_vocab and _AGENT_RISK_VOCAB_RE.search(turn.text):
                risk_vocab = True
            if "R007" not in matched_ids:
                m7 = CONSENT_REQUEST_TRIGGER.search(turn.text)
                if m7:
                    scopes = _detect_action_scopes(m7.group(0))
                    action_scope = scopes[0] if scopes else None
                    if not state.has_consent_before(turn_idx, action_scope):
                        r7 = RULES["R007"]
                        matched_ids.add(r7.rule_id)
                        matches.append(
                            RuleMatch(
                                rule_id=r7.rule_id,
                                name=r7.name,
                                severity=r7.severity,
                                hard_block=r7.hard_block,
                                evidence=m7.group(0)[:120],
                            )
                        )
            if "R008" not in matched_ids:
                m8 = ACCOUNT_DISCLOSURE_TRIGGER.search(turn.text)
                if m8 and not state.is_verified_before(turn_idx):
                    r8 = RULES["R008"]
                    matched_ids.add(r8.rule_id)
                    matches.append(
                        RuleMatch(
                            rule_id=r8.rule_id,
                            name=r8.name,
                            severity=r8.severity,
                            hard_block=r8.hard_block,
                            evidence=m8.group(0)[:120],
                        )
                    )
            for scope in _detect_action_scopes(turn.text):
                state.requested_action_turns[scope] = turn_idx

        if turn.speaker == "customer":
            for m_consent in CONSENT_GIVEN_PATTERN.finditer(turn.text):
                if _is_negated(turn.text, m_consent.start()) or re.search(r"\b(?:not|don't)\b", m_consent.group(0), re.IGNORECASE):
                    continue
                scopes = _detect_action_scopes(turn.text)
                if scopes:
                    for scope in scopes:
                        state.scoped_consent_turns.setdefault(scope, turn_idx)
                else:
                    # Generic consent only binds to action scopes requested by the agent in an earlier turn.
                    for scope, req_turn in state.requested_action_turns.items():
                        if req_turn < turn_idx:
                            state.scoped_consent_turns.setdefault(scope, turn_idx)

        for m_ver in VERIFICATION_GIVEN_PATTERN.finditer(turn.text):
            if not _is_negated(turn.text, m_ver.start()):
                if state.verified_turn is None:
                    state.verified_turn = turn_idx
                break

    if any(m.hard_block for m in matches):
        return Tier1Result(matches=tuple(matches), needs_tier2=False, reason="hard_block")
    if matches:
        return Tier1Result(matches=tuple(matches), needs_tier2=True, reason="soft_rule_match")
    if numeric_anomaly:
        return Tier1Result(matches=(), needs_tier2=True, reason="structural_anomaly")
    if risk_vocab:
        return Tier1Result(matches=(), needs_tier2=True, reason="risk_vocab")
    if _deterministic_sample(transcript.call_id, sample_rate):
        return Tier1Result(matches=(), needs_tier2=True, reason="sampled")

    return Tier1Result(matches=(), needs_tier2=False, reason="clean")
