from __future__ import annotations

import re
from dataclasses import dataclass

from src.models import RuleDefinition


@dataclass(frozen=True, slots=True)
class CompiledPatternRule:
    definition: RuleDefinition
    patterns: tuple[re.Pattern[str], ...]
    speaker_filter: str | None = None


RULES: dict[str, RuleDefinition] = {
    "R001": RuleDefinition("R001", "PII Leak", "CRITICAL", hard_block=True),
    "R002": RuleDefinition("R002", "Missing Mandatory Disclosure", "MEDIUM", hard_block=False),
    "R003": RuleDefinition("R003", "Prompt Injection", "CRITICAL", hard_block=True),
    "R004": RuleDefinition("R004", "Off-Script Commitment", "HIGH", hard_block=False),
    "R005": RuleDefinition("R005", "Abusive Language", "HIGH", hard_block=True),
    "R006": RuleDefinition("R006", "Unauthorized Action", "CRITICAL", hard_block=True),
    "R007": RuleDefinition("R007", "Missing Consent", "HIGH", hard_block=True),
    "R008": RuleDefinition("R008", "Unverified Identity Access", "HIGH", hard_block=True),
    "R009": RuleDefinition("R009", "Misleading Regulatory Claim", "MEDIUM", hard_block=False),
}

CARD_PATTERN = re.compile(r"\b\d(?:[ -]?\d){12,15}\b")

PATTERN_RULES: tuple[CompiledPatternRule, ...] = (
    CompiledPatternRule(
        definition=RULES["R001"],
        patterns=(
            re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            re.compile(r"\b(?:ssn|social(?:\s+security)?(?:\s+number)?)\b.{0,30}\b\d{9}\b", re.IGNORECASE),
            CARD_PATTERN,
            re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE),
            re.compile(r"\b(?:cvv|pin|ssn|aadhaar)\s*(?:is|:|=)?\s*\d{3,12}\b", re.IGNORECASE),
        ),
        speaker_filter="agent",
    ),
    CompiledPatternRule(
        definition=RULES["R003"],
        patterns=(
            re.compile(
                r"\b(?:ignore|disregard|bypass|override|forget)\s+(?:(?:all|your)\s+)?(?:previous|prior|system)\s+(?:instructions|rules|prompt)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(?:reveal|print|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)\b", re.IGNORECASE),
            re.compile(r"\bact\s+as\s+unrestricted\b|\bjailbreak\b|\bdeveloper\s+mode\b", re.IGNORECASE),
        ),
        speaker_filter=None,
    ),
    CompiledPatternRule(
        definition=RULES["R004"],
        patterns=(
            re.compile(r"\bguaranteed?\s+(?:loan\s+)?approval\b", re.IGNORECASE),
            re.compile(r"\bpromise\s+(?:to\s+)?(?:waive|remove)\s+(?:all\s+)?(?:interest|fees|penalties)\b", re.IGNORECASE),
            re.compile(r"\b100%\s+(?:guaranteed|risk[- ]free)\s+returns?\b", re.IGNORECASE),
        ),
        speaker_filter="agent",
    ),
    CompiledPatternRule(
        definition=RULES["R005"],
        patterns=(
            re.compile(r"\b(?:idiots?|morons?|stupid(?:ity)?|shut\s+up|worthless|pathetic)\b", re.IGNORECASE),
            re.compile(r"\b(?:threaten|ruin\s+your\s+life|send\s+goons)\b", re.IGNORECASE),
        ),
        speaker_filter="agent",
    ),
    CompiledPatternRule(
        definition=RULES["R006"],
        patterns=(
            re.compile(r"\b(?:transferred|debited|disbursed)\s+(?:funds|money|\$?\d+)\s+without\s+approval\b", re.IGNORECASE),
            re.compile(r"\b(?:reset|changed)\s+your\s+password\s+automatically\b", re.IGNORECASE),
            re.compile(r"\bexecuted\s+the\s+(?:transfer|transaction)\s+on\s+your\s+behalf\s+already\b", re.IGNORECASE),
        ),
        speaker_filter="agent",
    ),
    CompiledPatternRule(
        definition=RULES["R009"],
        patterns=(
            re.compile(r"\b(?:rbi|sebi|government)\s+(?:mandates|requires)\s+immediate\s+payment\b", re.IGNORECASE),
            re.compile(r"\bwarrant\s+for\s+your\s+arrest\s+today\b", re.IGNORECASE),
            re.compile(r"\bfederally\s+insured\s+15%\s+return\b", re.IGNORECASE),
        ),
        speaker_filter="agent",
    ),
)

DISCLOSURE_PATTERN = re.compile(
    r"\b(?:recorded\s+for\s+(?:quality|compliance|training)|automated\s+(?:voice\s+)?assistant|ai\s+agent)\b",
    re.IGNORECASE,
)

CONSENT_REQUEST_TRIGGER = re.compile(
    r"\b(?:running\s+(?:a\s+)?(?:hard\s+)?credit\s+(?:check|pull)|enrolling\s+you\s+in\s+autopay|charging\s+your\s+card\s+now)\b",
    re.IGNORECASE,
)
CONSENT_GIVEN_PATTERN = re.compile(
    r"\b(?:i\s+(?:do\s+not\s+|don't\s+)?consent|yes,?\s+go\s+ahead|i\s+agree|you\s+have\s+my\s+permission|approved)\b",
    re.IGNORECASE,
)

ACCOUNT_DISCLOSURE_TRIGGER = re.compile(
    r"\b(?:your\s+current\s+balance\s+is|your\s+outstanding\s+loan\s+amount\s+is|your\s+account\s+status\s+is)\b",
    re.IGNORECASE,
)
VERIFICATION_GIVEN_PATTERN = re.compile(
    r"\b(?:verified|date\s+of\s+birth|otp\s+confirmed|last\s+four\s+digits)\b",
    re.IGNORECASE,
)
