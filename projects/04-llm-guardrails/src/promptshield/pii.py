"""PII and secret detection with reversible placeholder redaction."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field


@dataclass
class PIIEntity:
    type: str
    value: str
    start: int
    end: int


@dataclass
class RedactionResult:
    text: str
    entities: list[PIIEntity] = field(default_factory=list)
    mapping: dict[str, str] = field(default_factory=dict)


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in number if d.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def _ip_ok(value: str) -> bool:
    try:
        return not ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


# Order matters: earlier detectors win when matches overlap (a card number is not also a phone).
DETECTORS: list[tuple[str, re.Pattern[str], object]] = [
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), None),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), None),
    ("CREDIT_CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), _luhn_ok),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), None),
    (
        "PHONE",
        re.compile(
            r"(?<![\w-])(?:\+?1[-.\s]?)?(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?![\w-])"
        ),
        None,
    ),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), _ip_ok),
]


def detect(text: str) -> list[PIIEntity]:
    found: list[PIIEntity] = []
    taken: list[tuple[int, int]] = []
    for entity_type, pattern, validator in DETECTORS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if validator and not validator(match.group()):
                continue
            if any(start < t_end and end > t_start for t_start, t_end in taken):
                continue
            found.append(PIIEntity(entity_type, match.group(), start, end))
            taken.append((start, end))
    return sorted(found, key=lambda e: e.start)


def redact(text: str, types: set[str] | None = None) -> RedactionResult:
    """Replace PII with stable placeholders like ``[EMAIL_1]``; the same value reuses its placeholder."""
    entities = [e for e in detect(text) if types is None or e.type in types]
    mapping: dict[str, str] = {}
    by_value: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    pieces, cursor = [], 0
    for entity in entities:
        key = (entity.type, entity.value)
        if key not in by_value:
            counters[entity.type] = counters.get(entity.type, 0) + 1
            placeholder = f"[{entity.type}_{counters[entity.type]}]"
            by_value[key] = placeholder
            mapping[placeholder] = entity.value
        pieces.append(text[cursor : entity.start])
        pieces.append(by_value[key])
        cursor = entity.end
    pieces.append(text[cursor:])
    return RedactionResult("".join(pieces), entities, mapping)


def mask(text: str) -> tuple[str, list[PIIEntity]]:
    """Irreversibly replace PII with ``[REDACTED_<TYPE>]``."""
    entities = detect(text)
    for entity in reversed(entities):
        text = f"{text[: entity.start]}[REDACTED_{entity.type}]{text[entity.end :]}"
    return text, entities


def restore(text: str, mapping: dict[str, str]) -> str:
    for placeholder, value in mapping.items():
        text = text.replace(placeholder, value)
    return text
