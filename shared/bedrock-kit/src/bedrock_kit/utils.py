"""Helpers for parsing structured content out of LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?P<lang>[a-zA-Z0-9_-]*)\s*\n(?P<body>.*?)```", re.DOTALL)


def extract_code_block(text: str, language: str | None = None) -> str | None:
    """Return the first fenced code block, preferring one tagged with ``language``."""
    blocks = [(m.group("lang").lower(), m.group("body").strip()) for m in _FENCE.finditer(text)]
    if language:
        for lang, body in blocks:
            if lang == language.lower():
                return body
    return blocks[0][1] if blocks else None


def extract_json(text: str) -> Any:
    """Parse the first JSON object or array in ``text``, tolerating code fences and prose."""
    candidate = extract_code_block(text, "json") or text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = candidate.find(opener), candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON found in model output: {text[:200]!r}")
