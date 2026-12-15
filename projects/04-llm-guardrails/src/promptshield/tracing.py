"""Minimal structured tracing: one JSON line per span, grouped by trace id."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.spans: list[dict[str, Any]] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def new_trace(self) -> str:
        return uuid.uuid4().hex[:16]

    @contextmanager
    def span(self, trace_id: str, name: str, **attributes: Any):
        record: dict[str, Any] = {
            "trace_id": trace_id,
            "span": name,
            "start": time.time(),
            **attributes,
        }
        started = time.perf_counter()
        try:
            yield record
        except Exception as err:
            record["error"] = repr(err)
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
            self.spans.append(record)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
