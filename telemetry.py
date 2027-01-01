"""Fire-and-forget JSONL telemetry emitter for Atlas (zero blocking, never raises)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

DEFAULT_EVENTS_PATH = os.path.expanduser("~/.cache/agy/atlas_events.jsonl")
MAX_BYTES = 2 * 1024 * 1024


def emit(
    node: str,
    status: str,
    *,
    trace_id: str = "",
    conv_id: str = "",
    parent: str = "",
    model: str = "",
    label: str = "",
    snippet: str = "",
    meta: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
) -> None:
    """Atomically append one JSONL event (<4KB) to the Atlas telemetry log."""
    if os.getenv("ATLAS_TELEMETRY", "1") == "0":
        return
    try:
        events_path = path or os.getenv("ATLAS_EVENTS_PATH") or DEFAULT_EVENTS_PATH
        directory = os.path.dirname(events_path)
        if directory:
            os.makedirs(directory, mode=0o700, exist_ok=True)
        try:
            if os.path.getsize(events_path) > MAX_BYTES:
                os.replace(events_path, events_path + ".1")
        except OSError:
            pass
        rec = {
            "v": 1,
            "ts": round(time.time(), 3),
            "pid": os.getpid(),
            "trace_id": trace_id or "",
            "conv_id": conv_id or "",
            "node": node,
            "parent": parent or "",
            "status": status,
            "model": model or "",
            "label": label or "",
            "snippet": (snippet or "").replace("\n", " ").strip()[:180],
            "meta": meta or {},
        }
        line = (json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:
        pass
