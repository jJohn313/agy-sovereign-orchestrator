"""Unit tests for fire-and-forget Atlas telemetry emitter."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import telemetry


class TelemetryTests(unittest.TestCase):
    def test_emit_appends_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "atlas_events.jsonl")
            telemetry.emit(
                "ornith",
                "working",
                trace_id="t1",
                conv_id="c1",
                parent="pre_hook",
                model="ornith-1.5-9b",
                label="Gate",
                snippet="hello\nworld",
                meta={"elapsed_ms": 12},
                path=log,
            )
            with open(log, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["v"], 1)
            self.assertEqual(rec["node"], "ornith")
            self.assertEqual(rec["status"], "working")
            self.assertEqual(rec["snippet"], "hello world")
            self.assertEqual(rec["meta"]["elapsed_ms"], 12)
            mode = os.stat(log).st_mode & 0o777
            self.assertEqual(mode, 0o600)

    def test_emit_rotates_on_max_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "atlas_events.jsonl")
            with open(log, "wb") as f:
                f.write(b"x" * (telemetry.MAX_BYTES + 10))
            telemetry.emit("pre_hook", "done", path=log)
            self.assertTrue(os.path.exists(log + ".1"))
            with open(log, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 1)

    def test_emit_respects_disable_env(self):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "atlas_events.jsonl")
            with patch.dict(os.environ, {"ATLAS_TELEMETRY": "0"}):
                telemetry.emit("user", "done", path=log)
            self.assertFalse(os.path.exists(log))

    def test_emit_fails_silently_on_bad_path(self):
        telemetry.emit("user", "done", path="/proc/nonexistent_dir_atlas/events.jsonl")


if __name__ == "__main__":
    unittest.main()
