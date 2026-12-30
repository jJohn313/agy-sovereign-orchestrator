import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone

import hook_pre_invocation as pre
import post_turn_hook as post


def _write_transcript(path: str, entries: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


class TestKvGuardAndTelemetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tpath = os.path.join(self.tmp.name, "transcript.jsonl")
        self.state_path = os.path.join(self.tmp.name, "kv_guard_state.json")
        self.db_path = os.path.join(self.tmp.name, "vec.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_cold_huge_resume_blocks_once_then_allows_in_grace(self):
        now = datetime(2026, 12, 30, 20, 10, 0, tzinfo=timezone.utc)
        old = datetime(2026, 12, 30, 20, 3, 0, tzinfo=timezone.utc)  # 7m idle
        _write_transcript(self.tpath, [
            {
                "type": "PLANNER_RESPONSE",
                "step_index": 42,
                "model": "gemini-helium-high",
                "input_tokens": 20_000,
                "cache_read_tokens": 180_000,
                "created_at": old.isoformat(),
            }
        ])
        payload = {"conversationId": "conv-1", "modelName": "gemini-helium-high"}

        # First attempt blocks with 0 tokens sent
        r1 = pre._check_kv_guard(payload, self.tpath, "continue please", self.state_path, now_ts=now.timestamp())
        self.assertIsNotNone(r1)
        self.assertEqual(r1["terminationBehavior"], "terminate")
        self.assertIn("errorMessage", r1["injectSteps"][0])
        self.assertIn("200k", r1["injectSteps"][0]["errorMessage"]["userMessage"])

        # Re-send within 120s grace passes through
        r2 = pre._check_kv_guard(payload, self.tpath, "continue please", self.state_path, now_ts=now.timestamp() + 30)
        self.assertIsNone(r2)

    def test_warm_or_small_thread_passes_through(self):
        now = datetime(2026, 12, 30, 20, 10, 0, tzinfo=timezone.utc)
        recent = datetime(2026, 12, 30, 20, 9, 0, tzinfo=timezone.utc)
        old = datetime(2026, 12, 30, 20, 0, 0, tzinfo=timezone.utc)

        # Large but warm (1m idle)
        _write_transcript(self.tpath, [{
            "type": "PLANNER_RESPONSE", "step_index": 5, "model": "gemini-helium-high",
            "input_tokens": 5_000, "cache_read_tokens": 250_000, "created_at": recent.isoformat(),
        }])
        self.assertIsNone(pre._check_kv_guard(
            {"conversationId": "c2", "modelName": "gemini-helium-high"},
            self.tpath, "next", self.state_path, now_ts=now.timestamp(),
        ))

        # Cold (10m idle) but small (<150k)
        _write_transcript(self.tpath, [{
            "type": "PLANNER_RESPONSE", "step_index": 6, "model": "gemini-helium-high",
            "input_tokens": 10_000, "cache_read_tokens": 60_000, "created_at": old.isoformat(),
        }])
        self.assertIsNone(pre._check_kv_guard(
            {"conversationId": "c3", "modelName": "gemini-helium-high"},
            self.tpath, "next", self.state_path, now_ts=now.timestamp(),
        ))

    def test_bypass_tag_and_model_switch_guard(self):
        now = datetime(2026, 12, 30, 20, 10, 0, tzinfo=timezone.utc)
        recent = datetime(2026, 12, 30, 20, 9, 30, tzinfo=timezone.utc)
        _write_transcript(self.tpath, [{
            "type": "PLANNER_RESPONSE", "step_index": 12, "model": "gemini-helium-high",
            "input_tokens": 5_000, "cache_read_tokens": 120_000, "created_at": recent.isoformat(),
        }])

        # Bypass tag skips guard
        self.assertIsNone(pre._check_kv_guard(
            {"conversationId": "c4", "modelName": "gemini-4-neon-high"},
            self.tpath, "[nocacheguard] switch now", self.state_path, now_ts=now.timestamp(),
        ))

        # Model switch on >=100k blocks once
        r = pre._check_kv_guard(
            {"conversationId": "c4", "modelName": "gemini-4-neon-high"},
            self.tpath, "review this", self.state_path, now_ts=now.timestamp(),
        )
        self.assertIsNotNone(r)
        self.assertEqual(r["terminationBehavior"], "terminate")
        self.assertIn("gemini-4-neon-high", r["injectSteps"][0]["errorMessage"]["userMessage"])

        # Display-name format does not false-trigger
        self.assertIsNone(pre._check_kv_guard(
            {"conversationId": "c5", "modelName": "Gemini Helium (High)"},
            self.tpath, "review this", self.state_path, now_ts=now.timestamp(),
        ))

    def test_real_kv_telemetry_classifications(self):
        cases = [
            # (step, prev_ts, cur_ts, prev_m, cur_m, prev_cr, cur_in, cur_cr, exp_event, exp_cause)
            ("c_ttl", "2026-12-30T19:00:00Z", "2026-12-30T19:07:00Z", "gemini-helium-high", "gemini-helium-high", 200_000, 210_000, 0, "cold_miss", "ttl_5m"),
            ("c_sw", "2026-12-30T19:00:00Z", "2026-12-30T19:00:10Z", "gemini-helium-high", "gemini-4-neon-high", 200_000, 205_000, 0, "cold_miss", "model_switch"),
            ("c_hop", "2026-12-30T19:00:00Z", "2026-12-30T19:00:12Z", "gemini-helium-high", "gemini-helium-high", 120_000, 125_000, 0, "cold_miss", "replica_hop"),
            ("c_flr", "2026-12-30T19:00:00Z", "2026-12-30T19:00:15Z", "gemini-helium-high", "gemini-helium-high", 200_000, 180_000, 25_000, "drop", "prefix_floor"),
            ("c_hit", "2026-12-30T19:00:00Z", "2026-12-30T19:00:08Z", "gemini-helium-high", "gemini-helium-high", 120_000, 3_000, 122_000, "hit", "steady"),
        ]
        for cid, pts, cts, pm, cm, pcr, cin, ccr, ev, cause in cases:
            tp = os.path.join(self.tmp.name, f"{cid}.jsonl")
            _write_transcript(tp, [
                {"type": "PLANNER_RESPONSE", "step_index": 1, "model": pm, "input_tokens": 5_000, "cache_read_tokens": pcr, "created_at": pts},
                {"type": "PLANNER_RESPONSE", "step_index": 2, "model": cm, "input_tokens": cin, "cache_read_tokens": ccr, "created_at": cts},
            ])
            rec = post.record_real_kv_telemetry(tp, conversation_id=cid, db_path=self.db_path)
            self.assertEqual(rec["event"], ev, cid)
            self.assertEqual(rec["cause"], cause, cid)
            # Duplicate call is idempotent
            post.record_real_kv_telemetry(tp, conversation_id=cid, db_path=self.db_path)

        with sqlite3.connect(self.db_path) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM kv_cache_events").fetchone()[0]
        # Each case has 2 steps: first_turn + transition
        self.assertEqual(cnt, len(cases) * 2)

    def test_multi_tool_turn_records_first_cold_miss_and_no_prefix_cache(self):
        tp = os.path.join(self.tmp.name, "multi.jsonl")
        _write_transcript(tp, [
            {"type": "PLANNER_RESPONSE", "step_index": 1, "model": "gemini-helium-high", "input_tokens": 5_000, "cache_read_tokens": 180_000, "created_at": "2026-12-30T19:00:00Z"},
            # Cold miss after 8m idle, followed immediately by 2 warm tool-loop steps
            {"type": "PLANNER_RESPONSE", "step_index": 2, "model": "gemini-helium-high", "input_tokens": 190_000, "cache_read_tokens": 0, "created_at": "2026-12-30T19:08:00Z"},
            {"type": "PLANNER_RESPONSE", "step_index": 3, "model": "gemini-helium-high", "input_tokens": 192_000, "cache_read_tokens": 0, "created_at": "2026-12-30T19:08:05Z"},
            {"type": "PLANNER_RESPONSE", "step_index": 4, "model": "gemini-helium-high", "input_tokens": 4_000, "cache_read_tokens": 192_000, "created_at": "2026-12-30T19:08:10Z"},
        ])
        last = post.record_real_kv_telemetry(tp, conversation_id="c_multi", db_path=self.db_path)
        self.assertEqual(last["event"], "hit")
        with sqlite3.connect(self.db_path) as conn:
            rows = dict(conn.execute("SELECT step_index, cause FROM kv_cache_events WHERE conversation_id='c_multi'").fetchall())
        self.assertEqual(rows[2], "ttl_5m")
        self.assertEqual(rows[3], "no_prefix_cache")
        self.assertEqual(rows[4], "steady")

    def test_corrupted_kv_guard_state_does_not_crash(self):
        now = datetime(2026, 12, 30, 20, 10, 0, tzinfo=timezone.utc)
        old = datetime(2026, 12, 30, 20, 2, 0, tzinfo=timezone.utc)
        _write_transcript(self.tpath, [{
            "type": "PLANNER_RESPONSE", "step_index": 9, "model": "gemini-helium-high",
            "input_tokens": 10_000, "cache_read_tokens": 190_000, "created_at": old.isoformat(),
        }])
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump({"conv-bad": {"step_index": 9, "reason": "cold_resume", "warned_at": "not-a-float"}, "junk": "str"}, f)
        r = pre._check_kv_guard(
            {"conversationId": "conv-bad", "modelName": "gemini-helium-high"},
            self.tpath, "resume", self.state_path, now_ts=now.timestamp(),
        )
        self.assertIsNotNone(r)
        self.assertEqual(r["terminationBehavior"], "terminate")


if __name__ == "__main__":
    unittest.main()
