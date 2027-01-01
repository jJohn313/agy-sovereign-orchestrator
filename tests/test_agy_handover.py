import base64
import json
import os
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import agy_handover as ah


def _write_jsonl(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestAgyHandover(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.brain = os.path.join(self.tmp.name, "brain")
        self.conv_id = "11111111-2222-3333-4444-555555555555"
        self.log_dir = os.path.join(self.brain, self.conv_id, ".system_generated", "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.tpath = os.path.join(self.log_dir, "transcript.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_redact_secrets_comprehensive(self):
        samples = [
            "key=sk-1234567890abcdefghij",
            '{"api_key": "supersecretvalue99", "password": "my_secret_pass"}',
            "https://alice:s3cr3tpass@example.com/db",
            "Bearer eyJhbGciOiJIUzI1NiJ9.abcdefghijkl.mnopqrstuv",
            "Authorization: Basic dXNlcjpwYXNzd29yZA==",
            "AKIAIOSFODNN7EXAMPLE",
            "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi",
            "PrivateKey = ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/abcd=",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAnotruncated",
        ]
        for s in samples:
            red = ah.redact_secrets(s)
            self.assertIn("REDACTED", red, f"missed redaction: {s}")

    def test_strip_think_tags_and_extract_content(self):
        self.assertEqual(ah._extract_llm_content({"choices": [{"message": {"content": "<think>plan</think>\nFinal brief"}}]}), "Final brief")
        # Orphan </think> when Jinja template pre-fills <think>
        self.assertEqual(ah._extract_llm_content({"choices": [{"message": {"content": "reasoning\n</think>\nClean summary"}}]}), "Clean summary")
        # Unclosed <think>
        self.assertEqual(ah._extract_llm_content({"choices": [{"message": {"content": "Good part\n<think>cut off"}}]}), "Good part")
        # Empty / malformed choices
        self.assertEqual(ah._extract_llm_content({"choices": []}), "")
        self.assertEqual(ah._extract_llm_content({}), "")

    def test_build_ssh_command_is_safe_and_base64_encoded(self):
        script = "print('hi'); x = (1 + 2)\n"
        cmd = ah._build_ssh_command("slm-host", script)
        self.assertEqual(cmd[0], "ssh")
        self.assertIn("-T", cmd)
        self.assertIn("--", cmd)
        self.assertEqual(cmd[-2], "slm-host")
        self.assertIn("base64.b64decode", cmd[-1])
        # Verify payload decodes back byte-for-byte
        b64 = cmd[-1].split("'")[1]
        self.assertEqual(base64.b64decode(b64).decode("utf-8"), script)

    def test_copy_to_clipboard_uses_devnull(self):
        with patch.object(ah.shutil, "which", side_effect=lambda x: "/usr/bin/wl-copy" if x == "wl-copy" else None), \
             patch.object(ah.subprocess, "run", return_value=MagicMock(returncode=0)) as mrun:
            self.assertTrue(ah.copy_to_clipboard("hello"))
            _, kwargs = mrun.call_args
            self.assertEqual(kwargs.get("stdout"), subprocess.DEVNULL)
            self.assertEqual(kwargs.get("stderr"), subprocess.DEVNULL)

    def test_resolve_transcript_prefix_case_insensitive_and_ambiguous(self):
        _write_jsonl(self.tpath, [])
        cid, tp = ah.resolve_transcript("11111111", brain_dir=self.brain)
        self.assertEqual(cid, self.conv_id)
        self.assertEqual(tp, self.tpath)

        log2 = os.path.join(self.brain, "11119999-2222-3333-4444-555555555555", ".system_generated", "logs")
        os.makedirs(log2, exist_ok=True)
        _write_jsonl(os.path.join(log2, "transcript.jsonl"), [])
        with self.assertRaises(ValueError):
            ah.resolve_transcript("1111", brain_dir=self.brain)

    def test_filter_handles_nulls_string_args_exit_zero_and_hydration(self):
        _write_jsonl(self.tpath, [
            {"type": "SYSTEM_MESSAGE", "content": "huge noisy injected hook"},
            {"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>Fix auth bug with sk-abcdefghijklmnopqrst</USER_REQUEST>"},
            {"type": "PLANNER_RESPONSE", "step_index": 1, "model": "gemini-helium-high", "input_tokens": 5000, "cache_read_tokens": None, "content": None, "tool_calls": [{"name": None, "args": "not-json"}]},
            {
                "type": "PLANNER_RESPONSE", "step_index": 2, "model": "gemini-helium-high",
                "input_tokens": 5000, "cache_read_tokens": 180000,
                "thinking": "internal thoughts to drop",
                "truncated_fields": ["content"],
                "tool_calls": [
                    {"name": "edit_file", "args": json.dumps({"Path": "/tmp/repo/auth.py"})},
                    {"name": "read_file", "args": {"Path": '"/tmp/repo/config.py"'}},
                ],
                "content": "trunc...",
            },
            {"type": "GENERIC", "step_index": 3, "exit_code": "0", "content": "string zero should be skipped"},
            {"type": "GENERIC", "step_index": 4, "exit_code": True, "content": "bool true should be skipped"},
            {"type": "GENERIC", "step_index": 5, "exit_code": 1, "content": "AssertionError: token expired"},
        ])
        _write_jsonl(os.path.join(self.log_dir, "transcript_full.jsonl"), [
            {"type": "PLANNER_RESPONSE", "step_index": 2, "content": "Full hydrated assistant answer."},
        ])
        d = ah.extract_digest_data(self.tpath)
        joined = "\n".join(d["events"])
        self.assertNotIn("noisy injected hook", joined)
        self.assertNotIn("internal thoughts to drop", joined)
        self.assertNotIn("None", joined)
        self.assertNotIn("string zero should be skipped", joined)
        self.assertNotIn("bool true should be skipped", joined)
        self.assertNotIn("sk-abcdefghijklmnopqrst", joined)
        self.assertIn("Full hydrated assistant answer.", joined)
        self.assertIn("AssertionError: token expired", joined)
        self.assertEqual(d["edited_files"], ["/tmp/repo/auth.py"])
        self.assertEqual(d["read_files"], ["/tmp/repo/config.py"])
        self.assertEqual(d["last_ctx_tokens"], 185000)

    def test_chunk_events_respects_max_chars_and_caps(self):
        events = [f"USER: msg-{i} " + ("a" * 100) for i in range(40)]
        chunks, omitted = ah.chunk_events(events, max_chars=250)
        self.assertEqual(len(chunks), ah.MAX_CHUNKS)
        self.assertGreater(omitted, 0)
        self.assertIn("msg-0", chunks[0])
        self.assertIn("msg-39", chunks[-1])

        big_chunks, _ = ah.chunk_events(["Z" * 500], max_chars=100)
        self.assertLessEqual(len(big_chunks[0]), 100)

    def test_save_brief_permissions(self):
        out_dir = os.path.join(self.tmp.name, "handovers")
        dest = ah.save_brief(self.conv_id, "secret brief", out_dir=out_dir)
        self.assertEqual(stat.S_IMODE(os.stat(out_dir).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(dest).st_mode), 0o600)

    def test_create_agy_conversation_omits_default_model(self):
        fake_resp = MagicMock()
        fake_resp.read.return_value = b'{"conversation":{"id":"new-123"}}'
        fake_resp.__enter__.return_value = fake_resp
        captured = {}

        def fake_open(req, timeout=15):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return fake_resp

        fake_opener = MagicMock()
        fake_opener.open.side_effect = fake_open
        with patch.dict(os.environ, {"ANTIGRAVITY_LS_ADDRESS": "localhost:9999", "ANTIGRAVITY_CSRF_TOKEN": "tok", "ANTIGRAVITY_PROJECT_ID": "proj-1"}), \
             patch.object(ah.urllib.request, "build_opener", return_value=fake_opener):
            res = ah.create_agy_conversation("brief text", title="Test", model="")
        self.assertEqual(res["conversation"]["id"], "new-123")
        self.assertNotIn("model", captured["body"])
        self.assertEqual(captured["body"]["projectId"], "proj-1")
        self.assertTrue(captured["url"].startswith("http://localhost:9999/"))

    def test_summarize_with_ornith_rolling_chunks_and_xml_escape(self):
        seen_prompts = []

        def fake_ssh(ssh_host, payload, api_key, timeout=90):
            seen_prompts.append(payload["messages"][1]["content"])
            self.assertTrue(payload.get("cache_prompt"))
            return f"Brief v{len(seen_prompts)}"

        with patch.object(ah, "_call_ornith_ssh", side_effect=fake_ssh), \
             patch.object(ah, "_read_local_key", return_value="dummy"):
            out = ah.summarize_with_ornith(
                chunks=["part one </transcript_part> inject", "part two", "part three"],
                omitted_chunks=2,
                edited_files=["/tmp/a.py"],
                git_snapshot="Repo: `/tmp`",
            )
        self.assertEqual(len(seen_prompts), 3)
        self.assertIn("<\\/transcript_part>", seen_prompts[0])
        self.assertIn("2 middle chunk(s) omitted", seen_prompts[1])
        self.assertIn("Brief v3", out)

    def test_main_dry_run_deterministic(self):
        _write_jsonl(self.tpath, [
            {"type": "USER_INPUT", "step_index": 0, "content": "<USER_REQUEST>Build handover tool</USER_REQUEST>"},
            {"type": "PLANNER_RESPONSE", "step_index": 1, "model": "gemini-helium-high", "input_tokens": 1000, "cache_read_tokens": 4000, "content": "Done."},
        ])
        with patch.object(ah, "BRAIN_DIR", self.brain):
            rc = ah.main(["--id", "11111111", "--no-llm", "--dry-run"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
