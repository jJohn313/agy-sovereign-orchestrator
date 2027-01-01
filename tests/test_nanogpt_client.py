import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import nanogpt_client as ng


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestNanoGPTClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.key_file = self.root / "nanogpt.env"
        self.state_file = self.root / "nanogpt_state.json"
        self.key_file.write_text("NANOGPT_API_KEY=sk-test-secret-123456\n", encoding="utf-8")
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        os.environ.pop("NANOGPT_API_KEY", None)

    def tearDown(self):
        self._env_patch.stop()
        self.tmp.cleanup()

    def test_missing_key_falls_back_cleanly(self):
        missing = self.root / "missing.env"
        called = []

        def fake_open(*args, **kwargs):
            called.append(True)
            raise AssertionError("network must not be called without key")

        client = ng.NanoGPTClient(key_file=missing, state_file=self.state_file, opener=fake_open)
        res = client.chat("sys", "hi", ["z-ai/glm-5.3-flash"])
        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["fallback"], "parent_orchestrator")
        self.assertEqual(called, [])

    def test_load_skill_strips_frontmatter_and_blocks_traversal(self):
        skills = self.root / "skills"
        (skills / "code-review-and-quality").mkdir(parents=True)
        (skills / "code-review-and-quality" / "SKILL.md").write_text(
            "---\nname: review\ndescription: test\n---\n\nCheck edge cases.", encoding="utf-8"
        )
        name, body = ng.load_skill_prompt("review", skills_dir=skills)
        self.assertEqual(name, "code-review-and-quality")
        self.assertEqual(body, "Check edge cases.")

        bad_name, bad_body = ng.load_skill_prompt("../etc", skills_dir=skills)
        self.assertIsNone(bad_name)
        self.assertEqual(bad_body, "")

    def test_model_fallback_chain_and_secret_redaction_and_no_provider_override(self):
        seen_requests = []

        def fake_open(req, timeout=None):
            seen_requests.append(req)
            body = json.loads(req.data.decode("utf-8"))
            if body["model"] == "model-a":
                raise urllib.error.URLError("timeout")
            return _FakeHTTPResponse(
                {
                    "model": "model-b",
                    "choices": [{"message": {"content": "<think>internal</think>LGTM"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            )

        client = ng.NanoGPTClient(key_file=self.key_file, state_file=self.state_file, opener=fake_open)
        res = client.chat(
            "sys",
            "token sk-1234567890abcdefghijklmnop",
            ["model-a", "model-b"],
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["model"], "model-b")
        self.assertEqual(res["content"], "LGTM")
        self.assertEqual(len(seen_requests), 2)

        # Ensure subscription-breaking headers are never sent
        headers_lower = {k.lower() for k in seen_requests[1].headers.keys()}
        self.assertNotIn("x-provider", headers_lower)
        self.assertNotIn("x-billing-mode", headers_lower)

        sent_payload = json.loads(seen_requests[1].data.decode("utf-8"))
        self.assertFalse(sent_payload["stickyProvider"])
        self.assertNotIn("sk-1234567890abcdefghijklmnop", sent_payload["messages"][1]["content"])

    def test_auth_401_trips_cooldown_and_short_circuits(self):
        calls = 0

        def fake_open(req, timeout=None):
            nonlocal calls
            calls += 1
            raise urllib.error.HTTPError(
                req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad key")
            )

        now = [1000.0]
        client = ng.NanoGPTClient(
            key_file=self.key_file,
            state_file=self.state_file,
            opener=fake_open,
            now_fn=lambda: now[0],
        )
        res1 = client.chat("sys", "hello", ["model-a", "model-b"])
        self.assertEqual(res1["status"], "unavailable")
        self.assertEqual(res1["fallback"], "parent_orchestrator")
        # Must stop on 401 without hammering model-b
        self.assertEqual(calls, 1)

        # Second call within cooldown returns immediately without hitting network
        now[0] = 1050.0
        res2 = client.chat("sys", "hello", ["model-a"])
        self.assertEqual(res2["status"], "unavailable")
        self.assertIn("Circuit breaker", res2["reason"])
        self.assertEqual(calls, 1)

    def test_all_models_fail_returns_fallback_and_cli_soft_fail(self):
        def fake_open(req, timeout=None):
            raise urllib.error.URLError("dns failure")

        client = ng.NanoGPTClient(key_file=self.key_file, state_file=self.state_file, opener=fake_open)
        res = client.chat("sys", "hello", ["model-a", "model-b"])
        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["fallback"], "parent_orchestrator")
        self.assertGreater(client.cooldown_remaining(), 0)

    def test_vision_image_encoding_and_routing(self):
        img = self.root / "shot.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        url, err = ng.encode_image_data_url(img)
        self.assertIsNone(err)
        self.assertTrue(url.startswith("data:image/png;base64,"))

        tier, models = ng.resolve_model_chain(skill_name="taste-skill", has_images=True)
        self.assertEqual(tier, "ui")
        self.assertIn("z-ai/glm-5.3-flash", models)
        self.assertNotIn("z-ai/glm-5.3:thinking", models)

        _, deep_vis = ng.resolve_model_chain(deep=True, has_images=True)
        self.assertNotIn("deepseek/deepseek-v4-pro-0813:thinking", deep_vis)
        self.assertEqual(deep_vis[0], "z-ai/glm-5.4:thinking")

    def test_multi_skill_presets_and_dual_skill_dirs(self):
        s1 = self.root / "skills"
        s2 = self.root / "ponytail"
        (s1 / "code-simplification").mkdir(parents=True)
        (s1 / "code-simplification" / "SKILL.md").write_text("---\nname: simplify\n---\nSimplify.", encoding="utf-8")
        (s2 / "ponytail-audit").mkdir(parents=True)
        (s2 / "ponytail-audit" / "SKILL.md").write_text("---\nname: pa\n---\nAudit bloat.", encoding="utf-8")

        expanded = ng.expand_skill_specs(["refine", "ponytail-audit,security"])
        self.assertEqual(
            expanded,
            [
                "code-simplification",
                "ponytail-audit",
                "ponytail-review",
                "performance-optimization",
                "security-and-hardening",
            ],
        )
        names, loaded = ng.load_skills(["simplify", "ponytail-audit"], skills_dirs=[s1, s2])
        self.assertEqual(names, ["code-simplification", "ponytail-audit"])
        self.assertEqual([n for n, _ in loaded], ["code-simplification", "ponytail-audit"])
        sys_prompt = ng.build_system_prompt(skills=loaded)
        self.assertIn("Apply ALL 2 active skill lenses", sys_prompt)
        self.assertIn("Simplify.", sys_prompt)
        self.assertIn("Audit bloat.", sys_prompt)

        tier, chain = ng.resolve_model_chain(skill_names=["code-simplification", "ponytail-audit"])
        self.assertEqual(tier, "refine")
        self.assertEqual(chain[0], "deepseek/deepseek-v4.1-flash-1214")

    def test_collect_context_folds_logs_and_truncates(self):
        log_file = self.root / "pytest.log"
        lines = [f"ok line {i}" for i in range(120)] + ["FAILED test_foo - AssertionError", "end line"]
        log_file.write_text("\n".join(lines), encoding="utf-8")
        ctx = ng.collect_context("Check failure", str(self.root), logs=[str(log_file)], max_chars=2000)
        self.assertIn("Folded", ctx)
        self.assertIn("FAILED test_foo", ctx)


if __name__ == "__main__":
    unittest.main()
