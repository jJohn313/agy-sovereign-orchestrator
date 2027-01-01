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
        os.chmod(self.key_file, 0o600)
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
        self.assertEqual(chain[0], "qwen/qwen3-coder")

    def test_dynamic_plan_infers_signals_and_honors_exclude(self):
        signals = ng.detect_change_signals(["src/Panel.qml", "src/exec_guard.py"], "check performance")
        self.assertTrue(signals["ui"])
        self.assertTrue(signals["security"])
        self.assertTrue(signals["perf"])

        neg_signals = ng.detect_change_signals(["daemon.py"], "audit daemon (no UI)")
        self.assertFalse(neg_signals["ui"])

        # Fallback planner (Ornith returns None) uses live catalog + excludes ui/vision
        plan = ng.build_plan(
            prompt="audit orchestrator",
            repo=str(self.root),
            files=["daemon.py", "Panel.qml"],
            exclude=["ui", "vision"],
            ornith_chat_fn=lambda s, u: None,
        )
        self.assertEqual(plan["planner"], "deterministic_fallback")
        tiers = {w["tier"] for w in plan["workers"]}
        self.assertNotIn("ui", tiers)
        self.assertNotIn("vision", tiers)
        self.assertGreaterEqual(len(plan["workers"]), 4)

        # Ornith planner strips hallucinated skills & keeps valid live skills
        def fake_ornith(sys_p, user_p):
            return json.dumps({
                "workers": [
                    {"id": "sec", "label": "Security", "tier": "security", "skills": ["security-and-hardening", "fake-skill"], "prompt": "Audit"},
                    {"id": "ui", "label": "UI", "tier": "ui", "skills": ["taste-skill"], "prompt": "UI"},
                ]
            })

        o_plan = ng.build_plan(
            prompt="audit",
            repo=str(self.root),
            files=["daemon.py"],
            exclude=["ui"],
            ornith_chat_fn=fake_ornith,
        )
        self.assertEqual(o_plan["planner"], "ornith+backfill")
        self.assertGreaterEqual(len(o_plan["workers"]), 4)
        self.assertEqual(o_plan["workers"][0]["skills"], ["security-and-hardening"])
        self.assertNotIn("ui", {w["tier"] for w in o_plan["workers"]})

    def test_run_plan_map_reduce_and_all_fail_fallback(self):
        calls = []

        def fake_open(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            calls.append(payload["model"])
            sys_txt = payload["messages"][0]["content"]
            if "engineering reducer" in sys_txt:
                return _FakeHTTPResponse({"model": "reducer-m", "choices": [{"message": {"content": "MERGED DIGEST"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}})
            return _FakeHTTPResponse({"model": payload["model"], "choices": [{"message": {"content": "Finding X"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}})

        client = ng.NanoGPTClient(key_file=self.key_file, state_file=self.state_file, opener=fake_open)
        plan = {
            "planner": "test",
            "workers": [
                {"id": "w1", "label": "W1", "tier": "review", "skills": ["code-review-and-quality"], "prompt": "check bugs"},
                {"id": "w2", "label": "W2", "tier": "security", "skills": ["security-and-hardening"], "prompt": "check sec"},
            ],
        }
        out_dir = self.root / "out"
        res = ng.run_plan(plan, client, str(self.root), out_dir=out_dir)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["workers_ok"], 2)
        self.assertEqual(res["digest"]["content"], "MERGED DIGEST")
        self.assertTrue((out_dir / "plan.json").is_file())
        self.assertTrue((out_dir / "worker_w1.md").is_file())
        self.assertTrue((out_dir / "digest.md").is_file())

        # All workers failing returns parent_orchestrator fallback
        def fail_open(req, timeout=None):
            raise urllib.error.URLError("offline")

        fail_client = ng.NanoGPTClient(key_file=self.key_file, state_file=self.root / "s2.json", opener=fail_open)
        fail_res = ng.run_plan(plan, fail_client, str(self.root))
        self.assertEqual(fail_res["status"], "unavailable")
        self.assertEqual(fail_res["fallback"], "parent_orchestrator")

    def test_hardening_key_mode_and_repo_containment(self):
        self.assertGreaterEqual(ng.MAX_INPUT_CHARS, 400_000)

        insecure = self.root / "bad.env"
        insecure.write_text("NANOGPT_API_KEY=sk-secret\n", encoding="utf-8")
        os.chmod(insecure, 0o644)
        with self.assertRaises(PermissionError):
            ng.load_api_key(insecure)

        c = ng.NanoGPTClient(key_file=insecure, state_file=self.state_file)
        st = c.status()
        self.assertEqual(st["status"], "insecure_key")
        res = c.chat("sys", "hi", ["model-a"])
        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["fallback"], "parent_orchestrator")

        repo_dir = self.root / "repo"
        repo_dir.mkdir()
        secret_file = self.root / "outside.txt"
        secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")
        ctx_blocked = ng.collect_context("check", str(repo_dir), files=[str(secret_file)])
        self.assertNotIn("TOP_SECRET_VALUE", ctx_blocked)
        ctx_allowed = ng.collect_context("check", str(repo_dir), files=[str(secret_file)], allow_outside_repo=True)
        self.assertIn("TOP_SECRET_VALUE", ctx_allowed)

    def test_collect_context_folds_logs_and_truncates(self):
        log_file = self.root / "pytest.log"
        lines = [f"ok line {i}" for i in range(120)] + ["FAILED test_foo - AssertionError", "end line"]
        log_file.write_text("\n".join(lines), encoding="utf-8")
        ctx = ng.collect_context("Check failure", str(self.root), logs=[str(log_file)], max_chars=2000)
        self.assertIn("Folded", ctx)
        self.assertIn("FAILED test_foo", ctx)

    def test_headless_remap_tier_rule_and_repo_scan(self):
        # Remap browser-testing-with-devtools -> taste-skill for headless text workers
        sanitized = ng._sanitize_workers(
            [{"id": "ui", "label": "UI", "tier": "ui", "skills": ["browser-testing-with-devtools"], "prompt": "Audit UI"}],
            available_skills={"taste-skill", "frontend-ui-engineering"},
            excluded=set(),
            max_workers=4,
        )
        self.assertEqual(sanitized[0]["skills"], ["taste-skill"])

        # Signals detect refactor + missing features
        sig = ng.detect_change_signals(["bills_pain001.py"], "refactor bloat and list missing features")
        self.assertTrue(sig["refine"])
        self.assertTrue(sig["features"])

        # Shallow repo scan discovers source files when repo is clean/non-git
        scan_repo = self.root / "clean_repo"
        scan_repo.mkdir()
        (scan_repo / "bills_pain001.py").write_text("x = 1\n", encoding="utf-8")
        (scan_repo / ".venv").mkdir()
        (scan_repo / ".venv" / "ignored.py").write_text("y = 2\n", encoding="utf-8")
        found = ng.list_changed_files(str(scan_repo))
        self.assertIn("bills_pain001.py", found)
        self.assertFalse(any(".venv" in f for f in found))


if __name__ == "__main__":
    unittest.main()
