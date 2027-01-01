"""Regression tests covering verified critical and high-severity audit fixes."""

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from code_indexer import IncrementalGitIndexer
from daemon import DaemonClient, OrchestratorDaemon
from ornith_client import OrnithClient
from exec_tool import ExecTool
from hook_post_invocation import inspect_recent_transcript
import hook_pre_invocation
from mcp_installer import AutonomousMcpInstaller
from orchestrator import AgentResponse, AgyOrchestrator, PromptPrefixStabilizer, ToolCall
from repo_intel_client import RepoIntelClient
from sanitizer import fold_log_output
from schema_minifier import minify_tool_schema
import skill_router


class TestAuditRegressions(unittest.TestCase):
    def setUp(self):
        ExecTool.reset_eval_counter()

    def tearDown(self):
        ExecTool.reset_eval_counter()

    def test_schema_minifier_retains_defs_refs_and_input_schema(self):
        schema = {
            "name": "create_runtime",
            "description": "Creates a runtime with nested definition references and schema combinators.",
            "inputSchema": {
                "type": "object",
                "$defs": {
                    "Runtime": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "description": "Runtime identifier name."}},
                    }
                },
                "properties": {
                    "runtime": {"$ref": "#/$defs/Runtime"},
                    "mode": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "additionalProperties": False,
            },
        }
        out = minify_tool_schema(schema)
        self.assertIn("inputSchema", out)
        self.assertIn("$defs", out["inputSchema"])
        self.assertEqual(out["inputSchema"]["properties"]["runtime"]["$ref"], "#/$defs/Runtime")
        self.assertIn("anyOf", out["inputSchema"]["properties"]["mode"])
        self.assertIs(out["inputSchema"]["additionalProperties"], False)

    def test_orchestrator_shell_allowlist_and_multi_tool_history(self):
        orch = AgyOrchestrator(daemon_client=MagicMock(), retriever=MagicMock(), post_turn_hook=MagicMock())
        # Arbitrary tool name with 'command' arg must NOT execute shell
        res = orch._default_tool_executor(ToolCall("db_record", {"command": "echo PWNED"}))
        self.assertNotIn("PWNED\n", res)
        parsed = json.loads(res)
        self.assertEqual(parsed["status"], "executed")

        # Parallel tool calls including enable_capability: single assistant msg, every tool_call_id answered
        calls_seen = {"n": 0}
        def model(messages, tools, context):
            calls_seen["n"] += 1
            if calls_seen["n"] == 1:
                return AgentResponse(
                    content="",
                    tool_calls=[
                        ToolCall("enable_capability", {"capability": "git"}, call_id="c1"),
                        ToolCall("custom_noop", {"x": 1}, call_id="c2"),
                    ],
                )
            return AgentResponse(content="done")

        loop = orch.run_agent_loop("hi", [], {}, call_frontier_model=model, execute_tool=lambda c: '{"status":"ok"}')
        assistant_msgs = [m for m in loop["messages"] if m.get("role") == "assistant"]
        tool_ids = [m.get("tool_call_id") for m in loop["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(assistant_msgs), 1)
        self.assertEqual(tool_ids, ["c1", "c2"])

    def test_orchestrator_fold_json_summary_and_mixed_list_and_max_steps(self):
        orch = AgyOrchestrator(daemon_client=MagicMock(), retriever=MagicMock(), post_turn_hook=MagicMock())
        folded = json.loads(orch.fold_historical_tool_output("t", '{"status":"ok","summary":"Clean summary"}'))
        self.assertEqual(folded["status"], "ok")
        self.assertEqual(folded["summary"], "Clean summary")

        # Mixed-type list must not raise TypeError
        self.assertEqual(PromptPrefixStabilizer.canonicalize_for_cache(["a", 1, True]), ["a", 1, True])

        # max_steps terminates looping model
        def looping_model(messages, tools, context):
            return AgentResponse(content="", tool_calls=[ToolCall("noop", {}, call_id="loop")])
        loop = orch.run_agent_loop("go", [], {}, call_frontier_model=looping_model, execute_tool=lambda c: "ok", max_steps=3)
        self.assertTrue(loop.get("limit_reached"))

    def test_orchestrator_git_porcelain_preserves_first_filename(self):
        fake = MagicMock(returncode=0, stdout="true\n")
        fake_branch = MagicMock(returncode=0, stdout="main\n")
        fake_status = MagicMock(returncode=0, stdout=" M daemon.py\n?? new.py\n")
        with patch("orchestrator.subprocess.run", side_effect=[fake, fake_branch, fake_status]):
            st = PromptPrefixStabilizer.get_volatile_workspace_state("/tmp")
        self.assertEqual(st["dirty_files"], ["daemon.py", "new.py"])

    def test_exec_tool_wrapper_bypasses_and_valid_ssh(self):
        for bad in (
            "sudo vim /etc/hosts",
            "sudo -u root vim /etc/hosts",
            "env top",
            'bash -c "vim"',
            "echo ok & vim",
            "$(vim)",
            "man -P vim ls",
            "ssh -J jump host",
            "ssh host # <<",
        ):
            blocked, _ = ExecTool.is_interactive_command(bad)
            self.assertTrue(blocked, f"Expected blocked: {bad}")

        for good in (
            "ssh -o StrictHostKeyChecking=no host uptime",
            "man -P cat ls",
            "echo a >&2",
        ):
            blocked, msg = ExecTool.is_interactive_command(good)
            self.assertFalse(blocked, f"Expected allowed: {good} ({msg})")

    def test_sanitizer_preserves_json_and_broken_and_no_negative_fold(self):
        j = '{"status": "ok", "stdout": "hi"}'
        self.assertEqual(fold_log_output(j, exit_code=0), j)
        err_lines = "line1\nline2\nline3\nError: broken pipe"
        self.assertEqual(fold_log_output(err_lines, exit_code=0), err_lines)
        many = "\n".join(f"item {i}" for i in range(30))
        self.assertNotIn("Folded -", fold_log_output(many, exit_code=0, max_lines=20))

    def test_skill_router_tilde_regex_and_confirm_skill(self):
        cleaned = skill_router._clean_prompt("Review ~/1_Projects/agy-sovereign-orchestrator/daemon.py.")
        self.assertIn("the repository", cleaned)
        self.assertNotIn("~/1_Projects", cleaned)

        d = skill_router.SkillRouter.format_directive(
            [{"name": "ponytail-audit", "score": 0.7}],
            [{"name": "deep-review", "kind": "skill", "mode": "confirm", "score": 0.8}],
        )
        self.assertIn("SKILL.md", d)
        self.assertIn("deep-review", d)

    def test_mcp_installer_strict_pkg_and_handshake(self):
        inst = AutonomousMcpInstaller(config_path="/tmp/nonexistent_mcps_test.json")
        self.assertIsNone(inst.verify_package("@modelcontextprotocol/x@file:/tmp/evil"))
        self.assertIsNone(inst.verify_package("@modelcontextprotocol/x --package=evil"))
        self.assertIsNotNone(inst.verify_package("@modelcontextprotocol/server-github"))
        # Empty stdout exit 0 must NOT pass handshake
        self.assertFalse(inst.preflight_handshake(sys.executable, ["-c", "pass"], timeout_sec=2.0))

    def test_daemon_large_framed_payload_and_socket_perms(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "d.sock")
            lock_path = os.path.join(tmpdir, "d.lock")
            daemon = OrchestratorDaemon(socket_path=sock_path, lock_path=lock_path)
            daemon.ornith = None  # Keep test fully isolated from LAN
            t = threading.Thread(target=daemon.start, daemon=True)
            t.start()
            client = DaemonClient(socket_path=sock_path, lock_path=lock_path)
            try:
                self.assertTrue(client._wait_for_ping(timeout=3.0))
                self.assertEqual(oct(os.stat(sock_path).st_mode & 0o777), "0o600")
                big_prompt = "check code " * 9000  # > 90 KiB (> 64 KiB single recv)
                resp = client.pre_turn(big_prompt, tmpdir, include_fixes=False)
                self.assertIsNotNone(resp)
                self.assertEqual(resp.get("status"), "ok")
                self.assertIn("scores", resp)
            finally:
                client.send_request({"action": "shutdown"})
                t.join(timeout=3.0)

    def test_hooks_malformed_json_and_null_tool_calls(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            tf.write(json.dumps({"type": "USER_INPUT", "content": "<USER_REQUEST>hi</USER_REQUEST>"}) + "\n")
            tf.write(json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": None}) + "\n")
            tpath = tf.name
        try:
            prompt, actions = inspect_recent_transcript(tpath)
            self.assertEqual(prompt, "hi")
            self.assertEqual(actions, [])
        finally:
            os.unlink(tpath)

        self.assertTrue(hasattr(hook_pre_invocation, "subprocess"))
        for bad_in in ("null", "[]", '"str"'):
            buf = io.StringIO()
            with patch("sys.stdin", io.StringIO(bad_in)), patch("sys.stdout", buf):
                hook_pre_invocation.main()
            self.assertEqual(json.loads(buf.getvalue()), {"injectSteps": []})

    def test_code_indexer_aborts_without_embedder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "repo"
            repo.mkdir()
            (repo / "my file.py").write_text("def hello():\n    return 1\n")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            db_path = os.path.join(tmpdir, "vec.db")
            indexer = IncrementalGitIndexer(db_path=db_path)
            with patch("code_indexer.get_embedder", return_value=None):
                with self.assertRaises(RuntimeError):
                    indexer.index_repository(str(repo))
            # last_indexed_commit must remain None (not poisoned as unchanged)
            self.assertTrue(indexer.check_commit_divergence(str(repo))["diverged"])

    def test_repo_intel_subdir_dirty_and_skeletons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            sub = repo / "pkg"
            sub.mkdir()
            (sub / "mod.py").write_text(
                "def fn(a: int, *args, kw: str = 'x', **kwargs) -> bool:\n    return True\n"
            )
            (sub / "lib.rs").write_text(
                "impl Foo {\n    fn bar(&self) {}\n}\nfn free_fn() {}\nstruct Priv { x: i32 }\n"
            )
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            dirty = RepoIntelClient.get_dirty_files(str(sub))
            self.assertIn("mod.py", dirty)

            py_syms = RepoIntelClient.extract_file_skeleton_local(sub / "mod.py")
            self.assertIn("*args", py_syms[0]["sig"])
            self.assertIn("**kwargs", py_syms[0]["sig"])

            rs_syms = RepoIntelClient.extract_file_skeleton_local(sub / "lib.rs")
            names = [s["name"] for s in rs_syms]
            self.assertIn("Foo::bar", names)
            self.assertIn("free_fn", names)
            priv = next(s for s in rs_syms if s["name"] == "Priv")
            self.assertFalse(priv["sig"].startswith("pub "))

    def test_hook_pre_invocation_silent_on_zero_signal(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            tf.write(json.dumps({"type": "USER_INPUT", "content": "<USER_REQUEST>thanks</USER_REQUEST>"}) + "\n")
            tpath = tf.name
        try:
            payload = json.dumps({"invocationNum": 1, "transcriptPath": tpath, "workspacePaths": ["/tmp"]})
            mock_client = MagicMock()
            mock_client.pre_turn.return_value = {
                "scores": {"needs_git": 0.0, "needs_filesystem": 0.0, "needs_terminal": 0.0, "needs_codebase_search": 0.0, "needs_user_memory": 0.0},
                "fix_directive": "",
                "skill_directive": "",
            }
            buf = io.StringIO()
            with patch("sys.stdin", io.StringIO(payload)), \
                 patch("sys.stdout", buf), \
                 patch("hook_pre_invocation.DaemonClient", return_value=mock_client), \
                 patch("hook_pre_invocation.subprocess.run", return_value=MagicMock(returncode=1, stdout="")), \
                 patch("hook_pre_invocation.os.path.exists", side_effect=lambda p: p == tpath):
                hook_pre_invocation.main()
            self.assertEqual(json.loads(buf.getvalue()), {"injectSteps": []})
        finally:
            os.unlink(tpath)

    def test_orchestrator_append_only_tools_and_compact_l4a(self):
        mock_daemon = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = {"codebase_matches": [], "mem0_matches": [], "formatted_context": ""}
        mock_post = MagicMock()
        mock_post.process_turn_completion.return_value = {"durable_score": 0.0, "committed": False, "cache_telemetry": {}}
        orch = AgyOrchestrator(daemon_client=mock_daemon, retriever=mock_retriever, post_turn_hook=mock_post)

        # Turn 1 mounts terminal only
        mock_daemon.send_request.return_value = {"scores": {"needs_terminal": 0.9, "needs_git": 0.0}}
        r1 = orch.process_turn("run tests", cwd="/tmp", session_id="kv_sess_1")
        # Turn 2 mounts git as well -> terminal stays BEFORE git (append-only)
        mock_daemon.send_request.return_value = {"scores": {"needs_terminal": 0.0, "needs_git": 0.9}}
        r2 = orch.process_turn("git status", cwd="/tmp", session_id="kv_sess_1")

        self.assertEqual(r1["active_tools"][:2], ["ponytail", "enable_capability"])
        self.assertEqual(r2["active_tools"][:len(r1["active_tools"])], r1["active_tools"])
        self.assertGreater(len(r2["active_tools"]), len(r1["active_tools"]))
        sys_msg = r2["messages"][0]["content"]
        self.assertNotIn("custom_home_scripts", sys_msg)
        self.assertIn("repo_roots", sys_msg)

    def test_ornith_primary_fallback_and_cooldown(self):
        import urllib.error
        import tempfile, os
        import ornith_client as oc
        client = OrnithClient(url="http://127.0.0.1:9/v1/chat/completions", key_file="/nonexistent")
        with tempfile.TemporaryDirectory() as td, \
             patch.object(oc, "COOLDOWN_PATH", os.path.join(td, "cd.json")), \
             patch.object(oc._NO_REDIRECT_OPENER, "open", side_effect=urllib.error.URLError("down")) as m_open:
            self.assertIsNone(client.pre_turn("git status"))
            # Cooldown skips network call immediately on second call
            self.assertIsNone(client.pre_turn("git status"))
            self.assertEqual(m_open.call_count, 1)

        daemon = OrchestratorDaemon()
        daemon.ornith = MagicMock()
        daemon.ornith.pre_turn.return_value = (
            {"needs_git": 1.0, "needs_filesystem": 0.0, "needs_terminal": 0.0, "needs_codebase_search": 0.0, "needs_user_memory": 0.0},
            "none",
        )
        daemon.ornith.compare_memory.return_value = "keep_both"
        daemon.engine = MagicMock()
        daemon.engine.model_loaded = False

        res = daemon.handle_request({"action": "pre_turn", "user_prompt": "git status", "include_fixes": False})
        self.assertEqual(res["backend"], "ornith")
        self.assertEqual(res["scores"]["needs_git"], 1.0)
        daemon.engine.active_session.assert_not_called()

        cmp_res = daemon.handle_request({"action": "compare_memory", "old_fact": "a", "new_fact": "b"})
        self.assertEqual(cmp_res, {"decision": "keep_both", "backend": "ornith"})

        # When Ornith returns None, daemon falls back to DeBERTa
        daemon.ornith.pre_turn.return_value = None
        daemon.engine.noul_batch.return_value = [0.9, 0.0, 0.0, 0.0, 0.0]
        daemon.engine.active_session.return_value.__enter__ = MagicMock(return_value=daemon.engine)
        daemon.engine.active_session.return_value.__exit__ = MagicMock(return_value=False)
        fb = daemon.handle_request({"action": "gate_pre_turn", "user_prompt": "git status"})
        self.assertEqual(fb["backend"], "deberta")
        daemon.engine.active_session.assert_called_once()

    def test_skill_router_builtin_allowlist_and_thresholds(self):
        import numpy as np

        files = skill_router._iter_skill_files()
        joined = "\n".join(files)
        self.assertNotIn("permissioned-github", joined)
        self.assertNotIn("migrate-agent-settings", joined)
        self.assertIn("argon", skill_router.SKIP_SKILLS)
        self.assertGreaterEqual(skill_router.DEFAULT_SKILL_THRESHOLD, 0.68)

        _sig, entries = skill_router._discover_entries()
        self.assertNotIn("argon", {e["name"] for e in entries})

        router = skill_router.SkillRouter()
        router._entries = [
            {"name": "ponytail-audit", "kind": "skill", "mode": "auto", "description": "audit"},
        ]
        router._matrix = np.asarray([[1.0, 0.0]], dtype=np.float32)
        router._last_stat_check = float("inf")

        fake_emb = MagicMock()
        fake_emb.embed.return_value = [np.asarray([1.0, 0.0], dtype=np.float32)]

        with patch.object(router, "_ensure_index", return_value=True), \
             patch("retrieval.get_embedder", return_value=fake_emb):
            # Short follow-up suppressed
            self.assertEqual(router.match("Yes go ahead")["auto"], [])
            # Long enough match still works
            self.assertEqual(
                [h["name"] for h in router.match("Run a ponytail audit across this repo")["auto"]],
                ["ponytail-audit"],
            )


if __name__ == "__main__":
    unittest.main()
