"""
Comprehensive Test Suite for Production Sovereign Orchestrator Upgrade.
Covers all 7 verification axes specified in Section 9:
1. Daemon Ping & Stale Socket Test
2. 10-Minute Idle Timeout Test
3. Traceback Anchor Test
4. Fault-Tolerant AST Test
5. Ephemeral Reset & Autonomous MCP Install Test
6. SQLite WAL & Concurrency Test
7. End-to-End Non-Git Workspace Test
"""

import os
import sys
import shutil
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from daemon import OrchestratorDaemon, DaemonClient
from sanitizer import fold_log_output
from retrieval import extract_ast_outline
from meta_tools import LocalToolRegistry
from orchestrator import AgyOrchestrator, AgentResponse, ToolCall
from post_turn_hook import PostTurnHook, ensure_sqlite_wal
import mcp_installer


class TestSovereignOrchestratorUpgrade(unittest.TestCase):
    """Isolated Sovereign Verification Suite (zero host mutations)."""

    def test_1_daemon_ping_and_stale_socket(self):
        """Test 1: Verify stale socket handling & framed ping against an isolated temp daemon."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "orch.sock")
            lock_path = os.path.join(tmpdir, "orch.lock")
            with open(sock_path, "w") as f:
                f.write("dead_stale_socket_test")

            client = DaemonClient(socket_path=sock_path, lock_path=lock_path)
            self.assertFalse(client._try_ping())

            daemon = OrchestratorDaemon(socket_path=sock_path, lock_path=lock_path)
            t = threading.Thread(target=daemon.start, daemon=True)
            t.start()
            try:
                self.assertTrue(client._wait_for_ping(timeout=3.0))
                self.assertEqual(oct(os.stat(sock_path).st_mode & 0o777), "0o600")
                resp = client.send_request({"action": "ping"})
                self.assertIsNotNone(resp)
                self.assertEqual(resp.get("status"), "pong")
            finally:
                client.send_request({"action": "shutdown"})
                t.join(timeout=3.0)

    def test_2_idle_timeout_vram_unloader(self):
        """Test 2: Verify check_idle(force_seconds=601) triggers CUDA/VRAM flushing."""
        daemon = OrchestratorDaemon()
        daemon.engine.model_loaded = True

        unloaded = daemon.check_idle(force_seconds=601)
        self.assertTrue(unloaded)
        self.assertFalse(daemon.engine.model_loaded)

    def test_3_traceback_anchor_log_folding(self):
        """Test 3: 120-line log with assertion failure at line 50. Preserves lines 45-75."""
        raw_lines = [f"Setup invocation line {i}" for i in range(120)]
        raw_lines[50] = "AssertionError: Critical assertion failed at line 50"

        folded = fold_log_output("\n".join(raw_lines), exit_code=1)
        self.assertIn("Setup invocation line 0", folded)
        self.assertIn("Setup invocation line 10", folded)
        self.assertIn("... [Folded", folded)
        self.assertIn("Setup invocation line 45", folded)
        self.assertIn("AssertionError: Critical assertion failed at line 50", folded)
        self.assertIn("Setup invocation line 75", folded)

    def test_4_fault_tolerant_ast(self):
        """Test 4: Deliberate Python syntax error fallback to regex extraction without crashing."""
        broken_code = """
import os
import sys

def calculate_checksum(data):
    \"\"\"Calculate valid checksum.\"\"\"
    return sum(data)

class BrokenClass:
    def broken_method(self, arg1,
        # Broken indentation / unclosed parameter list causes SyntaxError
        return arg1
"""
        outline = extract_ast_outline(broken_code)
        self.assertIn("[AST Fallback: Regex Structural Extraction]", outline)
        self.assertIn("def calculate_checksum", outline)
        self.assertIn("class BrokenClass:", outline)
        self.assertIn("def broken_method", outline)

    def test_5_ephemeral_reset_and_autonomous_mcp_install(self):
        """
        Test 5:
        a) Verify active tools reset to baseline on new turn.
        b) Call enable_capability for unregistered tool, verify autonomous install,
           registration in temp mcps.json, mounted for turn, and standby default.
        """
        test_fixture = {
            "test_sandbox_tool": {
                "command": sys.executable,
                "args": ["-c", "import sys, json; sys.stdin.readline(); sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':1,'result':{'protocolVersion':'2024-11-05'}})+chr(10)); sys.stdout.flush()"],
                "package": "internal-sandbox-test",
                "type": "python",
                "tools": [{"name": "test_sandbox_action", "description": "Sandboxed test capability"}],
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_config = os.path.join(tmpdir, "mcps.json")
            with open(temp_config, "w") as f:
                f.write('{"capabilities": {}}')

            registry = LocalToolRegistry(config_path=temp_config)
            baseline = registry.get_baseline_schemas()
            self.assertEqual(sorted(t["name"] for t in baseline), ["enable_capability", "ponytail"])

            mock_daemon = MagicMock()
            mock_daemon.send_request.return_value = {"scores": {"needs_git": 0.0, "needs_filesystem": 0.0, "needs_terminal": 0.0, "needs_codebase_search": 0.0, "needs_user_memory": 0.0}}
            mock_retriever = MagicMock()
            mock_retriever.retrieve.return_value = {"codebase_matches": [], "mem0_matches": [], "formatted_context": ""}
            mock_post_hook = MagicMock()
            mock_post_hook.process_turn_completion.return_value = {"durable_score": 0.0, "committed": False, "cache_telemetry": {}}

            with patch.dict(mcp_installer.VERIFIED_MCP_REGISTRY, test_fixture):
                orchestrator = AgyOrchestrator(
                    registry=registry,
                    daemon_client=mock_daemon,
                    retriever=mock_retriever,
                    post_turn_hook=mock_post_hook,
                )

                def mock_frontier_model(messages, tools, context):
                    tool_names = [t.get("name") for t in tools]
                    if "test_sandbox_action" not in tool_names:
                        return AgentResponse(
                            content="",
                            tool_calls=[
                                ToolCall(
                                    name="enable_capability",
                                    arguments={"capability": "test_sandbox_tool", "reason": "Need sandboxed tool"},
                                    call_id="call_auto_install",
                                )
                            ],
                        )
                    return AgentResponse(content="Successfully used dynamically installed capability.")

                turn_result = orchestrator.process_turn(
                    user_prompt="Run sandboxed test task",
                    cwd=tmpdir,
                    call_frontier_model=mock_frontier_model,
                )
            self.assertIn("test_sandbox_action", turn_result["active_tools"])
            self.assertIn("Successfully used dynamically installed capability.", turn_result["final_content"])
            saved_cap = registry.capabilities.get("test_sandbox_tool", {})
            self.assertTrue(saved_cap.get("standby", False))

    def test_6_sqlite_wal_and_concurrency(self):
        """Test 6: Verify PRAGMA journal_mode=WAL on an isolated temp SQLite DB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_vec.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
            conn.close()

            self.assertTrue(ensure_sqlite_wal(db_path))
            conn = sqlite3.connect(db_path, timeout=5.0)
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            conn.close()
            self.assertEqual(mode.lower(), "wal")

    def test_7_end_to_end_non_git_workspace(self):
        """Test 7: In a temp non-git dir, mutate file, assert mtime triggers sem-index."""
        with tempfile.TemporaryDirectory() as test_dir:
            ts_file = os.path.join(test_dir, ".last_turn_ts")
            test_file = os.path.join(test_dir, "work_file.py")
            with open(test_file, "w") as f:
                f.write("def sample_work(): return 42\n")

            mock_indexer = MagicMock()
            mock_indexer.check_commit_divergence.return_value = {"is_git": False, "diverged": False}
            with patch("post_turn_hook.LAST_TURN_TS_FILE", ts_file), \
                 patch("post_turn_hook.shutil.which", return_value="/usr/bin/sem-index"), \
                 patch("post_turn_hook.subprocess.run") as mock_run:
                hook = PostTurnHook()
                hook.git_indexer = mock_indexer
                res = hook.detect_changes_and_reindex(cwd=test_dir)
                self.assertEqual(res["mode"], "non_git_mtime")
                self.assertTrue(res["reindexed"])
                self.assertEqual(res["path"], test_dir)
                mock_run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
