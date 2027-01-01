"""
Sovereign Orchestrator Daemon & Unix Domain Socket Server.
Socket Path: ~/.config/agy/orchestrator.sock
Features:
- Sub-millisecond IPC for NLI decisions
- 10-Minute VRAM Auto-Idle Unloader (Fix 5 - Option A)
- Stale Socket Recovery with auto-spawn (Fix 3)
"""

import os
import sys
import time
import json
import socket
import select
import signal
import logging
import threading
import subprocess
import fcntl
from typing import Dict, Any, Optional, List, Set

from local_decision_engine import LocalDecisionEngine
from ornith_client import OrnithClient
from telemetry import emit as _atlas_emit

logger = logging.getLogger("agy.daemon")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [DAEMON] %(message)s")

ORCH_DIR = os.path.dirname(os.path.abspath(__file__))
SOCKET_PATH = os.path.expanduser("~/.config/agy/orchestrator.sock")
LOCK_PATH = os.path.expanduser("~/.config/agy/orchestrator.lock")
VENV_PYTHON = os.path.join(ORCH_DIR, ".venv", "bin", "python3")
IDLE_TIMEOUT_SECONDS = int(os.getenv("AGY_IDLE_TIMEOUT", "20"))  # Auto-exit after 20s idle to free RAM
MAX_IPC_BYTES = 4 * 1024 * 1024


def _allowed_index_roots() -> List[str]:
    env_roots = os.getenv("AGY_ALLOWED_INDEX_ROOTS", "").strip()
    if env_roots:
        return [os.path.realpath(r.strip()) for r in env_roots.split(os.pathsep) if r.strip()]
    home = os.path.expanduser("~")
    return [
        os.path.realpath(os.path.join(home, "1_Projects")),
        os.path.realpath(os.path.join(home, "Repositories")),
        os.path.realpath(os.path.join(home, "Projects")),
    ]


def _is_allowed_repo_path(repo_path: str) -> Optional[str]:
    """Resolve symlinks and verify repo_path sits strictly beneath an allowlisted root."""
    if not repo_path:
        return None
    real = os.path.realpath(repo_path)
    if not os.path.isdir(real):
        return None
    for root in _allowed_index_roots():
        if real == root:
            continue
        try:
            if os.path.commonpath([root, real]) == root:
                return real
        except ValueError:
            continue
    return None


def _recv_json_line(
    sock: socket.socket,
    max_bytes: int = MAX_IPC_BYTES,
    deadline_sec: float = 5.0,
) -> Optional[Dict[str, Any]]:
    """Read a newline-delimited (or EOF-terminated) JSON object with a wall-clock deadline."""
    chunks: List[bytes] = []
    total = 0
    deadline = time.monotonic() + deadline_sec
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"IPC read exceeded {deadline_sec:.1f}s wall-clock deadline")
        sock.settimeout(min(remaining, deadline_sec))
        recv_cap = max_bytes - total
        if recv_cap <= 0:
            raise ValueError(f"IPC message exceeded {max_bytes} bytes")
        chunk = sock.recv(min(65536, recv_cap))
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            chunks.append(chunk[:nl])
            total += nl
            break
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_bytes:
            # Peek 1 byte isn't needed; reject strictly over-cap payloads cleanly on next loop
            pass
    if not chunks:
        return None
    raw = b"".join(chunks).strip()
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


class OrchestratorDaemon:
    """Unix Domain Socket Daemon hosting the sovereign decision engine."""

    def __init__(self, socket_path: str = SOCKET_PATH, lock_path: str = LOCK_PATH):
        self.socket_path = socket_path
        self.lock_path = lock_path
        self.lock_file = None
        self.ornith = OrnithClient()
        self.engine = LocalDecisionEngine()
        self.running = False
        self.server_socket: Optional[socket.socket] = None
        self.last_activity_time = time.time()
        self.lock = threading.Lock()
        self._reindex_lock = threading.Lock()
        self._active_reindexes: Set[str] = set()

    def check_idle(self, force_seconds: Optional[int] = None, unload_locked: bool = True) -> bool:
        """
        Check if idle time exceeded limit.
        If idle >= IDLE_TIMEOUT_SECONDS, offload VRAM and terminate daemon to release host RAM.
        Skips idle termination while background reindex threads are active (unless force_seconds is set).
        """
        if force_seconds is None:
            with self._reindex_lock:
                if self._active_reindexes:
                    return False
        elapsed = force_seconds if force_seconds is not None else (time.time() - self.last_activity_time)
        if elapsed >= IDLE_TIMEOUT_SECONDS:
            if force_seconds is None:
                # Re-check immediately before committing to shutdown to close idle/reindex gap
                with self._reindex_lock:
                    if self._active_reindexes:
                        return False
            if unload_locked and self.engine.model_loaded:
                self.engine.unload_vram()
            logger.info("Idle timeout reached (%.1fs >= %ds). Terminating daemon to reclaim RAM/VRAM.", elapsed, IDLE_TIMEOUT_SECONDS)
            self.running = False
            return True
        return False

    def _idle_monitor_loop(self):
        """Background thread checking for idle inactivity (unloads VRAM outside self.lock)."""
        while self.running:
            time.sleep(2)
            should_unload = False
            with self.lock:
                if self.check_idle(unload_locked=False):
                    should_unload = self.engine.model_loaded
            if should_unload:
                self.engine.unload_vram()
                break
            if not self.running:
                break

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch IPC requests."""
        action = req.get("action", "")
        self.last_activity_time = time.time()

        if action == "ping":
            return {"status": "pong", "model_loaded": self.engine.model_loaded}

        elif action == "noul":
            state = req.get("state", "")
            prop = req.get("proposition", "")
            score = self.engine.noul(state, prop)
            return {"result": score}

        elif action == "noul_batch":
            state = req.get("state", "")
            propositions = req.get("propositions", [])
            with self.engine.active_session():
                scores = self.engine.noul_batch(state, propositions)
            return {"results": [round(float(s), 4) for s in scores]}

        elif action == "gate_pre_turn":
            prompt = req.get("user_prompt", "")
            cwd = req.get("cwd", "")
            ornith_res = self.ornith.pre_turn(prompt, cwd) if self.ornith else None
            if ornith_res is not None:
                return {"scores": ornith_res[0], "backend": "ornith"}

            state = f'The user asked: "{prompt}"' if prompt else f"WORKING_DIR: {cwd}"
            with self.engine.active_session():
                propositions = [
                    "The task requires using git or version control.",
                    "The task requires reading, writing, or viewing files or directories.",
                    "The task requires running terminal shell commands or tests.",
                    "The task requires searching the codebase or symbol definitions.",
                    "The user is stating a personal preference such as a preferred theme or habit.",
                ]
                scores = self.engine.noul_batch(state, propositions)

            return {
                "scores": {
                    "needs_git": round(scores[0], 4),
                    "needs_filesystem": round(scores[1], 4),
                    "needs_terminal": round(scores[2], 4),
                    "needs_codebase_search": round(scores[3], 4),
                    "needs_user_memory": round(scores[4], 4),
                },
                "backend": "deberta",
            }

        elif action == "pre_turn":
            prompt = req.get("user_prompt", "")
            cwd = req.get("cwd", "")
            trace_id = str(req.get("trace_id") or "")
            conv_id = str(req.get("conv_id") or "")
            include_fixes = req.get("include_fixes", True)
            fix_threshold = req.get("fix_threshold", 0.80)

            skill_directive = ""
            skill_meta: Dict[str, Any] = {"auto": [], "confirm": []}
            backend = "deberta"
            scores_dict: Optional[Dict[str, float]] = None

            if not hasattr(self, "_skill_router") or self._skill_router is None:
                try:
                    from skill_router import SkillRouter
                    self._skill_router = SkillRouter()
                except Exception as e:
                    logger.error("SkillRouter init failed: %s", e)
                    self._skill_router = None

            # Primary: optional self-hosted OpenAI-compatible SLM (0 MB local VRAM)
            pb_names: List[str] = []
            try:
                from skill_router import PLAYBOOKS
                pb_names = [pb["name"] for pb in PLAYBOOKS]
            except Exception:
                pass

            ornith_model = getattr(self.ornith, "model", "ornith-1.5-9b") if self.ornith else ""
            _atlas_emit("ornith", "working", trace_id=trace_id, conv_id=conv_id,
                        parent="pre_hook", model=ornith_model, label="Gate + Playbook", snippet=prompt)
            t_orn = time.monotonic()
            ornith_res = self.ornith.pre_turn(prompt, cwd, playbook_names=pb_names) if self.ornith else None
            if ornith_res is not None:
                scores_dict, matched_pb = ornith_res
                backend = "ornith"
                orn_ms = getattr(self.ornith, "last_latency_ms", 0) or int((time.monotonic() - t_orn) * 1000)
                active_gates = [k.replace("needs_", "") for k, v in scores_dict.items() if v > 0.5]
                _atlas_emit("ornith", "done", trace_id=trace_id, conv_id=conv_id,
                            parent="pre_hook", model=ornith_model, label="Gate + Playbook",
                            snippet=prompt, meta={"elapsed_ms": orn_ms, "gates": active_gates, "playbook": matched_pb, "url": getattr(self.ornith, "url", "")})
                if self._skill_router is not None:
                    try:
                        def _ornith_pb_scorer(_s: str, _hyps: List[str]) -> List[float]:
                            return [1.0 if name == matched_pb else 0.0 for name in pb_names]
                        sr = self._skill_router.match(prompt, nli_scorer=_ornith_pb_scorer)
                        skill_directive = sr.get("directive", "")
                        skill_meta = {"auto": sr.get("auto", []), "confirm": sr.get("confirm", [])}
                    except Exception as e:
                        logger.error("Daemon pre_turn skill routing failed: %s", e)
            else:
                orn_err = getattr(self.ornith, "last_error", "unavailable") if self.ornith else "disabled"
                _atlas_emit("ornith", "error", trace_id=trace_id, conv_id=conv_id,
                            parent="pre_hook", model=ornith_model, label="Gate + Playbook",
                            snippet=f"Fallback -> DeBERTa ({orn_err})",
                            meta={"error": orn_err, "url": getattr(self.ornith, "url", "") if self.ornith else ""})
                _atlas_emit("deberta", "working", trace_id=trace_id, conv_id=conv_id,
                            parent="pre_hook", model="deberta-v3-large", label="Fallback Gate", snippet=prompt)
                t_deb = time.monotonic()
                # Fallback: local DeBERTa-v3-large (single VRAM load/unload cycle)
                state = f'The user asked: "{prompt}"' if prompt else f"WORKING_DIR: {cwd}"
                gate_props = [
                    "The task requires using git or version control.",
                    "The task requires reading, writing, or viewing files or directories.",
                    "The task requires running terminal shell commands or tests.",
                    "The task requires searching the codebase or symbol definitions.",
                    "The user is stating a personal preference such as a preferred theme or habit.",
                ]
                with self.engine.active_session():
                    gate_scores = self.engine.noul_batch(state, gate_props)
                    scores_dict = {
                        "needs_git": round(gate_scores[0], 4),
                        "needs_filesystem": round(gate_scores[1], 4),
                        "needs_terminal": round(gate_scores[2], 4),
                        "needs_codebase_search": round(gate_scores[3], 4),
                        "needs_user_memory": round(gate_scores[4], 4),
                    }
                    if self._skill_router is not None:
                        try:
                            def _nli_in_session(s: str, hyps: List[str]) -> List[float]:
                                return self.engine.noul_batch(s, hyps)
                            sr = self._skill_router.match(prompt, nli_scorer=_nli_in_session)
                            skill_directive = sr.get("directive", "")
                            skill_meta = {"auto": sr.get("auto", []), "confirm": sr.get("confirm", [])}
                        except Exception as e:
                            logger.error("Daemon pre_turn skill routing failed: %s", e)
                active_gates = [k.replace("needs_", "") for k, v in (scores_dict or {}).items() if v > 0.5]
                _atlas_emit("deberta", "done", trace_id=trace_id, conv_id=conv_id,
                            parent="pre_hook", model="deberta-v3-large", label="Fallback Gate",
                            snippet=prompt, meta={"elapsed_ms": int((time.monotonic() - t_deb) * 1000), "gates": active_gates})

            fix_directive = ""
            if include_fixes and prompt:
                try:
                    from fix_ledger import FixLedger
                    fl = FixLedger()
                    matches = fl.search_fixes(prompt, limit=2, score_threshold=fix_threshold)
                    fix_directive = fl.format_directive(matches) if matches else ""
                except Exception as e:
                    logger.error("Daemon pre_turn query_fixes failed: %s", e)

            _atlas_emit("skill_router", "done", trace_id=trace_id, conv_id=conv_id,
                        parent=backend, model=backend, label="Skill Router",
                        snippet=", ".join((skill_meta.get("auto") or []) + (skill_meta.get("confirm") or [])) or "no match",
                        meta={"skills": (skill_meta.get("auto") or []) + (skill_meta.get("confirm") or []),
                              "fix_matched": bool(fix_directive)})

            return {
                "status": "ok",
                "backend": backend,
                "scores": scores_dict,
                "skill_directive": skill_directive,
                "skills": skill_meta,
                "fix_directive": fix_directive,
            }

        elif action == "filter_post_turn":
            prompt = req.get("user_prompt", "")
            summary = req.get("summary", "")
            conv_id = str(req.get("conv_id") or "")
            _atlas_emit("mem_filter", "working", conv_id=conv_id, parent="post_hook",
                        label="Durability Filter", snippet=prompt)
            o_score = self.ornith.filter_post_turn(prompt, summary) if self.ornith else None
            if o_score is not None:
                _atlas_emit("mem_filter", "done", conv_id=conv_id, parent="post_hook",
                            model=getattr(self.ornith, "model", "ornith-1.5-9b"),
                            label="Durability Filter", snippet=prompt,
                            meta={"backend": "ornith", "score": round(o_score, 4)})
                return {"is_durable_knowledge": round(o_score, 4), "backend": "ornith"}

            state = f'Exchange: User asked "{prompt}" and system responded: "{summary}"'
            with self.engine.active_session():
                durable = self.engine.noul(
                    state,
                    "This exchange establishes a permanent user preference, key architectural invariant, or durable rule."
                )
            _atlas_emit("mem_filter", "done", conv_id=conv_id, parent="post_hook",
                        model="deberta-v3-large", label="Durability Filter", snippet=prompt,
                        meta={"backend": "deberta", "score": round(durable, 4)})
            return {"is_durable_knowledge": round(durable, 4), "backend": "deberta"}

        elif action == "compare_memory":
            old_fact = req.get("old_fact", "")
            new_fact = req.get("new_fact", "")
            verdict = self.ornith.compare_memory(old_fact, new_fact) if self.ornith else None
            if verdict is not None:
                return {"decision": verdict, "backend": "ornith"}

            props = [
                f"Old recorded fact: {old_fact}. This old fact is now superseded or contradicted by: {new_fact}",
                f"Existing knowledge '{old_fact}' already completely captures: {new_fact}",
            ]
            with self.engine.active_session():
                sc = self.engine.noul_batch(f"New statement: {new_fact}\nExisting knowledge: {old_fact}", props)
            c_sc, e_sc = float(sc[0]), float(sc[1])
            decision = "supersede" if c_sc > 0.70 else ("duplicate" if e_sc > 0.75 else "keep_both")
            return {"decision": decision, "backend": "deberta", "scores": [round(c_sc, 4), round(e_sc, 4)]}

        elif action == "query_fixes":
            query = req.get("query", "")
            domain = req.get("domain", None)
            limit = req.get("limit", 2)
            threshold = req.get("threshold", 0.80)
            try:
                from fix_ledger import FixLedger
                fl = FixLedger()
                matches = fl.search_fixes(query, domain=domain, limit=limit, score_threshold=threshold)
                directive = fl.format_directive(matches) if matches else ""
                return {"status": "ok", "matches": matches, "directive": directive}
            except Exception as e:
                logger.error("Daemon query_fixes failed: %s", e)
                return {"status": "error", "message": str(e), "matches": [], "directive": ""}

        elif action == "route_skills":
            query = req.get("query", "")
            try:
                if not hasattr(self, "_skill_router") or self._skill_router is None:
                    from skill_router import SkillRouter
                    self._skill_router = SkillRouter()

                def _nli_scorer(state: str, hyps: List[str]) -> List[float]:
                    with self.engine.active_session():
                        return self.engine.noul_batch(state, hyps)

                res = self._skill_router.match(query, nli_scorer=_nli_scorer)
                return {"status": "ok", **res}
            except Exception as e:
                logger.error("Daemon route_skills failed: %s", e)
                return {"status": "error", "message": str(e), "auto": [], "confirm": [], "directive": ""}

        elif action == "record_fix":
            domain = req.get("domain", "")
            symptom = req.get("symptom", "")
            root_cause = req.get("root_cause", "")
            verified_fix = req.get("verified_fix", "")
            tags = req.get("tags", None)
            try:
                from fix_ledger import FixLedger
                fl = FixLedger()
                ok = fl.record_fix(domain, symptom, root_cause, verified_fix, tags=tags)
                return {"status": "ok", "recorded": ok}
            except Exception as e:
                logger.error("Daemon record_fix failed: %s", e)
                return {"status": "error", "message": str(e), "recorded": False}

        elif action == "record_dead_end":
            domain = req.get("domain", "")
            forbidden_approach = req.get("forbidden_approach", "")
            symptom = req.get("symptom", "")
            root_cause = req.get("root_cause", "")
            tags = req.get("tags", None)
            try:
                from fix_ledger import FixLedger
                fl = FixLedger()
                ok = fl.record_dead_end(domain, forbidden_approach, symptom, root_cause, tags=tags)
                return {"status": "ok", "recorded": ok}
            except Exception as e:
                logger.error("Daemon record_dead_end failed: %s", e)
                return {"status": "error", "message": str(e), "recorded": False}

        elif action == "check_idle":
            force_secs = req.get("force_seconds", 601)
            unloaded = self.check_idle(force_seconds=force_secs)
            return {"status": "idle_checked", "unloaded": unloaded, "model_loaded": self.engine.model_loaded}

        elif action == "async_reindex":
            repo_path = req.get("repo_path", "")
            norm_path = _is_allowed_repo_path(repo_path)
            if norm_path:
                with self._reindex_lock:
                    if norm_path in self._active_reindexes:
                        return {"status": "already_running", "repo_path": norm_path}
                    self._active_reindexes.add(norm_path)

                def _bg_index():
                    try:
                        from code_indexer import IncrementalGitIndexer
                        indexer = IncrementalGitIndexer()
                        res = indexer.index_repository(norm_path)
                        logger.info("Async reindex completed for %s: %s", norm_path, res)
                    except Exception as e:
                        logger.error("Async reindex failed for %s: %s", norm_path, e)
                    finally:
                        with self._reindex_lock:
                            self._active_reindexes.discard(norm_path)

                threading.Thread(target=_bg_index, daemon=True).start()
                return {"status": "enqueued", "repo_path": norm_path}
            return {"status": "error", "message": f"Invalid repo_path: {repo_path}"}

        elif action == "shutdown":
            self.running = False
            return {"status": "shutting_down"}

        return {"error": f"Unknown action: {action}"}

    def start(self):
        """Bind Unix Domain Socket and enter event loop."""
        os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
        self.lock_file = open(self.lock_path, "a+")
        try:
            fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            logger.info("Another orchestrator daemon is already running (locked %s). Exiting.", self.lock_path)
            sys.exit(0)

        # Record PID in lock file
        self.lock_file.seek(0)
        self.lock_file.truncate()
        self.lock_file.write(f"{os.getpid()}\n")
        self.lock_file.flush()

        os.makedirs(os.path.dirname(self.socket_path), exist_ok=True)
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        self.server_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            self.server_socket.bind(self.socket_path)
            os.chmod(self.socket_path, 0o600)
        finally:
            os.umask(old_umask)
        self.server_socket.listen(64)
        self.running = True

        # Start idle monitor
        idle_thread = threading.Thread(target=self._idle_monitor_loop, daemon=True)
        idle_thread.start()

        logger.info("Orchestrator daemon bound to %s (PID: %d)", self.socket_path, os.getpid())

        while self.running:
            try:
                rlist, _, _ = select.select([self.server_socket], [], [], 1.0)
                if not rlist:
                    continue

                client_sock, _ = self.server_socket.accept()
                with client_sock:
                    client_sock.settimeout(5.0)
                    try:
                        req = _recv_json_line(client_sock)
                        if req is None:
                            continue
                        with self.lock:
                            resp = self.handle_request(req)
                        client_sock.sendall(json.dumps(resp).encode("utf-8") + b"\n")
                    except Exception as err:
                        err_resp = {"error": str(err)}
                        try:
                            client_sock.sendall(json.dumps(err_resp).encode("utf-8") + b"\n")
                        except OSError:
                            pass
            except Exception as loop_err:
                if self.running:
                    logger.error("Error in daemon loop: %s", loop_err)

        self.cleanup()

    def cleanup(self):
        """Cleanup socket and unload VRAM. Never unlink lock file (prevents flock inode race)."""
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except Exception:
                pass
        if self.lock_file:
            try:
                fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_UN)
                self.lock_file.close()
            except Exception:
                pass
        self.engine.unload_vram()
        logger.info("Daemon cleanly stopped.")


class DaemonClient:
    """Client communicating with OrchestratorDaemon with Singleton Safety & Stale Recovery."""

    def __init__(self, socket_path: str = SOCKET_PATH, lock_path: str = LOCK_PATH):
        self.socket_path = socket_path
        self.lock_path = lock_path

    def _try_ping(self, timeout: float = 1.5) -> bool:
        """Attempt to ping daemon with timeout."""
        if not os.path.exists(self.socket_path):
            return False

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(self.socket_path)
            sock.sendall(json.dumps({"action": "ping"}).encode("utf-8") + b"\n")
            sock.shutdown(socket.SHUT_WR)
            resp = _recv_json_line(sock, max_bytes=65536)
            return bool(resp and resp.get("status") == "pong")
        except Exception:
            return False
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def _wait_for_ping(self, timeout: float = 6.0, interval: float = 0.2) -> bool:
        """Poll daemon ping until ready or timeout expires."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._try_ping(timeout=1.0):
                return True
            time.sleep(interval)
        return False

    def _is_locked(self) -> bool:
        """Check if another process holds the exclusive lock."""
        if not os.path.exists(self.lock_path):
            return False
        try:
            with open(self.lock_path, "r") as f:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    return False
                except (BlockingIOError, OSError):
                    return True
        except Exception:
            return False

    def ensure_daemon(self):
        """Ensure exactly one orchestrator daemon is running without duplicating instances."""
        if self._try_ping(timeout=1.0):
            return

        # If daemon holds the lock, it is starting up or serving an inference request
        if self._is_locked():
            if self._wait_for_ping(timeout=6.0, interval=0.15):
                return
            logger.warning("Daemon holds lock but failed ping after 6.0s; leaving lock intact.")
            return

        # Not responding and lock is free: try systemd service if available
        try:
            res = subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "agy-orchestrator.service"],
                capture_output=True,
                timeout=2.0,
            )
            action = "restart" if res.returncode == 0 else "start"
            subprocess.run(
                ["systemctl", "--user", action, "agy-orchestrator.service"],
                capture_output=True,
                timeout=3.0,
            )
            if self._wait_for_ping(timeout=6.0):
                return
        except Exception:
            pass

        # Standalone fallback: clean up dead socket (only when lock is free) and spawn detached daemon
        if self._is_locked():
            return
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        daemon_script = os.path.join(ORCH_DIR, "daemon.py")
        venv_python = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable

        logger.info("Spawning single orchestrator daemon...")
        subprocess.Popen(
            [venv_python, daemon_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        if self._wait_for_ping(timeout=6.0, interval=0.1):
            logger.info("Daemon ready and responding to ping.")
            return

        logger.warning("Daemon did not respond within 6.0s; will fallback to in-process engine.")

    def _raw_send(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(60.0)
        try:
            sock.connect(self.socket_path)
            sock.sendall(json.dumps(payload).encode("utf-8") + b"\n")
            sock.shutdown(socket.SHUT_WR)
            return _recv_json_line(sock)
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def send_request(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send request to daemon (direct connect first; auto-recover and retry once on failure)."""
        try:
            return self._raw_send(payload)
        except OSError:
            pass
        except Exception as err:
            logger.warning("IPC to daemon failed (%s); using in-process execution", err)
            return None

        self.ensure_daemon()
        try:
            return self._raw_send(payload)
        except Exception as err:
            logger.warning("IPC to daemon failed (%s); using in-process execution", err)
            return None

    def pre_turn(
        self,
        user_prompt: str,
        cwd: str,
        include_fixes: bool = True,
        fix_threshold: float = 0.80,
        trace_id: str = "",
        conv_id: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Execute gating + skill routing (+ optional fix lookup) in one daemon VRAM session."""
        return self.send_request({
            "action": "pre_turn",
            "user_prompt": user_prompt,
            "cwd": cwd,
            "include_fixes": include_fixes,
            "fix_threshold": fix_threshold,
            "trace_id": trace_id,
            "conv_id": conv_id,
        })

    def query_fixes(self, query: str, domain: Optional[str] = None, threshold: float = 0.80) -> str:
        """Query fix ledger via daemon or local fallback."""
        try:
            resp = self.send_request({
                "action": "query_fixes",
                "query": query,
                "domain": domain,
                "threshold": threshold,
            })
            if resp and resp.get("status") == "ok":
                return resp.get("directive", "")
        except Exception:
            pass

        # In-process fallback
        try:
            from fix_ledger import FixLedger
            fl = FixLedger()
            matches = fl.search_fixes(query, domain=domain, score_threshold=threshold)
            return fl.format_directive(matches) if matches else ""
        except Exception as e:
            logger.warning("query_fixes fallback failed: %s", e)
            return ""

    def route_skills(self, query: str) -> str:
        """Route prompt to matching auto skills / semi-auto playbooks via daemon."""
        try:
            resp = self.send_request({
                "action": "route_skills",
                "query": query,
            })
            if resp and resp.get("status") == "ok":
                return resp.get("directive", "")
        except Exception as e:
            logger.warning("route_skills failed: %s", e)
        return ""

    def record_fix(
        self,
        domain: str,
        symptom: str,
        root_cause: str,
        verified_fix: str,
        tags: Optional[List[str]] = None,
    ) -> bool:
        """Record verified fix via daemon or local fallback."""
        try:
            resp = self.send_request({
                "action": "record_fix",
                "domain": domain,
                "symptom": symptom,
                "root_cause": root_cause,
                "verified_fix": verified_fix,
                "tags": tags,
            })
            if resp and resp.get("status") == "ok":
                return resp.get("recorded", False)
        except Exception:
            pass

        # In-process fallback
        try:
            from fix_ledger import FixLedger
            fl = FixLedger()
            return fl.record_fix(domain, symptom, root_cause, verified_fix, tags=tags)
        except Exception as e:
            logger.warning("record_fix fallback failed: %s", e)
            return False

    def record_dead_end(
        self,
        domain: str,
        forbidden_approach: str,
        symptom: str,
        root_cause: str,
        tags: Optional[List[str]] = None,
    ) -> bool:
        """Record proven dead-end via daemon or local fallback."""
        try:
            resp = self.send_request({
                "action": "record_dead_end",
                "domain": domain,
                "forbidden_approach": forbidden_approach,
                "symptom": symptom,
                "root_cause": root_cause,
                "tags": tags,
            })
            if resp and resp.get("status") == "ok":
                return resp.get("recorded", False)
        except Exception:
            pass

        # In-process fallback
        try:
            from fix_ledger import FixLedger
            fl = FixLedger()
            return fl.record_dead_end(domain, forbidden_approach, symptom, root_cause, tags=tags)
        except Exception as e:
            logger.warning("record_dead_end fallback failed: %s", e)
            return False


def main():
    daemon = OrchestratorDaemon()

    def sig_handler(sig, frame):
        daemon.running = False

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    daemon.start()


if __name__ == "__main__":
    main()
