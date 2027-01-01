"""
Post-Turn Hook, Dual-Mode Change Detection & SQLite WAL Protection (Fix 2 & Fix 9).
Features:
- Dual-mode workspace change detection (Git + mtime)
- SQLite WAL concurrency protection on ~/.cache/workspaces_vec.db
- Mem0 write-gate strictly enforcing > 0.85 threshold
"""

import os
import sys
import json
import time
import shutil
import sqlite3
import tempfile
import subprocess
import logging
from contextlib import closing
from typing import Dict, Any, List, Optional
from jev_client import JevClient
from meta_tools import LocalToolRegistry
from code_indexer import IncrementalGitIndexer
from retrieval import WORKSPACES_DB_PATH, get_local_mem0_memory

logger = logging.getLogger("agy.post_turn_hook")

DURABLE_KNOWLEDGE_THRESHOLD = 0.85
LAST_TURN_TS_FILE = os.path.expanduser("~/.cache/agy/last_turn_ts")


def ensure_sqlite_wal(db_path: str = WORKSPACES_DB_PATH) -> bool:
    """Ensure SQLite database is configured with WAL mode and 5000ms busy_timeout."""
    if not os.path.exists(db_path):
        return False
    try:
        with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            mode = conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]
            conn.execute("PRAGMA busy_timeout = 5000;")
            return mode.lower() == "wal"
    except Exception as e:
        logger.warning("Could not set WAL pragma on %s: %s", db_path, e)
        return False


class PostTurnHook:
    """Evaluates turn outputs, executes dual-mode change detection, and gates Mem0 commits."""

    def __init__(
        self,
        jev_client: Optional[JevClient] = None,
        registry: Optional[LocalToolRegistry] = None,
        user_id: Optional[str] = None,
    ):
        self._custom_jev = jev_client is not None
        self._jev_client = jev_client
        self._registry = registry
        self.user_id = user_id or os.getenv("MEM0_USER", "default")
        self._memory = None
        self.git_indexer = IncrementalGitIndexer(WORKSPACES_DB_PATH)
        ensure_sqlite_wal(WORKSPACES_DB_PATH)

    @property
    def jev_client(self) -> JevClient:
        if self._jev_client is None:
            self._jev_client = JevClient()
        return self._jev_client

    @jev_client.setter
    def jev_client(self, value: JevClient):
        self._jev_client = value

    @property
    def registry(self) -> LocalToolRegistry:
        if self._registry is None:
            self._registry = LocalToolRegistry()
        return self._registry

    @registry.setter
    def registry(self, value: LocalToolRegistry):
        self._registry = value

    def dispatch_async_reindex(self, repo_path: str, reason: str = "") -> bool:
        """
        Dispatches an asynchronous, detached reindex task without blocking the turn loop.
        Prioritizes Unix domain socket IPC to OrchestratorDaemon, falling back to detached process.
        """
        try:
            from daemon import DaemonClient
            client = DaemonClient()
            if client._try_ping(timeout=0.8):
                resp = client.send_request({
                    "action": "async_reindex",
                    "repo_path": repo_path,
                    "reason": reason,
                })
                if resp and resp.get("status") == "enqueued":
                    logger.info("Enqueued async reindex via daemon for %s (%s)", repo_path, reason)
                    return True
        except Exception as e:
            logger.debug("Daemon async_reindex dispatch skipped: %s", e)

        # Fallback to detached process
        try:
            orch_dir = os.path.dirname(os.path.abspath(__file__))
            venv_python = os.path.join(orch_dir, ".venv/bin/python3")
            if not os.path.exists(venv_python):
                venv_python = sys.executable
            indexer_script = os.path.join(orch_dir, "code_indexer.py")
            subprocess.Popen(
                [venv_python, indexer_script, "--repo", repo_path],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info("Spawned detached background indexer for %s (%s)", repo_path, reason)
            return True
        except Exception as e:
            logger.warning("Failed to dispatch async reindex: %s", e)
            return False

    def _get_memory(self):
        if self._memory is None:
            self._memory = get_local_mem0_memory(include_history_and_llm=True)
        return self._memory

    def _commit_memory(self, text: str) -> bool:
        """Commit memory to Mem0 via optional shared hub client (offline outbox safe)."""
        try:
            bin_dir = os.path.expanduser("~/.local/bin")
            if bin_dir not in sys.path:
                sys.path.insert(0, bin_dir)
            import mem0_client
            res = mem0_client.add(text, user_id=self.user_id, scope="global")
            if res.get("status") in ("ok", "duplicate", "queued_offline"):
                logger.info("Committed durable memory (%s): %s", res.get("status"), text)
                return True
        except Exception as err:
            logger.warning("mem0_client commit failed: %s", err)

        try:
            res = subprocess.run(
                ["mem0-cli", "add", text, "--user", self.user_id],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                logger.info("Committed durable memory via mem0-cli: %s", text)
                return True
        except Exception as err:
            logger.warning("mem0-cli commit fallback failed: %s", err)

        return False

    def _consolidate_and_commit_memory(self, text: str) -> bool:
        """
        Memory Janitor: Deduplicate and supersede existing memories before committing.
        Checks existing memories with high semantic similarity (>= 0.80).
        Uses daemon NLI cross-examination:
        - Contradiction (> 0.70): Supersedes old memory -> delete old memory ID, commit new.
        - Entailment (> 0.75): Already fully captured -> skip duplicate insertion.
        - Otherwise: Normal commit.
        """
        try:
            bin_dir = os.path.expanduser("~/.local/bin")
            if bin_dir not in sys.path:
                sys.path.insert(0, bin_dir)
            import mem0_client
            results = mem0_client.search(text, user_id=self.user_id, limit=3)
            candidates = results.get("results", []) if isinstance(results, dict) else (results or [])
            high_conf = [c for c in candidates if c.get("score", 0.0) >= 0.80 and not c.get("offline")]
            memory = None
            _use_hub = True
        except Exception:
            _use_hub = False
            memory = self._get_memory()
            if not memory:
                return self._commit_memory(text)

        try:
            if not _use_hub:
                try:
                    results = memory.search(text, filters={"user_id": self.user_id}, limit=3)
                except Exception:
                    results = memory.search(text, user_id=self.user_id, limit=3)
                candidates = results.get("results", []) if isinstance(results, dict) else (results or [])
                high_conf = [c for c in candidates if c.get("score", 0.0) >= 0.80]

            if high_conf:
                from daemon import DaemonClient
                client = DaemonClient()
                valid_cands = [
                    (c.get("id"), c.get("memory", ""))
                    for c in high_conf
                    if c.get("id") and c.get("memory", "")
                ]
                for cand_id, cand_text in valid_cands:
                    cmp_resp = client.send_request({
                        "action": "compare_memory",
                        "old_fact": cand_text,
                        "new_fact": text,
                    })
                    decision = cmp_resp.get("decision", "keep_both") if cmp_resp else "keep_both"

                    if decision == "supersede":
                        logger.info("Memory Janitor (%s): Superseding memory [%s]: %s", cmp_resp.get("backend", "?"), cand_id, cand_text[:60])
                        try:
                            if _use_hub:
                                mem0_client.delete(cand_id)
                            else:
                                memory.delete(cand_id)
                        except Exception as del_err:
                            logger.warning("Could not delete superseded memory: %s", del_err)
                    elif decision == "duplicate":
                        logger.info("Memory Janitor (%s): Duplicate of memory [%s]. Skipping write.", cmp_resp.get("backend", "?"), cand_id)
                        return True
        except Exception as e:
            logger.warning("Memory Janitor pass skipped (%s); falling back to direct commit", e)

        return self._commit_memory(text)

    def detect_changes_and_reindex(self, cwd: Optional[str] = None) -> Dict[str, Any]:
        """
        Dual-Mode Change Detection (Fix 2 & Hybrid Upgrade):
        1. Commit Divergence: Check if git HEAD != last_indexed_commit in code_repos.
           If diverged or newly mounted repository -> trigger async incremental AST indexing.
        2. Git Working Tree: If git status --porcelain has dirty files -> sem-index $(git rev-parse --show-toplevel).
        3. Non-Git Workspace: Check file mtime against ~/.cache/agy/last_turn_ts -> sem-index $(pwd).
        """
        target_dir = os.path.abspath(cwd or os.getcwd())
        ensure_sqlite_wal(WORKSPACES_DB_PATH)

        # 1. Check Git & Commit Divergence
        div_info = self.git_indexer.check_commit_divergence(target_dir)
        if div_info.get("is_git"):
            toplevel = div_info.get("repo_path")
            if div_info.get("diverged"):
                logger.info(
                    "Commit divergence detected in %s (%s -> %s); dispatching async reindex",
                    toplevel,
                    div_info.get("last_commit"),
                    div_info.get("head_commit"),
                )
                self.dispatch_async_reindex(toplevel, reason="commit_divergence")
                if shutil.which("sem-index"):
                    try:
                        subprocess.run(["sem-index", toplevel], capture_output=True, timeout=15)
                    except subprocess.TimeoutExpired:
                        logger.warning("sem-index timed out for %s", toplevel)
                return {"mode": "git", "reindexed": True, "path": toplevel, "reason": "commit_divergence"}

            # If commit is up-to-date, check if working tree has dirty modifications
            try:
                status_res = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=target_dir,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except subprocess.TimeoutExpired:
                return {"mode": "git", "reindexed": False, "path": toplevel, "reason": "git_timeout"}
            if status_res.stdout.strip():
                if shutil.which("sem-index"):
                    logger.info("Git modifications detected in %s; triggering sem-index", toplevel)
                    try:
                        subprocess.run(["sem-index", toplevel], capture_output=True, timeout=15)
                    except subprocess.TimeoutExpired:
                        logger.warning("sem-index timed out for %s", toplevel)
                else:
                    logger.warning("Git modifications detected in %s, but 'sem-index' is not in PATH.", toplevel)
                return {"mode": "git", "reindexed": True, "path": toplevel, "reason": "dirty_worktree"}
            return {"mode": "git", "reindexed": False, "path": toplevel}

        # 2. Non-Git Workspace (mtime detection)
        # Never walk $HOME or / recursively (avoids FUSE/rclone/NFS mounts & massive trees)
        home_dir = os.path.abspath(os.path.expanduser("~"))
        if target_dir in (home_dir, "/"):
            return {"mode": "non_git_mtime", "reindexed": False, "path": target_dir, "reason": "skipped_home_or_root"}

        os.makedirs(os.path.dirname(LAST_TURN_TS_FILE), exist_ok=True)
        ts_map: Dict[str, float] = {}
        if os.path.exists(LAST_TURN_TS_FILE):
            try:
                with open(LAST_TURN_TS_FILE, "r", encoding="utf-8") as f:
                    raw_ts = f.read().strip()
                if raw_ts.startswith("{"):
                    parsed = json.loads(raw_ts)
                    if isinstance(parsed, dict):
                        ts_map = {str(k): float(v) for k, v in parsed.items()}
                elif raw_ts:
                    ts_map[target_dir] = float(raw_ts)
            except Exception:
                ts_map = {}
        last_ts = ts_map.get(target_dir, 0.0)

        def _save_ts(ts_val: float):
            ts_map[target_dir] = ts_val
            tmp_path = None
            try:
                ts_dir = os.path.dirname(os.path.abspath(LAST_TURN_TS_FILE))
                os.makedirs(ts_dir, exist_ok=True)
                with tempfile.NamedTemporaryFile("w", dir=ts_dir, delete=False, encoding="utf-8") as tf:
                    json.dump(ts_map, tf)
                    tmp_path = tf.name
                os.replace(tmp_path, LAST_TURN_TS_FILE)
            except Exception:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        max_mtime = 0.0
        skip_dirs = {"__pycache__", "node_modules", "venv", "target", "dist", "build"}
        try:
            root_dev = os.lstat(target_dir).st_dev
            for root, dirs, files in os.walk(target_dir, followlinks=False):
                kept_dirs = []
                for d in dirs:
                    if d.startswith(".") or d in skip_dirs:
                        continue
                    dpath = os.path.join(root, d)
                    try:
                        # Stay on the same filesystem (skips FUSE/rclone/NFS mounts)
                        if os.path.ismount(dpath) or os.lstat(dpath).st_dev != root_dev:
                            continue
                    except OSError:
                        continue
                    kept_dirs.append(d)
                dirs[:] = kept_dirs
                for fname in files:
                    if fname.startswith("."):
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        mtime = os.lstat(fpath).st_mtime
                        if mtime > max_mtime:
                            max_mtime = mtime
                    except OSError:
                        pass
        except Exception as e:
            logger.warning("Error checking mtime in %s: %s", target_dir, e)

        current_time = time.time()
        # If files were modified after last_ts, or first turn in non-git dir
        if max_mtime > last_ts or last_ts == 0.0:
            _save_ts(current_time)

            if shutil.which("sem-index"):
                logger.info("Non-Git workspace changes detected via mtime in %s; triggering sem-index", target_dir)
                try:
                    subprocess.run(["sem-index", target_dir], capture_output=True, timeout=15)
                except subprocess.TimeoutExpired:
                    logger.warning("sem-index timed out for %s", target_dir)
            else:
                logger.warning("Non-Git workspace changes detected via mtime in %s, but 'sem-index' is not installed or not in PATH.", target_dir)

            return {"mode": "non_git_mtime", "reindexed": True, "path": target_dir}

        _save_ts(current_time)
        return {"mode": "non_git_mtime", "reindexed": False, "path": target_dir}

    def _record_cache_telemetry(self, session_id: str, current_hash: str) -> Dict[str, Any]:
        """Record prefix cache hit/bust telemetry into SQLite WAL session store."""
        telemetry = {
            "current_hash": current_hash,
            "cache_hit": False,
            "session_hit_rate": 0.0,
        }

        try:
            os.makedirs(os.path.dirname(os.path.abspath(WORKSPACES_DB_PATH)), exist_ok=True)
            with closing(sqlite3.connect(WORKSPACES_DB_PATH, timeout=5.0)) as conn:
                conn.execute("PRAGMA busy_timeout = 5000;")
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS prefix_cache_sessions (
                            session_id TEXT PRIMARY KEY,
                            last_prefix_cache_hash TEXT,
                            total_turns INTEGER DEFAULT 0,
                            cache_hits INTEGER DEFAULT 0,
                            cache_busts INTEGER DEFAULT 0,
                            updated_at REAL
                        );
                    """)

                    row = conn.execute(
                        "SELECT last_prefix_cache_hash, total_turns, cache_hits, cache_busts FROM prefix_cache_sessions WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()

                    if row:
                        last_hash, total_turns, cache_hits, cache_busts = row
                        turn_idx = total_turns + 1
                        if last_hash is not None:
                            if current_hash == last_hash:
                                cache_hits += 1
                                telemetry["cache_hit"] = True
                                logger.debug("[CACHE HIT] Prefix invariant preserved: %s", current_hash[:12])
                            else:
                                cache_busts += 1
                                telemetry["cache_hit"] = False
                                logger.warning("[CACHE BUST] Prefix divergence at turn %d! %s -> %s", turn_idx, last_hash[:12], current_hash[:12])
                        total_turns += 1
                    else:
                        total_turns = 1
                        cache_hits = 0
                        cache_busts = 0

                    if total_turns > 1:
                        telemetry["session_hit_rate"] = round(cache_hits / (total_turns - 1), 4)

                    conn.execute("""
                        INSERT INTO prefix_cache_sessions (session_id, last_prefix_cache_hash, total_turns, cache_hits, cache_busts, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id) DO UPDATE SET
                            last_prefix_cache_hash=excluded.last_prefix_cache_hash,
                            total_turns=excluded.total_turns,
                            cache_hits=excluded.cache_hits,
                            cache_busts=excluded.cache_busts,
                            updated_at=excluded.updated_at
                    """, (session_id, current_hash, total_turns, cache_hits, cache_busts, time.time()))

        except Exception as e:
            logger.warning("Failed to record cache telemetry: %s", e)

        return telemetry

    def process_turn_completion(
        self,
        user_prompt: str,
        actions_summary: str,
        mutated_paths: Optional[List[str]] = None,
        cwd: Optional[str] = None,
        prefix_cache_hash: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Phase 4: Downstream Write-Gate & Dual-Mode Change Detection.
        """
        target_cwd = os.path.abspath(cwd or os.getcwd())
        resolved_session_id = (
            session_id
            or os.getenv("AGY_SESSION_ID")
            or os.getenv("AGY_CONVERSATION_ID")
            or target_cwd
        )

        # Record cache telemetry if hash is available
        cache_telemetry = {}
        if prefix_cache_hash:
            cache_telemetry = self._record_cache_telemetry(resolved_session_id, prefix_cache_hash)

        # 1. Update registry delta
        if mutated_paths:
            self.registry.update_registry_delta(mutated_paths)

        # 2. Dual-mode change detection
        change_info = self.detect_changes_and_reindex(cwd=cwd)

        # 3. Downstream Jev/NLI Write Filter (via IPC daemon if available and not custom mocked)
        from hook_pre_invocation import is_mem0_bypass
        if is_mem0_bypass(user_prompt):
            return {
                "durable_score": 0.0,
                "committed": False,
                "memory_text": None,
                "change_detection": change_info,
                "cache_telemetry": cache_telemetry,
            }

        durable_score: Optional[float] = None
        if not self._custom_jev:
            try:
                from daemon import DaemonClient
                client = DaemonClient()
                resp = client.send_request({
                    "action": "filter_post_turn",
                    "user_prompt": user_prompt,
                    "summary": actions_summary,
                })
                if resp and "is_durable_knowledge" in resp:
                    durable_score = float(resp["is_durable_knowledge"])
            except Exception:
                pass

        if durable_score is None:
            scores = self.jev_client.filter_post_turn(
                user_prompt=user_prompt,
                agent_actions_summary=actions_summary,
            )
            durable_score = float(scores.get("is_durable_knowledge", 0.0))

        result = {
            "durable_score": durable_score,
            "committed": False,
            "memory_text": None,
            "change_detection": change_info,
            "cache_telemetry": cache_telemetry,
        }

        if durable_score > DURABLE_KNOWLEDGE_THRESHOLD:
            memory_text = f"Preference/Rule established in prompt '{user_prompt}': {actions_summary}"
            committed = self._consolidate_and_commit_memory(memory_text)
            result["committed"] = committed
            result["memory_text"] = memory_text

        # Episodic Troubleshooting Fix & Dead-End Extraction
        try:
            from fix_ledger import FixLedger
            fl = FixLedger()
            cand = fl.extract_candidate_fix(user_prompt, actions_summary)
            if cand:
                from daemon import DaemonClient
                d_client = DaemonClient()
                if cand.get("entry_type") == "dead_end":
                    recorded = d_client.record_dead_end(
                        domain=cand["domain"],
                        forbidden_approach=cand.get("forbidden_approach", user_prompt),
                        symptom=cand.get("symptom", "Repeated failure or regression"),
                        root_cause=cand.get("root_cause", actions_summary),
                    )
                else:
                    recorded = d_client.record_fix(
                        domain=cand["domain"],
                        symptom=cand["symptom"],
                        root_cause=cand["root_cause"],
                        verified_fix=cand["verified_fix"],
                    )
                result["fix_recorded"] = recorded
        except Exception as e:
            logger.debug("Episodic fix extraction skipped: %s", e)

        return result


def record_real_kv_telemetry(
    transcript_path: str,
    conversation_id: Optional[str] = None,
    db_path: str = WORKSPACES_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Parse recent PLANNER_RESPONSE records from AGY's transcript.jsonl and log
    every unrecorded transition into kv_cache_events (idempotent via UNIQUE).
    Returns the latest transition record, or None if none were found.
    """
    if not transcript_path or not os.path.exists(transcript_path):
        return None

    from hook_pre_invocation import _parse_iso_ts, read_transcript_tail_lines

    responses = []
    file_size = 0
    was_truncated = False
    try:
        file_size = os.path.getsize(transcript_path)
        for tail_bytes in (262144, 1_048_576):
            was_truncated = file_size > tail_bytes
            responses = []
            for line in read_transcript_tail_lines(transcript_path, tail_bytes=tail_bytes):
                if '"PLANNER_RESPONSE"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if not isinstance(d, dict) or d.get("type") != "PLANNER_RESPONSE":
                    continue
                inp = d.get("input_tokens")
                cr = d.get("cache_read_tokens")
                if inp is None or cr is None:
                    continue
                responses.append({
                    "step_index": int(d.get("step_index") or 0),
                    "model": str(d.get("model") or "").strip().lower(),
                    "input_tokens": int(inp),
                    "cache_read_tokens": int(cr),
                    "ts": _parse_iso_ts(d.get("created_at", "")),
                })
            if len(responses) >= 2 or file_size <= tail_bytes:
                break
    except Exception:
        return None

    if not responses:
        return None

    conv_id = str(conversation_id or os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(transcript_path)))))
    records = []
    for idx, cur in enumerate(responses):
        prev = responses[idx - 1] if idx > 0 else None
        idle_s = (cur["ts"] - prev["ts"]) if (prev and cur["ts"] is not None and prev["ts"] is not None) else 0.0
        prev_cr = prev["cache_read_tokens"] if prev else 0
        prev_model = prev["model"] if prev else ""
        cur_prompt = cur["input_tokens"] + cur["cache_read_tokens"]
        prev_prompt = (prev["input_tokens"] + prev["cache_read_tokens"]) if prev else 0

        if prev is None:
            event, cause = "first_turn", "session_start"
        elif cur["cache_read_tokens"] == 0:
            event = "cold_miss"
        elif prev_cr > 0 and cur["cache_read_tokens"] < prev_cr - 2000:
            event = "drop"
        else:
            event, cause = "hit", "steady"

        if event in ("cold_miss", "drop"):
            if prev_model and cur["model"] and prev_model != cur["model"]:
                cause = "model_switch"
            elif prev_prompt > 0 and cur_prompt < prev_prompt * 0.85:
                cause = "compact_or_shrink"
            elif idle_s >= 300.0:
                cause = "ttl_5m"
            elif cur["cache_read_tokens"] >= 10_000:
                cause = "prefix_floor"
            elif prev_cr == 0:
                cause = "no_prefix_cache"
            elif idle_s < 60.0:
                cause = "replica_hop"
            else:
                cause = "idle_evict"

        records.append({
            "conversation_id": conv_id,
            "step_index": cur["step_index"],
            "model": cur["model"],
            "prev_model": prev_model,
            "idle_s": round(max(0.0, idle_s), 2),
            "input_tokens": cur["input_tokens"],
            "cache_read_tokens": cur["cache_read_tokens"],
            "prev_cache_read_tokens": prev_cr,
            "event": event,
            "cause": cause,
            "created_at": cur["ts"] if cur["ts"] is not None else time.time(),
        })

    # When reading a truncated tail, responses[0] is not truly session_start.
    if was_truncated and len(records) > 1:
        records = records[1:]

    try:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout = 5000;")
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS kv_cache_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        model TEXT,
                        prev_model TEXT,
                        idle_s REAL,
                        input_tokens INTEGER,
                        cache_read_tokens INTEGER,
                        prev_cache_read_tokens INTEGER,
                        event TEXT,
                        cause TEXT,
                        created_at REAL,
                        UNIQUE(conversation_id, step_index)
                    );
                """)
                conn.executemany("""
                    INSERT OR IGNORE INTO kv_cache_events (
                        conversation_id, step_index, model, prev_model, idle_s,
                        input_tokens, cache_read_tokens, prev_cache_read_tokens,
                        event, cause, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    (
                        r["conversation_id"],
                        r["step_index"],
                        r["model"],
                        r["prev_model"],
                        r["idle_s"],
                        r["input_tokens"],
                        r["cache_read_tokens"],
                        r["prev_cache_read_tokens"],
                        r["event"],
                        r["cause"],
                        r["created_at"],
                    )
                    for r in records
                ])
    except Exception as e:
        logger.warning("Failed to record real KV cache event: %s", e)

    return records[-1]
