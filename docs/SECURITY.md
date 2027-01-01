# Security & Hardening Reference

This document summarizes the orchestrator's security posture grouped by trust boundary. Every guarantee below is covered by offline unit tests (`131` passing across `18` suites).

## 1. IPC & File Permissions

- **Private UDS socket (`daemon.py`):** `~/.config/agy/orchestrator.sock` is bound under `umask(0o077)` with `0600` permissions.
- **Lockfile inode safety (`daemon.py`, `hook_pre_invocation.py`):** `flock` lockfiles are **never unlinked**, preventing inode-swap races between concurrent processes.
- **Symlink-resistant locking & atomic state (`hook_pre_invocation.py`):** `.kv_guard.lock` is opened with `O_NOFOLLOW` under `fcntl.flock`; the KV-guard state file is written atomically via `mkstemp` + `fchmod(0o600)` + `os.replace` (capped at 200 entries, pruned to newest 100).
- **No permission TOCTOU (`nanogpt_client.py`, `ornith_triage.py`):** `_atomic_write_json` calls `os.fchmod(fd, 0o600)` *before* `fdopen`. Raw diagnostic evidence bundles use `mkstemp` + `fchmod(0600)` before writing content.
- **Least-privilege artifacts:** `~/.config/agy/env` (`0600`), telemetry log `~/.cache/agy/atlas_events.jsonl` (`0600`), handover briefs (`0600` inside `0700` `~/.cache/agy/handovers/`), and `0600` non-symlink enforcement on local SLM API key files.
- **Atomic cache & config writes:** skill vector cache, repo skeletons, and `mcps.json` use temp-file + `os.replace` under locking where concurrent writers are possible.

## 2. Process & Shell Execution

- **Non-interactive bash guard (`exec_tool.py`):** peels wrapper commands (`sudo`, `doas`, `env`, `command`, `exec`, `bash -c`), splits chained/piped/`$(...)` subcommands, parses comments with `shlex.split(..., comments=True)`, and handles SSH flags (`-o`, `-J`, etc.) accurately.
- **Process-group timeout kills (`exec_tool.py`, `mcp_installer.py`):** child commands execute with `start_new_session=True` and terminate via `os.killpg` on timeout so background grandchildren do not linger.
- **Strict shell dispatch (`orchestrator.py`):** `_default_tool_executor` executes shell commands strictly for explicit shell tool names (`run_command`, `bash`, `terminal`, `terminal_action`).
- **Safe remote probes (`ornith_triage.py`):** `SAFE_HOST_RE` rejects leading `-` (option injection); SSH probe invocations place `--` before arguments and quote unit names with `shlex.quote`.
- **Isolated probe execution (`ornith_triage.py`):** `_run_probe` scrubs secret environment variables and caps captured output at `4 MiB`.
- **Safe git diff refs (`nanogpt_client.py`, `ornith_triage.py`):** `_safe_diff_ref` validates refs, passes `--no-ext-diff`, and separates paths with `--`.
- **Bounded subprocesses:** `git` and indexer helper calls enforce explicit timeouts (`timeout=15`); per-future exceptions inside `_execute_probes` are contained instead of tearing down concurrent checks.

## 3. SSRF, Secret Handling & File Boundaries

- **Endpoint allowlist & redirect blocking (`ornith_client.py`):** `_is_allowed_llm_url` restricts scheme and host (configurable via `ORCH_ALLOWED_HOSTS`), and `_NoRedirectHandler` blocks HTTP redirects to prevent SSRF pivots.
- **Secret redaction before truncation (`agy_handover.py`, `nanogpt_client.py`):** redaction runs *before* slicing text so partially clipped tokens do not slip past regex patterns. `nanogpt_client.py` redacts both user input and `system_prompt` (`<=16k`).
- **Outside-repo file guard (`nanogpt_client.py`):** `--allow-outside-repo` enforces a sensitive-directory/filename denylist (`~/.ssh`, `~/.config/agy`, `*.pem`, `*.key`, `.env*`, `id_*`) and caps file reads at `256 KiB`.
- **Plan-file sanitization (`nanogpt_client.py`):** payloads loaded via `--plan-file` pass through `_sanitize_workers()` before execution.
- **Transcript path confinement (`hook_pre_invocation.py`, `hook_post_invocation.py`):** `_is_safe_transcript_path` validates every transcript read (`get_latest_user_prompt`, `_is_fresh_user_turn`, `read_last_model_state`, `inspect_recent_transcript`) with `4 MiB` tail fallback caps.
- **Semantic lookup confinement (`ornith_triage.py`):** optional external `sem-find --` fallback invocations confine results to the configured projects root.

## 4. Parsing, Integrity & Anti-Hallucination

- **Null-delimited Git parsing (`code_indexer.py`, `repo_intel_client.py`):** uses `git ls-files -z`, `git diff --name-status -z`, and `git status --porcelain=v1 -uall -z` so unusual filenames, spaces, or quotes cannot spoof paths.
- **No silent zero-vector corruption (`code_indexer.py`):** skips >1 MiB/binary files and `.json` schema files; aborts indexing instead of inserting zero vectors if the embedder is unreachable; commits `DELETE` + `INSERT` + `last_indexed_commit` in one atomic SQLite transaction.
- **False-clean & hallucination guards (`ornith_triage.py`):**
  - `_classify_probe_clean` requires `rc == 0` and explicit healthy `active (...)` state for services.
  - Anchored `BENIGN_LINE_RE` (`(?<!\d)0 failed\b`) prevents suppressing real failures such as `"10 failed"`.
  - Broadened `FALSE_CLEAN_RE` arms on unclassified noisy output so suspicious logs are never stamped clean.
  - Word-boundary citation checks verify SLM outputs against the **visible** filtered corpus only; capped signals are surfaced via `signals_suppressed`.
- **Log sanitizer safety (`sanitizer.py`):** strips CSI private and OSC ANSI sequences without collapsing JSON or error lines, preserving traceback/error context windows without negative fold counts.
- **MCP installer validation (`mcp_installer.py`):** restricts packages strictly to `@modelcontextprotocol/[a-z0-9-]+`, requires a valid JSON-RPC `result` object from a handshake check (with process-group timeout kill), and writes `mcps.json` atomically under `flock`.
- **Strict input validation (`hook_pre_invocation.py`, `hook_post_invocation.py`):** anchored `is_mem0_bypass`, `^\d{1,20}$` validation for `away_thread_id`, and word-boundary durable-memory regex with prefix stripping and a `600`-char cap before committing memories.

## 5. Privacy, Telemetry Payload & Availability

- **Zero-persistence pragmas:** prompts containing `mem0_bypass`, `zero_persistence`, or `do not log this session` suppress Mem0 retrieval and post-turn durable memory commits.
- **Local telemetry payload (`ATLAS_TELEMETRY=1`):** writes to `~/.cache/agy/atlas_events.jsonl` (`0600`, `2 MiB` rotation) for **Atlas** (an optional local live-activity dashboard). **Payload includes prompt text snippets (`snippet`), `cwd`, and `transcript` path** in addition to timings and counts — and `hook_pre_invocation.py` emits before checking `mem0_bypass`. Set `ATLAS_TELEMETRY=0` if you do not want prompt snippets logged on disk.
- **Fault & cooldown isolation (`ornith_client.py`):** cross-process cooldown state (`~/.cache/agy/ornith_cooldown.json`) updates atomically, handles `JSONDecodeError` separately, and does **not** poison the shared cooldown on a single short `TimeoutError`.
- **Isolated test suite:** unit tests mock external backends and avoid live SSH hosts or APIs.
