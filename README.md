# AGY Sovereign System-1 Orchestrator

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)](https://python.org)
[![Tests: 131 Passing](https://img.shields.io/badge/Tests-131%20passing-success.svg)](#verification--test-suite)
[![Architecture: System--1%20UDS](https://img.shields.io/badge/Architecture-System--1%20UDS-orange.svg)](#architecture-overview)

Local-first System-1 gating, hybrid retrieval, skill routing, KV-cache stabilization, and tool-safety layer for the **Antigravity (`agy`) CLI**.

Two integration modes:
1. **AGY Lifecycle Hooks** (`hook_pre_invocation.py` / `hook_post_invocation.py`) — registered in `~/.gemini/config/hooks.json`. Emits compact `ephemeralMessage` hints only when signals fire (silent `{"injectSteps": []}` on zero-signal turns) so the provider's static KV-cache prefix stays intact.
2. **Standalone CLI Wrapper** (`orchestrator.py` via `~/.local/bin/agy`) — full 4-phase loop with prefix-locked prompt assembly, append-only session tool scoping, autonomous MCP escalation, and session management (`agy-tui` / `agy_manager.py`).

---

## Architecture Overview

```mermaid
flowchart TD
    User["User Prompt"] --> PreHook["PreInvocation Hook\n(tail-reads transcript, fail-safe JSON)"]
    PreHook --> Daemon["Auto-Spawning UDS Daemon\n(~/.config/agy/orchestrator.sock, 0600)"]

    subgraph UDS ["OrchestratorDaemon (4 MiB newline-framed JSON)"]
        PreTurn["Single-Session pre_turn\n(Ornith-1.5-9B primary / DeBERTa fallback)"]
        NLI["LocalDecisionEngine\n(DeBERTa-v3-large FP16 / ORCH_GATE_MODE=lite)"]
        Skills["SkillRouter\n(FastEmbed SKILL.md + NLI playbooks)"]
        Fixes["FixLedger\n(Moonveil mem0-hub / local Qdrant fallback)"]
        Idle["Idle Exit & VRAM Unloader\n(AGY_IDLE_TIMEOUT, default 20s)"]
        PreTurn --> NLI
        PreTurn --> Skills
        PreTurn --> Fixes
    end
    Daemon --> UDS

    PreHook --> Triage["Ornith Evidence & Elimination Layer\n(ornith_triage.py: fresh-turn auto-triage + orient)"]
    PreHook --> Ret["TargetedVectorRetriever\n(sqlite-vec + FTS5 BM25 + RRF + Cosine MMR)"]
    Ret --> Scout["EphemeralScout & RepoIntelClient\n(local + Moonveil AST skeletons + dirty-tree bypass)"]
    Ret --> Ephem["Compact Ephemeral Injection\n(silent on zero-signal turns)"]

    Ephem --> Loop["Frontier Turn / orchestrator.py Loop\n(append-only tools, max_steps=25)"]
    Loop --> Nano["On-Demand NanoGPT Pro Sub-Agent\n(nanogpt-sub: --plan / --run-plan Map-Reduce)"]
    Loop --> PostHook["PostInvocation Hook / PostTurnHook\n(dual-mode reindex + debounced skeleton refresh)"]

    subgraph PostTurn ["Post-Turn Lifecycle"]
        Idx["IncrementalGitIndexer\n(git -z diff, atomic SQLite WAL txn)"]
        Skel["Debounced repo_intel Refresh\n(O_CREAT|O_EXCL, 10m/repo)"]
        Jan["Memory Janitor\n(noul_batch / Ornith compare_memory)"]
        Hub["Moonveil mem0_client Hub\n(offline outbox safe)"]
        Tel["Atlas JSONL Telemetry\n(telemetry.py, fire-and-forget)"]
    end
    PostHook --> PostTurn
```

---

## Key Capabilities

### 1. Single-Session UDS Daemon & Hardened IPC (`daemon.py`, `local_decision_engine.py`)
- **Unix Domain Socket (`~/.config/agy/orchestrator.sock`)** bound with `umask(0o077)` and `0600` permissions; lock file is never unlinked (prevents `flock` inode races).
- **Newline-framed JSON IPC** capped at 4 MiB (fixes >64 KiB single-`recv` truncation), `5.0s` server request timeout, `60.0s` client response timeout, direct-connect-first RPC, and stale-socket recovery.
- **Single VRAM cycle `pre_turn`:** runs DeBERTa-v3-large gating (`noul_batch`) and `SkillRouter` inside one `active_session()` context window, plus `FixLedger` lookup.
- **Idle unload & auto-exit:** releases CUDA VRAM and exits after `AGY_IDLE_TIMEOUT` seconds (default `20s`), pausing exit while background `async_reindex` threads are active. Set `ORCH_GATE_MODE=lite` to skip loading the local NLI model.

### 2. KV-Cache & Token Optimizations (`hook_pre_invocation.py`, `orchestrator.py`, `schema_minifier.py`)
- **Silent zero-signal hook:** returns `{"injectSteps": []}` (0 tokens) when no gate exceeds `0.50` and no retrieval, fix, skill, or away directive fires. When active, emits only matched signals without duplicating static rules.
- **Compact `l4a_static`:** stores root directories (`repo_roots`, `script_roots`, `config_hubs`) and concise invariants instead of enumerating every script/repo on disk.
- **Append-only session tool scoping:** keeps mounted dynamic tool schemas appended in insertion order (`preserve_order=True`), preventing mid-session byte shifts when a new tool is mounted.
- **Historical tool compaction:** keeps $T-1$ tool responses raw and folds $T \le -2$ turns into compact JSON stubs (`status`, `summary` $\le 250$ chars) without overwriting parsed JSON `"ok"` summaries.
- **Schema minifier:** strips verbose metadata (`markdownDescription`, `examples`, `$schema`, etc.) and truncates non-exempt descriptions to $\le 12$ words while preserving `$defs`, `$ref`, `anyOf`, `oneOf`, `allOf`, `additionalProperties`, `inputSchema`, `format`, `minimum`, `maximum`, and `const`.
- **Per-session telemetry:** tracks hit/bust counts in SQLite (`prefix_cache_sessions`) keyed by `AGY_SESSION_ID`, `AGY_CONVERSATION_ID`, or `cwd`.

### 3. Semantic Skill & Playbook Router (`skill_router.py`)
- Scans `SKILL.md` frontmatter across `~/.gemini/skills`, `~/.gemini/config/plugins/ponytail/skills`, and an explicit allowlist of user-facing builtin skills (`agy-customizations`, `antigravity_guide`, `conversations`, `run-workflow`). Honors `disable-model-invocation: true` and `SKIP_SKILLS` (including deprecated `argon`).
- Caches normalized FastEmbed vectors at `~/.cache/agy/skill_router_cache.json` with a 10s stat-only TTL and content-hash signature; writes atomically via `NamedTemporaryFile` + `os.replace`.
- Strips `~/...` and absolute paths before embedding; skips short (`< 4` words) follow-ups; runs DeBERTa NLI scoring for confirm-first multi-agent playbooks.
- Tuned `DEFAULT_SKILL_THRESHOLD` to `0.68` (`be7614b`) after pruning noisy built-ins so unrelated skills stop firing.

### 4. Hybrid Retrieval, AST Indexing & Repo Intel (`retrieval.py`, `code_indexer.py`, `repo_intel_client.py`, `ephemeral_scout.py`)
- **Hybrid search:** combines dense `sqlite-vec` cosine search with stopword-filtered FTS5 BM25 via Reciprocal Rank Fusion (RRF), repo-scoped filtering via `code_repos` (returns `[]` instead of leaking unrelated repos when a target repo is unindexed), rank-decayed pure-lexical scoring, batched embedding fetches, and cosine MMR deduplication (`>= 0.80`).
- **Atomic AST-aware indexing:** `IncrementalGitIndexer` uses `git ls-files -z` and `git diff --name-status -z`, skips >1 MiB/binary files and `.json` schema files (`4bca9c2`), guards against concurrent runs with per-repo locks, aborts instead of inserting zero vectors when the embedder is unavailable, and commits `DELETE` + `INSERT` + `last_indexed_commit` in one SQLite transaction.
- **Repo intelligence & dirty-tree bypass:** fetches pre-computed skeletons from Moonveil (`http://192.168.178.67:8083/data/repo_intel`) with atomic cache writes and 60s negative backoff; uses `git status --porcelain=v1 -uall -z` so locally modified files (including in subdirectories) fall back to local Python/Rust/TS/JS/Go AST extraction.
- **Localization scout:** `EphemeralScout` uses identifier-aware tokenizing, bounded `os.walk`, single-instance lock (`~/.cache/agy/qwen_scout.lock`), model availability check via `/api/tags`, and immediate VRAM purge.

### 5. Episodic Fix Ledger & Memory Janitor (`fix_ledger.py`, `post_turn_hook.py`)
- Prefers the Moonveil HTTP `mem0_client` hub (with offline outbox), with an isolated local Qdrant fallback at `~/.local/share/agy/fix_ledger_qdrant` (no exclusive lock collision with Mem0).
- Memory Janitor runs batched `noul_batch` contradiction/entailment checks against high-confidence matches before committing (`> 0.85` durable knowledge threshold) and respects zero-persistence / `mem0_bypass` pragmas.
- Per-directory `last_turn_ts` tracking, mount-safe `os.walk` (skips `$HOME`, `/`, FUSE/NFS mounts), and `timeout=15` on all `git` and `sem-index` calls.

### 6. Execution Guard, Log Folding & MCP Safety (`exec_tool.py`, `sanitizer.py`, `mcp_installer.py`, `meta_tools.py`)
- **Non-interactive shell guard:** peels `sudo`/`doas`/`env`/`command`/`exec`/`bash -c`, splits `&`/`$(...)`/pipes, parses shell comments via `shlex.split(..., comments=True)`, handles SSH `-o`/`-J`/etc. flags accurately, and kills entire process groups (`start_new_session=True` + `os.killpg`) on timeout.
- **Strict shell dispatch:** `orchestrator._default_tool_executor` executes shell commands strictly for explicit shell tool names (`run_command`, `bash`, `terminal`, `terminal_action`).
- **Log sanitizer:** strips CSI private and OSC ANSI sequences, avoids collapsing JSON or error lines, and preserves traceback/error context windows without negative fold counts.
- **MCP installer:** validates `@modelcontextprotocol/[a-z0-9-]+` strictly, kills timed-out handshake process groups, requires a valid JSON-RPC `result` object, and writes `mcps.json` atomically under `flock`.

### 7. Zero-Persistence, Headless & Away Mode
- Prompts containing `mem0_bypass`, `zero_persistence`, or `do not log this session` suppress both Mem0 retrieval and post-turn durable memory commits.
- `agy exec -` forwards piped/headless prompts directly to the underlying `agy` binary with workspace-aware project tagging.
- Away detection checks semantic intent, `$XDG_RUNTIME_DIR/headless_away_mode` (or uid-owned `/tmp/headless_away_mode`), Hyprland DPMS state, and SSH env vars; uses `~/1_Projects/agy-voice-hub` if present for isolated Discord threads.

### 8. KV-Cache Guard, Real Telemetry & Zero-Quota Handover (`hook_pre_invocation.py`, `post_turn_hook.py`, `agy_handover.py`)
- **Zero-token PreInvocation guard:** checks the latest `PLANNER_RESPONSE` (256 KiB tail with 1 MiB fallback) and terminates before calling the frontier model (`terminationBehavior: terminate`) on cold huge resumes (`>=150k` ctx & `>=5m` idle) or mid-session model switches (`>=100k` ctx). Re-sending within `120s` proceeds; bypass anytime with `[nocacheguard]`, `skip compact`, or `AGY_KV_GUARD=0`.
- **Real provider KV telemetry:** `hook_post_invocation.py` calls `post_turn_hook.record_real_kv_telemetry()` to log every unrecorded `PLANNER_RESPONSE` transition (including the opening step of multi-tool turns) into SQLite `kv_cache_events` (`UNIQUE(conversation_id, step_index)`), classifying `hit`/`first_turn`/`cold_miss`/`drop` and causes (`ttl_5m`, `model_switch`, `compact_or_shrink`, `prefix_floor`, `no_prefix_cache`, `replica_hop`, `idle_evict`).
- **Zero-quota handover (`agy-handover`):** streams `transcript.jsonl` (hydrating truncated prompts/tail responses from `transcript_full.jsonl`), strips tool dumps/thinking/noise, redacts secrets *before* truncation, and summarizes via Moonveil `ornith-1.5-9b` (`127.0.0.1:11435` over base64 SSH, rolling chunks for huge chats) with a deterministic no-LLM fallback. Saves briefs `0600` inside `0700` `~/.cache/agy/handovers/`.
  - `agy-handover --list` — list recent chats with idle time, context size, and KB
  - `agy-handover --launch` — summarize latest chat and open a fresh `agy-bin` session
  - `agy-handover --id <prefix> --launch` — hand over a specific chat (also bound to `H` in `agy-tui` and `agy handover ...`)
  - `agy-handover --id <prefix> --no-llm --dry-run` — preview deterministic digest without calling Ornith or saving

### 9. On-Demand NanoGPT Pro Sub-Agent (`nanogpt_client.py` / `nanogpt-sub`)
*(Added since `7f1cdff`: `fa2e7fd`, `6dd5f0e`, `1157f68`, `cb60212` + diff-bucketing/hardening)*
- **Confirm-first Map-Reduce:** `--plan` (0 NanoGPT tokens) uses Ornith + the live `SKILL.md` catalog (`~/.gemini/skills` + `~/.gemini/config/plugins/ponytail/skills`) to propose parallel specialist workers with tightened tier rules, headless skill remapping, clean-repo scanning, and up to **400k input chars** (`1157f68`, `cb60212`). `--run-plan` fans out workers in parallel and runs a 1-shot reducer digest.
- **Why it saves quota:** heavy multi-axis audits (`review`, `security`, `perf`, `refine`, `ui`, `tests`) run off-context on fast 1× models (`--deep` reserved for explicit requests), returning a compact digest so raw files don't flood the frontier model's window.
- **Evidence-first diff filtering & bucketing:** `build_plan()` calls `ornith_triage.classify_diff_files()` to exclude mechanical/lockfile/whitespace-only diffs into `skipped_clean`, and `bucket_diff_files()` partitions large diffs (`>300` lines or `>6` files) into non-overlapping buckets with deterministic fallback.
- **Hardened & fail-open:** `--plan-file` payloads pass through `_sanitize_workers()`; `--diff` validates `diff_ref` with `--no-ext-diff` and `--`; `redact_secrets()` runs on both user text and `system_prompt` (`<=16k`); `--allow-outside-repo` blocks sensitive dirs/names (`~/.ssh`, `~/.config/agy`, `*.pem`/`*.key`/`.env*`/`id_*`) and caps files at `256 KiB`; `_atomic_write_json` calls `os.fchmod(fd, 0o600)` before `fdopen`. Returns exit code `2` (`fallback=parent_orchestrator`) when unavailable.

### 10. A/B-Verified Ornith Prompts (`ornith_client.py`, `nanogpt_client.py`)
*(Added in `86ee5b2`)*
- Promoted A/B-verified prompts for Moonveil's local `ornith-1.5-9b` (`:11434` LAN gateway; `:11435` loopback only on Moonveil):
  - **Gate:** `8/9` accuracy, **`-28%` tokens**
  - **Memory Janitor:** `6/7`
  - **Durable-knowledge filter:** `8/8`
  - **NanoGPT planner:** `5/6` accuracy, **`-60%` tokens**
- Added optional `max_input_chars` parameter (default `1200`) to `OrnithClient._chat()` so compressed diagnostic bundles aren't truncated mid-error, plus `system_prompt[:4000]` cap and strict single-verdict parsing in `compare_memory()`.

### 11. Fire-and-Forget Atlas Telemetry Bus (`telemetry.py`)
*(Added in `98b3f92`)*
- Non-blocking `0600` JSONL emitter (`~/.cache/agy/atlas_events.jsonl`, auto-rotated at `2 MiB`) instrumented across `daemon.py`, hooks, `ornith_client.py`, and `nanogpt_client.py` so live Atlas views trace Ornith, retrieval, KV-guard, and NanoGPT worker activity without adding latency or crashing turns.
- Set `ATLAS_TELEMETRY=0` to silence emissions (used via `setUpModule`/`tearDownModule` in unit tests so mocked failures never pollute the live dashboard).

### 12. Steered Ornith Evidence & Elimination Layer (`ornith_triage.py` / `ornith-check`)
*(Added on top of `98b3f92`)*
Unifies log triage, repo orientation, and NanoGPT diff bucketing around one fail-open **`EvidenceCard`** contract: **Checked & Clean** (negative evidence to skip re-checking), **Verbatim Signals** (never paraphrased away), **Brief**, **Scope Buckets**, **Suggested next probe** (read-only allowlist), and **`0600` raw bundle path** (`mkstemp` + `fchmod`).
- **Steered diagnostics (`ornith-check cmd --ask` / `file --ask`):** the frontier model picks the exact probe and question while local Ornith filters noisy logs for free. Focus-query ranking boosts matching lines above generic spam, strips `Modules linked in:`/`RIP:`/`Tainted:` dumps, supports negation (`ignore AppArmor and pipewire`), preserves `"working"` in `"not working"`, skips echoed `$ cmd` lines, raises `max_tokens=320`, and extracts `"summary"` if JSON truncates.
- **Instant repo orientation (`ornith-check orient "<repo-or-tool>" --ask "<task>"` & `warm`):** resolves repos from `/home/john/1_Projects` (exact matches bypass skip-list; fuzzy matches skip `archive`/backups; single `sem-find --` fallback confined to `projects_dir`), auto-builds `~/.cache/agy/repo_intel/<repo>/skeleton.json` for brand-new repos, ranks symbols and matching class methods by task keywords (so e.g. `invoicing.py` `send_*` stays visible), grounds cited full paths against the skeleton, and reports branch, dirty files, remotes, stack, and `test_cmd`. `ornith-check warm` pre-warms **46 active repos (`1.55 MiB`, 0 failures)**.
- **Direct Ornith quality benchmark (`ornith-check eval`):** verifies live recall, hallucination/false-clean guard self-tests, latency, and compression ratio (`recall=3/3 | guard_ok=True | rejected=0 | ~1s avg | 11.13x compression`).
- **Extra CLI modes:** `ornith-check service <unit> [--host moonveil]`, `crash`, `git [repo]`, `repo [repo] [--refresh]`, `moonveil [unit]`.
- **Measured hook impact:**
  - `PreInvocation` auto-triage fires **only once per fresh `USER_INPUT`** (`_is_fresh_user_turn` cached once), ignores pasted quotes/fences (`_strip_quoted_lines`, handles inline ```` ``` ````), triggers only on unquoted units or explicit crash tokens (`oom`/`segfault`/`panic`/`traceback`/`coredump`), runs inside a hard `4.0s` wall-clock budget (`3.0s` Ornith timeout), and stays silent on vague/chat turns.
  - `PostInvocation` spawns a debounced (`10m`/repo) non-blocking `skeleton.json` refresh using `O_CREAT|O_EXCL` + cleanup on `Popen` failure so every newly created/edited repo stays indexed automatically.
  - Cold-instance vague-prompt benchmarks dropped tool actions **`19 → 12` (`-37%`)** with `0` redundant `sem-find`, `0` `cat skeleton.json`, and `0` crashes even during a simulated Ornith outage (`18ms` fallback).

### 13. Security & Performance Hardening Summary
- **Ornith SSRF & cooldown safety (`ornith_client.py`):** scheme/host allowlist (`_is_allowed_llm_url`), redirect-disabling opener (`_NoRedirectHandler`), symlink/`0600` key-file enforcement, atomic cross-process cooldown (`~/.cache/agy/ornith_cooldown.json`), separate `JSONDecodeError` handling, and **no shared-cooldown poisoning on a single short `TimeoutError`**.
- **Probe & SSH safety (`ornith_triage.py`):** `SAFE_HOST_RE` rejects leading `-`, `--` separator + `shlex.quote(unit)` for SSH; `_run_probe` strips secret env vars and caps output at `4 MiB`; `_classify_probe_clean` requires `rc == 0` and recognizes healthy `active (...)` units; anchored `BENIGN_LINE_RE` (`(?<!\d)0 failed\b`) prevents suppressing `"10 failed"`; `FALSE_CLEAN_RE` arms on unclassified noisy output; word-boundary hallucination checks run against the **visible** filtered corpus only; `signals_suppressed` tracks capped signals; `_execute_probes` contains per-future exceptions.
- **Hook safety & latency (`hook_pre_invocation.py`, `hook_post_invocation.py`):** `_is_safe_transcript_path` applied to all transcript readers (`get_latest_user_prompt`, `_is_fresh_user_turn`, `read_last_model_state`, `inspect_recent_transcript`); `4 MiB` tail read caps; `fcntl.flock` + `O_NOFOLLOW` around KV-guard state/lock; SSH check precedes `hyprctl monitors -j` (skipped when away); anchored `is_mem0_bypass`; `^\d{1,20}$` validation for `away_thread_id`; word-boundary durable-memory keyword regex + prefix stripping / `600`-char cap before commit.

---

## Module Layout

| Module | Role |
|---|---|
| `daemon.py` | UDS daemon, framed IPC, Ornith-primary / DeBERTa-fallback `pre_turn`, `compare_memory`, `DaemonClient` |
| `ornith_client.py` | Primary self-hosted Ornith-1.5-9B client (Moonveil `:11434`, allowlist, no redirects, cross-process cooldown) |
| `ornith_triage.py` | Steered fail-open Evidence & Elimination layer (`ornith-check`: `orient`, `warm`, `cmd --ask`, `file --ask`, `eval`) |
| `nanogpt_client.py` | On-demand NanoGPT Pro sub-agent (`nanogpt-sub`: single-shot + Ornith `--plan`/`--run-plan` Map-Reduce, secret/diff guards) |
| `telemetry.py` | Fire-and-forget `0600` JSONL telemetry emitter for Atlas (`ATLAS_TELEMETRY=0` disables) |
| `local_decision_engine.py` | Fallback DeBERTa-v3-large NLI engine, VRAM lifecycle, `ORCH_GATE_MODE=lite` |
| `hook_pre_invocation.py` | AGY PreInvocation hook (KV-cache guard with `flock`, fresh-turn auto-triage, Repo State Card, confined transcript reads) |
| `hook_post_invocation.py` | AGY PostInvocation hook (real KV telemetry, word-boundary durable gate, debounced `repo_intel` refresh) |
| `post_turn_hook.py` | Dual-mode reindexing, SQLite telemetry (`kv_cache_events`), Memory Janitor, fix extraction |
| `agy_handover.py` | Zero-quota conversation handover CLI via Moonveil Ornith (rolling chunks + deterministic fallback) |
| `orchestrator.py` | Standalone 4-phase loop, prefix stabilizer, append-only tools, `max_steps=25` |
| `skill_router.py` | FastEmbed `SKILL.md` + NLI confirm-first playbook router |
| `retrieval.py` | Hybrid `sqlite-vec` + FTS5 BM25 + RRF + Vector MMR, shared Mem0/embedder helpers |
| `code_indexer.py` | Atomic AST-aware Git indexer (`git -z`, per-repo locks, zero-vector abort) |
| `repo_intel_client.py` | Moonveil skeleton client, dirty-tree bypass, local Python/Rust/TS/JS/Go extractor |
| `ephemeral_scout.py` | Ollama localization scout with single-instance lock & VRAM purge |
| `fix_ledger.py` | Verified troubleshooting fix & dead-end ledger (Moonveil hub + isolated Qdrant) |
| `exec_tool.py` | Non-interactive bash guard, wrapper peeling, process-group timeout kills |
| `sanitizer.py` | ANSI stripping & semantic error-anchored log folding |
| `schema_minifier.py` | MCP schema minifier preserving `$defs`/`$ref`/`anyOf`/`inputSchema` |
| `meta_tools.py` | Capability catalog, `enable_capability` dispatcher, sorted system anchors |
| `mcp_installer.py` | Strict package allowlist, JSON-RPC handshake, flocked atomic `mcps.json` writer |
| `jev_client.py` | Optional TypeSafe Jev client using stdlib `urllib.request` |
| `agy_manager.py` | Workspace-scoped curses session selector fallback |

---

## Quick Deployment

```bash
git clone https://github.com/jJohn313/agy-sovereign-orchestrator.git
# Local Forgejo mirror: forgejo@git.lan:John/agy-sovereign-orchestrator.git
cd agy-sovereign-orchestrator
./install.sh
```

`install.sh`:
1. Copies modules and tests to `~/.config/agy/orchestrator/` (and creates `~/.config/agy/env` mode `0600` if absent).
2. Provisions `~/.config/agy/orchestrator/.venv` (`uv` if available, else `python3 -m venv`) and installs `requirements.txt` (`numpy`, `sqlite-vec`, `fastembed`, `mem0ai`, `qdrant-client`, `torch`, `transformers`).
3. Installs `~/.local/bin/agy` without clobbering an existing binary (backs it up to `agy-bin`) and symlinks `agy-handover`, `nanogpt-sub`, and `ornith-check` into `~/.local/bin/`.
4. Merges `sovereign-orchestrator` non-destructively into `~/.gemini/config/hooks.json` (with `.bak` backup) and symlinks `~/.gemini/antigravity-cli/hooks.json`.
5. Runs the unit test suite and exits non-zero on failure.

---

## Verification & Test Suite

All **131 tests** across 18 suites run isolated (no live daemon, Mem0, `thejevai.com`, Moonveil SSH, NanoGPT API, or HuggingFace downloads required):

```bash
~/.config/agy/orchestrator/.venv/bin/python3 -m unittest discover -s tests/ -v
ornith-check eval   # live benchmark against Moonveil Ornith (recall, guards, latency, compression)
```

Suites: `test_agy_handover.py`, `test_audit_regressions.py`, `test_bash_guard.py`, `test_deberta_lifecycle.py`, `test_frontier_calibration.py`, `test_historical_compaction.py`, `test_hybrid_code_search.py`, `test_kv_guard.py`, `test_localization_scout.py`, `test_nanogpt_client.py`, `test_orchestrator.py`, `test_ornith_triage.py`, `test_prefix_cache_telemetry.py`, `test_repo_intel.py`, `test_retrieval.py`, `test_schema_minifier.py`, `test_sovereign_upgrade.py`, `test_telemetry.py`.

---

## Configuration

### `~/.config/agy/env` (mode `0600`)
```bash
# Optional TypeSafe Jev API key (defaults to local DeBERTa daemon)
TYPESAFE_API_KEY=""
# TYPESAFE_API_URL="https://thejevai.com/v1/systemone"

# Primary System-1 Backend: Ornith-1.5-9B on Moonveil (fallback: local DeBERTa)
# ORCH_PRIMARY_BACKEND="ornith"
# MOONVEIL_LLM_URL="http://192.168.178.67:11434/v1/chat/completions"
# MOONVEIL_ALLOWED_HOSTS=""          # Optional extra allowlisted hostnames
# MOONVEIL_LLM_KEY_FILE="~/.config/agy/moonveil_llm_key"   # must be 0600, non-symlink
# MOONVEIL_LLM_MODEL="ornith-1.5-9b"

# Steered Ornith triage & Atlas telemetry toggles
# ORNITH_TRIAGE_DISABLED="0"         # Set 1 for deterministic-only ornith-check
# NANOGPT_PLAN_NO_ORNITH="0"         # Set 1 to skip Ornith in nanogpt-sub --plan
# ATLAS_TELEMETRY="1"                # Set 0 to silence JSONL events (e.g. tests)

# Local NLI fallback model backbone & mode
NLI_MODEL_NAME="cross-encoder/nli-deberta-v3-large"
# ORCH_GATE_MODE="lite"

# Daemon idle exit timeout in seconds (default: 20)
# AGY_IDLE_TIMEOUT="20"

# Zero-token KV-cache guard (default: 1; set 0 to disable)
# AGY_KV_GUARD="1"

# agy-handover Moonveil Ornith overrides (optional)
# ORNITH_SSH_HOST="moonveil"
# ORNITH_MODEL="ornith-1.5-9b"
# ORNITH_URL=""

# Mem0 user namespace (default: john)
MEM0_USER="john"
```

### `~/.config/agy/mcps.json`
Defines installed capabilities (`git`, `filesystem`, `terminal`, `custom_home_tools`, `web_search`, `python_eval`) and dynamically registered standby MCP servers.

---

## License

MIT License — see [LICENSE](LICENSE).
