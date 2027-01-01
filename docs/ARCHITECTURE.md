# Architecture

The AGY Sovereign System-1 Orchestrator is a local-first gating, retrieval, skill-routing, KV-cache stabilization, and tool-safety layer for the Antigravity (`agy`) CLI. This document details its layered design, data flow, and operational contracts.

## 1. Three-Tier Adoption Model

| Tier | Entry Point | What You Get |
|---|---|---|
| **1 — Lifecycle Hooks (MVP)** | `hook_pre_invocation.py` / `hook_post_invocation.py` in `~/.gemini/config/hooks.json` | Silent zero-signal exit (`{"injectSteps": []}`), zero-token KV-cache guard, real `kv_cache_events` telemetry, error-anchored log folding, and shell/MCP safety. Zero extra models required. |
| **2 — Local SLM & Evidence Daemon** | `ornith_triage.py` (`ornith-check`), `daemon.py`, `agy_handover.py` | Single-session UDS daemon, fail-open `EvidenceCard` diagnostics and repo orientation, zero-quota conversation handovers, and DeBERTa-v3-large NLI fallback. |
| **3 — Standalone Loop, Retrieval & Optional Workers** | `orchestrator.py`, `retrieval.py`, `nanogpt_client.py` | Full 4-phase loop with prefix-locked prompt assembly, append-only session tool scoping, hybrid `sqlite-vec` + BM25 search, AST skeletons, and optional Map-Reduce worker fan-out. |

## 2. Full Data Flow

```mermaid
flowchart TD
    User["User Prompt"] --> PreHook["PreInvocation Hook\n(tail-reads transcript, fail-safe JSON)"]
    PreHook --> Daemon["Auto-Spawning UDS Daemon\n(~/.config/agy/orchestrator.sock, 0600)"]

    subgraph UDS ["OrchestratorDaemon (4 MiB newline-framed JSON)"]
        PreTurn["Single-Session pre_turn\n(Local SLM primary / DeBERTa fallback)"]
        NLI["LocalDecisionEngine\n(DeBERTa-v3-large FP16 / ORCH_GATE_MODE=lite)"]
        Skills["SkillRouter\n(FastEmbed SKILL.md + NLI playbooks)"]
        Fixes["FixLedger\n(optional HTTP hub / local Qdrant fallback)"]
        Idle["Idle Exit & VRAM Unloader\n(AGY_IDLE_TIMEOUT, default 20s)"]
        PreTurn --> NLI
        PreTurn --> Skills
        PreTurn --> Fixes
    end
    Daemon --> UDS

    PreHook --> Triage["Evidence & Elimination Layer\n(ornith_triage.py: fresh-turn auto-triage + orient)"]
    PreHook --> Ret["TargetedVectorRetriever\n(sqlite-vec + FTS5 BM25 + RRF + Cosine MMR)"]
    Ret --> Scout["EphemeralScout & RepoIntelClient\n(local + optional HTTP AST skeletons + dirty-tree bypass)"]
    Ret --> Ephem["Compact Ephemeral Injection\n(silent on zero-signal turns)"]

    Ephem --> Loop["Frontier Turn / orchestrator.py Loop\n(append-only tools, max_steps=25)"]
    Loop --> Worker["On-Demand Map-Reduce Sub-Agent\n(nanogpt-sub: --plan / --run-plan)"]
    Loop --> PostHook["PostInvocation Hook / PostTurnHook\n(dual-mode reindex + debounced skeleton refresh)"]

    subgraph PostTurn ["Post-Turn Lifecycle"]
        Idx["IncrementalGitIndexer\n(git -z diff, atomic SQLite WAL txn)"]
        Skel["Debounced repo_intel Refresh\n(O_CREAT|O_EXCL, 10m/repo)"]
        Jan["Memory Janitor\n(noul_batch / SLM compare_memory)"]
        Hub["Optional Memory Hub\n(offline outbox safe)"]
        Tel["JSONL Telemetry Bus\n(telemetry.py, fire-and-forget)"]
    end
    PostHook --> PostTurn
```

## 3. Evidence & Elimination Contract (`ornith_triage.py`)

All log triage, repository orientation, and diff bucketing unify around a single fail-open **`EvidenceCard`**:

- **Checked & Clean** — explicit negative evidence showing what was already probed and found healthy, stopping the frontier model from wasting turns re-inspecting clean logs or files.
- **Verbatim Signals** — matched errors and failing lines are preserved verbatim, never paraphrased away.
- **Brief** — compact summary sized for minimal context injection.
- **Scope Buckets** — large diffs and repositories grouped into non-overlapping buckets.
- **Suggested next probe** — constrained to a read-only allowlist.
- **Raw bundle path** — full unfiltered output stored `0600` via `mkstemp` + `fchmod` for auditability.

**CLI modes (`ornith-check`):**
- `cmd --ask "<question>" -- <cmd>` and `file --ask "<question>" <log>`: negation-aware focus ranking (e.g. `ignore X and Y`), strips register/module dumps (`Modules linked in:`/`RIP:`/`Tainted:`), preserves `"working"` inside `"not working"`, skips echoed `$ cmd` lines, `max_tokens=320`, and extracts `"summary"` if JSON truncates.
- `orient "<repo-or-tool>" --ask "<task>"` and `warm`: resolves repositories locally (exact names bypass skip-list; fuzzy skips archives/backups; optional external `sem-find --` CLI fallback confined to projects root, skipped if not installed), auto-builds `~/.cache/agy/repo_intel/<repo>/skeleton.json`, ranks symbols and matching class methods by task keywords, grounds cited full paths against the skeleton, and reports branch, dirty files, remotes, stack, and `test_cmd`.
- `service <unit> [--host <host>]`, `remote [unit] [--host <host>]`, `crash`, `git [repo]`, `repo [repo] [--refresh]`, and `eval`.

**Hook gating:**
- `PreInvocation` auto-triage runs **only once per fresh `USER_INPUT`** (cached `_is_fresh_user_turn`), ignores pasted quotes and inline/fenced code (`_strip_quoted_lines`), triggers only on unquoted unit names or explicit crash tokens (`oom`/`segfault`/`panic`/`traceback`/`coredump`), runs inside a hard `4.0s` wall-clock budget (`3.0s` SLM timeout), and stays silent on vague/chat turns.
- `PostInvocation` spawns a debounced (`10m`/repo) non-blocking `skeleton.json` refresh using `O_CREAT|O_EXCL` with cleanup on `Popen` failure.

## 4. KV-Cache Economics

The orchestrator treats the frontier provider's prefix cache as a scarce resource:

- **Silent zero-signal hook:** `hook_pre_invocation.py` returns `{"injectSteps": []}` (0 tokens) when no gate exceeds `0.50` and no retrieval, fix, skill, or away directive fires. When active, only matched signals are emitted — no duplicated static rules.
- **Compact static anchor (`l4a_static`):** stores root directories and concise invariants instead of enumerating every script or repository on disk.
- **Append-only session tool scoping:** mounted dynamic tool schemas remain in insertion order (`preserve_order=True`), preventing mid-session byte shifts of the cached prefix when a new tool mounts.
- **Historical tool compaction:** `T-1` tool responses stay raw; `T <= -2` turns fold into compact JSON stubs (`status`, `summary` ≤ 250 chars) without overwriting parsed JSON `"ok"` summaries.
- **Schema minifier (`schema_minifier.py`):** strips verbose metadata (`markdownDescription`, `examples`, `$schema`, etc.) and truncates non-exempt descriptions to ≤ 12 words while preserving `$defs`, `$ref`, `anyOf`, `oneOf`, `allOf`, `additionalProperties`, `inputSchema`, `format`, `minimum`, `maximum`, and `const`.
- **Zero-token KV-cache guard:** checks the latest `PLANNER_RESPONSE` (256 KiB tail, 1 MiB fallback) and terminates before calling the frontier model (`terminationBehavior: terminate`) on cold huge resumes (`>=150k` ctx & `>=5m` idle) or mid-session model switches (`>=100k` ctx). Re-sending within `120s` proceeds; bypass via `[nocacheguard]`, `skip compact`, or `AGY_KV_GUARD=0`.
- **Real provider telemetry (`kv_cache_events`):** `post_turn_hook.record_real_kv_telemetry()` records every unrecorded `PLANNER_RESPONSE` transition (including the opening step of multi-tool turns) into SQLite (`UNIQUE(conversation_id, step_index)`), classifying `hit`/`first_turn`/`cold_miss`/`drop` and causes (`ttl_5m`, `model_switch`, `compact_or_shrink`, `prefix_floor`, `no_prefix_cache`, `replica_hop`, `idle_evict`).
- **Per-session hit/bust counts:** tracked in SQLite `prefix_cache_sessions` keyed by `AGY_SESSION_ID`, `AGY_CONVERSATION_ID`, or `cwd`.

## 5. UDS Daemon & Local Inference (`daemon.py`, `ornith_client.py`, `local_decision_engine.py`)

- Unix Domain Socket at `~/.config/agy/orchestrator.sock`, bound under `umask(0o077)` with `0600` permissions; lockfiles are never unlinked.
- Newline-framed JSON IPC capped at `4 MiB` (avoids >64 KiB single-`recv` truncation), `5.0s` server request timeout, `60.0s` client response timeout, direct-connect-first RPC, and stale-socket recovery.
- **Single VRAM cycle `pre_turn`:** runs gating (`noul_batch`, batched NLI entailment scoring returning `P(entailment) ∈ [0, 1]` in one forward pass) and `SkillRouter` inside one `active_session()` context window plus `FixLedger` lookup.
- **Idle unload & auto-exit:** releases CUDA VRAM and exits after `AGY_IDLE_TIMEOUT` seconds (default `20s`), pausing exit while background `async_reindex` threads are active. `ORCH_GATE_MODE=lite` skips loading local NLI weights.
- **Primary/fallback model routing:** OpenAI-compatible self-hosted SLM (`ornith-1.5-9b` default) is primary; local DeBERTa-v3-large NLI is the fallback. `OrnithClient._chat()` supports `max_input_chars` (default `1200`) and `system_prompt[:4000]`.
- **Zero-quota handover (`agy_handover.py`):** streams `transcript.jsonl` (hydrating truncated entries from `transcript_full.jsonl`), strips tool dumps/thinking noise, redacts secrets *before* truncation, and summarizes via rolling chunks with deterministic no-LLM fallback. Saves briefs `0600` inside `0700` `~/.cache/agy/handovers/`.

## 6. Hybrid Retrieval, AST Indexing & Skill Routing

- **Retrieval (`retrieval.py`):** dense `sqlite-vec` cosine search combined with stopword-filtered FTS5 BM25 via Reciprocal Rank Fusion (RRF), repo-scoped filtering via `code_repos` (returns `[]` instead of leaking unrelated repos when unindexed), rank-decayed pure-lexical scoring, batched embedding fetches, and cosine MMR deduplication (`>= 0.80`).
- **Incremental Git indexing (`code_indexer.py`):** uses `git ls-files -z` and `git diff --name-status -z`, skips >1 MiB/binary files and `.json` schema files, guards against concurrent runs with per-repo locks, aborts instead of inserting zero vectors when the embedder is unavailable, and commits `DELETE` + `INSERT` + `last_indexed_commit` inside one SQLite WAL transaction.
- **Repo intelligence (`repo_intel_client.py`):** optionally fetches pre-computed AST skeletons over HTTP with atomic cache writes and `60s` negative backoff; uses `git status --porcelain=v1 -uall -z` so locally modified files fall back to local Python/Rust/TS/JS/Go AST extraction.
- **Localization scout (`ephemeral_scout.py`):** identifier-aware tokenizing, bounded `os.walk`, single-instance lock, `/api/tags` availability check, and immediate VRAM purge.
- **Skill router (`skill_router.py`):** scans `SKILL.md` frontmatter from configured skill dirs plus an explicit builtin allowlist; caches normalized FastEmbed vectors with a `10s` stat-only TTL and atomic writes; strips absolute/`~/` paths before embedding; skips `<4`-word follow-ups; `DEFAULT_SKILL_THRESHOLD = 0.68`.
- **Fix ledger & Memory Janitor (`fix_ledger.py`, `post_turn_hook.py`):** prefers an optional HTTP memory hub (with offline outbox), falling back to isolated local Qdrant (`~/.local/share/agy/fix_ledger_qdrant`); runs batched contradiction/entailment checks before committing (`>0.85` durable threshold).

## 7. On-Demand Map-Reduce Sub-Agent (`nanogpt_client.py`)

- **Confirm-first Map-Reduce:** `--plan` (0 remote tokens) uses the local SLM + live `SKILL.md` catalog to propose parallel specialist workers (up to `400k` input chars); `--run-plan` fans out workers in parallel and synthesizes one reducer digest.
- **Evidence-first diff filtering & bucketing:** `build_plan()` calls `ornith_triage.classify_diff_files()` to exclude mechanical, lockfile, and whitespace-only diffs into `skipped_clean`, and `bucket_diff_files()` partitions large diffs (`>300` lines or `>6` files) into non-overlapping buckets with deterministic fallback.
- **Fail-open:** returns exit code `2` (`fallback=parent_orchestrator`) when unavailable.

## 8. Telemetry & Optional Headless Modes

- **Telemetry (`telemetry.py`):** fire-and-forget `0600` JSONL emitter (`~/.cache/agy/atlas_events.jsonl`, auto-rotated at `2 MiB`) for **Atlas** (an optional local live-activity dashboard). Set `ATLAS_TELEMETRY=0` to disable (scoped via `setUpModule`/`tearDownModule` in unit tests).
- **Zero-persistence:** prompts containing `mem0_bypass`, `zero_persistence`, or `do not log this session` suppress both retrieval and post-turn commits.
- **Away detection:** checks semantic intent, `$XDG_RUNTIME_DIR/headless_away_mode` (or uid-owned `/tmp/headless_away_mode`), optional desktop DPMS state (skipped over SSH), and SSH env vars; supports an optional Discord away-mode bridge when installed.

## 9. Benchmarks

**Cold-instance vague-prompt triage benchmark:**

| Metric | Before Tuning | After Tuning | Delta |
|---|---|---|---|
| Tool actions | 19 (12 cmds, 7 reads) | 12 (9 cmds, 3 reads) | **−37%** |
| Redundant semantic lookups | 1 | 0 | Eliminated |
| Raw `skeleton.json` reads | 1 (17 KB) | 0 | Eliminated |
| Crashes (incl. simulated SLM outage) | 0 | 0 | — |
| Deterministic fallback latency | — | 18 ms | — |

**Live SLM triage benchmark (`ornith-check eval`):** `recall=3/3 | guard_ok=True | rejected=0 | ~1s avg | 11.13x compression`.

**A/B-verified local SLM prompts:** Gate `8/9` (`−28%` tokens), Memory Janitor `6/7`, Durable-knowledge filter `8/8`, Sub-agent planner `5/6` (`−60%` tokens).
