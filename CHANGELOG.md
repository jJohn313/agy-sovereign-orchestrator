# Changelog

All notable changes to `agy-sovereign-orchestrator` are documented in this file.

## Unreleased

### Documentation
- Rewrote `README.md` for cold open-source readers with a progressive 3-tier adoption path (Tier 1 Hooks & KV-Guard → Tier 2 Local SLM Evidence Layer → Tier 3 Hybrid Retrieval & Optional Workers).
- Separated personal/homelab configuration into `examples/profile.env.example` and stripped personal topology from top-level documentation.
- Extracted deep architectural notes, threat-model hardening details, and benchmarks into `docs/ARCHITECTURE.md` and `docs/SECURITY.md`.
- Added visual header and Evidence & Elimination artwork under `docs/assets/`.

## 2027-01-02 — `eefd596`

### Added
- **Steered Evidence & Elimination Layer (`ornith_triage.py`, `ornith-check`):**
  - Unified `EvidenceCard` contract across log diagnostics, repository orientation, and diff bucketing (`Checked & Clean`, verbatim signals, `Brief`, `Scope Buckets`, read-only `Suggested next probe`, `0600` `mkstemp` raw bundle).
  - `ornith-check cmd --ask` and `file --ask` with negation-aware focus ranking (`ignore X and Y`), stack/register noise stripping, inline fenced-code handling, `max_tokens=320`, and summary regex fallback.
  - `ornith-check orient "<repo-or-tool>" --ask "<task>"` and `warm` (46 active repos warmed, `1.55 MiB`, 0 failures) with task-ranked symbol extraction, full-path citation grounding, and clean deterministic fallback when the local SLM is unreachable.
  - `ornith-check eval` live benchmark (`recall=3/3 | guard_ok=True | rejected=0 | ~1s avg | 11.13x compression`).
  - Extra CLI modes: `service <unit> [--host <host>]`, `crash`, `git [repo]`, `repo [repo] [--refresh]`.
- **Fresh-turn `PreInvocation` auto-triage** (hard `4.0s` budget, `3.0s` SLM timeout, cached `_is_fresh_user_turn`, unquoted unit/crash triggers only) and debounced `PostInvocation` `skeleton.json` refresh (`O_CREAT|O_EXCL`, `10m`/repo).
- **Evidence-first diff filtering & bucketing** in `nanogpt_client.py` (`classify_diff_files()` and `bucket_diff_files()` exclude mechanical/lockfile/whitespace-only diffs into `skipped_clean` and partition large diffs).
- **Unit tests:** added `tests/test_ornith_triage.py` and expanded `tests/test_nanogpt_client.py` (`131` passing tests across 18 isolated suites).

### Security & Reliability
- **`ornith_client.py`:** scheme/host allowlist (`_is_allowed_llm_url`), redirect-blocking opener (`_NoRedirectHandler`), symlink/`0600` key-file enforcement, atomic cross-process cooldown, separate `JSONDecodeError` handling, and **no shared-cooldown poisoning on a single short `TimeoutError`**. Added `max_input_chars` parameter (default `1200`) and `system_prompt[:4000]` cap.
- **`ornith_triage.py`:** `SAFE_HOST_RE`, `--` separator + `shlex.quote` for SSH probes, secret env stripping and `4 MiB` output cap in `_run_probe`, strict `rc == 0` / healthy `active (...)` check in `_classify_probe_clean`, anchored `BENIGN_LINE_RE` (`(?<!\d)0 failed\b`), broadened `FALSE_CLEAN_RE`, visible-corpus word-boundary hallucination check, `signals_suppressed` accounting.
- **Hooks (`hook_pre_invocation.py`, `hook_post_invocation.py`):** `_is_safe_transcript_path` on all transcript readers, `4 MiB` tail fallback cap, `fcntl.flock` + `O_NOFOLLOW` on KV-guard lock/state, SSH check before desktop DPMS query, anchored `is_mem0_bypass`, strict `^\d{1,20}$` validation for `away_thread_id`, word-boundary durable-memory regex with `600`-char cap.
- **`nanogpt_client.py`:** `_sanitize_workers()` on `--plan-file`, `_safe_diff_ref` + `--no-ext-diff` + `--` on `--diff`, `redact_secrets(system_prompt)[:16000]`, sensitive-dir/name denylist + `256 KiB` cap on `--allow-outside-repo`, and `os.fchmod(fd, 0o600)` before `fdopen`.

### Benchmarks
- Cold-instance vague-prompt triage benchmark (local SLM healthy vs simulated outage):
  - Before cooldown/prompt tightening: `19` tool actions (with redundant semantic lookup + raw `skeleton.json` read).
  - After `TimeoutError` cooldown isolation + directive tuning: **`12` tool actions (`-37%`)**, `0` redundant lookups, `0` raw log dumps; outage fallback completed in `18ms`.

## 2027-01-01 — `fa2e7fd` → `98b3f92`

### Added
- **`telemetry.py` (`98b3f92`):** fire-and-forget `0600` JSONL telemetry bus (`~/.cache/agy/atlas_events.jsonl`, auto-rotated at `2 MiB`, disabled via `ATLAS_TELEMETRY=0`).
- **`nanogpt_client.py` (`fa2e7fd`, `6dd5f0e`, `1157f68`, `cb60212`):** on-demand Map-Reduce worker client (`nanogpt-sub`) with local-SLM `--plan` (0 remote tokens), parallel `--run-plan`, 1-shot reducer digest, tightened tier rules, headless skill remapping, clean-repo scanning, and `400k` input character cap.

### Changed
- **A/B-verified local SLM prompts (`86ee5b2`):**
  - Gate prompt: `8/9` accuracy, **`-28%` tokens**
  - Memory Janitor prompt: `6/7` accuracy
  - Durable-knowledge filter: `8/8` accuracy
  - Sub-agent planner prompt: `5/6` accuracy, **`-60%` tokens**

## 2026-12-31 — `7f1cdff` → `4bca9c2`

### Fixed
- **`code_indexer.py` (`4bca9c2`):** excluded `.json` schema files from the `code_chunks` vector/FTS index.
- **`skill_router.py` (`be7614b`):** tuned `DEFAULT_SKILL_THRESHOLD` to `0.68` after pruning noisy built-in skills.
- **`retrieval.py` & `skill_router.py` (`7f1cdff`):** enforced repo-scoped hybrid search (returning `[]` instead of leaking unrelated repos when a target repo is unindexed) and replaced broad built-in scanning with an explicit allowlist.

## 2026-12-30 — `7b401b8` → `c60c0bd`

### Added
- **`agy_handover.py` (`c60c0bd`):** zero-quota conversation handover CLI with rolling-chunk SLM summarization, secret redaction before truncation, and deterministic no-LLM fallback.
- **Zero-token KV-cache guard & real telemetry (`c60c0bd`):** `PreInvocation` termination on cold huge resumes (`>=150k` ctx, `>=5m` idle) and mid-session model switches (`>=100k` ctx); `kv_cache_events` SQLite tracking in `post_turn_hook.py`.
- **Self-hosted SLM primary backend (`a7da6d4`):** OpenAI-compatible local SLM (`ornith-1.5-9b`) primary with DeBERTa-v3-large NLI fallback.

### Changed & Hardened
- **KV-cache stabilization (`6cd2ad5`):** silent `{"injectSteps": []}` on zero-signal turns, compact `l4a_static` roots, append-only session tool schemas.
- **Audit hardening (`7b401b8`):** framed 4 MiB UDS IPC, non-unlinked `flock` lockfiles, process-group timeout kills, dead code cleanup.
