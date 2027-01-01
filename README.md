# AGY Sovereign System-1 Orchestrator

![AGY Sovereign System-1 Orchestrator](docs/assets/hero-banner.jpg)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)](https://python.org)
[![Tests: 131 Passing](https://img.shields.io/badge/Tests-131%20passing-success.svg)](#verification)
[![Design: Fail-Open](https://img.shields.io/badge/Design-Fail--Open-orange.svg)](docs/SECURITY.md)

A local-first **System-1 orchestration layer** for the **Antigravity (`agy`) CLI**: KV-cache stabilization, noise-filtering evidence cards, hybrid retrieval, skill routing, and POSIX-hardened tool safety.

It solves three concrete problems:

1. **KV-cache prefix busts.** Hooks stay silent on zero-signal turns (`{"injectSteps": []}`), dynamic tool schemas are append-only, and a zero-token `PreInvocation` guard terminates cold huge resumes before they rebuild an expensive prefix cache.
2. **Frontier token burn on noisy logs.** An optional local SLM distills logs, diffs, and repository state into compact **Evidence Cards** — verbatim signals paired with explicit *"Checked & Clean"* negatives — so the frontier model reads a digest instead of a raw dump.
3. **Fragile, unsafe tool glue.** Non-interactive shell guards, process-group timeout kills, strict MCP package allowlists, secret redaction before truncation, and `0600`/`0700` file discipline across every state and IPC boundary.

---

## Progressive Adoption

You do not need the entire stack. Adopt one tier at a time — each layer fails open cleanly to the one below it.

| Tier | Entry Point / Modules | Extra Models | Effort |
|---|---|---|---|
| **1 — Hooks, Safety & KV-Guard** *(MVP)* | `hook_pre_invocation.py`, `hook_post_invocation.py`, `schema_minifier.py`, `sanitizer.py`, `exec_tool.py`, `mcp_installer.py`, `telemetry.py` *(optional `post_turn_hook.py` for KV telemetry, pulls in `numpy`)* | None | Minutes |
| **2 — Local SLM & Evidence Cards** | `ornith_client.py`, `ornith_triage.py` (`ornith-check`), `daemon.py`, `local_decision_engine.py`, `agy_handover.py` | 1 local SLM (or DeBERTa fallback) | ~1 hour |
| **3 — Standalone Loop, Retrieval & Optional Workers** | `orchestrator.py`, `retrieval.py`, `code_indexer.py`, `repo_intel_client.py`, `skill_router.py`, `fix_ledger.py`, `post_turn_hook.py`, `nanogpt_client.py` | Local embeddings (+ optional remote worker) | Optional |

**Tier 1 is the minimum viable subset:** register the two lifecycle hooks in `~/.gemini/config/hooks.json` (with `ORCH_PRIMARY_BACKEND=off` and `ORCH_GATE_MODE=lite`) to get KV-cache protection, silent zero-signal turns, and hardened shell/MCP checks without any local SLM or NLI weights (the daemon still fails open if absent). Real per-step `kv_cache_events` logging calls `record_real_kv_telemetry()` in `post_turn_hook.py`, which currently imports `numpy`-backed retrieval modules at top level. Note that `./install.sh` installs the full stack by default.

---

## Architecture at a Glance

```mermaid
flowchart TD
    P["User Prompt"] --> KV["PreInvocation Hook\n(KV-Guard + silent zero-signal exit)"]
    KV -->|"cold huge resume / model switch"| T["Terminate before frontier call\n(0 tokens spent)"]
    KV -->|"active turn"| SLM["Optional Local SLM\nEvidence Card: signals + Checked & Clean"]
    SLM --> F["Frontier Turn\n(append-only tools, prefix-locked)"]
    F --> POST["PostInvocation Hook\n(real KV telemetry + debounced refresh)"]
    POST --> IDX["Incremental Git Indexer\n(atomic SQLite WAL)"]
```

Deep dive (full UDS daemon flow, KV-cache event taxonomy, hybrid retrieval, and Map-Reduce planner): **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Evidence & Elimination

![Evidence & Elimination: noisy streams distilled into crisp signal bars](docs/assets/signal-distillation.jpg)

`ornith-check` unifies log triage, repository orientation, and diff bucketing around one fail-open **`EvidenceCard`** contract:

- **Checked & Clean** — explicit negative evidence so the frontier model stops re-probing healthy units and clean files.
- **Verbatim Signals** — matched errors and failing lines are preserved verbatim, never paraphrased away.
- **Scope Buckets** — large diffs and repos are grouped into non-overlapping buckets for targeted inspection.
- **Suggested next probe** — constrained to a read-only allowlist, with a `0600` raw bundle path when full fidelity is needed.

On cold-instance vague prompts, this cut tool actions from **19 → 12 (−37%)** with zero redundant searches, zero raw log dumps, and zero crashes during a simulated SLM outage (`18 ms` deterministic fallback).

```bash
ornith-check orient my-repo --ask "where notifications get sent"
ornith-check cmd --ask "errors since boot, ignore dbus" -- journalctl -b -p warning
ornith-check eval          # live recall, guard, latency, and compression benchmark
agy-handover --list        # zero-quota conversation handover briefs
```

---

## Engineering Pillars

- **KV-cache economics** — silent zero-signal hooks, append-only dynamic tool schemas, historical tool compaction, structure-preserving MCP schema minification, and per-step `kv_cache_events` SQLite telemetry. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **POSIX & security posture** — `0600` UDS socket with non-unlinked `flock` lockfiles, `O_NOFOLLOW`, `fchmod` before `fdopen`, `start_new_session` + `os.killpg` timeout kills, URL allowlists with redirects disabled, null-delimited `git -z` parsing, and secret redaction before truncation. See [docs/SECURITY.md](docs/SECURITY.md).
- **Fail-open & offline verification** — every backend degrades to a deterministic no-LLM path; all **131 unit tests** run completely offline with zero live daemons, SSH hosts, external APIs, or model downloads.

---

## Quick Start

```bash
git clone https://github.com/jJohn313/agy-sovereign-orchestrator.git
cd agy-sovereign-orchestrator
./install.sh
```

`install.sh` copies modules to `~/.config/agy/orchestrator/`, provisions a virtualenv (`uv` or `venv`), installs `~/.local/bin/agy` without clobbering an existing binary (backs it up to `agy-bin`), symlinks `agy-handover`, `nanogpt-sub`, and `ornith-check`, merges the hooks non-destructively into `~/.gemini/config/hooks.json` (with `.bak`), and runs the full test suite.

For self-hosted or remote SLM overrides, copy **[examples/profile.env.example](examples/profile.env.example)** to `~/.config/agy/env` (`chmod 600`).

---

## Module Map

**Tier 1 — Hooks, Safety & KV-Guard**
`hook_pre_invocation.py` · `hook_post_invocation.py` · `schema_minifier.py` · `sanitizer.py` · `exec_tool.py` · `mcp_installer.py` · `telemetry.py`

**Tier 2 — Local SLM, Evidence Cards & Daemon**
`ornith_client.py` · `ornith_triage.py` (`ornith-check`) · `daemon.py` · `local_decision_engine.py` · `agy_handover.py`

**Tier 3 — Standalone Loop, Retrieval & Optional Workers**
`orchestrator.py` · `retrieval.py` · `code_indexer.py` · `repo_intel_client.py` · `ephemeral_scout.py` · `skill_router.py` · `fix_ledger.py` · `post_turn_hook.py` · `nanogpt_client.py` (`nanogpt-sub`) · `meta_tools.py` · `agy_manager.py` · `jev_client.py`

---

## Core Configuration

Key toggles in `~/.config/agy/env` (mode `0600`; full template in [examples/profile.env.example](examples/profile.env.example)):

```bash
# Zero-token KV-cache guard (default: 1; set 0 to disable)
AGY_KV_GUARD="1"
# UDS daemon idle exit & VRAM unload timeout in seconds
AGY_IDLE_TIMEOUT="20"
# Local JSONL telemetry for optional Atlas activity viewer (0 disables; logs prompt snippets)
ATLAS_TELEMETRY="1"
# Optional OpenAI-compatible local SLM
ORCH_LLM_URL="http://127.0.0.1:11434/v1/chat/completions"
ORCH_LLM_MODEL="ornith-1.5-9b"
# Root directory searched by `ornith-check orient` / `warm`
ORCH_PROJECTS_DIR="~/projects"
# Optional local NLI fallback mode ("lite" skips loading NLI weights)
# ORCH_GATE_MODE="lite"
# Namespace for optional episodic memory
MEM0_USER="default"
```

---

## Verification

```bash
~/.config/agy/orchestrator/.venv/bin/python3 -m unittest discover -s tests/ -v
```

All **131 tests across 18 suites** run offline and isolated. Run `ornith-check eval` to benchmark a live local SLM endpoint.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — full Mermaid diagram, Evidence & Elimination contract, KV-cache telemetry, UDS IPC, hybrid retrieval, Map-Reduce worker design, and benchmarks.
- [docs/SECURITY.md](docs/SECURITY.md) — trust-boundary hardening reference (IPC, process/shell guards, SSRF/secret handling, parsing & anti-hallucination).
- [CHANGELOG.md](CHANGELOG.md) — chronological release history, A/B prompt metrics, and commit-level changes.
- [examples/profile.env.example](examples/profile.env.example) — generic configuration template for optional remote/self-hosted backends.

---

## License

MIT License — see [LICENSE](LICENSE).
