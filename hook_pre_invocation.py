#!/usr/bin/env python3
"""
Sovereign Orchestrator - PreInvocation Hook for Antigravity CLI / AGY.
Fires before model invocation on every turn.
Runs DeBERTa-v3-large neural gating on CUDA (on-demand VRAM, instant unload),
runs targeted vector retrieval (Mem0 + codebase), and injects dynamic directives.
"""

import sys
import os
import concurrent.futures
import fcntl
import json
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone

# Add orchestrator directory to python path
ORCH_DIR = os.path.dirname(os.path.abspath(__file__))
if ORCH_DIR not in sys.path:
    sys.path.insert(0, ORCH_DIR)

from daemon import DaemonClient

MEM0_BYPASS_TAGS = (
    "mem0_bypass",
    "zero_persistence",
    "mem0 bypass",
    "zero persistence",
    "do not log this session",
)


_MEM0_BYPASS_RE = re.compile(
    r"(?:^\s*\[?\s*(?:mem0_bypass|zero_persistence|mem0 bypass|zero persistence|do not log this session)\s*\]?\s*[:.]?\s*$|"
    r"\[(?:mem0_bypass|zero_persistence)\])",
    re.IGNORECASE | re.MULTILINE,
)


def is_mem0_bypass(prompt: str) -> bool:
    """Check whether the user prompt explicitly opted out of Mem0 persistence (anchored, not arbitrary substring)."""
    return bool(prompt and _MEM0_BYPASS_RE.search(prompt))


def _is_safe_transcript_path(transcript_path: str) -> bool:
    """Confine transcriptPath reads to uid-owned .jsonl files under known AGY or temp roots."""
    if not transcript_path or not isinstance(transcript_path, str):
        return False
    try:
        real = os.path.realpath(transcript_path)
        if not real.endswith(".jsonl"):
            return False
        st = os.lstat(real)
        if st.st_uid != os.getuid():
            return False
        allowed_roots = (
            os.path.realpath(os.path.expanduser("~/.gemini")),
            os.path.realpath(tempfile.gettempdir()),
        )
        return any(real == r or real.startswith(r + os.sep) for r in allowed_roots)
    except OSError:
        return False


def extract_user_request(raw_text: str) -> str:
    """Extract clean user request text from raw transcript content."""
    if not raw_text:
        return ""
    match = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", raw_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def read_transcript_tail_lines(transcript_path: str, tail_bytes: int = 262144):
    """Read trailing lines from a JSONL transcript without loading huge files eagerly."""
    size = os.path.getsize(transcript_path)
    with open(transcript_path, "rb") as f:
        if size > tail_bytes:
            f.seek(size - tail_bytes)
            chunk = f.read()
            nl = chunk.find(b"\n")
            if nl != -1:
                chunk = chunk[nl + 1:]
        else:
            chunk = f.read()
    return chunk.decode("utf-8", errors="ignore").splitlines()


def _is_fresh_user_turn(transcript_path: str) -> bool:
    """Return True only when the latest transcript record is a fresh USER_INPUT (not a tool-result resume)."""
    if not _is_safe_transcript_path(transcript_path) or not os.path.exists(transcript_path):
        return False
    try:
        for line in reversed(read_transcript_tail_lines(transcript_path, tail_bytes=65536)):
            s = line.strip()
            if not s:
                continue
            data = json.loads(s)
            if isinstance(data, dict):
                return data.get("type") == "USER_INPUT"
            return False
    except Exception:
        return False
    return False


def get_latest_user_prompt(transcript_path: str) -> str:
    """Read backwards from transcript to find the latest USER_INPUT (confined + capped)."""
    if not _is_safe_transcript_path(transcript_path) or not os.path.exists(transcript_path):
        return ""
    try:
        max_bytes = 4 * 1024 * 1024
        size = os.path.getsize(transcript_path)
        for is_tail in (True, False):
            if is_tail:
                lines = read_transcript_tail_lines(transcript_path)
            else:
                lines = read_transcript_tail_lines(transcript_path, tail_bytes=max_bytes)
            for line in reversed(lines):
                line = line.strip()
                if not line or '"USER_INPUT"' not in line:
                    continue
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and data.get("type") == "USER_INPUT":
                        return extract_user_request(data.get("content", ""))
                except Exception:
                    continue
            if size <= 262144:
                break
    except Exception:
        pass
    return ""


KV_GUARD_STATE_PATH = os.path.expanduser("~/.cache/agy/kv_guard_state.json")
KV_COLD_CTX_THRESHOLD = 150_000
KV_COLD_IDLE_SECONDS = 300.0
KV_MODEL_SWITCH_CTX_THRESHOLD = 100_000
KV_GRACE_SECONDS = 120.0
_MODEL_ID_RE = re.compile(r"^[a-z0-9.\-]+$")


def _parse_iso_ts(raw_ts: str):
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def read_last_model_state(transcript_path: str):
    """Return latest PLANNER_RESPONSE token/time/model metadata from transcript tail."""
    if not _is_safe_transcript_path(transcript_path) or not os.path.exists(transcript_path):
        return None
    try:
        file_size = os.path.getsize(transcript_path)
        for tail_bytes in (262144, 1_048_576):
            for line in reversed(read_transcript_tail_lines(transcript_path, tail_bytes=tail_bytes)):
                if '"PLANNER_RESPONSE"' not in line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                if not isinstance(data, dict) or data.get("type") != "PLANNER_RESPONSE":
                    continue
                inp = data.get("input_tokens")
                cr = data.get("cache_read_tokens")
                if inp is None or cr is None:
                    continue
                return {
                    "step_index": int(data.get("step_index") or 0),
                    "input_tokens": int(inp),
                    "cache_read_tokens": int(cr),
                    "model": str(data.get("model") or "").strip().lower(),
                    "ts": _parse_iso_ts(data.get("created_at", "")),
                }
            if file_size <= tail_bytes:
                break
    except Exception:
        pass
    return None


def _check_kv_guard(
    payload: dict,
    transcript_path: str,
    user_prompt: str,
    state_path: str = KV_GUARD_STATE_PATH,
    now_ts=None,
):
    """
    Zero-token PreInvocation guard: blocks cold huge resumes (>=150k ctx & >=5m idle)
    and huge mid-session model switches (>=100k ctx) once before calling the model.
    Re-sending within KV_GRACE_SECONDS lets the turn proceed normally.
    """
    if os.getenv("AGY_KV_GUARD", "1") == "0":
        return None
    prompt_l = (user_prompt or "").strip().lower()
    if (
        not prompt_l
        or prompt_l.startswith("/compact")
        or "[nocacheguard]" in prompt_l
        or "skip compact" in prompt_l
    ):
        return None

    last = read_last_model_state(transcript_path)
    if not last:
        return None

    now = float(now_ts if now_ts is not None else time.time())
    prev_ctx = last["input_tokens"] + last["cache_read_tokens"]
    idle_s = (now - last["ts"]) if last["ts"] is not None else 0.0
    cur_model = str(payload.get("modelName") or "").strip().lower()
    prev_model = last["model"]

    reason = None
    msg = ""
    if prev_ctx >= KV_COLD_CTX_THRESHOLD and idle_s >= KV_COLD_IDLE_SECONDS:
        reason = "cold_resume"
        mins = int(idle_s // 60)
        msg = (
            f"[KV-Cache Guard — 0 tokens sent] This thread has ~{prev_ctx // 1000}k tokens "
            f"and has been idle {mins}m (>=5m TTL cliff). Sending now will likely re-prefill "
            f"cold at 1.0x. Run `/compact`, or run `agy-handover --launch` in a terminal "
            f"(0 quota) — or re-send within 2m to proceed anyway (or include [nocacheguard])."
        )
    elif (
        prev_ctx >= KV_MODEL_SWITCH_CTX_THRESHOLD
        and cur_model
        and prev_model
        and _MODEL_ID_RE.match(cur_model)
        and _MODEL_ID_RE.match(prev_model)
        and cur_model != prev_model
    ):
        reason = "model_switch"
        msg = (
            f"[KV-Cache Guard — 0 tokens sent] Switching model ({prev_model} -> {cur_model}) "
            f"inside a ~{prev_ctx // 1000}k-token thread wipes KV-cache reuse. Use a subagent "
            f"or fresh chat instead — or re-send within 2m to proceed anyway (or include [nocacheguard])."
        )

    if not reason:
        return None

    conv_key = str(payload.get("conversationId") or transcript_path)
    state_dir = os.path.dirname(os.path.abspath(state_path))
    lock_fd = None
    try:
        os.makedirs(state_dir, mode=0o700, exist_ok=True)
        lfd = os.open(os.path.join(state_dir, ".kv_guard.lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        lock_fd = os.fdopen(lfd, "a+")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
    except Exception:
        pass

    try:
        state = {}
        try:
            if os.path.exists(state_path):
                with open(state_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        state = loaded
        except Exception:
            state = {}

        def _safe_ts(val) -> float:
            try:
                return float(val or 0.0)
            except (TypeError, ValueError):
                return 0.0

        entry = state.get(conv_key)
        if (
            isinstance(entry, dict)
            and entry.get("step_index") == last["step_index"]
            and entry.get("reason") == reason
            and (now - _safe_ts(entry.get("warned_at"))) <= KV_GRACE_SECONDS
        ):
            return None

        state[conv_key] = {
            "step_index": last["step_index"],
            "reason": reason,
            "warned_at": now,
        }
        try:
            clean_state = {k: v for k, v in state.items() if isinstance(v, dict)}
            if len(clean_state) > 200:
                newest = sorted(
                    clean_state.items(),
                    key=lambda kv: _safe_ts(kv[1].get("warned_at")),
                    reverse=True,
                )[:100]
                clean_state = dict(newest)
            fd, tmp = tempfile.mkstemp(dir=state_dir, prefix=".kv_guard_")
            handed_off = False
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    handed_off = True
                    json.dump(clean_state, f)
                os.replace(tmp, state_path)
            except Exception:
                if not handed_off:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                if os.path.exists(tmp):
                    os.unlink(tmp)
        except Exception:
            pass
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                lock_fd.close()
            except Exception:
                pass

    return {
        "injectSteps": [{"errorMessage": {"userMessage": msg}}],
        "terminationBehavior": "terminate",
    }


def main():
    try:
        raw_input = sys.stdin.read()
        if not raw_input:
            print(json.dumps({"injectSteps": []}))
            return

        payload = json.loads(raw_input)
        if not isinstance(payload, dict):
            print(json.dumps({"injectSteps": []}))
            return
        invocation_num = int(payload.get("invocationNum") or 1)
    except Exception:
        print(json.dumps({"injectSteps": []}))
        return

    # Only run DeBERTa gating on the initial model call for a user prompt (invocation 1)
    if invocation_num > 1:
        print(json.dumps({"injectSteps": []}))
        return

    transcript_path = payload.get("transcriptPath", "")
    if not isinstance(transcript_path, str):
        transcript_path = ""
    workspace_paths = payload.get("workspacePaths", [])
    cwd = (
        workspace_paths[0]
        if isinstance(workspace_paths, list) and workspace_paths and isinstance(workspace_paths[0], str)
        else os.getcwd()
    )

    user_prompt = payload.get("lastUserInput").strip() if isinstance(payload.get("lastUserInput"), str) else ""
    if not user_prompt:
        user_prompt = get_latest_user_prompt(transcript_path)
    if not user_prompt:
        print(json.dumps({"injectSteps": []}))
        return

    conv_id = str(payload.get("conversationId") or "")
    model_name = str(payload.get("modelName") or "")
    trace_id = f"{conv_id[:8] or 'anon'}:{int(time.time() * 1000)}"
    try:
        from telemetry import emit as _atlas_emit
    except Exception:
        def _atlas_emit(*_a, **_kw):
            pass

    _atlas_emit("user", "done", trace_id=trace_id, conv_id=conv_id, label="User Prompt", snippet=user_prompt, meta={"cwd": cwd})
    _atlas_emit("pre_hook", "working", trace_id=trace_id, conv_id=conv_id, parent="user", label="Pre-Turn Hook", snippet=user_prompt, meta={"cwd": cwd})

    # Phase 0: Zero-token KV-cache cold-resume / model-switch guard (before daemon/model call)
    guard_resp = _check_kv_guard(payload, transcript_path, user_prompt)
    if guard_resp is not None:
        _atlas_emit("kv_guard", "waiting", trace_id=trace_id, conv_id=conv_id, parent="pre_hook", label="KV Guard", snippet="Cold-resume / model-switch warning")
        _atlas_emit("pre_hook", "done", trace_id=trace_id, conv_id=conv_id, parent="user", label="Pre-Turn Hook", snippet="Blocked by KV Guard")
        print(json.dumps(guard_resp))
        return

    try:
        # Phase 1: Single-session DeBERTa Neural Gating + Skill Routing + Fix Lookup
        client = DaemonClient()
        resp = client.pre_turn(
            user_prompt=user_prompt,
            cwd=cwd,
            fix_threshold=0.80,
            trace_id=trace_id,
            conv_id=conv_id,
        )

        scores = resp.get("scores", {}) if isinstance(resp, dict) else {}
        backend = resp.get("backend", "deberta") if isinstance(resp, dict) else "unknown"
        fix_directive = resp.get("fix_directive", "") if isinstance(resp, dict) else ""
        skill_directive = resp.get("skill_directive", "") if isinstance(resp, dict) else ""

        # Phase 2: Targeted Vector Retrieval
        cb_gate = scores.get("needs_codebase_search", 0.0)
        mem_gate = scores.get("needs_user_memory", 0.0)
        if is_mem0_bypass(user_prompt):
            mem_gate = 0.0

        retrieval_text = ""
        pre_scope_text = ""
        repo_overview_text = ""
        if cb_gate > 0.5 or mem_gate > 0.5:
            _atlas_emit("retrieval", "working", trace_id=trace_id, conv_id=conv_id, parent="pre_hook", label="Mem0 + Code Retrieval", snippet=user_prompt, meta={"cb_gate": cb_gate, "mem_gate": mem_gate})
            t_ret = time.monotonic()
            try:
                from retrieval import TargetedVectorRetriever
                retriever = TargetedVectorRetriever()
                ret_ctx = retriever.retrieve(
                    user_prompt=user_prompt,
                    codebase_gate=cb_gate,
                    mem0_gate=mem_gate,
                    cwd=cwd,
                )
                formatted = ret_ctx.get("formatted_context", "")
                pre_scope = ret_ctx.get("pre_resolved_scope", "")
                repo_overview = ret_ctx.get("repo_intel_overview", "")
                if pre_scope:
                    pre_scope_text = pre_scope
                elif repo_overview:
                    repo_overview_text = repo_overview
                if formatted and formatted != pre_scope:
                    retrieval_text = f"### Retrieved Codebase References & Directives:\n{formatted}"
                _atlas_emit("retrieval", "done", trace_id=trace_id, conv_id=conv_id, parent="pre_hook", label="Mem0 + Code Retrieval", snippet="context injected" if (pre_scope_text or repo_overview_text or retrieval_text) else "no hits", meta={"elapsed_ms": int((time.monotonic() - t_ret) * 1000), "cb_gate": cb_gate, "mem_gate": mem_gate})
            except Exception as e:
                _atlas_emit("retrieval", "error", trace_id=trace_id, conv_id=conv_id, parent="pre_hook", label="Mem0 + Code Retrieval", meta={"error": str(e)[:120]})

        # Phase 3: Build compact ephemeral directives (silent on zero-signal turns)
        active_gates = [f"{k.replace('needs_', '')}={v:.2f}" for k, v in scores.items() if v > 0.50]
        directive_parts = []
        if active_gates:
            directive_parts.append(f"[Sovereign Orchestrator] Active gates: {', '.join(active_gates)}")

        if pre_scope_text:
            directive_parts.append(pre_scope_text)
        elif repo_overview_text:
            directive_parts.append(repo_overview_text)
        if retrieval_text:
            directive_parts.append(retrieval_text)

        # Phase 2.5: Episodic Troubleshooting Fix Retrieval (already fetched in pre_turn)
        if fix_directive:
            directive_parts.append(f"### Verified Prior Troubleshooting Solutions:\n{fix_directive}")

        # Phase 2.6: Ephemeral Skill & Semi-Auto Playbook Routing (KV-cache safe)
        if skill_directive:
            directive_parts.append(skill_directive)

        # Phase 2.7: Fail-open Local Auto-Triage (ONLY on fresh USER_INPUT with high-precision cues) & Repo State Card
        try:
            from ornith_triage import auto_triage_for_prompt, build_repo_state_card, is_diagnostic_prompt
            fresh_turn = _is_fresh_user_turn(transcript_path)
            want_triage = fresh_turn and is_diagnostic_prompt(user_prompt)
            want_repo = fresh_turn and cb_gate > 0.5 and not pre_scope_text
            if want_triage or want_repo:
                ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)
                try:
                    f_triage = ex.submit(auto_triage_for_prompt, user_prompt, cwd) if want_triage else None
                    f_repo = ex.submit(build_repo_state_card, cwd) if want_repo else None
                    deadline = time.monotonic() + 4.0
                    if f_triage is not None:
                        try:
                            rem = max(0.05, deadline - time.monotonic())
                            triage_card = f_triage.result(timeout=rem)
                            if triage_card is not None:
                                directive_parts.append(triage_card.format_markdown())
                        except Exception:
                            directive_parts.append("[Auto-Triage] Timed out or unavailable; run `ornith-check crash` manually if needed.")
                    if f_repo is not None:
                        try:
                            rem = max(0.05, deadline - time.monotonic())
                            repo_card = f_repo.result(timeout=rem)
                            if repo_card is not None:
                                directive_parts.append(repo_card.format_markdown(max_signals=6))
                        except Exception:
                            pass
                finally:
                    ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

        # Detect Away / Headless / SSH Mode
        is_away = False
        away_reasons = []

        # 1. Semantic away intent (avoids false positives like 'refactor this away' or 'throw away')
        away_patterns = [
            r"\b(?:i\s+am|i\'?m|i\s+will\s+be|i\'?ll\s+be|going|heading|stepping|step)\s+away\b",
            r"\baway\s+from\s+(?:my\s+)?(?:desk|pc|computer|screen)\b",
            r"\bnot\s+(?:at|on|in\s+front\s+of)\s+(?:my\s+)?(?:desk|pc|computer|screen)\b",
            r"\b(?:leave|leaving)\s+(?:my\s+)?(?:desk|pc|computer)\b",
            r"\bafk\b",
        ]
        if any(re.search(pat, user_prompt, re.IGNORECASE) for pat in away_patterns):
            is_away = True
            away_reasons.append("Prompt indicates user is stepping away / not at desk")

        # 2. Super+Shift+H Headless mode flag (prefer XDG_RUNTIME_DIR; accept /tmp only if owned by uid)
        runtime_flag = (
            os.path.join(os.environ["XDG_RUNTIME_DIR"], "headless_away_mode")
            if os.environ.get("XDG_RUNTIME_DIR")
            else ""
        )
        tmp_flag = "/tmp/headless_away_mode"
        flag_path = None
        if runtime_flag and os.path.exists(runtime_flag):
            flag_path = runtime_flag
        elif os.path.exists(tmp_flag):
            try:
                if os.stat(tmp_flag).st_uid == os.getuid():
                    flag_path = tmp_flag
            except OSError:
                pass
        if flag_path:
            is_away = True
            away_reasons.append(f"Headless Away power-saving mode active ({flag_path})")

        # 3. SSH session detected (cheap env check before spawning hyprctl)
        if os.getenv("SSH_CONNECTION") or os.getenv("SSH_CLIENT") or os.getenv("SSH_TTY"):
            is_away = True
            away_reasons.append("Connected via remote SSH session")

        # 4. All DPMS monitors off (optional Hyprland check; skip if away already detected)
        if not is_away and shutil.which("hyprctl"):
            try:
                res_dpms = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=2)
                if res_dpms.returncode == 0 and res_dpms.stdout.strip():
                    mon_data = json.loads(res_dpms.stdout)
                    if mon_data and all(not m.get("dpmsStatus", True) for m in mon_data):
                        is_away = True
                        away_reasons.append("All display monitors powered off (DPMS off)")
            except Exception:
                pass

        if is_away:
            reasons_str = "; ".join(away_reasons)
            away_thread_id = None
            voice_hub_dir = os.path.expanduser(os.getenv("ORCH_VOICE_HUB_DIR", "").strip())
            if voice_hub_dir and os.path.isdir(voice_hub_dir):
                try:
                    if voice_hub_dir not in sys.path:
                        sys.path.insert(0, voice_hub_dir)
                    from agy_voice.discord_hub import get_or_create_workflow_thread
                    conv_tag = "session"
                    if transcript_path:
                        parts = transcript_path.split("/")
                        for p in parts:
                            if len(p) == 36 and p.count("-") == 4:
                                conv_tag = p[:8]
                                break
                    thread_name = f"Away: AGY [{conv_tag}] ({os.path.basename(cwd) or '~'})"
                    away_thread_id = get_or_create_workflow_thread(thread_name)
                except Exception:
                    pass

            safe_tid = str(away_thread_id).strip() if away_thread_id else ""
            if not re.match(r"^\d{1,20}$", safe_tid):
                safe_tid = ""
            user_label = os.getenv("ORCH_USER_LABEL", "The user").strip() or "The user"
            tg_cmd = os.getenv("ORCH_AWAY_TELEGRAM_CMD", "").strip()
            dc_cmd = os.getenv("ORCH_AWAY_DISCORD_CMD", "").strip()
            notify_lines = []
            if tg_cmd:
                notify_lines.append(f"- Post summaries via `{tg_cmd} --summary ...`")
            if dc_cmd:
                notify_lines.append(f"- High-priority voice briefing via `{dc_cmd} --voice ...`")
            if safe_tid and dc_cmd:
                notify_lines.append(f"- Session thread ID `{safe_tid}`: route updates via `{dc_cmd} --channel {safe_tid} --summary ...`")
            notify_block = ("\n".join(notify_lines) + "\n") if notify_lines else ""

            if notify_block:
                away_body = (
                    f"{user_label} is NOT at the desk. When finishing a task, reaching a milestone, or requiring input:\n"
                    f"{notify_block}"
                )
            else:
                away_body = f"{user_label} is NOT at the desk.\n"

            directive_parts.append(
                f"[REMOTE / AWAY MODE DETECTED: {reasons_str}]\n"
                f"{away_body}"
                f"Do not wait for terminal input at the desk."
            )

        _atlas_emit("pre_hook", "done", trace_id=trace_id, conv_id=conv_id, parent="user", label="Pre-Turn Hook", snippet=", ".join(active_gates) or "clean pass", meta={"backend": backend, "gates": active_gates, "away": is_away})
        if conv_id:
            _atlas_emit(f"agy:{conv_id}", "working", trace_id=trace_id, conv_id=conv_id, parent="pre_hook", model=model_name, label=os.path.basename(cwd) or "AGY", snippet=user_prompt, meta={"cwd": cwd, "transcript": transcript_path})

        if not directive_parts:
            print(json.dumps({"injectSteps": []}))
            return

        injected_message = "\n".join(directive_parts)

        result = {
            "injectSteps": [
                {
                    "ephemeralMessage": injected_message
                }
            ]
        }
        print(json.dumps(result))

    except Exception:
        # Fail safe: never crash the CLI
        print(json.dumps({"injectSteps": []}))


if __name__ == "__main__":
    main()
