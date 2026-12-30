#!/usr/bin/env python3
"""
Sovereign Orchestrator - PreInvocation Hook for Antigravity CLI / AGY.
Fires before model invocation on every turn.
Runs DeBERTa-v3-large neural gating on CUDA (on-demand VRAM, instant unload),
runs targeted vector retrieval (Mem0 + codebase), and injects dynamic directives.
"""

import sys
import os
import json
import re
import subprocess

# Add orchestrator directory to python path
ORCH_DIR = os.path.dirname(os.path.abspath(__file__))
if ORCH_DIR not in sys.path:
    sys.path.insert(0, ORCH_DIR)

from daemon import DaemonClient
from retrieval import TargetedVectorRetriever

MEM0_BYPASS_TAGS = (
    "mem0_bypass",
    "zero_persistence",
    "mem0 bypass",
    "zero persistence",
    "do not log this session",
)


def is_mem0_bypass(prompt: str) -> bool:
    """Check whether the user prompt explicitly opted out of Mem0 persistence."""
    prompt_lower = (prompt or "").lower()
    return any(tag in prompt_lower for tag in MEM0_BYPASS_TAGS)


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


def get_latest_user_prompt(transcript_path: str) -> str:
    """Read backwards from transcript to find the latest USER_INPUT."""
    if not transcript_path or not os.path.exists(transcript_path):
        return ""
    try:
        for lines_fn in (
            lambda: read_transcript_tail_lines(transcript_path),
            lambda: open(transcript_path, "r", encoding="utf-8", errors="ignore").read().splitlines(),
        ):
            for line in reversed(lines_fn()):
                line = line.strip()
                if not line or '"USER_INPUT"' not in line:
                    continue
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and data.get("type") == "USER_INPUT":
                        return extract_user_request(data.get("content", ""))
                except Exception:
                    continue
            if os.path.getsize(transcript_path) <= 262144:
                break
    except Exception:
        pass
    return ""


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

    user_prompt = get_latest_user_prompt(transcript_path)
    if not user_prompt:
        print(json.dumps({"injectSteps": []}))
        return

    try:
        # Phase 1: Single-session DeBERTa Neural Gating + Skill Routing + Fix Lookup
        client = DaemonClient()
        resp = client.pre_turn(user_prompt=user_prompt, cwd=cwd, fix_threshold=0.80)

        scores = resp.get("scores", {}) if isinstance(resp, dict) else {}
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
            try:
                retriever = TargetedVectorRetriever()
                ret_ctx = retriever.retrieve(
                    user_prompt=user_prompt,
                    codebase_gate=cb_gate,
                    mem0_gate=mem_gate,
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
            except Exception as e:
                pass

        # Phase 3: Build Injected Directives
        gating_summary = ", ".join(f"{k.replace('needs_', '')}={v:.2f}" for k, v in scores.items())
        directive_parts = [
            f"[Sovereign Orchestrator | DeBERTa-v3 Neural Gating Active]",
            f"Gating: {gating_summary}",
            "Mandatory Policies: Ponytail minimal diff policy strictly enforced (no redundant prose, minimal targeted edits, stdlib/native first). Silent reuse-first gate. Search before reading whole files.",
        ]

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

        # 3. All DPMS monitors off
        try:
            res_dpms = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=2)
            if res_dpms.returncode == 0 and res_dpms.stdout.strip():
                mon_data = json.loads(res_dpms.stdout)
                if mon_data and all(not m.get("dpmsStatus", True) for m in mon_data):
                    is_away = True
                    away_reasons.append("All Hyprland monitors powered off (DPMS off)")
        except Exception:
            pass

        # 4. SSH session detected
        if os.getenv("SSH_CONNECTION") or os.getenv("SSH_CLIENT") or os.getenv("SSH_TTY"):
            is_away = True
            away_reasons.append("Connected via remote SSH session")

        if is_away:
            reasons_str = "; ".join(away_reasons)
            away_thread_id = None
            try:
                voice_hub_dir = os.path.expanduser("~/1_Projects/agy-voice-hub")
                if os.path.isdir(voice_hub_dir) and voice_hub_dir not in sys.path:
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

            thread_directive = f"3. An isolated Discord thread has been spawned for this session: Thread ID `{away_thread_id}`. Route updates via `/home/john/scripts/discord_voice_bot.py --channel {away_thread_id} --summary ...`\n" if away_thread_id else ""

            directive_parts.append(
                f"[REMOTE / AWAY MODE DETECTED: {reasons_str}]\n"
                f"John is NOT at his desk. When finishing a task, reaching a milestone, or requiring input:\n"
                f"1. Post summaries and screenshots into his dedicated Telegram Forum Topic using `/home/john/scripts/telegram_voice.py --summary ...`\n"
                f"2. High-priority voice briefing/decision can be dispatched via Discord voice (`/home/john/scripts/discord_voice_bot.py --voice ...`).\n"
                f"{thread_directive}"
                f"Do not wait for terminal input at the desk."
            )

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
