#!/usr/bin/env python3
"""
Sovereign Orchestrator - PostInvocation Hook for Antigravity CLI / AGY.
Fires after model & tool execution completes on every turn.
Runs change detection, triggers sem-index for mutated workspace files,
and evaluates durable knowledge filtering with DeBERTa-v3 to write to Mem0.
"""

import sys
import os
import json

ORCH_DIR = os.path.dirname(os.path.abspath(__file__))
if ORCH_DIR not in sys.path:
    sys.path.insert(0, ORCH_DIR)

from daemon import DaemonClient
from hook_pre_invocation import _is_safe_transcript_path, extract_user_request, is_mem0_bypass, read_transcript_tail_lines
import re

_DURABLE_KW_RE = re.compile(
    r"\b(?:remember|always|never|preference|rule|policy|config|architectural|invariant)\b",
    re.IGNORECASE,
)


def inspect_recent_transcript(transcript_path: str):
    """Extract latest prompt and chronological actions from transcript tail (confined + capped at 4 MiB)."""
    if not _is_safe_transcript_path(transcript_path) or not os.path.exists(transcript_path):
        return None, []
    try:
        file_size = os.path.getsize(transcript_path)
        for is_tail in (True, False):
            if is_tail:
                lines = read_transcript_tail_lines(transcript_path)
            else:
                max_bytes = 4 * 1024 * 1024
                with open(transcript_path, "rb") as f:
                    if file_size > max_bytes:
                        f.seek(file_size - max_bytes)
                        chunk = f.read()
                        nl = chunk.find(b"\n")
                        if nl != -1:
                            chunk = chunk[nl + 1:]
                    else:
                        chunk = f.read()
                lines = chunk.decode("utf-8", errors="ignore").splitlines()
            user_prompt = ""
            actions = []
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        continue
                    stype = data.get("type")
                    if stype == "USER_INPUT" and not user_prompt:
                        user_prompt = extract_user_request(data.get("content", ""))
                        break
                    elif stype == "PLANNER_RESPONSE":
                        for tc in (data.get("tool_calls") or []):
                            if isinstance(tc, dict):
                                actions.append(tc.get("name", ""))
                except Exception:
                    continue
            if user_prompt or not is_tail or file_size <= 262144:
                actions.reverse()
                return user_prompt, actions
        return None, []
    except Exception:
        return None, []


def main():
    try:
        raw_input = sys.stdin.read()
        if not raw_input:
            print("{}")
            return
        payload = json.loads(raw_input)
        if not isinstance(payload, dict):
            print("{}")
            return
    except Exception:
        print("{}")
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

    conv_id = str(payload.get("conversationId") or "")
    try:
        from telemetry import emit as _atlas_emit
    except Exception:
        def _atlas_emit(*_a, **_kw):
            pass

    if conv_id:
        _atlas_emit(f"agy:{conv_id}", "done", conv_id=conv_id, label=os.path.basename(cwd) or "AGY", meta={"cwd": cwd, "transcript": transcript_path})
    _atlas_emit("post_hook", "working", conv_id=conv_id, parent=f"agy:{conv_id}" if conv_id else "", label="Post-Turn Hook", meta={"cwd": cwd})

    kv_rec = None
    try:
        # Record real provider KV-cache hit/miss/drop telemetry from transcript.jsonl
        from post_turn_hook import record_real_kv_telemetry
        kv_rec = record_real_kv_telemetry(
            transcript_path=transcript_path,
            conversation_id=payload.get("conversationId"),
        )
        if kv_rec:
            inp = int(kv_rec.get("input_tokens") or 0)
            cr = int(kv_rec.get("cache_read_tokens") or 0)
            tot = inp + cr
            _atlas_emit("kv_guard", "done", conv_id=conv_id, parent="post_hook", label="KV Guard",
                        snippet=f"{kv_rec.get('event','?')} ({kv_rec.get('cause','')})",
                        meta={"tokens_in": inp, "kv_cache_read": cr,
                              "kv_hit_rate": round(cr / tot, 3) if tot > 0 else 0.0,
                              "event": kv_rec.get("event", ""), "cause": kv_rec.get("cause", "")})
    except Exception:
        pass

    user_prompt, actions = inspect_recent_transcript(transcript_path)
    if not user_prompt:
        _atlas_emit("post_hook", "done", conv_id=conv_id, parent=f"agy:{conv_id}" if conv_id else "", label="Post-Turn Hook")
        print("{}")
        return

    hook = None
    try:
        # Enforce zero-persistence / Mem0 bypass pragma
        if is_mem0_bypass(user_prompt):
            _atlas_emit("post_hook", "done", conv_id=conv_id, parent=f"agy:{conv_id}" if conv_id else "", label="Post-Turn Hook", snippet="mem0 bypass")
            print("{}")
            return

        # Check if durable memory filter is needed (word-boundary match avoids e.g. 'nevertheless')
        if _DURABLE_KW_RE.search(user_prompt):
            client = DaemonClient()
            resp = client.send_request({
                "action": "filter_post_turn",
                "user_prompt": user_prompt,
                "summary": f"Executed actions: {', '.join(actions) if actions else 'Discussion'}",
                "conv_id": conv_id,
            })
            if resp and float(resp.get("is_durable_knowledge", 0.0)) > 0.85:
                from post_turn_hook import PostTurnHook
                hook = PostTurnHook()
                clean_directive = user_prompt.strip().replace("User Directive:", "").strip()[:600]
                if clean_directive:
                    hook._consolidate_and_commit_memory(f"User Directive: {clean_directive}")
    except Exception:
        pass

    try:
        # Detect commit divergence or workspace modifications and dispatch async reindexing
        if hook is None:
            from post_turn_hook import PostTurnHook
            hook = PostTurnHook()
        hook.detect_changes_and_reindex(cwd=cwd)
    except Exception:
        pass

    try:
        # Debounced non-blocking local repo_intel skeleton refresh (max once / 10m per repo)
        if any(a in ("edit_file", "write_file", "run_command") for a in actions):
            from ornith_triage import maybe_refresh_repo_intel_async
            maybe_refresh_repo_intel_async(cwd)
    except Exception:
        pass

    _atlas_emit("post_hook", "done", conv_id=conv_id, parent=f"agy:{conv_id}" if conv_id else "", label="Post-Turn Hook", snippet=", ".join(actions[:4]) or "completed", meta={"actions": actions[:8]})
    print("{}")


if __name__ == "__main__":
    main()
