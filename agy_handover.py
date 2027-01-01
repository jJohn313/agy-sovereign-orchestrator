#!/usr/bin/env python3
"""
agy-handover: 0-Gemini-quota conversation handover tool.

Reads an AGY transcript.jsonl (stripping raw tool dumps, thinking blocks, and
system noise), redacts secrets BEFORE truncation, summarizes via a local/remote
ornith-1.5-9b (rolling chunked summary for arbitrarily large chats) with a
deterministic no-LLM fallback, saves the brief (0600 inside 0700 dir), and
hands off via ConversationService/CreateConversation (inside AGY) or clipboard /
--launch (from a plain shell).
"""

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

BRAIN_DIR = os.path.expanduser("~/.gemini/antigravity-cli/brain")
HANDOVER_DIR = os.path.expanduser("~/.cache/agy/handovers")
DEFAULT_KEY_FILE = os.path.expanduser("~/.config/agy/llm_api_key")
DEFAULT_SSH_HOST = os.getenv("ORNITH_SSH_HOST", os.getenv("ORCH_REMOTE_HOST", ""))
DEFAULT_MODEL = os.getenv("ORNITH_MODEL", "ornith-1.5-9b")
DEFAULT_CHUNK_CHARS = 24_000  # conservative for dense code/JSON inside 32k/slot (-c 65536 -np 2)
MAX_RUNNING_CHARS = 6_000
MAX_CHUNKS = 12
REMOTE_TIMEOUT_S = 90

# Secret redaction patterns (always applied BEFORE truncation and on final brief)
_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----", re.DOTALL), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*"), "[REDACTED_PRIVATE_KEY_TRUNCATED]"),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"), "[REDACTED_BOT_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)[^/\s@]+(@)"), r"\1[REDACTED]\2"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{16,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(Basic\s+)[A-Za-z0-9+/=]{12,}"), r"\1[REDACTED_BASIC_AUTH]"),
    (re.compile(r"(?i)(PrivateKey\s*=\s*)[A-Za-z0-9+/=]{32,}"), r"\1[REDACTED_WIREGUARD_KEY]"),
    (re.compile(r"(?i)([\"']?(?:[A-Z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|CLIENT[_-]?SECRET|CSRF[_-]?TOKEN|PRIVATE[_-]?KEY|BOT[_-]?TOKEN|SECRET|TOKEN|PASSWORD|PASSWD))[\"']?\s*[:=]\s*[\"']?)[^\s\"',;}]{8,}"), r"\1[REDACTED]"),
]

_USER_REQ_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)
_THINK_BALANCED_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_STEP_IDX_RE = re.compile(r'"step_index"\s*:\s*(\d+)')

_EDIT_TOOLS = {"edit_file", "write_file", "delete_file"}
_READ_TOOLS = {"read_file"}

_SYSTEM_PROMPT = (
    "You write concise, accurate engineering handover briefs so a fresh coding "
    "agent can continue work seamlessly with zero lost decisions. Preserve exact "
    "file paths, symbol names, commands, test counts, errors, constraints, and "
    "open questions. Never invent details not present in the input. Be terse "
    "and structured in Markdown."
)


def redact_secrets(text: str) -> str:
    if not text:
        return ""
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _strip_think_tags(content: str) -> str:
    text = _THINK_BALANCED_RE.sub("", content or "")
    # If Jinja template pre-filled <think>, output may start mid-reasoning and contain only </think>
    parts = _THINK_CLOSE_RE.split(text)
    if len(parts) > 1:
        text = parts[-1]
    text = _THINK_UNCLOSED_RE.sub("", text)
    return text.strip()


def _extract_llm_content(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices") or []
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    if not isinstance(msg, dict):
        return ""
    return _strip_think_tags(str(msg.get("content") or ""))


def _parse_iso_ts(raw: str) -> Optional[float]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _fmt_age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d{(s % 86400) // 3600}h"


def _extract_user_request(raw: str) -> str:
    if not raw:
        return ""
    m = _USER_REQ_RE.search(raw)
    return (m.group(1) if m else raw).strip()


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    suffix = " ...[truncated]"
    keep = max(0, limit - len(suffix))
    return text[:keep].rstrip() + suffix


def _safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_ctx_tokens(rec: Dict[str, Any]) -> Optional[int]:
    inp = rec.get("input_tokens")
    cr = rec.get("cache_read_tokens")
    if inp is None and cr is None:
        return None
    try:
        return int(inp or 0) + int(cr or 0)
    except (TypeError, ValueError):
        return None


def _find_conversations(brain_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    root = brain_dir or BRAIN_DIR
    if not os.path.isdir(root):
        return []
    items = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                if not _UUID_RE.match(entry.name):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    tpath = os.path.join(entry.path, ".system_generated", "logs", "transcript.jsonl")
                    st = os.lstat(tpath)
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    items.append({"id": entry.name, "path": tpath, "mtime": st.st_mtime, "size": st.st_size})
                except OSError:
                    continue
    except OSError:
        return []
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def resolve_transcript(target_id: Optional[str] = None, brain_dir: Optional[str] = None) -> Tuple[str, str]:
    """Return (conversation_id, transcript_path) or raise ValueError."""
    root = brain_dir or BRAIN_DIR
    convs = _find_conversations(root)
    if not convs:
        raise ValueError(f"No AGY transcripts found under {root}")

    want = (target_id or os.getenv("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
    if not want:
        non_empty = [c for c in convs if c["size"] > 0]
        pick = non_empty[0] if non_empty else convs[0]
        return pick["id"], pick["path"]

    want_l = want.lower()
    exact = [c for c in convs if c["id"].lower() == want_l]
    if exact:
        return exact[0]["id"], exact[0]["path"]

    pref = [c for c in convs if c["id"].lower().startswith(want_l)]
    if len(pref) == 1:
        return pref[0]["id"], pref[0]["path"]
    if len(pref) > 1:
        ids = ", ".join(c["id"][:8] for c in pref[:5])
        raise ValueError(f"Ambiguous conversation prefix '{want}': matches {ids}")
    raise ValueError(f"Conversation '{want}' not found under {root}")


def _quick_preview(path: str) -> Tuple[str, int, float]:
    """Return (redacted_first_user_prompt_preview, last_ctx_tokens, last_ts)."""
    preview = ""
    last_ctx = 0
    last_ts = 0.0
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not preview and '"USER_INPUT"' in line:
                    d = _safe_json_loads(line)
                    if d and d.get("type") == "USER_INPUT":
                        raw = redact_secrets(_extract_user_request(str(d.get("content") or "")))
                        preview = raw.replace("\n", " ")[:70]
                if '"PLANNER_RESPONSE"' in line:
                    d = _safe_json_loads(line)
                    if d and d.get("type") == "PLANNER_RESPONSE":
                        ctx = _parse_ctx_tokens(d)
                        if ctx is not None:
                            last_ctx = ctx
                        ts = _parse_iso_ts(str(d.get("created_at") or ""))
                        if ts:
                            last_ts = ts
    except OSError:
        pass
    return preview, last_ctx, last_ts


def list_conversations(limit: int = 10, brain_dir: Optional[str] = None) -> None:
    convs = _find_conversations(brain_dir)[:limit]
    now = datetime.now(timezone.utc).timestamp()
    print(f"{'ID':10} {'IDLE':>7} {'CTX':>7} {'KB':>7}  PROMPT")
    for c in convs:
        preview, ctx, last_ts = _quick_preview(c["path"])
        age = _fmt_age(now - (last_ts or c["mtime"]))
        ctx_s = f"{ctx // 1000}k" if ctx >= 1000 else str(ctx)
        print(f"{c['id'][:8]:10} {age:>7} {ctx_s:>7} {c['size'] // 1024:>7}  {preview}")


def _unwrap_arg(val: Any) -> str:
    """Transcript tool_call args are sometimes double-JSON-encoded strings."""
    if isinstance(val, str):
        s = val.strip()
        if s.startswith('"') and s.endswith('"'):
            try:
                inner = json.loads(s)
                if isinstance(inner, str):
                    return inner
            except Exception:
                pass
        return val
    return str(val) if val is not None else ""


def _load_full_overrides(transcript_path: str, wanted_steps: set) -> Dict[int, Dict[str, Any]]:
    """Lazily read only needed truncated steps from transcript_full.jsonl."""
    if not wanted_steps:
        return {}
    full_path = os.path.join(os.path.dirname(transcript_path), "transcript_full.jsonl")
    if not os.path.exists(full_path):
        return {}
    overrides: Dict[int, Dict[str, Any]] = {}
    try:
        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = _STEP_IDX_RE.search(line[:512])
                if not m:
                    continue
                si = int(m.group(1))
                if si not in wanted_steps:
                    continue
                d = _safe_json_loads(line)
                if d and isinstance(d.get("step_index"), int):
                    overrides[d["step_index"]] = d
                    if len(overrides) >= len(wanted_steps):
                        break
    except OSError:
        pass
    return overrides


def _is_nonzero_exit(ec: Any) -> bool:
    if ec is None or isinstance(ec, bool):
        return False
    return str(ec).strip() not in ("", "0")


def extract_digest_data(transcript_path: str) -> Dict[str, Any]:
    """Stream transcript.jsonl and strip noise (tool stdout, thinking, system messages)."""
    raw_records: List[Dict[str, Any]] = []
    truncated_steps = set()

    with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = _safe_json_loads(line)
            if not d:
                continue
            stype = d.get("type")
            if stype not in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC"):
                continue
            if stype == "GENERIC" and not _is_nonzero_exit(d.get("exit_code")):
                continue
            raw_records.append(d)
            if stype in ("USER_INPUT", "PLANNER_RESPONSE"):
                tfields = d.get("truncated_fields")
                si = d.get("step_index")
                if isinstance(si, int) and isinstance(tfields, list) and (set(tfields) & {"content", "tool_calls"}):
                    truncated_steps.add(si)

    # Hydrate only truncated USER_INPUTs and final truncated responses
    user_trunc = {
        r["step_index"] for r in raw_records
        if r.get("type") == "USER_INPUT" and isinstance(r.get("step_index"), int) and r["step_index"] in truncated_steps
    }
    tail_trunc = {
        r["step_index"] for r in raw_records[-12:]
        if isinstance(r.get("step_index"), int) and r["step_index"] in truncated_steps
    }
    overrides = _load_full_overrides(transcript_path, user_trunc | tail_trunc)

    # Identify last 2 non-empty assistant replies so they receive the larger cap
    non_empty_assistant_idxs = [
        i for i, r in enumerate(raw_records)
        if r.get("type") == "PLANNER_RESPONSE" and str((overrides.get(r.get("step_index")) or r).get("content") or "").strip()
    ]
    recent_reply_idxs = set(non_empty_assistant_idxs[-2:])

    user_prompts: List[str] = []
    assistant_replies: List[str] = []
    edited_files: List[str] = []
    read_files: List[str] = []
    errors: List[str] = []
    events: List[str] = []
    path_hints: Counter = Counter()
    last_ctx = 0
    last_model = ""
    last_ts: Optional[float] = None
    seen_edited = set()
    seen_read = set()

    for idx, rec in enumerate(raw_records):
        si = rec.get("step_index")
        if isinstance(si, int) and si in overrides:
            merged = dict(rec)
            for k in (rec.get("truncated_fields") or ()):
                if k in overrides[si]:
                    merged[k] = overrides[si][k]
            rec = merged
        stype = rec.get("type")

        if stype == "USER_INPUT":
            text = redact_secrets(_extract_user_request(str(rec.get("content") or "")))
            if text:
                user_prompts.append(_truncate(text, 2000))
                events.append(f"USER: {_truncate(text, 1800)}")

        elif stype == "PLANNER_RESPONSE":
            ctx = _parse_ctx_tokens(rec)
            if ctx is not None:
                last_ctx = ctx
            if rec.get("model"):
                last_model = str(rec["model"])
            ts = _parse_iso_ts(str(rec.get("created_at") or ""))
            if ts:
                last_ts = ts

            tc_notes = []
            for tc in (rec.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                name = str(tc.get("name") or "")
                raw_args = tc.get("args")
                if isinstance(raw_args, str):
                    parsed_args = _safe_json_loads(raw_args)
                    args = parsed_args if parsed_args is not None else {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}

                if name in _EDIT_TOOLS:
                    p = _unwrap_arg(args.get("Path"))
                    if p:
                        if p not in seen_edited:
                            seen_edited.add(p)
                            edited_files.append(p)
                        parent = os.path.dirname(p)
                        if parent and parent not in ("/", os.path.expanduser("~")):
                            path_hints[parent] += 2
                        tc_notes.append(f"{name}({os.path.basename(p)})")
                    else:
                        tc_notes.append(name)
                elif name in _READ_TOOLS:
                    p = _unwrap_arg(args.get("Path"))
                    if p:
                        if p not in seen_read:
                            seen_read.add(p)
                            read_files.append(p)
                        parent = os.path.dirname(p)
                        if parent and parent not in ("/", os.path.expanduser("~")):
                            path_hints[parent] += 1
                        tc_notes.append(f"{name}({os.path.basename(p)})")
                elif name == "run_command":
                    raw_summary = _unwrap_arg(args.get("toolSummary")) or _unwrap_arg(args.get("CommandLine"))
                    summary = _truncate(redact_secrets(raw_summary), 100)
                    tc_notes.append(f"cmd({summary})")
                elif name:
                    tc_notes.append(name)

            content = redact_secrets(str(rec.get("content") or "").strip())
            if content:
                cap = 2400 if idx in recent_reply_idxs else 1200
                capped = _truncate(content, cap)
                assistant_replies.append(capped)
                events.append(f"ASSISTANT: {capped}")
            if tc_notes:
                events.append("TOOLS: " + ", ".join(tc_notes[:12]))

        elif stype == "GENERIC":
            exit_code = rec.get("exit_code")
            snippet = _truncate(redact_secrets(str(rec.get("content") or "")), 400)
            err_line = f"[exit {exit_code}] {snippet}"
            errors.append(err_line)
            events.append(f"ERROR: {err_line}")

    return {
        "events": events,
        "user_prompts": user_prompts,
        "assistant_replies": assistant_replies,
        "edited_files": edited_files,
        "read_files": read_files,
        "errors": errors[-10:],
        "path_hints": path_hints,
        "last_ctx_tokens": last_ctx,
        "last_model": last_model,
        "last_ts": last_ts,
    }


def _infer_repo_dir(cwd: Optional[str], path_hints: Counter) -> Optional[str]:
    candidates = []
    if cwd:
        candidates.append(os.path.abspath(cwd))
    for p, _ in path_hints.most_common(6):
        candidates.append(p)
    candidates.append(os.getcwd())
    home = os.path.expanduser("~")
    seen = set()
    for c in candidates:
        if not c or c in seen or not os.path.isdir(c) or c in ("/", home):
            continue
        seen.add(c)
        try:
            r = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=c, capture_output=True, text=True, timeout=2.0,
            )
            if r.returncode == 0:
                root = r.stdout.strip()
                if root and root not in ("/", home):
                    return root
        except Exception:
            continue
    return None


def gather_git_snapshot(repo_dir: Optional[str]) -> str:
    if not repo_dir or not os.path.isdir(repo_dir):
        return ""
    parts = [f"Repo: `{repo_dir}`"]
    for label, cmd in [
        ("Status", ["git", "status", "-sb"]),
        ("Diff stat (vs HEAD)", ["git", "diff", "HEAD", "--stat"]),
    ]:
        try:
            r = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, timeout=2.0)
            out = redact_secrets(r.stdout.strip())
            if r.returncode == 0 and out:
                lines = out.splitlines()[:35]
                parts.append(f"**{label}:**\n```\n" + "\n".join(lines) + "\n```")
        except Exception:
            continue
    return "\n".join(parts) if len(parts) > 1 else ""


def chunk_events(events: List[str], max_chars: int = DEFAULT_CHUNK_CHARS) -> Tuple[List[str], int]:
    """Pack filtered events into bounded chunks. Returns (chunks, omitted_count)."""
    if not events:
        return [], 0
    cut_suffix = " ...[cut]"
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for ev in events:
        if len(ev) > max_chars:
            ev = ev[:max(0, max_chars - len(cut_suffix))] + cut_suffix
        add_len = len(ev) + 1
        if cur and cur_len + add_len > max_chars:
            chunks.append("\n".join(cur))
            cur = [ev]
            cur_len = len(ev)
        else:
            cur.append(ev)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))

    omitted = 0
    if len(chunks) > MAX_CHUNKS:
        omitted = len(chunks) - MAX_CHUNKS
        chunks = [chunks[0]] + chunks[-(MAX_CHUNKS - 1):]
    return chunks, omitted


def _escape_xml_delims(text: str) -> str:
    return (
        text.replace("</transcript_part>", "<\\/transcript_part>")
        .replace("</current_brief>", "<\\/current_brief>")
    )


def _read_local_key() -> str:
    for env_name in ("ORNITH_API_KEY", "ORCH_LLM_KEY"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    key_file = os.getenv("ORCH_LLM_KEY_FILE", "").strip() or DEFAULT_KEY_FILE
    try:
        if os.path.exists(key_file):
            with open(key_file, "r", encoding="utf-8") as f:
                return f.read().strip()
    except OSError:
        pass
    return ""


def _normalize_chat_url(base_url: str) -> str:
    u = base_url.strip().rstrip("/")
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    if u.endswith("/v1/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def _call_ornith_direct(base_url: str, payload: Dict[str, Any], api_key: str, timeout: int = REMOTE_TIMEOUT_S) -> str:
    url = _normalize_chat_url(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return _extract_llm_content(data)


def _build_ssh_command(ssh_host: str, remote_py: str) -> List[str]:
    """Build safe SSH command with base64-encoded python script (no shell quoting bugs)."""
    b64 = base64.b64encode(remote_py.encode("utf-8")).decode("ascii")
    remote_cmd = f"python3 -c \"import base64; exec(base64.b64decode('{b64}'))\""
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", ssh_host, remote_cmd]


def _call_ornith_ssh(ssh_host: str, payload: Dict[str, Any], api_key: str, timeout: int = REMOTE_TIMEOUT_S) -> str:
    """Call remote loopback SLM endpoint over SSH without leaking the API key in argv/ps."""
    remote_py = (
        "import json, sys, urllib.error, urllib.request\n"
        "env = json.loads(sys.stdin.read())\n"
        "key = env.get('api_key', '')\n"
        "hdrs = {'Content-Type': 'application/json'}\n"
        "if key: hdrs['Authorization'] = 'Bearer ' + key\n"
        "req = urllib.request.Request("
        "'http://127.0.0.1:11435/v1/chat/completions', "
        "data=json.dumps(env['payload']).encode('utf-8'), headers=hdrs, method='POST')\n"
        "opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
        "try:\n"
        "    with opener.open(req, timeout=env['timeout']) as r:\n"
        "        sys.stdout.write(r.read().decode('utf-8'))\n"
        "except urllib.error.HTTPError as e:\n"
        "    sys.stderr.write(f'HTTP {e.code}: ' + e.read().decode('utf-8', 'ignore')[:300])\n"
        "    sys.exit(2)\n"
    )
    wrapper = json.dumps({"api_key": api_key, "payload": payload, "timeout": timeout})
    proc = subprocess.run(
        _build_ssh_command(ssh_host, remote_py),
        input=wrapper,
        capture_output=True,
        text=True,
        timeout=timeout + 15,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip()[-300:]
        raise RuntimeError(f"SSH Ornith call failed (rc={proc.returncode}): {err_tail}")
    data = json.loads(proc.stdout)
    return _extract_llm_content(data)


def summarize_with_ornith(
    chunks: List[str],
    omitted_chunks: int,
    edited_files: List[str],
    git_snapshot: str,
    model: str = DEFAULT_MODEL,
    direct_url: Optional[str] = None,
    ssh_host: str = DEFAULT_SSH_HOST,
) -> str:
    if not chunks:
        raise ValueError("No filtered events to summarize")

    api_key = _read_local_key()
    if not api_key:
        print("[warn] No local SLM API key found (ORNITH_API_KEY / ORCH_LLM_KEY / llm_api_key).", file=sys.stderr)
    call_fn = (
        (lambda p: _call_ornith_direct(direct_url, p, api_key))
        if direct_url
        else (lambda p: _call_ornith_ssh(ssh_host, p, api_key))
    )

    running = ""
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        safe_chunk = _escape_xml_delims(chunk)
        if i == 1:
            user_msg = (
                f"Summarize part {i}/{total} of a coding session transcript into a compact handover brief.\n"
                "Sections: Goal, Key Decisions & Findings, Files Modified/Inspected, Errors/Blockers, Open Next Steps.\n"
                "Drop superseded open items or errors once later replies or file edits resolve them.\n\n"
                f"<transcript_part>\n{safe_chunk}\n</transcript_part>"
            )
        else:
            gap_note = f" (Note: {omitted_chunks} middle chunk(s) omitted due to length.)" if (i == 2 and omitted_chunks) else ""
            safe_running = _escape_xml_delims(_truncate(running, MAX_RUNNING_CHARS))
            user_msg = (
                f"Update the running handover brief with part {i}/{total}{gap_note}. "
                "Keep it crisp (~400-700 words total), preserving exact paths, numbers, decisions, "
                "unresolved errors, and the latest state/next step. Drop superseded chatter and any "
                "earlier open items or blockers resolved by later replies or file edits.\n\n"
                f"<current_brief>\n{safe_running}\n</current_brief>\n\n"
                f"<transcript_part>\n{safe_chunk}\n</transcript_part>"
            )
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 1400,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        updated = call_fn(payload)
        if not updated:
            raise RuntimeError(f"Empty summary returned for chunk {i}/{total}")
        running = updated

    extras = []
    if edited_files:
        extras.append("**Verified Edited Files (from tool calls):**\n" + "\n".join(f"- `{p}`" for p in edited_files[-25:]))
    if git_snapshot:
        extras.append(git_snapshot)
    return running + ("\n\n" + "\n\n".join(extras) if extras else "")


def build_deterministic_digest(digest: Dict[str, Any], git_snapshot: str) -> str:
    """Zero-LLM fallback brief built purely from extracted transcript facts."""
    sections = ["### Goal & User Prompts (recent)"]
    prompts = digest["user_prompts"]
    if prompts:
        shown = prompts[:1] + (["...(earlier prompts omitted; see source transcript)"] if len(prompts) > 7 else []) + prompts[max(1, len(prompts) - 6):]
        for p in shown:
            if p.startswith("...("):
                sections.append(f"- {p}")
            else:
                sections.append(f"- {_truncate(p, 350)}")
    else:
        sections.append("- (no user prompts captured)")

    if digest["edited_files"]:
        sections.append("\n### Files Modified / Written")
        for p in digest["edited_files"][-25:]:
            sections.append(f"- `{p}`")

    if digest["read_files"]:
        sections.append("\n### Key Files Read")
        for p in digest["read_files"][-15:]:
            sections.append(f"- `{p}`")

    if digest["assistant_replies"]:
        sections.append("\n### Latest Assistant Conclusion")
        sections.append(_truncate(digest["assistant_replies"][-1], 1800))

    if digest["errors"]:
        sections.append("\n### Recent Non-Zero Command Errors")
        for e in digest["errors"][-5:]:
            clean = e.replace("\n", " ").replace("`", "'")[:260]
            sections.append(f"- `{clean}`")

    if git_snapshot:
        sections.append("\n### Live Git Snapshot\n" + git_snapshot)

    return "\n".join(sections)


def format_handover_brief(
    conv_id: str,
    transcript_path: str,
    digest: Dict[str, Any],
    body: str,
    engine_label: str,
    user_note: str = "",
) -> str:
    ctx_k = f"~{digest['last_ctx_tokens'] // 1000}k" if digest["last_ctx_tokens"] >= 1000 else str(digest["last_ctx_tokens"])
    header = [
        f"# Session Handover — from `{conv_id[:8]}`",
        "",
        f"- **Previous conversation:** `{conv_id}` ({ctx_k} tokens, model `{digest['last_model'] or 'unknown'}`)",
        f"- **Verbatim transcript:** `{transcript_path}` (read only targeted lines if exact quotes are needed)",
        f"- **Summary engine:** `{engine_label}` (0 Google AI Pro tokens spent on handover)",
        "",
        "Continue from this compact state. Do not re-summarize unless asked; verify live files before editing.",
        "",
        "---",
        "",
        body.strip(),
    ]
    if user_note.strip():
        header += ["", "---", "", f"**Next instruction:** {user_note.strip()}"]
    return redact_secrets("\n".join(header) + "\n")


def save_brief(conv_id: str, brief: str, out_dir: str = HANDOVER_DIR) -> str:
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    os.chmod(out_dir, 0o700)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = os.path.join(out_dir, f"{conv_id[:8]}-{ts}-{os.getpid()}.md")
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".handover_")
    handed_off = False
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            handed_off = True
            f.write(brief)
        os.replace(tmp, dest)
    except Exception:
        if not handed_off:
            try:
                os.close(fd)
            except OSError:
                pass
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return dest


def create_agy_conversation(brief: str, title: str, model: str = "") -> Dict[str, Any]:
    addr = os.getenv("ANTIGRAVITY_LS_ADDRESS", "").strip().rstrip("/")
    csrf = os.getenv("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not addr or not csrf:
        raise RuntimeError("ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN not set")
    if not addr.startswith(("http://", "https://")):
        addr = "http://" + addr

    body: Dict[str, Any] = {
        "title": title,
        "tags": ["handover"],
        "prompt": [{"text": brief}],
    }
    if model:
        body["model"] = model
    proj = os.getenv("ANTIGRAVITY_PROJECT_ID", "").strip()
    if proj:
        body["projectId"] = proj

    req = urllib.request.Request(
        f"{addr}/product.v1.ConversationService/CreateConversation",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def copy_to_clipboard(text: str) -> bool:
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"]):
        if shutil.which(cmd[0]):
            try:
                # DEVNULL prevents hanging on background daemon inheriting stdout/stderr pipes
                r = subprocess.run(
                    cmd, input=text, text=True, timeout=3,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if r.returncode == 0:
                    return True
            except Exception:
                continue
    return False


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="0-frontier-quota AGY conversation handover via local/remote SLM.")
    ap.add_argument("--id", help="Source conversation ID or unique prefix (defaults to active or latest).")
    ap.add_argument("--list", action="store_true", help="List recent conversations and exit.")
    ap.add_argument("--cwd", help="Workspace directory for git status/diff snapshot.")
    ap.add_argument("--note", default="", help="Optional next instruction appended to the handover brief.")
    ap.add_argument("--url", default=os.getenv("ORNITH_URL", ""), help="Direct Ornith OpenAI base URL (skips SSH).")
    ap.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help=f"SSH host for loopback :11435 (default: {DEFAULT_SSH_HOST}).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ornith model name (default: {DEFAULT_MODEL}).")
    ap.add_argument("--new-model", default="", help="Optional model ID/alias for new chat (omit to use AGY default).")
    ap.add_argument("--title", default="", help="Custom title for the new conversation.")
    ap.add_argument("--no-llm", action="store_true", help="Skip Ornith; build deterministic no-LLM digest.")
    ap.add_argument("--no-create", action="store_true", help="Do not call ConversationService/CreateConversation.")
    ap.add_argument("--no-clip", action="store_true", help="Do not copy handover brief to clipboard.")
    ap.add_argument("--dry-run", action="store_true", help="Print brief and stats without saving/creating.")
    ap.add_argument("--launch", action="store_true", help="Launch agy interactively seeded with the saved brief path.")
    args = ap.parse_args(argv)

    if args.list:
        list_conversations()
        return 0

    try:
        conv_id, tpath = resolve_transcript(args.id)
        digest = extract_digest_data(tpath)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    repo_dir = _infer_repo_dir(args.cwd, digest["path_hints"])
    git_snap = gather_git_snapshot(repo_dir)
    chunks, omitted = chunk_events(digest["events"])

    engine_label = "deterministic-fallback"
    body = ""
    if not args.no_llm and chunks:
        try:
            body = summarize_with_ornith(
                chunks=chunks,
                omitted_chunks=omitted,
                edited_files=digest["edited_files"],
                git_snapshot=git_snap,
                model=args.model,
                direct_url=(args.url or None),
                ssh_host=args.ssh_host,
            )
            engine_label = f"{args.model} ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})"
        except Exception as e:
            print(f"[warn] Ornith unavailable ({e}); using deterministic digest.", file=sys.stderr)
            body = build_deterministic_digest(digest, git_snap)
    else:
        body = build_deterministic_digest(digest, git_snap)

    brief = format_handover_brief(conv_id, tpath, digest, body, engine_label, args.note)
    raw_chars = sum(len(x) for x in digest["events"])

    if args.dry_run:
        print(f"[dry-run] conv={conv_id} filtered={raw_chars:,} chars -> {len(chunks)} chunk(s), omitted={omitted}, engine={engine_label}")
        print(brief)
        return 0

    saved_path = save_brief(conv_id, brief)
    print(f"Saved handover brief ({engine_label}, {len(brief):,} chars): {saved_path}")

    has_ls = bool(os.getenv("ANTIGRAVITY_LS_ADDRESS") and os.getenv("ANTIGRAVITY_CSRF_TOKEN"))
    if has_ls and not args.no_create and not args.launch:
        title = args.title or f"Handover from {conv_id[:8]}"
        try:
            res = create_agy_conversation(brief, title=title, model=args.new_model)
            conv_obj = res.get("conversation") if isinstance(res, dict) else None
            if isinstance(conv_obj, dict) and conv_obj.get("id"):
                new_id = conv_obj["id"]
            elif isinstance(res, dict):
                new_id = res.get("conversationId") or res.get("id") or "unknown"
            else:
                new_id = "unknown"
            print(f"Created new AGY conversation: {new_id} (title={title!r})")
            return 0
        except Exception as e:
            print(f"[warn] CreateConversation failed ({e}); falling back to clipboard.", file=sys.stderr)

    if args.launch:
        if not sys.stdin.isatty():
            print("error: --launch requires an interactive TTY", file=sys.stderr)
            return 1
        # Must invoke agy-bin directly: ~/.local/bin/agy shim swallows --prompt-interactive
        local_agy_bin = os.path.expanduser("~/.local/bin/agy-bin")
        agy_exe = (
            os.getenv("AGY_ORIGINAL_BIN")
            or shutil.which("agy-bin")
            or (local_agy_bin if os.access(local_agy_bin, os.X_OK) else "agy-bin")
        )
        bootstrap = f"Read and continue from the session handover brief at {saved_path}"
        cmd = [agy_exe, f"--prompt-interactive={bootstrap}"]
        if args.new_model:
            cmd += ["--model", args.new_model]
        os.execvp(agy_exe, cmd)

    if not args.no_clip and copy_to_clipboard(brief):
        print("Copied brief to clipboard.")
    print(f'Launch manually: agy-bin --prompt-interactive={shlex.quote(f"Read and continue from the session handover brief at {saved_path}")}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
