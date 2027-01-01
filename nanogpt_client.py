#!/usr/bin/env python3
"""
On-demand NanoGPT Pro sub-agent CLI & stdlib HTTP client.

Design invariants:
- Completely decoupled from AGY hooks and OrchestratorDaemon startup: if NanoGPT
  is unreachable, rate-limited, missing a key, or errors out, the normal
  orchestrator continues unaffected and callers receive a structured fallback
  signal (fallback="parent_orchestrator").
- Single-shot context packing: reuses sanitizer.fold_log_output(),
  RepoIntelClient, and agy_handover.redact_secrets() / _strip_think_tags().
- Injects live ~/.gemini/skills/<name>/SKILL.md instructions directly so
  sub-agents follow the exact same review/perf/security/UI standards.
- Never sends X-Provider or promptCaching headers that could bypass NanoGPT
  subscription billing.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from agy_handover import _strip_think_tags, redact_secrets
from repo_intel_client import RepoIntelClient
from sanitizer import fold_log_output

DEFAULT_API_URL = "https://api.nano-gpt.com/api/v1/chat/completions"
DEFAULT_KEY_FILE = Path.home() / ".config" / "agy" / "nanogpt.env"
DEFAULT_STATE_FILE = Path.home() / ".cache" / "agy" / "nanogpt_state.json"
DEFAULT_SKILLS_DIRS: List[Path] = [
    Path.home() / ".gemini" / "skills",
    Path.home() / ".gemini" / "config" / "plugins" / "ponytail" / "skills",
]

TRANSIENT_COOLDOWN_SEC = 30.0
AUTH_QUOTA_COOLDOWN_SEC = 300.0
DEFAULT_TIMEOUT_SEC = 90.0
DEFAULT_MAX_TOKENS = 16384
MAX_INPUT_CHARS = 120_000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}

# Short alias -> real folder name inside DEFAULT_SKILLS_DIRS
SKILL_ALIASES: Dict[str, str] = {
    "review": "code-review-and-quality",
    "test": "test-driven-development",
    "tests": "test-driven-development",
    "tdd": "test-driven-development",
    "perf": "performance-optimization",
    "security": "security-and-hardening",
    "simplify": "code-simplification",
    "doubt": "doubt-driven-development",
    "debug": "debugging-and-error-recovery",
    "ui": "frontend-ui-engineering",
    "ux": "frontend-ui-engineering",
    "taste": "taste-skill",
    "design-taste-frontend": "taste-skill",
    "ponytail": "ponytail",
    "ponytail-audit": "ponytail-audit",
    "ponytail-review": "ponytail-review",
    "ponytail-debt": "ponytail-debt",
}

# Multi-skill bundle presets (expanded when passed to --skill)
SKILL_PRESETS: Dict[str, List[str]] = {
    "refine": ["code-simplification", "ponytail-audit", "ponytail-review", "performance-optimization"],
    "audit": ["code-review-and-quality", "doubt-driven-development", "security-and-hardening"],
    "ui-polish": ["frontend-ui-engineering", "taste-skill"],
    "ponytail-full": ["ponytail", "ponytail-audit", "ponytail-review", "ponytail-debt"],
}

# Tier -> ordered fallback model chain.
# Verified against NanoGPT Pro 2x/1x dashboard:
# - 2x: GLM 5/5.1/5.2/5.4/Latest, Kimi K2.7 Code, DeepSeek V4 Pro / Latest,
#       Amazon Ergo 1.0, MiniMax M4 / Latest, Tencent Hy4, Kimi K3.1 Pro Abliterated.
# - 1x: Every other included text model (GLM 5.3, GLM 5.3 Flash, MiMo V2.6 Flash/Pro,
#       DeepSeek V4.1 Flash, Qwen 3.8 Flash, OrcaCyber GLM 5.3 Flash, Kimi K2.5/K2.6, MiniMax M3).
# Override any tier via env NANOGPT_MODEL_<TIER> or --model.
TIER_MODELS: Dict[str, List[str]] = {
    "fast": [
        "deepseek/deepseek-v4.1-flash-1214",
        "z-ai/glm-5.3-flash",
        "xiaomi/mimo-v2.6-flash",
    ],
    "review": [
        "z-ai/glm-5.3",
        "deepseek/deepseek-v4.1-flash-1214",
        "xiaomi/mimo-v2.6-pro",
    ],
    "refine": [
        "deepseek/deepseek-v4.1-flash-1214",
        "z-ai/glm-5.3",
        "xiaomi/mimo-v2.6-pro",
    ],
    "security": [
        "orca/orcacyber-glm-5.3-flash",
        "z-ai/glm-5.3",
        "deepseek/deepseek-v4.1-flash-1214",
    ],
    "ui": [
        "z-ai/glm-5.3-flash",
        "deepseek/deepseek-v4.1-flash-1214",
        "xiaomi/mimo-v2.6-pro",
    ],
    "vision": [
        "z-ai/glm-5.3-flash",
        "deepseek/deepseek-v4.1-flash-1214",
        "xiaomi/mimo-v2.6-pro",
    ],
    "deep": [
        "deepseek/deepseek-v4-pro-0813:thinking",
        "z-ai/glm-5.4:thinking",
        "z-ai/glm-5.3",
    ],
}

# Default tier by resolved skill folder name
SKILL_DEFAULT_TIER: Dict[str, str] = {
    "code-review-and-quality": "review",
    "performance-optimization": "refine",
    "code-simplification": "refine",
    "ponytail": "refine",
    "ponytail-audit": "refine",
    "ponytail-review": "refine",
    "ponytail-debt": "fast",
    "test-driven-development": "fast",
    "debugging-and-error-recovery": "fast",
    "security-and-hardening": "security",
    "doubt-driven-development": "review",
    "frontend-ui-engineering": "ui",
    "taste-skill": "ui",
}

_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n?", re.DOTALL)
_SAFE_SKILL_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")


def load_api_key(key_file: Optional[Path] = None) -> str:
    """Load NANOGPT_API_KEY from environment or 0600 env file without echoing it."""
    env_key = os.getenv("NANOGPT_API_KEY", "").strip()
    if env_key:
        return env_key
    target = Path(key_file or os.getenv("NANOGPT_KEY_FILE", str(DEFAULT_KEY_FILE)))
    if not target.is_file():
        return ""
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("NANOGPT_API_KEY="):
                val = line.split("=", 1)[1].strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                return val.strip()
    except OSError:
        return ""
    return ""


def resolve_skill_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    cleaned = name.strip().lower()
    return SKILL_ALIASES.get(cleaned, cleaned)


def expand_skill_specs(raw_skills: Optional[List[str]]) -> List[str]:
    """Expand repeatable/comma-separated --skill args and preset bundles, deduplicating in order."""
    out: List[str] = []
    seen = set()
    for item in raw_skills or []:
        for token in item.split(","):
            key = token.strip().lower()
            if not key:
                continue
            expanded = SKILL_PRESETS.get(key, [key])
            for sub in expanded:
                resolved = resolve_skill_name(sub)
                if resolved and resolved not in seen:
                    seen.add(resolved)
                    out.append(resolved)
    return out


def load_skill_prompt(
    skill: Optional[str],
    skills_dir: Optional[Path] = None,
    skills_dirs: Optional[List[Path]] = None,
) -> Tuple[Optional[str], str]:
    """Read live SKILL.md body (frontmatter stripped). Returns (resolved_name, prompt_text)."""
    resolved = resolve_skill_name(skill)
    if not resolved or not _SAFE_SKILL_RE.match(resolved):
        return None, ""
    search_dirs = skills_dirs if skills_dirs is not None else ([skills_dir] if skills_dir is not None else DEFAULT_SKILLS_DIRS)
    for raw_base in search_dirs:
        base = raw_base.resolve()
        skill_path = (base / resolved / "SKILL.md").resolve()
        try:
            skill_path.relative_to(base)
        except ValueError:
            continue
        if skill_path.is_file():
            try:
                raw = skill_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            body = _FRONTMATTER_RE.sub("", raw, count=1).strip()
            return resolved, body
    return resolved, ""


def load_skills(
    raw_skills: Optional[List[str]],
    skills_dirs: Optional[List[Path]] = None,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return (resolved_names, [(name, body), ...]) for one or more skills/presets."""
    names = expand_skill_specs(raw_skills)
    loaded: List[Tuple[str, str]] = []
    for name in names:
        resolved, body = load_skill_prompt(name, skills_dirs=skills_dirs)
        if resolved and body:
            loaded.append((resolved, body))
    return names, loaded


def build_system_prompt(
    skill_name: Optional[str] = None,
    skill_body: str = "",
    is_ui: bool = False,
    skills: Optional[List[Tuple[str, str]]] = None,
) -> str:
    parts = [
        "You are an expert software engineering sub-agent invoked on-demand for a "
        "single-shot, high-signal analysis. Be concise, concrete, and cite exact "
        "file paths, symbols, or line context. Do not invent code that was not shown. "
        "Flag assumptions explicitly."
    ]
    if is_ui:
        parts.append(
            "When evaluating UI/UX or screenshots, focus on concrete improvements "
            "grounded in what already exists: layout hierarchy, spacing/alignment, "
            "contrast/readability, responsive overflow, interaction affordances, "
            "and ready-to-apply CSS/Tailwind/QML/HTML/Rust-TUI patches."
        )
    entries = list(skills or [])
    if not entries and skill_body:
        entries = [(skill_name or "skill", skill_body)]
    if entries:
        if len(entries) == 1:
            n, b = entries[0]
            parts.append(f"Follow the active skill guidelines below ({n}):\n\n{b}")
        else:
            joined = ", ".join(n for n, _ in entries)
            parts.append(
                f"Apply ALL {len(entries)} active skill lenses below ({joined}). "
                "Reconcile overlaps cleanly and organize findings by severity/impact."
            )
            for n, b in entries:
                parts.append(f"### Active Skill: {n}\n\n{b}")
    return "\n\n".join(parts)


def resolve_model_chain(
    tier: str = "auto",
    skill_name: Optional[str] = None,
    skill_names: Optional[List[str]] = None,
    explicit_model: Optional[str] = None,
    deep: bool = False,
    has_images: bool = False,
) -> Tuple[str, List[str]]:
    if explicit_model:
        return "explicit", [explicit_model.strip()]
    names = list(skill_names or ([skill_name] if skill_name else []))
    if deep:
        effective = "deep"
    elif tier and tier != "auto":
        effective = tier.strip().lower()
    elif any(n in ("security-and-hardening",) for n in names):
        effective = "security"
    elif any(n in ("frontend-ui-engineering", "taste-skill") for n in names):
        effective = "ui"
    elif any(n in ("code-review-and-quality", "doubt-driven-development") for n in names):
        effective = "review"
    elif any(n in ("code-simplification", "ponytail", "ponytail-audit", "ponytail-review", "performance-optimization") for n in names):
        effective = "refine"
    elif names and names[0] in SKILL_DEFAULT_TIER:
        effective = SKILL_DEFAULT_TIER[names[0]]
    else:
        effective = "review"

    if has_images and effective not in ("ui", "vision", "deep", "security", "review", "fast", "refine"):
        effective = "vision"

    env_override = os.getenv(f"NANOGPT_MODEL_{effective.upper()}", "").strip()
    chain = list(TIER_MODELS.get(effective, TIER_MODELS["review"]))
    if has_images:
        # Ensure vision-capable fallback models stay ahead when images are attached
        chain = [m for m in chain if "pro-0813" not in m and m != "z-ai/glm-5.3:thinking"] or list(TIER_MODELS["vision"])
        if effective == "deep":
            chain = ["z-ai/glm-5.4:thinking", "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash-1214"]
    if env_override:
        overrides = [m.strip() for m in env_override.split(",") if m.strip()]
        chain = overrides + [m for m in chain if m not in overrides]
    return effective, chain


def encode_image_data_url(image_path: Path) -> Tuple[Optional[str], Optional[str]]:
    """Return (data_url, error_message)."""
    if not image_path.is_file():
        return None, f"Image not found: {image_path}"
    try:
        size = image_path.stat().st_size
        if size <= 0 or size > MAX_IMAGE_BYTES:
            return None, f"Image size out of range (max {MAX_IMAGE_BYTES // (1024 * 1024)} MiB): {image_path}"
        mime, _ = mimetypes.guess_type(str(image_path))
        if mime not in ALLOWED_IMAGE_MIMES:
            return None, f"Unsupported image MIME '{mime}' for {image_path}"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}", None
    except OSError as exc:
        return None, f"Failed to read image {image_path}: {exc}"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".nanogpt_", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    except OSError:
        pass


class NanoGPTClient:
    """Thin stdlib HTTP client for NanoGPT Pro with circuit breaker & graceful fallback."""

    def __init__(
        self,
        api_url: Optional[str] = None,
        key_file: Optional[Path] = None,
        state_file: Optional[Path] = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        opener: Optional[Callable[..., Any]] = None,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        self.api_url = api_url or os.getenv("NANOGPT_API_URL", DEFAULT_API_URL)
        self.key_file = Path(key_file or os.getenv("NANOGPT_KEY_FILE", str(DEFAULT_KEY_FILE)))
        self.state_file = Path(state_file or os.getenv("NANOGPT_STATE_FILE", str(DEFAULT_STATE_FILE)))
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen
        self._now = now_fn or time.time

    def _read_state(self) -> Dict[str, Any]:
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def cooldown_remaining(self) -> float:
        state = self._read_state()
        until = float(state.get("disabled_until", 0.0) or 0.0)
        rem = until - self._now()
        return max(0.0, rem)

    def _trip_cooldown(self, seconds: float, reason: str) -> None:
        _atomic_write_json(
            self.state_file,
            {
                "disabled_until": self._now() + seconds,
                "reason": reason[:200],
                "updated_at": self._now(),
            },
        )

    def _clear_cooldown(self) -> None:
        if self.state_file.exists():
            _atomic_write_json(self.state_file, {"disabled_until": 0.0, "reason": "", "updated_at": self._now()})

    def status(self) -> Dict[str, Any]:
        key = load_api_key(self.key_file)
        rem = self.cooldown_remaining()
        state = self._read_state()
        return {
            "status": "cooldown" if rem > 0 else ("ready" if key else "missing_key"),
            "key_configured": bool(key),
            "key_file": str(self.key_file),
            "api_url": self.api_url,
            "cooldown_remaining_sec": round(rem, 1),
            "last_error": state.get("reason", "") if rem > 0 else "",
            "tiers": TIER_MODELS,
        }

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        models: List[str],
        image_urls: Optional[List[str]] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.1,
        keep_thinking: bool = False,
        ignore_cooldown: bool = False,
    ) -> Dict[str, Any]:
        key = load_api_key(self.key_file)
        if not key:
            return {
                "status": "unavailable",
                "fallback": "parent_orchestrator",
                "reason": f"NANOGPT_API_KEY not configured (expected {self.key_file})",
            }

        if not ignore_cooldown:
            rem = self.cooldown_remaining()
            if rem > 0:
                reason = self._read_state().get("reason", "cooldown active")
                return {
                    "status": "unavailable",
                    "fallback": "parent_orchestrator",
                    "reason": f"Circuit breaker active ({rem:.0f}s left): {reason}",
                }

        safe_user_text = redact_secrets(user_text)
        if image_urls:
            user_content: Any = [{"type": "text", "text": safe_user_text}]
            for url in image_urls:
                user_content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            user_content = safe_user_text

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        errors: List[str] = []

        for model in models:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stickyProvider": False,
            }
            req = urllib.request.Request(
                self.api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with self._opener(req, timeout=self.timeout) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw_body)
                choices = data.get("choices") or []
                if not choices:
                    errors.append(f"{model}: empty choices")
                    continue
                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "\n".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                if not keep_thinking:
                    content = _strip_think_tags(str(content))
                content = str(content).strip()
                if not content:
                    finish_reason = choices[0].get("finish_reason") or "unknown"
                    errors.append(f"{model}: blank response (finish={finish_reason})")
                    continue
                self._clear_cooldown()
                return {
                    "status": "ok",
                    "model": data.get("model") or model,
                    "content": content,
                    "usage": data.get("usage") or {},
                    "attempts": errors,
                    "fallback": None,
                }
            except urllib.error.HTTPError as exc:
                code = exc.code
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                if code in (401, 403, 429):
                    reason = f"HTTP {code} from {model}: {detail or exc.reason}"
                    self._trip_cooldown(AUTH_QUOTA_COOLDOWN_SEC, reason)
                    return {
                        "status": "unavailable",
                        "fallback": "parent_orchestrator",
                        "reason": reason,
                    }
                errors.append(f"{model}: HTTP {code} {detail or exc.reason}")
                continue
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
                continue

        reason = "; ".join(errors) or "All NanoGPT models failed"
        self._trip_cooldown(TRANSIENT_COOLDOWN_SEC, reason)
        return {
            "status": "unavailable",
            "fallback": "parent_orchestrator",
            "reason": reason,
        }


def collect_context(
    prompt: str,
    repo: str,
    diff_ref: Optional[str] = None,
    files: Optional[List[str]] = None,
    logs: Optional[List[str]] = None,
    include_skeleton: bool = False,
    max_chars: int = MAX_INPUT_CHARS,
) -> str:
    sections: List[str] = []
    if prompt:
        sections.append(f"## Task\n{prompt.strip()}")

    if include_skeleton:
        try:
            overview = RepoIntelClient.format_repo_overview(repo)
            if overview:
                sections.append(f"## Repo Skeleton\n{overview}")
            if files:
                scope = RepoIntelClient.format_pre_resolved_scope(files, repo)
                if scope:
                    sections.append(f"## Target File Outlines\n{scope}")
        except Exception:
            pass

    if diff_ref is not None:
        cmd = ["git", "diff", "--no-color"]
        if diff_ref and diff_ref != "WORKING":
            cmd.append(diff_ref)
        try:
            res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=10.0)
            if res.returncode == 0 and res.stdout.strip():
                sections.append(f"## Git Diff ({diff_ref or 'working'})\n```diff\n{res.stdout.strip()}\n```")
        except Exception:
            pass

    for raw_file in files or []:
        p = Path(raw_file)
        if not p.is_absolute():
            p = Path(repo) / p
        if p.is_file():
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
                sections.append(f"## File: {raw_file}\n```\n{content}\n```")
            except OSError:
                pass

    for raw_log in logs or []:
        p = Path(raw_log)
        if not p.is_absolute():
            p = Path(repo) / p
        if p.is_file():
            try:
                raw_text = p.read_text(encoding="utf-8", errors="replace")
                folded = fold_log_output(raw_text, exit_code=1, max_lines=80)
                sections.append(f"## Log: {raw_log}\n```\n{folded}\n```")
            except OSError:
                pass

    combined = "\n\n".join(sections).strip()
    if len(combined) > max_chars:
        combined = combined[:max_chars] + f"\n\n... [Truncated at {max_chars} chars to protect weekly input quota]"
    return combined


def _emit(result: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    if result.get("status") == "ok":
        usage = result.get("usage") or {}
        in_tok = usage.get("prompt_tokens", "?")
        out_tok = usage.get("completion_tokens", "?")
        attempts = result.get("attempts") or []
        fb_note = f" fallback_from={len(attempts)}" if attempts else ""
        print(f"<!-- nanogpt-sub model={result.get('model')} in={in_tok} out={out_tok}{fb_note} -->")
        if attempts:
            print(f"<!-- prior_attempts: {' | '.join(attempts)} -->", file=sys.stderr)
        print(result.get("content", ""))
    else:
        print(
            f"[nanogpt-sub unavailable -> fallback={result.get('fallback', 'parent_orchestrator')}] "
            f"{result.get('reason', 'unknown error')}",
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nanogpt-sub",
        description="On-demand single-shot NanoGPT Pro sub-agent with live SKILL.md reuse and graceful fallback.",
    )
    p.add_argument("--status", action="store_true", help="Show NanoGPT readiness, cooldown, and routing tiers.")
    p.add_argument(
        "--skill",
        action="append",
        default=[],
        dest="skills",
        help="Skill name, alias, comma-list, or preset (repeatable). Presets: refine, audit, ui-polish, ponytail-full.",
    )
    p.add_argument("--tier", default="auto", choices=["auto", "fast", "review", "refine", "security", "ui", "vision", "deep"])
    p.add_argument("--model", help="Explicit NanoGPT model ID override.")
    p.add_argument("--deep", action="store_true", help="Use flagship 2x tier (e.g. DeepSeek V4 Pro / GLM 5.4).")
    p.add_argument("--prompt", default="", help="Task prompt, or '-' to read from stdin.")
    p.add_argument("--repo", default=os.getcwd(), help="Repository root path (default: cwd).")
    p.add_argument("--diff", nargs="?", const="WORKING", default=None, help="Include git diff (optionally pass ref like HEAD~1).")
    p.add_argument("--skeleton", action="store_true", help="Include RepoIntel AST overview/outlines.")
    p.add_argument("--file", action="append", default=[], dest="files", help="Include file content (repeatable).")
    p.add_argument("--log", action="append", default=[], dest="logs", help="Include sanitizer-folded log file (repeatable).")
    p.add_argument("--image", action="append", default=[], dest="images", help="Include screenshot/image for vision UI critique (repeatable).")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--max-input-chars", type=int, default=MAX_INPUT_CHARS)
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--keep-thinking", action="store_true")
    p.add_argument("--ignore-cooldown", action="store_true")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p.add_argument("--soft-fail", action="store_true", help="Exit 0 with fallback message if NanoGPT is unavailable.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    client = NanoGPTClient(timeout=args.timeout)

    if args.status:
        info = client.status()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"status={info['status']} key_configured={info['key_configured']} cooldown={info['cooldown_remaining_sec']}s")
            if info["last_error"]:
                print(f"last_error={info['last_error']}")
            for tier, chain in info["tiers"].items():
                print(f"  {tier:8s}: {', '.join(chain)}")
            print("presets:")
            for preset, items in SKILL_PRESETS.items():
                print(f"  {preset:13s}: {', '.join(items)}")
        return 0

    prompt_text = args.prompt
    if prompt_text == "-":
        prompt_text = sys.stdin.read()

    image_urls: List[str] = []
    for raw_img in args.images:
        img_path = Path(raw_img)
        if not img_path.is_absolute():
            img_path = Path(args.repo) / img_path
        url, err = encode_image_data_url(img_path)
        if err:
            result = {"status": "unavailable", "fallback": "parent_orchestrator", "reason": err}
            _emit(result, args.json)
            return 0 if args.soft_fail else 2
        if url:
            image_urls.append(url)

    skill_names, loaded_skills = load_skills(args.skills)
    user_text = collect_context(
        prompt=prompt_text,
        repo=args.repo,
        diff_ref=args.diff,
        files=args.files,
        logs=args.logs,
        include_skeleton=args.skeleton,
        max_chars=args.max_input_chars,
    )
    if not user_text and not image_urls:
        result = {
            "status": "unavailable",
            "fallback": "parent_orchestrator",
            "reason": "No prompt, diff, file, log, or image supplied.",
        }
        _emit(result, args.json)
        return 0 if args.soft_fail else 2

    is_ui = (
        any(n in ("frontend-ui-engineering", "taste-skill") for n in skill_names)
        or args.tier in ("ui", "vision")
        or bool(image_urls)
    )
    system_prompt = build_system_prompt(skills=loaded_skills, is_ui=is_ui)
    tier_used, models = resolve_model_chain(
        tier=args.tier,
        skill_names=skill_names,
        explicit_model=args.model,
        deep=args.deep,
        has_images=bool(image_urls),
    )

    result = client.chat(
        system_prompt=system_prompt,
        user_text=user_text,
        models=models,
        image_urls=image_urls,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        keep_thinking=args.keep_thinking,
        ignore_cooldown=args.ignore_cooldown,
    )
    result["tier"] = tier_used
    result["skills"] = [n for n, _ in loaded_skills]
    _emit(result, args.json)

    if result.get("status") == "ok":
        return 0
    return 0 if args.soft_fail else 2


if __name__ == "__main__":
    raise SystemExit(main())
