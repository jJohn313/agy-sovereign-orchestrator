"""
Stdlib client for self-hosted Ornith-1.5-9B on Moonveil (llama-server).

Used as the primary System-1 backend inside OrchestratorDaemon; returns None on
any network/auth/parse failure so callers seamlessly fall back to local DeBERTa.
Uses non-thinking mode + prompt caching and an in-process cooldown circuit breaker
so a down/busy Moonveil never stalls turns.
"""

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("agy.ornith_client")

DEFAULT_URL = "http://192.168.178.67:11434/v1/chat/completions"
DEFAULT_KEY_FILE = os.path.expanduser("~/.config/agy/moonveil_llm_key")
DEFAULT_MODEL = "ornith-1.5-9b"
DEFAULT_TIMEOUT = 1.8
TRANSIENT_COOLDOWN_SEC = 30.0
AUTH_COOLDOWN_SEC = 300.0

_GATE_SYS = (
    "Classify what a coding agent needs for the user message. "
    "Output ONLY compact JSON with keys git, fs, term, cb, mem (values 0 or 1) "
    "and pb (one of: none, diff-adversarial-review, parallel-repo-review, "
    "research-then-build, parallel-feature-build). "
    "git=commits/diffs/push, fs=read/write files, term=shell/tests/services, "
    "cb=codebase search/symbols/audit, mem=user preferences/past decisions/remember. "
    "Use pb=diff-adversarial-review for reviewing git diff/PR, "
    "parallel-repo-review for full repo audit/bug hunt, "
    "research-then-build for exploring many files before editing, "
    "parallel-feature-build for building independent modules in parallel, else none."
)

_DURABLE_SYS = (
    "Decide if this exchange establishes a permanent user preference, durable rule, "
    "or key architectural invariant worth saving to long-term memory. "
    "Output ONLY JSON: {\"score\": <0.0 to 1.0>}."
)

_JANITOR_SYS = (
    "Compare OLD and NEW memory facts. Output ONLY one word:\n"
    "- supersede: NEW updates, corrects, or contradicts OLD about the SAME subject.\n"
    "- duplicate: NEW says the same thing as OLD (already captured).\n"
    "- keep_both: OLD and NEW are about DIFFERENT subjects, tools, or machines (both can be true).\n"
    "Example: OLD='Hyprland uses Lua.' NEW='Moonveil has 8GB VRAM.' -> keep_both"
)


def _strip_json_fences(text: str) -> str:
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.removeprefix("```json").removeprefix("```")
        clean = clean.removesuffix("```").strip()
    return clean


class OrnithClient:
    """Thin HTTP client for Moonveil's Ornith-1.5-9B with cooldown circuit breaker."""

    def __init__(
        self,
        url: Optional[str] = None,
        key_file: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.url = url or os.getenv("MOONVEIL_LLM_URL", DEFAULT_URL)
        self.key_file = key_file or os.getenv("MOONVEIL_LLM_KEY_FILE", DEFAULT_KEY_FILE)
        self.model = model or os.getenv("MOONVEIL_LLM_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self._disabled_until: float = 0.0
        self._cached_key: Optional[str] = None

    @property
    def enabled(self) -> bool:
        mode = os.getenv("ORCH_PRIMARY_BACKEND", "ornith").strip().lower()
        return mode not in ("deberta", "local", "off", "none")

    def _get_api_key(self) -> str:
        env_key = os.getenv("MOONVEIL_LLM_KEY", "").strip()
        if env_key:
            return env_key
        if self._cached_key is None:
            try:
                if os.path.isfile(self.key_file):
                    with open(self.key_file, "r", encoding="utf-8") as f:
                        self._cached_key = f.read().strip()
                else:
                    self._cached_key = ""
            except OSError:
                self._cached_key = ""
        return self._cached_key

    def _chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 64) -> Optional[str]:
        if not self.enabled or time.monotonic() < self._disabled_until:
            return None

        key = self._get_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt[:1200]},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                return None
            return (choices[0].get("message", {}).get("content") or "").strip()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                self._disabled_until = time.monotonic() + AUTH_COOLDOWN_SEC
                logger.warning("Ornith auth failed (HTTP %d); falling back to DeBERTa for %.0fs.", e.code, AUTH_COOLDOWN_SEC)
            else:
                self._disabled_until = time.monotonic() + TRANSIENT_COOLDOWN_SEC
                logger.warning("Ornith HTTP %d; falling back to DeBERTa for %.0fs.", e.code, TRANSIENT_COOLDOWN_SEC)
            return None
        except Exception as e:
            self._disabled_until = time.monotonic() + TRANSIENT_COOLDOWN_SEC
            logger.warning("Ornith unreachable (%s); falling back to DeBERTa for %.0fs.", type(e).__name__, TRANSIENT_COOLDOWN_SEC)
            return None

    def pre_turn(
        self,
        user_prompt: str,
        cwd: str = "",
        playbook_names: Optional[List[str]] = None,
    ) -> Optional[Tuple[Dict[str, float], str]]:
        """Return (gate_scores_dict, matched_playbook_name) or None on fallback."""
        text = user_prompt.strip() if user_prompt else f"WORKING_DIR: {cwd}"
        raw = self._chat(_GATE_SYS, text, max_tokens=64)
        if not raw:
            return None
        try:
            obj = json.loads(_strip_json_fences(raw))
            if not isinstance(obj, dict):
                return None
            scores = {
                "needs_git": 1.0 if obj.get("git") else 0.0,
                "needs_filesystem": 1.0 if obj.get("fs") else 0.0,
                "needs_terminal": 1.0 if obj.get("term") else 0.0,
                "needs_codebase_search": 1.0 if obj.get("cb") else 0.0,
                "needs_user_memory": 1.0 if obj.get("mem") else 0.0,
            }
            pb = str(obj.get("pb", "none")).strip().lower()
            valid_pbs = set(playbook_names or [])
            if valid_pbs and pb not in valid_pbs:
                pb = "none"
            return scores, pb
        except Exception:
            logger.debug("Ornith pre_turn parse failed: %r", raw[:120])
            return None

    def filter_post_turn(self, user_prompt: str, summary: str) -> Optional[float]:
        """Return durable-knowledge score in [0, 1] or None on fallback."""
        user_msg = f'User: "{user_prompt}"\nActions: "{summary}"'
        raw = self._chat(_DURABLE_SYS, user_msg, max_tokens=24)
        if not raw:
            return None
        try:
            obj = json.loads(_strip_json_fences(raw))
            val = float(obj["score"])
            return max(0.0, min(1.0, val))
        except Exception:
            logger.debug("Ornith filter_post_turn parse failed: %r", raw[:120])
            return None

    def compare_memory(self, old_fact: str, new_fact: str) -> Optional[str]:
        """Return 'supersede', 'duplicate', 'keep_both', or None on fallback."""
        raw = self._chat(_JANITOR_SYS, f"OLD: {old_fact}\nNEW: {new_fact}", max_tokens=8)
        if not raw:
            return None
        verdict = raw.lower().strip().strip(".\"'`")
        if verdict in ("supersede", "duplicate", "keep_both"):
            return verdict
        for token in ("keep_both", "supersede", "duplicate"):
            if token in verdict:
                return token
        logger.debug("Ornith compare_memory unexpected verdict: %r", raw[:80])
        return None
