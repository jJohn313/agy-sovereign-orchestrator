import os
import json
import logging
import subprocess
import urllib.request
import urllib.error
import fcntl
import time
import re
from contextlib import contextmanager
from typing import List

logger = logging.getLogger("agy.ephemeral_scout")
LOCK_PATH = os.path.expanduser("~/.cache/agy/qwen_scout.lock")


@contextmanager
def _acquire_qwen_lock(timeout: float = 3.0):
    """Ensure strictly single-instance execution of Qwen across AGY instances."""
    lock_file = None
    acquired = False
    start_time = time.monotonic()
    try:
        os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
        lock_file = open(LOCK_PATH, "a+")
        while time.monotonic() - start_time < timeout:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except (BlockingIOError, OSError):
                time.sleep(0.05)
        if not acquired:
            logger.warning("Another AGY instance is executing Qwen scout; skipping to prevent concurrent VRAM contention")
            yield False
            return
        yield True
    except OSError as e:
        logger.warning("Could not acquire Qwen scout lock: %s", e)
        yield False
    finally:
        if acquired and lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
            except Exception:
                pass
        if lock_file:
            try:
                lock_file.close()
            except Exception:
                pass


def _tokenize_identifier(text: str) -> set:
    """Split on path separators, snake_case, kebab-case, dots, and camelCase."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return set(re.findall(r"[a-z0-9]+", expanded.lower()))


class EphemeralScout:
    """Two-tier localization scout with SLM for finding the correct files."""

    def __init__(self, model_name: str = "qwen2.5-coder:1.5b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url

    def is_available(self) -> bool:
        """Probe Ollama with 100ms timeout and verify target model is installed."""
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.1) as response:
                if response.status != 200:
                    return False
                data = json.loads(response.read().decode("utf-8"))
                models = [m.get("name", "") for m in (data.get("models") or []) if isinstance(m, dict)]
                return any(m == self.model_name or m.startswith(f"{self.model_name}:") for m in models)
        except Exception as e:
            logger.debug(f"Ollama not available: {e}")
            return False

    def _score_candidate(self, query: str, path: str) -> float:
        """Weight basename higher than the full directory path (identifier-aware Jaccard)."""
        q_tokens = _tokenize_identifier(query)
        if not q_tokens:
            return 0.0
        base_tokens = _tokenize_identifier(os.path.basename(path))
        path_tokens = _tokenize_identifier(path)
        j_base = len(q_tokens & base_tokens) / len(q_tokens | base_tokens) if base_tokens else 0.0
        j_path = len(q_tokens & path_tokens) / len(q_tokens | path_tokens) if path_tokens else 0.0
        return j_base * 2.0 + j_path

    def _generate_candidates(self, query: str, cwd: str) -> List[str]:
        """Generate up to 15 candidates using cascading tiers."""
        candidates = set()

        # Tier 1: git ls-files (tracked + untracked non-ignored)
        try:
            res = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                cwd=cwd, capture_output=True, text=True, timeout=1.0
            )
            if res.returncode == 0 and res.stdout:
                candidates.update(res.stdout.splitlines())
        except Exception as e:
            logger.debug(f"git ls-files failed: {e}")

        # Tier 2: rg --files
        if not candidates:
            try:
                import shutil
                if shutil.which("rg"):
                    res = subprocess.run(
                        ["rg", "--files"],
                        cwd=cwd, capture_output=True, text=True, timeout=1.0
                    )
                    if res.returncode == 0 and res.stdout:
                        candidates.update(res.stdout.splitlines())
            except Exception as e:
                logger.debug(f"rg --files failed: {e}")

        # Tier 3: bounded os.walk (max depth 4, max 2000 files)
        if not candidates:
            exclude_dirs = {".git", "node_modules", "target", "dist", ".venv", "__pycache__", ".cache", "build"}
            base_depth = cwd.rstrip(os.sep).count(os.sep)
            for root, dirs, files in os.walk(cwd):
                if root.rstrip(os.sep).count(os.sep) - base_depth >= 4:
                    dirs[:] = []
                else:
                    dirs[:] = [d for d in dirs if d not in exclude_dirs]
                for f in files:
                    rel_path = os.path.relpath(os.path.join(root, f), cwd)
                    candidates.add(rel_path)
                    if len(candidates) >= 2000:
                        break
                if len(candidates) >= 2000:
                    break

        candidates_list = sorted(c for c in candidates if c)

        if len(candidates_list) <= 15:
            return candidates_list

        # Score and sort deterministically if > 15
        scored = [(c, self._score_candidate(query, c)) for c in candidates_list]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [c for c, _ in scored[:15]]

    def purge_vram(self) -> None:
        """Force Ollama to immediately purge the model from VRAM."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=json.dumps({"model": self.model_name, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=1.5):
                pass
        except Exception as e:
            logger.debug(f"Failed to purge {self.model_name} from VRAM: {e}")

    def resolve_scope(self, query: str, cwd: str) -> List[str]:
        """Use SLM to pick 1-3 most critical paths, anti-hallucination filtered."""
        candidates = self._generate_candidates(query, cwd)
        if not candidates:
            return []

        prompt = (
            f"User Query: {query}\n\n"
            f"Candidate Files:\n"
            + "\n".join(f"- {c}" for c in candidates) +
            "\n\nBased on the user query, select 1 to 3 most critical file paths from the candidate list above. "
            "Return the paths strictly in JSON format as a list of strings under the key 'targets'. "
            "Example: {\"targets\": [\"path/to/file.py\"]}"
        )

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "keep_alive": 0
        }

        try:
            with _acquire_qwen_lock(timeout=3.0) as locked:
                if not locked:
                    return []

                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/api/generate",
                    data=data,
                    headers={"Content-Type": "application/json"}
                )

                try:
                    with urllib.request.urlopen(req, timeout=2.5) as response:
                        result = json.loads(response.read().decode("utf-8"))
                        resp_obj = json.loads(result.get("response", "{}"))
                        raw_targets = resp_obj.get("targets", []) if isinstance(resp_obj, dict) else []
                        if not isinstance(raw_targets, list):
                            return []

                        seen = set()
                        authoritative_targets = []
                        for p in raw_targets:
                            if isinstance(p, str) and p in candidates and p not in seen and os.path.exists(os.path.join(cwd, p)):
                                seen.add(p)
                                authoritative_targets.append(p)
                                if len(authoritative_targets) >= 3:
                                    break
                        return authoritative_targets
                finally:
                    self.purge_vram()
        except Exception as e:
            logger.warning(f"EphemeralScout resolution skipped or failed: {e}; falling back to standard discovery")
            return []
