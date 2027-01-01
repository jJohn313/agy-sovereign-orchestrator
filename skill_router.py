#!/usr/bin/env python3
"""
Lightweight semantic Skill & Multi-Agent Playbook Router for Sovereign Orchestrator.

Scans SKILL.md frontmatter across local Antigravity skill directories plus a small set
of multi-agent workflow playbooks, caches FastEmbed vectors keyed by file mtime/size,
and returns compact ephemeral routing hints (never full SKILL.md bodies, zero static
KV-cache prefix impact).

Modes:
- auto: single-agent workflow skills (model reads SKILL.md if relevant)
- confirm: heavy/multi-agent playbooks (model proposes plan briefly and confirms first)
"""

import glob
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("agy.skill_router")

CACHE_PATH = os.path.expanduser("~/.cache/agy/skill_router_cache.json")

SKILL_DIRS = [os.path.expanduser("~/.gemini/skills")] + [
    os.path.expanduser(d.strip())
    for d in os.getenv("ORCH_EXTRA_SKILL_DIRS", "").split(":")
    if d.strip()
]

# Only user-facing builtins actually registered in the CLI <skills> prompt.
# Unlisted builtins (e.g. permissioned-github, migrate-agent-settings) exist on
# disk with no distinguishing frontmatter flag and are gated internally by agy.
BUILTIN_SKILLS_DIR = os.path.expanduser("~/.gemini/antigravity-cli/builtin/skills")
BUILTIN_SKILL_ALLOWLIST = {
    "agy-customizations",
    "antigravity_guide",
    "conversations",
    "run-workflow",
}

# Skip meta-routers, deprecated workarounds, already-always-on policies, and internal swarm-worker roles.
SKIP_SKILLS = {
    "argon",
    "using-agent-skills",
    "ponytail",
    "ponytail-help",
    "ponytail-gain",
    "swarm_monitor",
    "swarm_pane",
    "swarm_narrator",
    "native_swarm",
    "native_swarm_coordination",
    "native_swarm_sizing",
}

CONFIRM_SKILLS: set = set()

# High-value multi-agent patterns that aren't represented by a single SKILL.md.
# Ordered so narrower intents (e.g. diff review) win ties against broader repo audits.
PLAYBOOKS: List[Dict[str, str]] = [
    {
        "name": "diff-adversarial-review",
        "mode": "confirm",
        "description": (
            "Fresh-context adversarial review of uncommitted changes, a pull request, or "
            "a git branch diff before merging or shipping. Launches an isolated reviewer "
            "given only the diff and requirements to catch regressions, swallowed errors, "
            "missing edge cases, and weak assumptions."
        ),
        "nli_hypothesis": "The user wants to review uncommitted git changes or a diff.",
        "plan": "Launch one fresh-context read-only reviewer on git diff + requirements, then verify concrete failure scenarios.",
    },
    {
        "name": "parallel-repo-review",
        "mode": "confirm",
        "description": (
            "Full repository audit or thorough code review across a whole project using "
            "multiple parallel read-only fresh-context subagents (e.g. diff/lifecycle, "
            "security, concurrency/reliability, architecture/UI), followed by source-line "
            "verification and one deduplicated ranked report. Use when asked to review, "
            "audit, check for bugs, find edge cases, inspect security issues, or run a "
            "multi-agent review on a repository or codebase."
        ),
        "nli_hypothesis": "The user wants to review, audit, or find bugs in a repository or codebase.",
        "plan": "Spawn 3-4 parallel read-only fresh-context reviewers by axis/module, verify top findings against source, return one ranked report.",
    },
    {
        "name": "research-then-build",
        "mode": "confirm",
        "description": (
            "Offload broad codebase exploration, tracing across many files, or noisy log "
            "investigation to a read-only research subagent to keep the main chat context "
            "clean before designing or implementing the fix in one owner context."
        ),
        "nli_hypothesis": "The user wants to explore many files across a codebase before making a change.",
        "plan": "Delegate broad read-only exploration to a research subagent, then apply the fix in this clean context.",
    },
    {
        "name": "parallel-feature-build",
        "mode": "confirm",
        "description": (
            "Build, implement, or refactor multiple independent modules or decoupled slices "
            "in parallel using isolated subagents or /teamwork, then run a fresh-context "
            "review on the combined diff once integrated."
        ),
        "nli_hypothesis": "The user wants to build multiple things in parallel.",
        "plan": "Split independent modules across parallel workers (/teamwork or subagents), integrate, then review the combined diff.",
    },
]

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Calibrated empirically for BAAI/bge-small-en-v1.5 (with query prefix) and DeBERTa-v3 NLI.
DEFAULT_SKILL_THRESHOLD = 0.68
DEFAULT_PLAYBOOK_THRESHOLD = 0.70
DEFAULT_NLI_PLAYBOOK_THRESHOLD = 0.70
MAX_AUTO_SKILLS = 3
MAX_CONFIRM_PLAYBOOKS = 1


def _parse_frontmatter(path: str) -> Tuple[Optional[str], str, bool]:
    """Extract name, description, and disable-model-invocation flag from YAML frontmatter."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read(4096)
    except OSError:
        return None, "", False

    if not text.startswith("---"):
        return None, "", False
    end = text.find("\n---", 3)
    if end == -1:
        return None, "", False

    lines = text[3:end].splitlines()
    name: Optional[str] = None
    desc_parts: List[str] = []
    in_desc_block = False
    model_disabled = False

    for line in lines:
        if in_desc_block:
            if line.startswith((" ", "\t")):
                stripped = line.strip()
                if stripped:
                    desc_parts.append(stripped)
                continue
            in_desc_block = False

        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip().strip("\"'")
        elif line.startswith("disable-model-invocation:"):
            model_disabled = line.split(":", 1)[1].strip().lower() == "true"
        elif line.startswith("description:"):
            val = line.split(":", 1)[1].strip()
            if val in (">", ">-", "|", "|-", ""):
                in_desc_block = True
            else:
                desc_parts.append(val.strip("\"'"))

    desc = " ".join(desc_parts).strip()
    return name, desc, model_disabled


def _iter_skill_files() -> List[str]:
    """Return sorted SKILL.md paths across user dirs plus allowlisted builtins."""
    paths: List[str] = []
    for base in SKILL_DIRS:
        if not os.path.isdir(base):
            continue
        paths.extend(sorted(glob.glob(os.path.join(base, "*", "SKILL.md"))))
    if os.path.isdir(BUILTIN_SKILLS_DIR):
        for dirname in sorted(BUILTIN_SKILL_ALLOWLIST):
            md_path = os.path.join(BUILTIN_SKILLS_DIR, dirname, "SKILL.md")
            if os.path.isfile(md_path):
                paths.append(md_path)
    return paths


def _clean_prompt(prompt: str) -> str:
    """Strip fenced code blocks, pasted transcripts, and raw paths before embedding."""
    if not prompt:
        return ""
    text = re.sub(r"```.*?```", " ", prompt, flags=re.DOTALL)
    # If the user pasted an earlier conversation transcript, favor their trailing note.
    if len(text) > 900 and ("▸ Thought" in text or "────" in text):
        text = text[-600:]
    else:
        text = text[:1000]
    # Long filesystem paths dilute short sentence vectors; keep semantic hint.
    def _replace_path(match: re.Match) -> str:
        raw = match.group(0).rstrip(".,;:!?)\"'/")
        if "/1_Projects/" in raw:
            return "the repository"
        return raw.rsplit("/", 1)[-1] or "path"

    text = re.sub(r"(?:~/[^\s]+|/home/[^\s]+|/mnt/[^\s]+|/etc/[^\s]+)", _replace_path, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _stat_signature() -> str:
    """Fast stat-only signature over SKILL.md paths, mtimes, sizes, and router config."""
    sig_items: List[str] = []
    for md_path in _iter_skill_files():
        try:
            st = os.stat(md_path)
            sig_items.append(f"{md_path}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            continue
    raw = json.dumps(
        {
            "files": sig_items,
            "builtin_allow": sorted(BUILTIN_SKILL_ALLOWLIST),
            "skip": sorted(SKIP_SKILLS),
            "confirm": sorted(CONFIRM_SKILLS),
            "playbooks": PLAYBOOKS,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _discover_entries() -> Tuple[str, List[Dict[str, Any]]]:
    """Collect active skill frontmatters + playbooks (deduplicated) and compute cache signature."""
    entries: List[Dict[str, Any]] = []
    seen_skills = set()

    for md_path in _iter_skill_files():
        dir_name = os.path.basename(os.path.dirname(md_path))
        name, desc, model_disabled = _parse_frontmatter(md_path)
        skill_name = name or dir_name
        if skill_name in seen_skills:
            continue
        if model_disabled or dir_name in SKIP_SKILLS or skill_name in SKIP_SKILLS:
            continue
        if not desc or desc.upper().startswith("ONLY FOR "):
            continue

        seen_skills.add(skill_name)
        entries.append({
            "name": skill_name,
            "kind": "skill",
            "mode": "confirm" if skill_name in CONFIRM_SKILLS else "auto",
            "description": desc[:600],
            "path": md_path,
        })

    for pb in PLAYBOOKS:
        entries.append({
            "name": pb["name"],
            "kind": "playbook",
            "mode": pb["mode"],
            "description": pb["description"],
            "plan": pb["plan"],
        })

    from retrieval import EMBEDDING_MODEL_NAME

    raw_sig = json.dumps(
        {
            "model": EMBEDDING_MODEL_NAME,
            "entries": [f"{e['kind']}:{e['name']}:{e['description']}" for e in entries],
        },
        sort_keys=True,
    )
    signature = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]
    return signature, entries


class SkillRouter:
    """In-memory cached semantic matcher over SKILL.md metadata and playbooks."""

    def __init__(self, cache_path: str = CACHE_PATH):
        self.cache_path = cache_path
        self._signature: Optional[str] = None
        self._stat_sig: Optional[str] = None
        self._last_stat_check: float = 0.0
        self._entries: List[Dict[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None

    def _ensure_index(self) -> bool:
        now = time.monotonic()
        if self._matrix is not None and (now - self._last_stat_check) < 10.0:
            return True

        stat_sig = _stat_signature()
        self._last_stat_check = now
        if self._matrix is not None and stat_sig == self._stat_sig:
            return True

        signature, entries = _discover_entries()
        if signature == self._signature and self._matrix is not None:
            self._stat_sig = stat_sig
            return True

        # Try disk cache first
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if (
                    cached.get("signature") == signature
                    and len(cached.get("vectors", [])) == len(entries)
                ):
                    mat = np.asarray(cached["vectors"], dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self._signature = signature
                    self._stat_sig = stat_sig
                    self._entries = entries
                    self._matrix = mat / norms
                    return True
            except Exception as e:
                logger.debug("SkillRouter cache read failed: %s", e)

        # Compute fresh embeddings via shared FastEmbed instance
        from retrieval import get_embedder

        embedder = get_embedder()
        if embedder is None or not entries:
            return False

        docs = [
            f"{e['name'].replace('-', ' ')}: {e['description']}"
            for e in entries
        ]
        vecs = [np.asarray(v, dtype=np.float32) for v in embedder.embed(docs)]
        if not vecs:
            return False

        mat = np.vstack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_mat = mat / norms

        self._signature = signature
        self._stat_sig = stat_sig
        self._entries = entries
        self._matrix = norm_mat

        tmp_path = None
        try:
            cache_dir = os.path.dirname(os.path.abspath(self.cache_path))
            os.makedirs(cache_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=cache_dir, delete=False, encoding="utf-8") as tf:
                json.dump(
                    {
                        "signature": signature,
                        "vectors": np.round(norm_mat, 5).tolist(),
                    },
                    tf,
                )
                tmp_path = tf.name
            os.replace(tmp_path, self.cache_path)
        except Exception as e:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            logger.debug("SkillRouter cache write failed: %s", e)

        return True

    def match(
        self,
        prompt: str,
        skill_threshold: float = DEFAULT_SKILL_THRESHOLD,
        playbook_threshold: float = DEFAULT_PLAYBOOK_THRESHOLD,
        nli_playbook_threshold: float = DEFAULT_NLI_PLAYBOOK_THRESHOLD,
        max_skills: int = MAX_AUTO_SKILLS,
        max_playbooks: int = MAX_CONFIRM_PLAYBOOKS,
        nli_scorer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Return matching auto skills and confirm-first playbooks for a prompt."""
        clean = _clean_prompt(prompt)
        if len(clean) < 12 or len(clean.split()) < 4:
            return {"auto": [], "confirm": [], "directive": ""}

        if not self._ensure_index() or self._matrix is None:
            return {"auto": [], "confirm": [], "directive": ""}

        from retrieval import get_embedder

        embedder = get_embedder()
        if embedder is None:
            return {"auto": [], "confirm": [], "directive": ""}

        q_list = list(embedder.embed([BGE_QUERY_PREFIX + clean]))
        if not q_list:
            return {"auto": [], "confirm": [], "directive": ""}
        q = np.asarray(q_list[0], dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return {"auto": [], "confirm": [], "directive": ""}
        q = q / q_norm

        scores = self._matrix @ q

        auto_hits: List[Dict[str, Any]] = []
        confirm_hits: List[Dict[str, Any]] = []

        # High-precision NLI scoring for multi-agent playbooks when daemon engine is available.
        use_nli_playbooks = nli_scorer is not None and len(clean) >= 16
        if use_nli_playbooks:
            try:
                hyps = [pb["nli_hypothesis"] for pb in PLAYBOOKS]
                nli_scores = nli_scorer(clean, hyps)
                paired = sorted(zip(PLAYBOOKS, nli_scores), key=lambda x: x[1], reverse=True)
                for pb, sc in paired:
                    if float(sc) < nli_playbook_threshold:
                        continue
                    confirm_hits.append({
                        "name": pb["name"],
                        "kind": "playbook",
                        "mode": "confirm",
                        "score": round(float(sc), 3),
                        "plan": pb["plan"],
                    })
                    if len(confirm_hits) >= max_playbooks:
                        break
            except Exception as e:
                logger.debug("NLI playbook scoring failed, falling back to BGE: %s", e)
                use_nli_playbooks = False

        ranked_idx = np.argsort(scores)[::-1]
        for idx in ranked_idx:
            entry = self._entries[int(idx)]
            score = float(scores[int(idx)])
            is_pb = entry["kind"] == "playbook"
            if is_pb and use_nli_playbooks:
                continue
            thresh = playbook_threshold if is_pb else skill_threshold
            if score < thresh:
                continue

            item = {
                "name": entry["name"],
                "kind": entry["kind"],
                "mode": entry["mode"],
                "score": round(score, 3),
            }
            if entry.get("plan"):
                item["plan"] = entry["plan"]
            if entry["mode"] == "confirm":
                if entry["kind"] == "skill":
                    if not any(h["name"] == item["name"] for h in confirm_hits):
                        confirm_hits.append(item)
                elif len(confirm_hits) < max_playbooks:
                    confirm_hits.append(item)
            else:
                if len(auto_hits) < max_skills:
                    auto_hits.append(item)

        directive = self.format_directive(auto_hits, confirm_hits)
        return {"auto": auto_hits, "confirm": confirm_hits, "directive": directive}

    @staticmethod
    def format_directive(auto_hits: List[Dict[str, Any]], confirm_hits: List[Dict[str, Any]]) -> str:
        """Format compact ephemeral hints (no SKILL.md bodies)."""
        lines: List[str] = []
        for hit in confirm_hits:
            if hit.get("kind") == "skill":
                lines.append(
                    f"Confirm-first skill match: {hit['name']} ({hit['score']:.2f}). "
                    "Read SKILL.md and ask the user to confirm before invoking."
                )
            else:
                plan_txt = f" Plan: {hit['plan']}" if hit.get("plan") else ""
                lines.append(
                    f"Semi-auto workflow match: {hit['name']} ({hit['score']:.2f}).{plan_txt} "
                    "Before launching subagents or heavy workflows, briefly propose this pattern and matched skills and ask the user to confirm."
                )
        if auto_hits:
            names = ", ".join(f"{h['name']} ({h['score']:.2f})" for h in auto_hits)
            lines.append(f"Suggested skills (read SKILL.md if relevant): {names}")
        return "\n".join(lines)
