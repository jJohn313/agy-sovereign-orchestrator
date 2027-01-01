"""
Repository Intelligence & AST Skeleton Client for Sovereign Orchestrator.
Provides dense structural code representations (types, structs, interfaces, methods)
for Layer 5 turn payload injection without altering invariant prefix cache hashes (L1-L4a).
Enforces dirty-tree detection to prioritize fresh local edits over cached remote state.
"""

import ast
import json
import logging
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Optional, Set

logger = logging.getLogger("agy.repo_intel")

CACHE_DIR = Path(os.path.expanduser("~/.cache/agy/repo_intel"))
REMOTE_INTEL_URL = os.getenv("ORCH_INTEL_URL", "").strip().rstrip("/")
CACHE_TTL_SEC = 3600  # 1 hour local cache


class RepoIntelClient:
    """Fetches optional pre-computed HTTP AST skeletons or generates lightweight local AST outlines."""

    @staticmethod
    def get_repo_name(cwd: str) -> str:
        """Derives repository name from git or folder basename."""
        try:
            p = Path(cwd).resolve()
            for parent in [p] + list(p.parents):
                if (parent / ".git").exists():
                    return parent.name
            return p.name
        except Exception:
            return "unknown"

    @staticmethod
    def _get_repo_root(cwd: str) -> Optional[Path]:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                return Path(res.stdout.strip()).resolve()
        except Exception:
            pass
        return None

    @staticmethod
    def get_dirty_files(cwd: str) -> Set[str]:
        """
        Returns set of dirty file paths (both repo-root-relative and cwd-relative when inside a subdir).
        Uses porcelain=v1 -uall -z to handle new directories, quoted paths, and 1-char filenames.
        """
        dirty: Set[str] = set()
        try:
            res = subprocess.run(
                ["git", "status", "--porcelain=v1", "-uall", "-z"],
                cwd=cwd,
                capture_output=True,
                timeout=1.0,
            )
            if res.returncode != 0 or not res.stdout:
                return dirty
            repo_root = RepoIntelClient._get_repo_root(cwd)
            cwd_path = Path(cwd).resolve()
            tokens = [t.decode("utf-8", errors="replace") for t in res.stdout.split(b"\x00") if t]
            idx = 0
            while idx < len(tokens):
                entry = tokens[idx]
                idx += 1
                if len(entry) < 4:
                    continue
                status_xy = entry[:2]
                rel_repo = entry[3:]
                if status_xy[0] in ("R", "C") and idx < len(tokens):
                    idx += 1  # consume orig_path token in -z porcelain format
                dirty.add(rel_repo)
                if repo_root is not None:
                    try:
                        rel_cwd = str((repo_root / rel_repo).relative_to(cwd_path))
                        dirty.add(rel_cwd)
                    except ValueError:
                        pass
        except Exception:
            pass
        return dirty

    _FAILED_FETCH_CACHE: Dict[str, float] = {}

    @classmethod
    def fetch_skeleton(cls, repo_name: str) -> Optional[Dict[str, Any]]:
        """Fetches pre-computed skeleton from optional HTTP endpoint or local cache."""
        import tempfile
        import urllib.parse

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = urllib.parse.quote(repo_name, safe="")
        local_cache_file = CACHE_DIR / repo_name / "skeleton.json"

        # Check local cache freshness
        if local_cache_file.exists():
            try:
                mtime = local_cache_file.stat().st_mtime
                if time.time() - mtime < CACHE_TTL_SEC:
                    with open(local_cache_file, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if isinstance(cached, dict) and "files" in cached:
                        return cached
                    local_cache_file.unlink(missing_ok=True)
            except Exception as e:
                logger.debug("Failed to read local skeleton cache: %s", e)

        last_fail = cls._FAILED_FETCH_CACHE.get(repo_name, 0.0)
        if time.monotonic() - last_fail < 60.0:
            return None

        if not REMOTE_INTEL_URL:
            return None

        # Attempt fetch from configured optional HTTP skeleton endpoint
        url = f"{REMOTE_INTEL_URL}/{safe_name}/skeleton.json"
        tmp_path = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Agy-Orchestrator-Intel/1.0"})
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict) or "files" not in data:
                    cls._FAILED_FETCH_CACHE[repo_name] = time.monotonic()
                    return None
                repo_cache_dir = CACHE_DIR / repo_name
                repo_cache_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile("w", dir=str(repo_cache_dir), delete=False, encoding="utf-8") as tf:
                    json.dump(data, tf)
                    tmp_path = tf.name
                os.replace(tmp_path, local_cache_file)
                cls._FAILED_FETCH_CACHE.pop(repo_name, None)
                logger.info("Retrieved fresh skeleton for %s from remote intel endpoint", repo_name)
                return data
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            cls._FAILED_FETCH_CACHE[repo_name] = time.monotonic()

        return None

    @classmethod
    def format_repo_overview(cls, cwd: str) -> str:
        """Returns a compact 1-line God-Node orientation header when cached/remote intel exists."""
        repo_name = cls.get_repo_name(cwd)
        if not repo_name or repo_name == "unknown":
            return ""
        skeleton_data = cls.fetch_skeleton(repo_name)
        if not skeleton_data:
            return ""
        god_nodes = skeleton_data.get("god_nodes", [])
        if not god_nodes:
            return ""
        return f"Repository: `{repo_name}` | Core God-Nodes: {', '.join(f'`{g}`' for g in god_nodes[:5])}"

    @classmethod
    def extract_file_skeleton_local(cls, file_path: Path) -> List[Dict[str, Any]]:
        """
        Fallback local AST signature extraction (Python, Rust, TS/JS, Go).
        Captures full parameter types, struct fields, and return types.
        """
        if not file_path.exists() or file_path.is_dir():
            return []

        ext = file_path.suffix.lower()
        symbols = []

        if ext == ".py":
            def _fmt_py_sig(fn_node, skip_self: bool = False) -> str:
                args_str = ast.unparse(fn_node.args)
                if skip_self:
                    args_str = re.sub(r"^(?:self|cls)(?:,\s*|\s*$)", "", args_str)
                ret = f" -> {ast.unparse(fn_node.returns)}" if fn_node.returns else ""
                prefix = "async def" if isinstance(fn_node, ast.AsyncFunctionDef) else "def"
                return f"{prefix} {fn_node.name}({args_str}){ret}"

            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(content)
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        methods = [
                            _fmt_py_sig(item, skip_self=True)
                            for item in node.body
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        ]
                        symbols.append({
                            "kind": "class",
                            "name": node.name,
                            "line": node.lineno,
                            "sig": f"class {node.name}",
                            "methods": methods[:8]
                        })
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append({
                            "kind": "function",
                            "name": node.name,
                            "line": node.lineno,
                            "sig": _fmt_py_sig(node, skip_self=False),
                        })
            except Exception:
                pass

        elif ext == ".rs":
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                lines = content.splitlines()
                i = 0
                current_impl = None
                impl_depth: Optional[int] = None
                brace_depth = 0
                while i < len(lines):
                    line = lines[i].strip()
                    open_b = line.count("{")
                    close_b = line.count("}")

                    # Impl block
                    m_impl = re.match(r'^impl(?:\s*<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z0-9_:]+)', line)
                    if m_impl and impl_depth is None:
                        current_impl = m_impl.group(1).split("::")[-1]
                        impl_depth = brace_depth

                    # Struct, Enum, Trait with fields
                    m_decl = re.match(r'^(pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+(\w+)', line)
                    if m_decl:
                        vis = m_decl.group(1) or ""
                        kind, name = m_decl.group(2), m_decl.group(3)
                        start_line = i + 1
                        body_parts = []
                        if "{" in line:
                            decl_depth = brace_depth
                            while i < len(lines):
                                cur = lines[i].strip()
                                brace_depth += cur.count("{") - cur.count("}")
                                if i > start_line - 1 and cur != line:
                                    field = cur.rstrip(",").strip()
                                    if field and field != "}" and not field.startswith("//") and not field.startswith("#"):
                                        body_parts.append(field)
                                if brace_depth <= decl_depth:
                                    break
                                i += 1
                        else:
                            brace_depth += open_b - close_b
                        fields_str = ", ".join(body_parts[:6])
                        sig = f"{vis}{kind} {name} {{ {fields_str} }}" if fields_str else f"{vis}{kind} {name}"
                        symbols.append({"kind": kind, "name": name, "line": start_line, "sig": sig})
                        if impl_depth is not None and brace_depth <= impl_depth:
                            current_impl = None
                            impl_depth = None
                        i += 1
                        continue

                    # Functions with parameters and returns
                    m_fn = re.match(r'^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)\s*(?:<.*>)?\s*\((.*?)\)(?:\s*->\s*([^{]+))?', line)
                    if m_fn:
                        name = m_fn.group(1)
                        sig = line.split("{")[0].strip()
                        if current_impl:
                            name = f"{current_impl}::{name}"
                        symbols.append({"kind": "function", "name": name, "line": i + 1, "sig": sig})

                    brace_depth += open_b - close_b
                    if impl_depth is not None and brace_depth <= impl_depth:
                        current_impl = None
                        impl_depth = None
                    i += 1
            except Exception:
                pass

        elif ext in (".ts", ".tsx", ".js", ".jsx", ".go"):
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                type_re = re.compile(r'^(?:export\s+)?(?:default\s+)?(?:interface|type|class)\s+(\w+)')
                go_type_re = re.compile(r'^type\s+(\w+)\s+(?:struct|interface)')
                fn_re = re.compile(r'^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+(\w+)')
                go_fn_re = re.compile(r'^func\s+(?:\([^)]*\)\s+)?(\w+)')
                for lineno, line in enumerate(content.splitlines(), start=1):
                    s = line.strip()
                    m = type_re.match(s) or go_type_re.match(s)
                    if m:
                        symbols.append({
                            "kind": "type",
                            "name": m.group(1),
                            "line": lineno,
                            "sig": s.split('{')[0].strip(),
                        })
                        continue
                    m = fn_re.match(s) or go_fn_re.match(s)
                    if m:
                        symbols.append({
                            "kind": "function",
                            "name": m.group(1),
                            "line": lineno,
                            "sig": s.split('{')[0].strip(),
                        })
            except Exception:
                pass

        return symbols

    @classmethod
    def format_pre_resolved_scope(cls, target_files: List[str], cwd: str) -> str:
        """
        Builds dense AST signatures for the given target files.
        Formulated specifically for Layer 5 turn payload insertion.
        Prioritizes fresh local AST extraction if target is dirty in working tree.
        """
        if not target_files:
            return ""

        repo_name = cls.get_repo_name(cwd)
        dirty_files = cls.get_dirty_files(cwd)

        skeleton_data = cls.fetch_skeleton(repo_name)
        god_nodes = skeleton_data.get("god_nodes", []) if skeleton_data else []
        server_files = skeleton_data.get("files", {}) if skeleton_data else {}

        lines = [
            "### Pre-Resolved Execution Scope (Authoritative)",
            f"Repository: `{repo_name}`" + (f" | Core God-Nodes: {', '.join(f'`{g}`' for g in god_nodes[:3])}" if god_nodes else ""),
            "Target files resolved with structural AST signatures:\n"
        ]

        for target in target_files:
            p = Path(cwd) / target if not Path(target).is_absolute() else Path(target)
            rel_path = target
            try:
                rel_path = str(p.relative_to(Path(cwd)))
            except Exception:
                pass

            # Dirty Tree Gate: If file is modified locally, bypass server cache
            is_dirty = rel_path in dirty_files or target in dirty_files
            if is_dirty:
                symbols = cls.extract_file_skeleton_local(p)
                status_tag = " (locally modified)"
            else:
                symbols = server_files.get(rel_path) or cls.extract_file_skeleton_local(p)
                status_tag = ""

            lines.append(f"• `{rel_path}`{status_tag}")
            if symbols:
                for sym in symbols[:10]:
                    sig = sym.get("sig", "")
                    line_no = sym.get("line", "")
                    lines.append(f"    - L{line_no}: `{sig}`")
                    methods = sym.get("methods", [])
                    for m in methods[:4]:
                        lines.append(f"        • `{m}`")
            else:
                lines.append("    (no structural signatures found)")

        return "\n".join(lines)
