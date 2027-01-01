"""
Targeted Hybrid Retrieval & Fault-Tolerant AST Parsing Layer for AGY.
Wraps Codebase index and Mem0 vector database with:
- Hybrid Code Search: Dense (sqlite-vec) + Sparse (FTS5 BM25)
- Reciprocal Rank Fusion (RRF)
- Semantic Vector MMR Deduplication (cosine similarity >= 0.80) replacing Jaccard
- Strict Top-4 candidate budget and canonical [codebase:path:lines] tagging
- SQLite WAL concurrency protection
"""

import os
import ast
import math
import re
import sqlite3
import subprocess
import threading
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple
import numpy as np

logger = logging.getLogger("agy.retrieval")

from ephemeral_scout import EphemeralScout
from repo_intel_client import RepoIntelClient

DEFAULT_SIMILARITY_THRESHOLD = 0.75
WORKSPACES_DB_PATH = os.path.expanduser("~/.cache/workspaces_vec.db")
REPO_ROOT_DIRS = tuple(
    os.path.expanduser(p) for p in ("~/1_Projects", "~/Repositories", "~/Projects")
)
_REPO_PATH_MENTION_RE = re.compile(
    r"(?:1_Projects|Repositories|Projects)/([A-Za-z0-9._-]+)"
)
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_SMART_READ_BYTES = 2 * 1024 * 1024
_FTS5_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "you", "your", "our",
    "how", "what", "why", "when", "where", "which", "who", "does", "did",
    "please", "check", "fix", "all", "into", "about", "there", "here", "just",
})

_embedder = None
_embedder_lock = threading.Lock()


def compute_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Computes word-level Jaccard similarity between two strings."""
    tokens_a = set(re.findall(r"\w+", text_a.lower()))
    tokens_b = set(re.findall(r"\w+", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


def compute_cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Computes cosine similarity between two 1D embedding vectors."""
    if vec_a is None or vec_b is None:
        return 0.0
    try:
        a = np.asarray(vec_a, dtype=np.float64)
        b = np.asarray(vec_b, dtype=np.float64)
        if a.ndim != 1 or a.shape != b.shape or a.size == 0:
            return 0.0
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a == 0.0 or norm_b == 0.0 or not math.isfinite(norm_a) or not math.isfinite(norm_b):
            return 0.0
        sim = float(np.dot(a, b) / (norm_a * norm_b))
        return sim if math.isfinite(sim) else 0.0
    except Exception:
        return 0.0


# Regex fallback pattern for broken code or non-Python code
STRUCTURAL_REGEX = re.compile(
    r"^(?:[ \t]*)(?:async\s+def\s+[a-zA-Z0-9_]+|def\s+[a-zA-Z0-9_]+|class\s+[a-zA-Z0-9_]+|export\s+(?:default\s+)?(?:function|class|const|let|var)\s+[a-zA-Z0-9_]+|function\s+[a-zA-Z0-9_]+)",
    re.MULTILINE,
)


def get_embedder():
    """Lazily load thread-safe shared FastEmbed text embedding model."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                try:
                    from fastembed import TextEmbedding
                    _embedder = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)
                except Exception as e:
                    logger.warning("Could not initialize FastEmbed embedder: %s", e)
                    _embedder = None
    return _embedder


def get_local_mem0_memory(include_history_and_llm: bool = False):
    """Shared local Mem0 Qdrant initializer for retrieval and post-turn consolidation."""
    os.environ["MEM0_TELEMETRY"] = "false"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        from mem0 import Memory
        mem_config: Dict[str, Any] = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": os.path.expanduser("~/.local/share/mem0/qdrant"),
                    "collection_name": "agent_memories",
                    "embedding_model_dims": 384,
                },
            },
            "embedder": {
                "provider": "fastembed",
                "config": {"model": EMBEDDING_MODEL_NAME},
            },
            "version": "v1.1",
        }
        if include_history_and_llm:
            mem_config["history_db_path"] = os.path.expanduser("~/.local/share/mem0/history.db")
            mem_config["llm"] = {"provider": "openai", "config": {"api_key": "dummy-local-key"}}
        return Memory.from_config(mem_config)
    except Exception as e:
        logger.warning("Could not instantiate local Mem0 client: %s", e)
        return None


def extract_ast_outline(code: str, target_symbol: Optional[str] = None) -> str:
    """
    Fault-tolerant structural outline extraction.
    Tries Python ast.parse(); on SyntaxError or parsing error, falls back immediately
    to fast regex extraction of definitions.
    If target_symbol is provided, attempts to capture its full body as well.
    """
    outline_lines: List[str] = []
    symbol_body: Optional[str] = None

    try:
        parsed = ast.parse(code)
        code_lines = code.splitlines()

        for node in parsed.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                outline_lines.append(f"{prefix} {node.name}(...) (line {node.lineno})")
                if target_symbol and node.name == target_symbol:
                    end_lineno = getattr(node, "end_lineno", node.lineno)
                    symbol_body = "\n".join(code_lines[node.lineno - 1 : end_lineno])

            elif isinstance(node, ast.ClassDef):
                outline_lines.append(f"class {node.name} (line {node.lineno}):")
                if target_symbol and node.name == target_symbol:
                    end_lineno = getattr(node, "end_lineno", node.lineno)
                    symbol_body = "\n".join(code_lines[node.lineno - 1 : end_lineno])

                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        outline_lines.append(f"    {prefix} {item.name}(...) (line {item.lineno})")
                        if target_symbol and item.name == target_symbol:
                            end_lineno = getattr(item, "end_lineno", item.lineno)
                            symbol_body = "\n".join(code_lines[item.lineno - 1 : end_lineno])

    except Exception:
        # Fault-tolerant regex fallback
        outline_lines = ["[AST Fallback: Regex Structural Extraction]"]
        code_lines = code.splitlines()
        for idx, line in enumerate(code_lines, 1):
            if STRUCTURAL_REGEX.match(line):
                outline_lines.append(f"{line.strip()} (line {idx})")
                if target_symbol and re.search(rf"\b{re.escape(target_symbol)}\b", line):
                    symbol_body = "\n".join(code_lines[idx - 1 : min(idx + 30, len(code_lines))])

    header = "\n".join(outline_lines)
    if symbol_body:
        return f"{header}\n\n# --- Full Target Symbol Body: {target_symbol} ---\n{symbol_body}"
    return header


def extract_git_diff_hunks(cwd: str, rel_path: str, context_lines: int = 15) -> Optional[str]:
    """Extract unified diff hunks with context for an uncommitted modified file."""
    try:
        cmd = ["git", "diff", f"-U{context_lines}", "--", rel_path]
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=1.5)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        cmd_staged = ["git", "diff", "--cached", f"-U{context_lines}", "--", rel_path]
        res_staged = subprocess.run(cmd_staged, cwd=cwd, capture_output=True, text=True, timeout=1.5)
        if res_staged.returncode == 0 and res_staged.stdout.strip():
            return res_staged.stdout.strip()
    except Exception:
        pass
    return None


def read_file_content_smart(file_path: str, target_symbol: Optional[str] = None, cwd: Optional[str] = None) -> str:
    """
    Context Extraction Strategy:
    - If file is clean in Git: Inject Tree-Sitter interface skeleton / AST outline instead of raw file dump.
    - If file is dirty/modified locally:
        * <= 300 lines: Inject full content.
        * > 300 lines with target_symbol: Inject targeted AST outline + symbol body.
        * > 300 lines without target_symbol: Diff-anchored hydration (Tree-sitter outline + active diff hunks).
    """
    if not os.path.exists(file_path):
        return f"# Error: File not found: {file_path}"

    try:
        p = Path(file_path).resolve()
        cwd_path = Path(cwd or os.getcwd()).resolve()
        try:
            rel_path = str(p.relative_to(cwd_path))
        except Exception:
            rel_path = p.name

        dirty_files = RepoIntelClient.get_dirty_files(str(cwd_path))
        is_dirty = rel_path in dirty_files or str(p) in dirty_files or file_path in dirty_files

        if os.path.getsize(file_path) > MAX_SMART_READ_BYTES:
            return f"# Error: File exceeds {MAX_SMART_READ_BYTES} byte smart-read cap: {file_path}"
        with open(file_path, "rb") as fb:
            if b"\x00" in fb.read(4096):
                return f"# Binary file skipped: {file_path}"

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        lines = content.splitlines()

        if not is_dirty:
            symbols = RepoIntelClient.extract_file_skeleton_local(p)
            if symbols:
                skeleton_lines = [f"# File: {rel_path} ({len(lines)} lines - clean working tree; structural AST skeleton)"]
                for sym in symbols[:20]:
                    sig = sym.get("sig", "")
                    line_no = sym.get("line", "")
                    skeleton_lines.append(f"  - L{line_no}: {sig}")
                    methods = sym.get("methods", [])
                    for m in methods[:6]:
                        skeleton_lines.append(f"      • {m}")
                if target_symbol:
                    body_outline = extract_ast_outline(content, target_symbol=target_symbol)
                    if "# --- Full Target Symbol Body:" in body_outline:
                        body_part = body_outline.split("# --- Full Target Symbol Body:", 1)[1]
                        skeleton_lines.append(f"\n# --- Full Target Symbol Body:{body_part}")
                return "\n".join(skeleton_lines)
            else:
                outline = extract_ast_outline(content, target_symbol=target_symbol)
                return f"# File: {rel_path} ({len(lines)} lines - clean working tree; structural view)\n{outline}"

        if len(lines) <= 300:
            return content

        if target_symbol:
            outline = extract_ast_outline(content, target_symbol=target_symbol)
            return (
                f"# File: {rel_path} ({len(lines)} lines - Exceeds 300 lines; targeted symbol view)\n"
                f"{outline}"
            )

        # Diff-Anchored Dirty Hydration for large files without target_symbol
        diff_hunks = extract_git_diff_hunks(str(cwd_path), rel_path)
        if diff_hunks:
            outline = extract_ast_outline(content)
            return (
                f"# File: {rel_path} ({len(lines)} lines - locally modified; diff-anchored view)\n"
                f"### High-Level Structural AST Outline:\n{outline}\n\n"
                f"### Active In-Flight Diff Hunks (context +/- 15 lines):\n"
                f"```diff\n{diff_hunks}\n```"
            )

        outline = extract_ast_outline(content, target_symbol=target_symbol)
        return (
            f"# File: {file_path} ({len(lines)} lines - Exceeds 300 lines; condensed structural view)\n"
            f"{outline}"
        )
    except Exception as err:
        return f"# Error reading {file_path}: {err}"


def _detect_mentioned_repos(query: str, indexed_names: Set[str]) -> List[str]:
    """Detect repository names explicitly referenced by path or distinctive name in query."""
    if not query:
        return []
    found: List[str] = []
    seen_lower: Set[str] = set()

    def _add(name: str) -> None:
        key = name.lower()
        if key and key not in seen_lower:
            seen_lower.add(key)
            found.append(name)

    for m in _REPO_PATH_MENTION_RE.finditer(query):
        _add(m.group(1))

    known_names: Set[str] = set(indexed_names)
    for root in REPO_ROOT_DIRS:
        if not os.path.isdir(root):
            continue
        try:
            for entry in os.scandir(root):
                if entry.is_dir() and not entry.name.startswith("."):
                    known_names.add(entry.name)
        except OSError:
            continue

    q_lower = query.lower()
    for name in sorted(known_names, key=len, reverse=True):
        # Avoid false matches on generic short words like "cli" or "shell" unless path-qualified
        if "-" not in name and "_" not in name and len(name) < 8:
            continue
        n_lower = name.lower()
        if n_lower in seen_lower or n_lower not in q_lower:
            continue
        if re.search(rf"(?<![a-z0-9_-]){re.escape(n_lower)}(?![a-z0-9_-])", q_lower):
            _add(name)

    return found


def sanitize_fts5_query(query: str) -> str:
    """Sanitize raw prompt text into safe, stopword-filtered FTS5 query terms."""
    terms = re.findall(r"[a-zA-Z0-9_\.]+", query)
    if not terms:
        return ""
    safe_terms = [
        f'"{t}"'
        for t in terms
        if len(t) >= 2 and t.lower() not in _FTS5_STOPWORDS
    ][:12]
    return " OR ".join(safe_terms)


class CodebaseRetriever:
    """
    Hybrid Code Search over AST code chunks and workspaces index.
    Combines dense sqlite-vec embeddings with sparse FTS5 BM25 ranks via RRF.
    """

    def __init__(self, db_path: str = WORKSPACES_DB_PATH, threshold: float = DEFAULT_SIMILARITY_THRESHOLD):
        self.db_path = db_path
        self.threshold = threshold

    def _get_connection(self) -> Optional[sqlite3.Connection]:
        if not os.path.exists(self.db_path):
            return None
        try:
            import sqlite_vec
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            return conn
        except Exception as e:
            logger.error("Failed connecting to codebase vector DB: %s", e)
            return None

    def _resolve_repo_scope(
        self,
        conn: sqlite3.Connection,
        query: str,
        cwd: Optional[str] = None,
        active_repo: Optional[str] = None,
    ) -> Tuple[bool, List[int]]:
        """
        Determine whether search should be restricted to specific code_repos IDs.
        Returns (is_scoped, repo_ids). When is_scoped=True and repo_ids=[], the
        caller must return [] rather than leaking unrelated repositories.
        """
        try:
            repo_rows = conn.execute(
                "SELECT id, repo_name, repo_path FROM code_repos;"
            ).fetchall()
        except sqlite3.Error:
            return False, []

        indexed_names = {r[1] for r in repo_rows if r[1]}

        def _pick_ids(target_name: str, exact_path: Optional[str] = None) -> List[int]:
            if exact_path:
                norm_target = os.path.normpath(exact_path)
                exact = [rid for rid, _, rpath in repo_rows if rpath and os.path.normpath(rpath) == norm_target]
                if exact:
                    return exact
            name_lower = target_name.lower()
            matches = [(rid, rpath) for rid, rname, rpath in repo_rows if rname and rname.lower() == name_lower]
            if not matches:
                return []
            existing = [rid for rid, rpath in matches if rpath and os.path.isdir(rpath)]
            return existing if existing else [rid for rid, _ in matches]

        # 1. Explicit repo mention(s) in prompt take highest priority
        mentioned = _detect_mentioned_repos(query, indexed_names)
        if mentioned:
            ids: List[int] = []
            for name in mentioned:
                for rid in _pick_ids(name):
                    if rid not in ids:
                        ids.append(rid)
            return True, ids

        # 2. Explicit active_repo parameter
        if active_repo:
            if os.path.isabs(active_repo):
                return True, _pick_ids(os.path.basename(os.path.normpath(active_repo)), exact_path=active_repo)
            return True, _pick_ids(active_repo)

        # 3. Active git repo derived from cwd (skip $HOME itself)
        if cwd:
            try:
                cwd_resolved = Path(cwd).resolve()
                home_resolved = Path.home().resolve()
                if cwd_resolved != home_resolved:
                    repo_root = RepoIntelClient._get_repo_root(str(cwd_resolved))
                    if repo_root is not None and repo_root != home_resolved:
                        return True, _pick_ids(repo_root.name, exact_path=str(repo_root))
            except Exception:
                pass

        return False, []

    def search(
        self,
        query: str,
        limit: int = 5,
        cwd: Optional[str] = None,
        active_repo: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query hybrid code index using sqlite-vec + FTS5 BM25 with RRF.
        Scopes results to prompt-mentioned repos or active cwd git repo;
        returns [] instead of leaking unrelated repos when a target repo is unindexed.
        """
        conn = self._get_connection()
        if conn is None:
            return []

        embedder = get_embedder()
        try:
            # 1. Check if code_chunks table exists
            table_check = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='code_chunks';"
            ).fetchone()
            has_code_chunks = bool(table_check)

            is_scoped, repo_ids = (
                self._resolve_repo_scope(conn, query, cwd=cwd, active_repo=active_repo)
                if has_code_chunks
                else (bool(active_repo), [])
            )
            if is_scoped and not repo_ids:
                conn.close()
                return []

            results: List[Dict[str, Any]] = []
            query_bytes = None
            query_vec = None
            if embedder is not None:
                import sqlite_vec
                embs = list(embedder.embed([query]))
                if embs:
                    query_vec = np.asarray(embs[0], dtype=np.float32)
                    query_bytes = sqlite_vec.serialize_float32(query_vec.tolist())

            if has_code_chunks:
                results = self._search_hybrid_chunks(
                    conn,
                    query,
                    embedder,
                    limit,
                    query_bytes=query_bytes,
                    query_vec=query_vec,
                    repo_ids=repo_ids if is_scoped else None,
                )

            # Only fall back to global workspaces summary index when unscoped
            if not results and not is_scoped:
                results = self._search_workspaces(conn, query, embedder, limit, query_bytes=query_bytes)

            conn.close()
            return results

        except Exception as err:
            logger.error("Error in hybrid codebase search: %s", err)
            try:
                conn.close()
            except Exception:
                pass
            return []

    def _search_hybrid_chunks(
        self,
        conn: sqlite3.Connection,
        query: str,
        embedder: Any,
        limit: int,
        query_bytes: Optional[bytes] = None,
        query_vec: Optional[np.ndarray] = None,
        repo_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Execute dense vec_code_chunks + sparse code_fts and merge via RRF."""
        import sqlite_vec

        dense_candidates: Dict[int, Dict[str, Any]] = {}
        dense_ranks: Dict[int, int] = {}

        # 1. Dense Search
        if query_bytes is None and embedder is not None:
            embeddings = list(embedder.embed([query]))
            if embeddings:
                query_vec = np.asarray(embeddings[0], dtype=np.float32)
                query_bytes = sqlite_vec.serialize_float32(query_vec.tolist())

        if query_bytes is not None:
            try:
                if repo_ids:
                    # sqlite-vec 0.1.9 applies k globally before JOIN/WHERE filters,
                    # so score only the scoped repo's embeddings directly via NumPy.
                    placeholders = ",".join("?" for _ in repo_ids)
                    scoped_sql = f"""
                        SELECT c.id, c.file_path, c.symbol_breadcrumb, c.symbol_type,
                               c.start_line, c.end_line, c.content, v.embedding, r.repo_name
                        FROM code_chunks c
                        JOIN vec_code_chunks v ON v.chunk_id = c.id
                        JOIN code_repos r ON r.id = c.repo_id
                        WHERE c.repo_id IN ({placeholders})
                    """
                    rows = conn.execute(scoped_sql, repo_ids).fetchall()
                    q_vec = query_vec if query_vec is not None else np.frombuffer(query_bytes, dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_vec))
                    if q_norm > 0 and rows:
                        q_unit = q_vec / q_norm
                        scored = []
                        for row in rows:
                            emb_blob = row[7]
                            if not emb_blob:
                                continue
                            vec = np.frombuffer(emb_blob, dtype=np.float32)
                            v_norm = float(np.linalg.norm(vec))
                            if v_norm == 0 or vec.shape != q_unit.shape:
                                continue
                            sim = max(0.0, float(np.dot(vec, q_unit) / v_norm))
                            if math.isfinite(sim):
                                scored.append((sim, row, vec.tolist()))
                        scored.sort(key=lambda x: x[0], reverse=True)
                        for rank_idx, (sim, row, emb_list) in enumerate(scored[: limit * 4], 1):
                            cid, path, breadcrumb, stype, start_l, end_l, content, _blob, rname = row
                            dense_candidates[cid] = {
                                "id": cid,
                                "path": path,
                                "repo_name": rname,
                                "name": breadcrumb,
                                "summary": content,
                                "symbol_type": stype,
                                "start_line": start_l,
                                "end_line": end_l,
                                "dense_sim": sim,
                                "embedding": emb_list,
                            }
                            dense_ranks[cid] = rank_idx
                else:
                    query_sql = """
                        SELECT c.id, c.file_path, c.symbol_breadcrumb, c.symbol_type,
                               c.start_line, c.end_line, c.content, v.distance, v.embedding, r.repo_name
                        FROM vec_code_chunks v
                        JOIN code_chunks c ON c.id = v.chunk_id
                        JOIN code_repos r ON r.id = c.repo_id
                        WHERE v.embedding MATCH ? AND k = ?
                        ORDER BY v.distance ASC
                    """
                    rows = conn.execute(query_sql, (query_bytes, limit * 4)).fetchall()
                    for rank_idx, (cid, path, breadcrumb, stype, start_l, end_l, content, dist, emb_blob, rname) in enumerate(rows, 1):
                        if dist is None or not math.isfinite(dist):
                            continue
                        sim = max(0.0, 1.0 - dist)
                        emb = np.frombuffer(emb_blob, dtype=np.float32).tolist() if emb_blob else None
                        dense_candidates[cid] = {
                            "id": cid,
                            "path": path,
                            "repo_name": rname,
                            "name": breadcrumb,
                            "summary": content,
                            "symbol_type": stype,
                            "start_line": start_l,
                            "end_line": end_l,
                            "dense_sim": sim,
                            "embedding": emb,
                        }
                        dense_ranks[cid] = rank_idx
            except Exception as e:
                logger.debug("Dense chunk query error: %s", e)

        # 2. Sparse FTS5 Search
        sparse_candidates: Dict[int, Dict[str, Any]] = {}
        sparse_ranks: Dict[int, int] = {}
        fts_query = sanitize_fts5_query(query)

        if fts_query:
            if repo_ids:
                placeholders = ",".join("?" for _ in repo_ids)
                fts_sql = f"""
                    SELECT c.id, c.file_path, c.symbol_breadcrumb, c.symbol_type,
                           c.start_line, c.end_line, c.content, bm25(code_fts) as score, r.repo_name
                    FROM code_fts
                    JOIN code_chunks c ON c.id = code_fts.rowid
                    JOIN code_repos r ON r.id = c.repo_id
                    WHERE code_fts MATCH ? AND c.repo_id IN ({placeholders})
                    ORDER BY score ASC
                    LIMIT ?
                """
                fts_params: Tuple[Any, ...] = (fts_query, *repo_ids, limit * 4)
            else:
                fts_sql = """
                    SELECT c.id, c.file_path, c.symbol_breadcrumb, c.symbol_type,
                           c.start_line, c.end_line, c.content, bm25(code_fts) as score, r.repo_name
                    FROM code_fts
                    JOIN code_chunks c ON c.id = code_fts.rowid
                    JOIN code_repos r ON r.id = c.repo_id
                    WHERE code_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?
                """
                fts_params = (fts_query, limit * 4)
            try:
                rows = conn.execute(fts_sql, fts_params).fetchall()
                for rank_idx, (cid, path, breadcrumb, stype, start_l, end_l, content, bm_score, rname) in enumerate(rows, 1):
                    sparse_candidates[cid] = {
                        "id": cid,
                        "path": path,
                        "repo_name": rname,
                        "name": breadcrumb,
                        "summary": content,
                        "symbol_type": stype,
                        "start_line": start_l,
                        "end_line": end_l,
                        "bm25_score": bm_score,
                    }
                    sparse_ranks[cid] = rank_idx
            except Exception as e:
                logger.debug("Sparse chunk query error: %s", e)

        # 3. Reciprocal Rank Fusion (RRF)
        all_ids = set(dense_candidates.keys()) | set(sparse_candidates.keys())
        if not all_ids:
            return []

        fused = []
        k_rrf = 60
        w_dense = 0.6
        w_sparse = 0.4

        for cid in all_ids:
            score_dense = 0.0
            score_sparse = 0.0
            if cid in dense_ranks:
                score_dense = w_dense / (k_rrf + dense_ranks[cid])
            if cid in sparse_ranks:
                score_sparse = w_sparse / (k_rrf + sparse_ranks[cid])
            rrf_score = score_dense + score_sparse

            # Retrieve candidate metadata
            cand = dense_candidates.get(cid) or sparse_candidates.get(cid)
            cand_copy = dict(cand)

            # Dense matches use dense_sim boosted by sparse match presence;
            # Pure lexical matches decay by BM25 rank instead of a flat 0.85 boost
            if cid in dense_candidates and cid in sparse_ranks:
                dense_sim = cand_copy.get("dense_sim", 0.0)
                final_sim = max(min(1.0, dense_sim + 0.08), 0.85)
            elif cid in dense_candidates:
                final_sim = cand_copy.get("dense_sim", 0.0)
            else:
                final_sim = max(0.60, 0.84 - 0.03 * (sparse_ranks[cid] - 1))

            cand_copy["rrf_score"] = rrf_score
            cand_copy["similarity"] = round(final_sim, 4)

            if cand_copy["similarity"] >= self.threshold:
                fused.append(cand_copy)

        # Batch-fetch any missing embeddings in a single query
        missing_ids = [c["id"] for c in fused if c.get("embedding") is None]
        if missing_ids:
            placeholders = ",".join("?" for _ in missing_ids)
            emb_rows = conn.execute(
                f"SELECT chunk_id, embedding FROM vec_code_chunks WHERE chunk_id IN ({placeholders})",
                missing_ids,
            ).fetchall()
            emb_map = {
                cid: np.frombuffer(blob, dtype=np.float32).tolist()
                for cid, blob in emb_rows
                if blob
            }
            for c in fused:
                if c.get("embedding") is None and c["id"] in emb_map:
                    c["embedding"] = emb_map[c["id"]]

        # Sort descending by RRF score
        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        return fused[:limit]

    def _search_workspaces(
        self,
        conn: sqlite3.Connection,
        query: str,
        embedder: Any,
        limit: int,
        query_bytes: Optional[bytes] = None,
    ) -> List[Dict[str, Any]]:
        """Legacy fallback to workspaces table."""
        if query_bytes is None and embedder is None:
            return []
        ws_check = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='vec_workspaces';"
        ).fetchone()
        if not ws_check:
            return []
        if query_bytes is None:
            import sqlite_vec
            embeddings = list(embedder.embed([query]))
            if not embeddings:
                return []
            query_bytes = sqlite_vec.serialize_float32(embeddings[0].tolist())

        query_sql = """
            SELECT w.path, w.name, w.summary, v.distance, v.embedding
            FROM vec_workspaces v
            JOIN workspaces w ON w.id = v.workspace_id
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance ASC
        """
        rows = conn.execute(query_sql, (query_bytes, limit)).fetchall()
        filtered_results: List[Dict[str, Any]] = []
        for path, name, summary, dist, emb_blob in rows:
            if dist is None or not math.isfinite(dist):
                continue
            similarity = max(0.0, 1.0 - dist)
            if similarity >= self.threshold:
                emb = np.frombuffer(emb_blob, dtype=np.float32).tolist() if emb_blob else None
                filtered_results.append({
                    "path": path,
                    "name": name,
                    "summary": summary,
                    "similarity": round(similarity, 4),
                    "embedding": emb,
                })
        return filtered_results


class Mem0Retriever:
    """Vector search over Mem0 agent memory store."""

    def __init__(self, user_id: Optional[str] = None, threshold: float = DEFAULT_SIMILARITY_THRESHOLD):
        self.user_id = user_id or os.getenv("MEM0_USER", "default")
        self.threshold = threshold
        self._memory = None

    def _get_memory(self):
        if self._memory is None:
            self._memory = get_local_mem0_memory(include_history_and_llm=False)
        return self._memory

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Query user memory vector store (prefers optional HTTP hub + offline outbox).
        Filters strictly by cosine similarity >= threshold.
        """
        hub_client = None
        try:
            import sys as _sys
            bin_dir = os.path.expanduser("~/.local/bin")
            if bin_dir not in _sys.path:
                _sys.path.insert(0, bin_dir)
            import mem0_client as _mc
            hub_client = _mc
        except Exception:
            hub_client = None

        if hub_client is not None:
            try:
                results = hub_client.search(query=query, user_id=self.user_id, limit=limit)
                memories = results.get("results", []) if isinstance(results, dict) else results
                filtered_results: List[Dict[str, Any]] = []
                for item in memories:
                    score = item.get("score", 0.0)
                    if score >= self.threshold:
                        md = item.get("metadata") or {}
                        host = md.get("host")
                        text = item.get("memory", "")
                        if host and (md.get("scope") == "host" or item.get("cross_host")):
                            text = f"[{host}] {text}"
                        filtered_results.append({
                            "id": item.get("id"),
                            "memory": text,
                            "score": round(score, 4),
                        })
                return filtered_results
            except Exception as err:
                logger.warning("mem0_client search failed, falling back to local store: %s", err)

        memory = self._get_memory()
        if memory is None:
            return []

        try:
            try:
                results = memory.search(query=query, filters={"user_id": self.user_id}, limit=limit)
            except Exception:
                results = memory.search(query=query, user_id=self.user_id, limit=limit)
            filtered_results: List[Dict[str, Any]] = []
            memories = results.get("results", []) if isinstance(results, dict) else results

            for item in memories:
                score = item.get("score", 0.0)
                if score >= self.threshold:
                    filtered_results.append({
                        "id": item.get("id"),
                        "memory": item.get("memory", ""),
                        "score": round(score, 4),
                    })
            return filtered_results
        except Exception as err:
            logger.error("Error querying Mem0: %s", err)
            return []


class TargetedVectorRetriever:
    """
    Retrieval coordinator: Codebase + Mem0 vector retrieval.
    Enforces:
    - Codebase Gate > 0.5 & Mem0 Gate > 0.5 triggers
    - Hard cap max_k = 4
    - Semantic Vector MMR (cosine similarity >= 0.80) replacing lexical Jaccard
    - Canonical Layer 5 output formatting
    """

    def __init__(
        self,
        codebase_retriever: Optional[CodebaseRetriever] = None,
        mem0_retriever: Optional[Mem0Retriever] = None,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ):
        self.threshold = threshold
        self.codebase_retriever = codebase_retriever or CodebaseRetriever(threshold=threshold)
        self.mem0_retriever = mem0_retriever or Mem0Retriever(threshold=threshold)

    def retrieve(
        self,
        user_prompt: str,
        codebase_gate: float,
        mem0_gate: float,
        max_k: int = 4,
        cwd: Optional[str] = None,
        active_repo: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Phase 2: Targeted Vector Retrieval.
        - If Codebase Gate > 0.5: Query Codebase index (repo-scoped when applicable), filter >= threshold.
        - If Mem0 Gate > 0.5: Query Mem0 vector DB, filter >= threshold.
        - Applies dynamic Top-K capping (max_k=4 default, 6-8 for frontier models) and Semantic Vector MMR deduplication.
        """
        context: Dict[str, Any] = {
            "codebase_matches": [],
            "mem0_matches": [],
            "formatted_context": "",
            "pre_resolved_scope": "",
            "repo_intel_overview": "",
        }

        if max_k <= 0:
            return context

        effective_cwd = cwd or os.getcwd()
        fetch_limit = max(5, max_k * 2)
        candidates = []

        if codebase_gate > 0.5:
            matches = self.codebase_retriever.search(
                user_prompt,
                limit=fetch_limit,
                cwd=effective_cwd,
                active_repo=active_repo,
            )
            for m in matches:
                candidates.append({
                    "source": "codebase",
                    "score": m["similarity"],
                    "rrf_score": m.get("rrf_score"),
                    "path": m["path"],
                    "name": m["name"],
                    "text": m.get("summary") or m.get("name") or "",
                    "embedding": m.get("embedding"),
                    "raw": m,
                })

        if mem0_gate > 0.5:
            matches = self.mem0_retriever.search(user_prompt, limit=fetch_limit)
            for m in matches:
                candidates.append({
                    "source": "mem0",
                    "score": m["score"],
                    "rrf_score": None,
                    "id": m.get("id"),
                    "text": m.get("memory") or "",
                    "embedding": m.get("embedding"),
                    "raw": m,
                })

        if not candidates:
            if codebase_gate > 0.5:
                scout = EphemeralScout()
                if scout.is_available():
                    authoritative_targets = scout.resolve_scope(user_prompt, effective_cwd)
                    if authoritative_targets:
                        context["pre_resolved_scope"] = RepoIntelClient.format_pre_resolved_scope(authoritative_targets, effective_cwd)
            return context

        # Preserve relative RRF order for codebase items when all share RRF; otherwise sort by similarity score
        candidates.sort(
            key=lambda x: (x["score"], x["rrf_score"] or 0.0),
            reverse=True,
        )

        # Batch-embed all candidates missing precomputed vectors in one call
        missing_emb_cands = [c for c in candidates if c.get("embedding") is None and c.get("text")]
        if missing_emb_cands:
            embedder = get_embedder()
            if embedder is not None:
                try:
                    embs = list(embedder.embed([c["text"] for c in missing_emb_cands]))
                    for c, emb in zip(missing_emb_cands, embs):
                        c["embedding"] = emb.tolist()
                except Exception:
                    pass

        accepted = []

        for cand in candidates:
            if len(accepted) >= max_k:
                break

            cand_emb = cand.get("embedding")

            is_redundant = False
            if cand_emb is not None:
                for acc in accepted:
                    acc_emb = acc.get("embedding")
                    if acc_emb is not None:
                        sim = compute_cosine_similarity(cand_emb, acc_emb)
                        if sim >= 0.80:
                            is_redundant = True
                            break
                    else:
                        # Fallback to Jaccard if comparing against unvectorized item
                        if compute_jaccard_similarity(cand["text"], acc["text"]) > 0.60:
                            is_redundant = True
                            break
            else:
                # Fallback to lexical Jaccard if no embedding is available
                for acc in accepted:
                    if compute_jaccard_similarity(cand["text"], acc["text"]) > 0.60:
                        is_redundant = True
                        break

            if not is_redundant:
                accepted.append(cand)

        if not accepted:
            return context

        # Format surviving chunks strictly to preserve Layer 5 prefix cache format
        lines = []
        for item in accepted:
            if item["source"] == "codebase":
                path = item["path"]
                raw = item.get("raw", {})
                repo_name = raw.get("repo_name")
                display_path = (
                    f"{repo_name}/{path}"
                    if repo_name and not os.path.isabs(path) and not path.startswith(f"{repo_name}/")
                    else path
                )
                start_line = raw.get("start_line")
                end_line = raw.get("end_line")
                if start_line is not None and end_line is not None:
                    tag = f"[codebase:{display_path}:{start_line}-{end_line}]"
                else:
                    tag = f"[codebase:{display_path}]"

                summary_snippet = item["text"].strip().split("\n")[0]
                lines.append(f"- {tag} ({item['score']:.2f}) {summary_snippet}")
            elif item["source"] == "mem0":
                mem_id = item.get("id")
                tag_id = mem_id if mem_id is not None else "rule"
                tag = f"[mem0:{tag_id}]"
                lines.append(f"- {tag} ({item['score']:.2f}) {item['text']}")

        context["formatted_context"] = "\n".join(lines)
        context["codebase_matches"] = [item["raw"] for item in accepted if item["source"] == "codebase"]
        context["mem0_matches"] = [item["raw"] for item in accepted if item["source"] == "mem0"]
        if codebase_gate > 0.5 and context["codebase_matches"]:
            try:
                cwd_resolved = Path(effective_cwd).resolve()
                home_resolved = Path.home().resolve()
                if cwd_resolved != home_resolved and RepoIntelClient._get_repo_root(str(cwd_resolved)) is not None:
                    context["repo_intel_overview"] = RepoIntelClient.format_repo_overview(str(cwd_resolved))
            except Exception:
                pass

        return context
