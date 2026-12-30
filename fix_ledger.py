"""
Case-Based Episodic Fix Ledger for Sovereign AGY Orchestrator.
Records verified troubleshooting solutions (Qt6, Hyprland, Wayland, Rust, systemd, etc.)
and retrieves them with sub-5ms latency before turns, auto-unloading VRAM/RAM immediately.
"""

import os
import json
import time
import uuid
import logging
import re
from typing import Dict, Any, List, Optional
try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
except ImportError:
    QdrantClient = None  # type: ignore
    Distance = VectorParams = PointStruct = Filter = FieldCondition = MatchValue = None  # type: ignore

logger = logging.getLogger("agy.fix_ledger")

QDRANT_PATH = os.path.expanduser("~/.local/share/agy/fix_ledger_qdrant")
COLLECTION_NAME = "troubleshooting_fixes"
VECTOR_DIM = 384


def _load_hub_client():
    import sys
    bin_dir = os.path.expanduser("~/.local/bin")
    if bin_dir not in sys.path:
        sys.path.insert(0, bin_dir)
    try:
        import mem0_client
        return mem0_client
    except Exception:
        return None


class FixLedger:
    """Manages the episodic memory of verified troubleshooting fixes and solutions."""

    def __init__(self, qdrant_path: str = QDRANT_PATH):
        self.qdrant_path = qdrant_path
        self._hub = _load_hub_client()
        if self._hub is None:
            self._ensure_collection()

    def _ensure_collection(self):
        if QdrantClient is None:
            return
        client = None
        try:
            os.makedirs(self.qdrant_path, exist_ok=True)
            client = QdrantClient(path=self.qdrant_path)
            existing = [c.name for c in client.get_collections().collections]
            if COLLECTION_NAME not in existing:
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
                )
        except Exception as e:
            logger.warning("Could not initialize Qdrant collection %s: %s", COLLECTION_NAME, e)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def _embed_text(self, text: str) -> List[float]:
        """Generate embedding using shared thread-safe FastEmbed singleton."""
        from retrieval import get_embedder
        embedder = get_embedder()
        if embedder is None:
            raise RuntimeError("FastEmbed embedder unavailable")
        embeddings = list(embedder.embed([text]))
        return embeddings[0].tolist()

    def record_fix(
        self,
        domain: str,
        symptom: str,
        root_cause: str,
        verified_fix: str,
        tags: Optional[List[str]] = None,
    ) -> bool:
        """
        Record a verified fix into the episodic memory.
        Uses deterministic UUID so repeated updates overwrite the same entry.
        """
        domain_clean = (domain or "general").strip().lower()
        symptom_clean = (symptom or "").strip()
        root_cause_clean = (root_cause or "").strip()
        fix_clean = (verified_fix or "").strip()

        if not symptom_clean or not fix_clean:
            return False

        # Text representation for dense vector embedding
        searchable_text = f"[{domain_clean}] Symptom: {symptom_clean} | Root cause: {root_cause_clean} | Fix: {fix_clean}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_clean}:{symptom_clean}"))

        payload = {
            "entry_type": "fix",
            "domain": domain_clean,
            "symptom": symptom_clean,
            "root_cause": root_cause_clean,
            "verified_fix": fix_clean,
            "tags": tags or [domain_clean],
            "recorded_at": time.time(),
        }

        if self._hub is not None:
            ok = self._hub.record_fix_event({
                "entry_type": "fix",
                "domain": domain_clean,
                "symptom": symptom_clean,
                "root_cause": root_cause_clean,
                "verified_fix": fix_clean,
                "tags": tags or [domain_clean],
            })
            if ok:
                logger.info("Recorded verified fix via mem0-hub [%s]: %s", domain_clean, symptom_clean[:60])
                return True

        client = None
        try:
            vector = self._embed_text(searchable_text)
            os.makedirs(self.qdrant_path, exist_ok=True)
            client = QdrantClient(path=self.qdrant_path)
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=payload,
                    )
                ],
            )
            logger.info("Recorded verified fix into ledger [%s]: %s", domain_clean, symptom_clean[:60])
            return True
        except Exception as e:
            logger.error("Failed to record fix in ledger: %s", e)
            return False
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def record_dead_end(
        self,
        domain: str,
        forbidden_approach: str,
        failure_symptom: str,
        root_cause: str,
        tags: Optional[List[str]] = None,
    ) -> bool:
        """
        Record a proven dead-end / architectural anti-pattern to prevent future relapse.
        """
        domain_clean = (domain or "general").strip().lower()
        forbidden_clean = (forbidden_approach or "").strip()
        symptom_clean = (failure_symptom or "").strip()
        root_cause_clean = (root_cause or "").strip()

        if not forbidden_clean or not symptom_clean:
            return False

        searchable_text = f"[{domain_clean}] FORBIDDEN ANTI-PATTERN: {forbidden_clean} | Symptom: {symptom_clean} | Root cause: {root_cause_clean}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_clean}:dead_end:{forbidden_clean}"))

        payload = {
            "entry_type": "dead_end",
            "domain": domain_clean,
            "forbidden_approach": forbidden_clean,
            "symptom": symptom_clean,
            "root_cause": root_cause_clean,
            "verified_fix": f"DO NOT USE: {forbidden_clean}. Symptom: {symptom_clean}. Cause: {root_cause_clean}",
            "tags": tags or [domain_clean, "dead_end"],
            "recorded_at": time.time(),
        }

        if self._hub is not None:
            ok = self._hub.record_fix_event({
                "entry_type": "dead_end",
                "domain": domain_clean,
                "forbidden_approach": forbidden_clean,
                "symptom": symptom_clean,
                "root_cause": root_cause_clean,
                "tags": tags or [domain_clean, "dead_end"],
            })
            if ok:
                logger.info("Recorded proven dead-end via mem0-hub [%s]: %s", domain_clean, forbidden_clean[:60])
                return True

        client = None
        try:
            vector = self._embed_text(searchable_text)
            os.makedirs(self.qdrant_path, exist_ok=True)
            client = QdrantClient(path=self.qdrant_path)
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=payload,
                    )
                ],
            )
            logger.info("Recorded proven dead-end into ledger [%s]: %s", domain_clean, forbidden_clean[:60])
            return True
        except Exception as e:
            logger.error("Failed to record dead end in ledger: %s", e)
            return False
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def search_fixes(
        self,
        query: str,
        domain: Optional[str] = None,
        limit: int = 3,
        score_threshold: float = 0.80,
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant past fixes and proven dead-ends matching current query / error trace.
        """
        if not query or not query.strip():
            return []

        if self._hub is not None:
            hub_hits = self._hub.search_fixes(
                query.strip(),
                domain=domain,
                limit=limit,
                score_threshold=score_threshold,
            )
            if hub_hits is not None:
                return hub_hits

        client = None
        try:
            vector = self._embed_text(query.strip())
            client = QdrantClient(path=self.qdrant_path)
            q_filter = None
            if domain and Filter is not None:
                q_filter = Filter(must=[FieldCondition(key="domain", match=MatchValue(value=domain.lower()))])

            res = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                query_filter=q_filter,
                limit=limit,
                score_threshold=score_threshold,
            )

            matches = []
            for hit in getattr(res, "points", []):
                payload = hit.payload or {}
                matches.append({
                    "score": round(hit.score, 4),
                    "entry_type": payload.get("entry_type", "fix"),
                    "domain": payload.get("domain", ""),
                    "forbidden_approach": payload.get("forbidden_approach", ""),
                    "symptom": payload.get("symptom", ""),
                    "root_cause": payload.get("root_cause", ""),
                    "verified_fix": payload.get("verified_fix", ""),
                    "recorded_at": payload.get("recorded_at", 0),
                })
            return matches
        except Exception as e:
            logger.warning("Error searching fix ledger: %s", e)
            return []
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    def format_directive(self, matches: List[Dict[str, Any]]) -> str:
        """Format matching fixes and dead-ends into authoritative directives."""
        if not matches:
            return ""

        fixes = []
        dead_ends = []
        for m in matches:
            domain = m.get("domain", "GENERAL").upper()
            score = m.get("score", 0.0)
            entry_type = m.get("entry_type", "fix")
            if entry_type == "dead_end" or m.get("forbidden_approach"):
                forbidden = m.get("forbidden_approach") or m.get("verified_fix")
                dead_ends.append(
                    f"⚠️ [PROVEN DEAD-END - {domain}] (Confidence: {score:.2f})\n"
                    f"- FORBIDDEN / DO NOT REPEAT: {forbidden}\n"
                    f"- Failure Symptom: {m.get('symptom')}\n"
                    f"- Root Cause: {m.get('root_cause')}"
                )
            else:
                fixes.append(
                    f"[VERIFIED PRIOR FIX - {domain}] (Confidence: {score:.2f})\n"
                    f"- Problem/Symptom: {m.get('symptom')}\n"
                    f"- Root Cause: {m.get('root_cause')}\n"
                    f"- Verified Solution: {m.get('verified_fix')}"
                )

        blocks = []
        if dead_ends:
            blocks.append("### ⚠️ Proven Dead-Ends & Forbidden Anti-Patterns (Do NOT Repeat):\n" + "\n\n".join(dead_ends))
        if fixes:
            blocks.append("### Verified Prior Troubleshooting Solutions:\n" + "\n\n".join(fixes))

        return "\n\n".join(blocks)

    def extract_candidate_fix(
        self,
        user_prompt: str,
        actions_summary: str,
    ) -> Optional[Dict[str, str]]:
        """
        Heuristic rule-based check to detect if this turn solved an explicit problem
        or established an anti-pattern.
        """
        text = f"{user_prompt}\n{actions_summary}"
        
        # Check for error/fix indicators (require technical context for dead-ends to avoid noisy triggers)
        has_error = bool(re.search(r"\b(error|failed|exception|traceback|undefined|syntaxerror|bug|regression|crash)\b", text, re.I))
        has_solution = bool(re.search(r"\b(fixed|solved|resolved|solution|root cause|working now|patch|repaired)\b", text, re.I))
        has_anti_pattern = bool(re.search(r"\b(forbidden|wrong approach|broken approach|dead end|anti-pattern)\b", text, re.I))
        
        if not (has_error and (has_solution or has_anti_pattern)) and not has_anti_pattern:
            return None

        # Detect domain
        domain = "general"
        for candidate in ["qt6", "pyside6", "quickshell", "wayland", "hyprland", "rust", "systemd", "docker", "python", "pipewire", "fastembed", "git"]:
            if re.search(rf"\b{candidate}\b", text, re.I):
                domain = candidate
                break

        if has_anti_pattern:
            return {
                "entry_type": "dead_end",
                "domain": domain,
                "forbidden_approach": user_prompt.strip(),
                "symptom": "Repeated failure, syntax error, or behavioral regression",
                "root_cause": actions_summary.strip()[:300],
                "verified_fix": f"DO NOT REPEAT: {user_prompt.strip()}",
            }

        return {
            "entry_type": "fix",
            "domain": domain,
            "symptom": user_prompt.strip(),
            "root_cause": "Identified during turn execution",
            "verified_fix": actions_summary.strip()[:500],
        }
