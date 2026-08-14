"""Self-RAG chunking critic helpers (per-PDF chunk_size / overlap only)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

CHUNK_SIZE_MIN = 1000
CHUNK_SIZE_MAX = 2000
OVERLAP_MIN = 200
OVERLAP_MAX = 800
DEFAULT_REINDEX_THRESHOLD = 0.6

CHUNKING_CRITIC_SYSTEM = """
You evaluate text chunking quality for scientific PDF RAG (bioplastic papers).

Given current chunk_size, overlap, page count, mean chunk length, and sample child chunks,
decide if the split is adequate for retrieving formulation / methods / properties context.

Return ONLY valid JSON:
{
  "chunking_score": 0.0-1.0,
  "issues": ["too_large"|"too_small"|"weak_overlap"|"noisy_boundaries"],
  "suggested_chunk_size": <int>,
  "suggested_overlap": <int>,
  "reindex": true|false
}
Rules:
- reindex=true if chunking clearly hurts retrieval (score < 0.6),
  OR if issues include "weak_overlap" (always reindex and increase overlap).
- suggested_chunk_size in [1000, 2000], suggested_overlap in [200, 800],
  and overlap < chunk_size/2.
- Prefer modest changes over extreme sizes.
No markdown, no explanation.
"""


def clamp_chunk_params(chunk_size: int, overlap: int) -> Tuple[int, int]:
    size = int(chunk_size)
    ov = int(overlap)
    size = max(CHUNK_SIZE_MIN, min(CHUNK_SIZE_MAX, size))
    ov = max(OVERLAP_MIN, min(OVERLAP_MAX, ov))
    max_ov = max(OVERLAP_MIN, size // 2 - 1)
    if ov >= size / 2:
        ov = max(OVERLAP_MIN, min(ov, max_ov))
    return size, ov


def parse_chunking_critic_result(raw_obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw_obj, dict):
        raw_obj = {}
    try:
        score = float(raw_obj.get("chunking_score", 1.0))
    except (TypeError, ValueError):
        score = 1.0
    score = max(0.0, min(1.0, score))

    issues = raw_obj.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]

    try:
        sug_size = int(raw_obj.get("suggested_chunk_size", 800))
    except (TypeError, ValueError):
        sug_size = 800
    try:
        sug_ov = int(raw_obj.get("suggested_overlap", 150))
    except (TypeError, ValueError):
        sug_ov = 150
    sug_size, sug_ov = clamp_chunk_params(sug_size, sug_ov)

    reindex = bool(raw_obj.get("reindex", False))
    return {
        "chunking_score": score,
        "issues": [str(x) for x in issues],
        "suggested_chunk_size": sug_size,
        "suggested_overlap": sug_ov,
        "reindex": reindex,
    }


def should_reindex(result: Dict[str, Any], threshold: float = DEFAULT_REINDEX_THRESHOLD) -> bool:
    issues = result.get("issues") or []
    if any(str(i).lower() == "weak_overlap" for i in issues):
        return True
    return bool(result.get("reindex")) and float(result.get("chunking_score", 1.0)) < threshold


def bump_overlap_for_weak(chunk_size: int, overlap: int) -> Tuple[int, int]:
    """Increase overlap when critic flags weak_overlap but params were unchanged."""
    bumped = max(overlap + 50, int(overlap * 1.5))
    return clamp_chunk_params(chunk_size, bumped)


def build_chunking_critic_prompt(stats: Dict[str, Any]) -> str:
    samples: List[str] = stats.get("sample_chunks") or []
    sample_block = "\n---\n".join(samples[:5]) if samples else "(none)"
    return (
        "Evaluate chunking for this scientific PDF.\n\n"
        f"page_count: {stats.get('page_count')}\n"
        f"chunk_size: {stats.get('chunk_size')}\n"
        f"overlap: {stats.get('overlap')}\n"
        f"n_children: {stats.get('n_children')}\n"
        f"n_parents: {stats.get('n_parents')}\n"
        f"mean_child_len: {stats.get('mean_child_len')}\n\n"
        f"SAMPLE CHILD CHUNKS:\n{sample_block}\n\n"
        "Return ONLY JSON."
    )
