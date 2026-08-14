"""Vision LLM gap-fill for figure-only property values + null-safe merge."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


def _env_flag(name: str, default: str = "1") -> bool:
    return (os.getenv(name) or default).strip().lower() in {"1", "true", "yes", "on"}


def figure_vision_enabled() -> bool:
    return _env_flag("BIOPACK_FIGURE_VISION", "1")


def vision_max_images() -> int:
    try:
        return max(1, int(os.getenv("BIOPACK_FIGURE_VISION_MAX") or "3"))
    except ValueError:
        return 3


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not str(v).strip())


def select_priority_figures(
    figures: Sequence[Dict[str, Any]],
    gap_properties: Sequence[str],
    *,
    max_n: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Rank figures by OCR/caption relevance to remaining null properties."""
    max_n = max_n if max_n is not None else vision_max_images()
    gaps = [g.lower() for g in gap_properties if g]
    scored: List[tuple[float, Dict[str, Any]]] = []
    for fig in figures:
        blob = f"{fig.get('caption') or ''} {fig.get('ocr_text') or ''} {fig.get('fig_id') or ''}".lower()
        base = float(fig.get("score") or 0.0)
        bonus = 0.0
        for g in gaps:
            token = g.lower().replace("_", " ")
            short = g.split("_")[0].lower()
            if short in blob or token in blob or g.lower() in blob:
                bonus += 1.0
            # common aliases
            if g.upper() in ("DPPH", "ABTS", "FRAP", "TPC", "TFC") and g.lower() in blob:
                bonus += 1.5
        if not (fig.get("image_path") and Path(str(fig["image_path"])).exists()):
            continue
        scored.append((base + bonus, fig))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [f for _, f in scored[:max_n]]


def collect_null_properties(records: Sequence[Dict[str, Any]], properties: Sequence[str]) -> List[str]:
    missing = []
    for prop in properties:
        if any(_blank(r.get(prop)) for r in records) or not records:
            missing.append(prop)
    return missing


def apply_figure_hints(
    records: List[Dict[str, Any]],
    hints: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Fill only null properties from figure hints.
    Never overwrite non-null values. Sets figure provenance when filling.
    """
    if not records or not hints:
        return records

    def _match_record(hint: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        fh = str(hint.get("formulation_hint") or "").strip().lower()
        if not fh:
            return records[0] if len(records) == 1 else None
        for r in records:
            fid = str(r.get("formulation_id") or "").strip().lower()
            if fid and (fid == fh or fh in fid or fid in fh):
                return r
        # soft match F1 / sample names in additives etc.
        for r in records:
            blob = " ".join(
                str(r.get(k) or "")
                for k in ("formulation_id", "feedstock", "polymer_matrix", "additives", "active_agent")
            ).lower()
            if fh in blob:
                return r
        return records[0] if len(records) == 1 else None

    for hint in hints:
        prop = hint.get("property")
        if not prop or not isinstance(prop, str):
            continue
        val = hint.get("value")
        if _blank(val):
            continue
        rec = _match_record(hint)
        if rec is None:
            continue
        if not _blank(rec.get(prop)):
            continue  # never overwrite
        rec[prop] = val
        unit = hint.get("unit")
        if unit and _blank(rec.get(f"{prop}_raw_unit")) and _blank(rec.get(f"{prop}_std_unit")):
            # store on common raw_unit patterns when field exists in schema naming
            raw_u_key = f"{prop}_raw_unit"
            # properties like DPPH use DPPH_raw_unit
            if prop in ("DPPH", "ABTS", "FRAP", "TPC", "TFC", "opacity"):
                rec.setdefault(f"{prop}_raw_value", val)
                rec.setdefault(f"{prop}_raw_unit", unit)
            else:
                rec.setdefault(raw_u_key, unit)
                rec.setdefault(f"{prop}_raw_value", val)

        fig_id = hint.get("fig_id") or "figure"
        page = hint.get("page")
        rec["value_source"] = "figure"
        if fig_id:
            rec["source_table_or_figure"] = str(fig_id)
        if page is not None:
            rec["source_page"] = page
        # property-level provenance when supported
        rec[f"{prop}_value_source"] = "figure"
        if fig_id:
            rec[f"{prop}_source_table_or_figure"] = str(fig_id)
        if page is not None:
            rec[f"{prop}_source_page"] = page
        if _blank(rec.get("validation_status")):
            rec["validation_status"] = "medium"

    return records


VISION_SYSTEM = """You extract numeric experimental values visible IN the figure image
(labels on bars, axis tick numbers paired with series names, annotated percentages).
Return ONLY a JSON array of objects with keys:
formulation_hint, property, value, unit, fig_id, page
Use property names from the allowed list exactly.
Do NOT invent values from bar heights when no number is readable.
Do NOT estimate geometry. If unsure, omit the entry.
No markdown."""


def _image_to_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else "png"
    return f"data:image/{mime};base64,{b64}"


def build_vision_user_payload(
    figures: Sequence[Dict[str, Any]],
    gap_properties: Sequence[str],
) -> List[Dict[str, Any]]:
    """OpenAI-style multimodal content list."""
    parts: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Extract readable numeric values for these missing properties if visible:\n"
                + ", ".join(gap_properties)
                + "\nReturn JSON array only."
            ),
        }
    ]
    for fig in figures:
        path = fig.get("image_path")
        if not path or not Path(str(path)).exists():
            continue
        meta = (
            f"fig_id={fig.get('fig_id')} page={fig.get('page')} "
            f"caption={fig.get('caption') or ''}"
        )
        parts.append({"type": "text", "text": meta})
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_to_data_url(str(path))},
            }
        )
    return parts


def parse_vision_hints(raw: str) -> List[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    text = re.sub(r"```json|```", "", text).strip()
    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if not match:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(match.group(1))
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = data.get("hints") or data.get("values") or [data]
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


def extract_vision_hints(
    figures: Sequence[Dict[str, Any]],
    gap_properties: Sequence[str],
    *,
    call_vision: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
    model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Call Vision LLM on priority figures. `call_vision(system, content_parts) -> raw text`.
    If call_vision is None or vision disabled, return [].
    """
    if not figure_vision_enabled():
        return []
    if not gap_properties or not figures:
        return []
    selected = select_priority_figures(figures, gap_properties)
    if not selected or call_vision is None:
        return []
    content = build_vision_user_payload(selected, gap_properties)
    if len(content) < 2:
        return []
    try:
        raw = call_vision(VISION_SYSTEM, content)
        hints = parse_vision_hints(raw)
        # stamp fig meta if missing
        if len(selected) == 1:
            for h in hints:
                h.setdefault("fig_id", selected[0].get("fig_id"))
                h.setdefault("page", selected[0].get("page"))
        return hints
    except Exception as e:
        print(f"  [WARN] figure vision failed: {e}")
        return []


def format_vision_hints_for_prompt(hints: Sequence[Dict[str, Any]]) -> str:
    if not hints:
        return ""
    return json.dumps(list(hints), ensure_ascii=False, indent=2)
