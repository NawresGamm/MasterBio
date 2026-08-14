"""Standardize feedstock, polymer, plasticizer and additive labels for ML."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

_ALIASES_PATH = Path(__file__).resolve().parent / "data" / "material_aliases.json"

# Whole-token aliases (after cleanup, lowercase key).
DEFAULT_EXACT_ALIASES: Dict[str, str] = {
    "ch": "Chitosan",
    "cmc": "Carboxymethyl cellulose",
    "mc": "Methyl cellulose",
    "ha": "Hyaluronic acid",
    "phb": "PHB",
    "pha": "PHA",
    "phas": "PHA",
    "pla": "PLA",
    "pva": "PVA",
    "sbp": "Sugar beet pulp",
    "ofim": "OFIM",
    "cbp phb": "PHB",
    "ceo": "Essential oil",
    "teo": "Essential oil",
    "dppe": "DPPE",
    "ppps": "PPPS",
    "c": "Cellulose",
    "gel": "Gelatin",
    # FR / EN common short labels
    "heo": "Essential oil",
    "eo": "Essential oil",
    "huile essentielle": "Essential oil",
    "huiles essentielles": "Essential oil",
    "clou de girofle": "Clove",
    "girofle": "Clove",
    "clove": "Clove",
    "the": "Tea",
    "thé": "Tea",
    "tea": "Tea",
    "the vert": "Green tea",
    "thé vert": "Green tea",
    "green tea": "Green tea",
}

# Substring rules: first match wins (order matters — specific before generic).
SUBSTRING_CANONICAL: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"carboxymethyl\s+cellulose|\bcmc\b", re.I), "Carboxymethyl cellulose"),
    (re.compile(r"methyl\s+cellulose", re.I), "Methyl cellulose"),
    (re.compile(r"microcrystalline\s+cellulose|\bmcc\b", re.I), "Microcrystalline cellulose"),
    (re.compile(r"bacterial\s+cellulose|\bbnc\b", re.I), "Bacterial cellulose"),
    (re.compile(r"nanocellulose|\bcnf\b", re.I), "Nanocellulose"),
    (re.compile(r"\bcellulose\b", re.I), "Cellulose"),
    (re.compile(r"chitosan", re.I), "Chitosan"),
    (re.compile(r"sodium\s+alginate|alginate", re.I), "Sodium alginate"),
    (re.compile(r"fish\s+gelatin|fish\s+gelatine", re.I), "Fish gelatin"),
    (re.compile(r"gelatin|gelatine", re.I), "Gelatin"),
    (re.compile(r"starch", re.I), "Starch"),
    (re.compile(r"pectin", re.I), "Pectin"),
    (re.compile(r"carrageenan", re.I), "Carrageenan"),
    (re.compile(r"agarose|\bagar\b", re.I), "Agar"),
    (re.compile(r"konjac", re.I), "Konjac glucomannan"),
    (re.compile(r"gum\s+arabic", re.I), "Gum arabic"),
    (re.compile(r"zein", re.I), "Zein"),
    (re.compile(r"gluten", re.I), "Gluten"),
    (re.compile(r"casein", re.I), "Casein"),
    (re.compile(r"glycerol|glycerine|glycerin", re.I), "Glycerol"),
    (re.compile(r"sorbitol", re.I), "Sorbitol"),
    (re.compile(r"citric\s+acid", re.I), "Citric acid"),
    (re.compile(r"sucrose\s+ester", re.I), "Sucrose ester"),
    # Essential oils & botanicals (FR + EN) — specific before generic "essential oil"
    (re.compile(r"clou\s+de\s+girofle|\bgirofle\b|\bclove\b", re.I), "Clove"),
    (re.compile(r"tea\s*tree|arbre\s+[aà]\s+th[eé]|melaleuca\s+alternifolia", re.I), "Tea tree"),
    (re.compile(r"th[eé]\s+vert|green\s+tea", re.I), "Green tea"),
    (re.compile(r"\bth[eé]\b|\btea\b(?!\s*tree)", re.I), "Tea"),
    (re.compile(r"\bthym(?:e|us)?\b", re.I), "Thyme"),
    (re.compile(r"origan|oregano", re.I), "Oregano"),
    (re.compile(r"cannelle|cinnamon", re.I), "Cinnamon"),
    (re.compile(r"romarin|rosemar", re.I), "Rosemary"),
    (re.compile(r"menthe|peppermint|spearmint", re.I), "Mint"),
    (re.compile(r"citron|lemon", re.I), "Lemon"),
    (re.compile(r"orange", re.I), "Orange"),
    (re.compile(r"ail|\bgarlic\b", re.I), "Garlic"),
    (re.compile(r"gingembre|ginger", re.I), "Ginger"),
    (re.compile(r"eucalyptus", re.I), "Eucalyptus"),
    (re.compile(r"lavande|lavender", re.I), "Lavender"),
    (re.compile(r"ortie|nettle", re.I), "Nettle"),
    (re.compile(r"poivre\s+noir|black\s+pepper", re.I), "Black pepper"),
    (re.compile(r"\bsage\b|sauge", re.I), "Sage"),
    (re.compile(r"hyssop(?:us)?", re.I), "Hyssop"),
    (re.compile(r"cyclodextrin", re.I), "Cyclodextrin"),
    (re.compile(r"huile\s*essentielle|essential\s*oil|\bHE\b", re.I), "Essential oil"),
    (re.compile(r"curcumin", re.I), "Curcumin"),
    (re.compile(r"neem", re.I), "Neem extract"),
    (re.compile(r"fructose", re.I), "Fructose"),
    (re.compile(r"tapioca", re.I), "Tapioca starch"),
    (re.compile(r"cassava", re.I), "Cassava starch"),
    (re.compile(r"corn\s+starch", re.I), "Corn starch"),
    (re.compile(r"potato\s+starch", re.I), "Potato starch"),
    (re.compile(r"\bpla\b", re.I), "PLA"),
    (re.compile(r"\bphb\b", re.I), "PHB"),
    (re.compile(r"\bpva\b", re.I), "PVA"),
]

FILM_FORMATION_CANONICAL = [
    (re.compile(r"solution[\s\-]*casting|solvent\s+casting|\bcast(ing)?\b", re.I), "Solution casting"),
    (re.compile(r"extrusion", re.I), "Extrusion"),
    (re.compile(r"thermoforming", re.I), "Thermoforming"),
    (re.compile(r"compression\s+mold(?:ing|ing)|compression\s+moulding", re.I), "Compression molding"),
    (re.compile(r"hot\s+press", re.I), "Hot pressing"),
    (re.compile(r"electrospinning", re.I), "Electrospinning"),
]

MATERIAL_TEXT_COLUMNS = [
    "feedstock",
    "polymer_matrix",
    "plasticizer_type",
    "additives",
    "active_agent",
    "film_formation_method",
]

_COMPOSITE_SPLIT = re.compile(r"[,;+|&]+")
# Slash only as material separator (A/B), never for concentration units w/v, v/v, w/w.
_PART_SPLIT = re.compile(r"\s*[-–—]\s*|(?<![wv])\s*/\s*(?![vw])|\s*\+\s*", re.I)
_CONC_UNIT = re.compile(r"\b(?:w\s*/\s*v|v\s*/\s*v|w\s*/\s*w)\b", re.I)
_NOISE = re.compile(
    r"\s*(%[\w/.]*|\([^)]*\)|\bfilm\b|\bfilms\b|\bmatrix\b|\bbased\b|\bcomposite\b)\s*",
    re.I,
)
_WS = re.compile(r"\s+")


def _load_extra_aliases() -> Dict[str, str]:
    if not _ALIASES_PATH.is_file():
        return {}
    try:
        data = json.loads(_ALIASES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k).strip().lower(): str(v).strip() for k, v in data.items()}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _ascii_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def _cleanup_fragment(text: str) -> str:
    if not text or not str(text).strip():
        return ""
    t = _ascii_fold(str(text).strip())
    t = _CONC_UNIT.sub(" ", t)
    t = _NOISE.sub(" ", t)
    t = _WS.sub(" ", t).strip(" .")
    return t


def normalize_material_label(raw: Any, exact_aliases: Optional[Dict[str, str]] = None) -> str:
    """Map one label (e.g. 'chitosan film', 'CH') to a canonical name."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    cleaned = _cleanup_fragment(str(raw))
    if not cleaned:
        return ""
    key = cleaned.lower()
    aliases = {**DEFAULT_EXACT_ALIASES, **(exact_aliases or {})}
    if key in aliases:
        return aliases[key]
    for pattern, canonical in SUBSTRING_CANONICAL:
        if pattern.search(cleaned):
            return canonical
    if len(cleaned) <= 4 and cleaned.isupper():
        return cleaned
    return cleaned.title()


def _normalize_composite(raw: Any, exact_aliases: Dict[str, str]) -> str:
    cleaned = _cleanup_fragment(str(raw)) if raw is not None and not pd.isna(raw) else ""
    if not cleaned:
        return ""
    parts = _PART_SPLIT.split(cleaned)
    if len(parts) == 1:
        return normalize_material_label(parts[0], exact_aliases)
    normalized = [normalize_material_label(p, exact_aliases) for p in parts if p.strip()]
    normalized = [p for p in normalized if p]
    if not normalized:
        return ""
    # Stable composite label (dedupe while preserving order).
    seen: set[str] = set()
    unique: List[str] = []
    for p in normalized:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return "-".join(unique)


def normalize_additives_list(raw: Any, exact_aliases: Dict[str, str]) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    tokens = _COMPOSITE_SPLIT.split(text)
    if len(tokens) == 1:
        tokens = _PART_SPLIT.split(text)
    normalized = [_normalize_composite(tok, exact_aliases) for tok in tokens if tok.strip()]
    normalized = [n for n in normalized if n]
    seen: set[str] = set()
    unique: List[str] = []
    for n in normalized:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return "; ".join(sorted(unique, key=str.lower))


def normalize_film_formation(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    for pattern, canonical in FILM_FORMATION_CANONICAL:
        if pattern.search(text):
            return canonical
    return text[:1].upper() + text[1:]


_PLASTICIZER_UNIT_TAIL = re.compile(
    r"[\s,;:]*\d*(?:[.,]\d+)?\s*(?:%\s*[wv]/[wv]|%\s*w/w|%|w/v|v/v|w/w)\s*$",
    re.I,
)


def strip_concentration_from_name(raw: Any) -> str:
    """Keep material name only: 'glycerol %v/v' -> 'glycerol' then canonicalize."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    text = _PLASTICIZER_UNIT_TAIL.sub("", text).strip(" ,;-")
    return text


def normalize_material_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize text material columns; return dataframe and change statistics."""
    cols = [c for c in (columns or MATERIAL_TEXT_COLUMNS) if c in df.columns]
    exact_aliases = _load_extra_aliases()
    out = df.copy()
    stats: Dict[str, Any] = {"columns": {}, "examples": []}

    for col in cols:
        before = out[col].astype("string")
        if col == "additives":
            after = before.map(lambda v: normalize_additives_list(v, exact_aliases))
        elif col == "film_formation_method":
            after = before.map(normalize_film_formation)
        elif col in ("plasticizer_type", "feedstock", "active_agent"):
            after = before.map(
                lambda v: normalize_material_label(
                    strip_concentration_from_name(v), exact_aliases
                )
            )
        else:
            after = before.map(lambda v: _normalize_composite(v, exact_aliases))
        changed_mask = before.fillna("") != after.fillna("")
        n_changed = int(changed_mask.sum())
        stats["columns"][col] = {
            "values_changed": n_changed,
            "unique_before": int(before.nunique(dropna=True)),
            "unique_after": int(after.nunique(dropna=True)),
        }
        out[col] = after.replace("", pd.NA)

        if n_changed and len(stats["examples"]) < 25:
            meaningful = changed_mask & before.notna() & (before.fillna("").str.strip() != "")
            sample = out.loc[meaningful, col].head(3)
            for idx, new_val in sample.items():
                old_val = before.loc[idx]
                stats["examples"].append({
                    "column": col,
                    "before": str(old_val),
                    "after": str(new_val),
                })

    stats["alias_file"] = str(_ALIASES_PATH) if _ALIASES_PATH.is_file() else None
    stats["extra_aliases_loaded"] = len(exact_aliases)
    return out, stats


def collapse_rare_categories(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    min_count: int = 3,
    other_label: str = "Other",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replace categorical levels seen < min_count times with Other."""
    cols = [c for c in (columns or MATERIAL_TEXT_COLUMNS) if c in df.columns]
    out = df.copy()
    stats: Dict[str, Any] = {"min_count": min_count, "columns": {}}
    for col in cols:
        s = out[col].astype("string")
        counts = s.value_counts(dropna=True)
        rare = set(counts[counts < min_count].index.astype(str))
        if not rare:
            stats["columns"][col] = {"rare_levels": 0, "unique_after": int(s.nunique(dropna=True))}
            continue
        out[col] = s.map(
            lambda v, rare=rare: other_label
            if (v is not None and str(v) in rare)
            else v
        )
        stats["columns"][col] = {
            "rare_levels": len(rare),
            "unique_before": int(counts.shape[0]),
            "unique_after": int(out[col].nunique(dropna=True)),
        }
    return out, stats
