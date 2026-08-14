"""Normalize water-vapor metrics into separate WVP and WVTR targets."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from extraction.value_units import parse_raw_number_and_unit

# Canonical units (expert recommendation).
WVP_CANONICAL_UNIT = "g.mm/(m2.day.kPa)"
WVTR_CANONICAL_UNIT = "g/(m2.day)"

_MMHG_TO_KPA = 7.500616827  # 1 kPa = 7.5006… mmHg → WVP_/mmHg * factor = WVP_/kPa


def _norm_unit_text(unit: Any) -> str:
    if unit is None or (isinstance(unit, float) and pd.isna(unit)):
        return ""
    t = str(unit).lower()
    t = (
        t.replace("·", "")
        .replace("⋅", "")
        .replace("×", "x")
        .replace("−", "-")
        .replace("–", "-")
        .replace("²", "2")
        .replace("³", "3")
        .replace("μ", "u")
        .replace("µ", "u")
    )
    t = re.sub(r"\s+", "", t)
    t = t.replace("h2o", "").replace("water", "")
    return t


def _extract_sci_factor(unit_text: str) -> float:
    """Parse leading ×10^n / 10^-n factors embedded in unit strings."""
    m = re.search(r"(?:x)?10\^?\(?(-?\d+)\)?", unit_text)
    if m:
        return 10.0 ** int(m.group(1))
    m = re.search(r"10\^(-?\d+)", unit_text)
    if m:
        return 10.0 ** int(m.group(1))
    return 1.0


def infer_vapor_metric(metric: Any, unit: Any) -> str:
    """Return 'wvp', 'wvtr', or 'unknown'."""
    m = str(metric).strip().lower() if metric is not None and not (isinstance(metric, float) and pd.isna(metric)) else ""
    if m in {"wvp", "wvtr"}:
        return m
    u = _norm_unit_text(unit)
    if not u:
        return "unknown"
    # Transmission rate patterns (no pressure term).
    if re.search(r"g/?m2/(?:day|d|24h)|g/m2[./]?(?:day|d|24h)|g·?m-?2·?(?:day|d)", u):
        if "kpa" not in u and "mmhg" not in u and "pa" not in u:
            return "wvtr"
    if "kpa" in u or "mmhg" in u or re.search(r"/pa|pa-1|s-1m-1", u):
        return "wvp"
    return "unknown"


def convert_to_wvtr(value: float, unit: Any) -> Optional[float]:
    """Convert to g/(m²·day)."""
    u = _norm_unit_text(unit)
    factor = _extract_sci_factor(u)
    v = float(value) * factor
    if not u or u in {"g/m2/day", "g/m2.day", "g/m2day", "g/m2/d", "gm-2day-1", "g/m2x24h", "g/m2/24h", "g/m224h"}:
        return v
    if re.search(r"g/?m2/?h\b|g/m2h|g·?m-?2·?h", u) and "day" not in u and "24" not in u:
        return v * 24.0
    if re.search(r"g/?m2/(?:day|d|24)", u) or "g/m2.day" in u or "g/m2day" in u:
        return v
    # Already day-based with odd separators
    if "m2" in u and ("day" in u or "24h" in u or u.endswith("/d")) and "pa" not in u and "kpa" not in u:
        return v
    return None


def convert_to_wvp(value: float, unit: Any) -> Optional[float]:
    """Convert to g·mm/(m²·day·kPa)."""
    u = _norm_unit_text(unit)
    if not u or u == "g":
        return None
    sci = _extract_sci_factor(u)
    v = float(value) * sci
    u_pat = re.sub(r"(?:x)?10\^?\(?-?\d+\)?", "", u)
    u_pat = u_pat.replace("^", "")

    # Canonical-ish: g.mm / m2 / day / kPa (any separators / exponents)
    if (
        "mm" in u_pat
        and re.search(r"m-?2|m2", u_pat)
        and ("day" in u_pat or "d-1" in u_pat)
        and "kpa" in u_pat
    ):
        return v
    if (
        "mm" in u_pat
        and re.search(r"m-?2|m2", u_pat)
        and ("day" in u_pat or "d-1" in u_pat)
        and "mmhg" in u_pat
    ):
        return v * _MMHG_TO_KPA

    # g.mm / m2 / h / kPa
    if "mm" in u_pat and re.search(r"m-?2|m2", u_pat) and "kpa" in u_pat and "h" in u_pat and "day" not in u_pat:
        return v * 24.0

    # g.mm / (h · cm2 · Pa)  → *24 * 1e4 * 1e3
    if "mm" in u_pat and "cm2" in u_pat and "pa" in u_pat and "h" in u_pat:
        return v * 24.0 * 10_000.0 * 1_000.0

    # g/(m·s·Pa) family
    if re.search(r"g/?m\.?s\.?pa|g/s\.?m\.?pa|g/?s.?pa.?m|gm-1s-1pa-1|gpa-1s-1m-1|g/spam", u_pat):
        return v * 8.64e10
    if re.search(r"g\.?m/?m2/?h/?pa|gm/m2hpa", u_pat):
        # g·m/(m²·h·Pa) = g/(m·h·Pa) → *1000mm *24 *1000 = 2.4e7
        return v * 2.4e7

    # g.mm/(m2.s.Pa)
    if "mm" in u_pat and re.search(r"m-?2|m2", u_pat) and re.search(r"(?<![ck])pa", u_pat) and "s" in u_pat:
        return v * 86400.0 * 1000.0

    # g.mm/(kPa·h·m2)
    if "mm" in u_pat and "kpa" in u_pat and "h" in u_pat and re.search(r"m-?2|m2", u_pat):
        return v * 24.0

    return None


def _row_number(row: Dict[str, Any]) -> Optional[float]:
    for key in (
        "water_vapor_permeability_raw_value",
        "water_vapor_permeability",
        "water_vapor_permeability_std_value",
    ):
        if key not in row:
            continue
        n = row.get(key)
        if isinstance(n, str):
            parsed, _ = parse_raw_number_and_unit(n)
            if parsed is not None:
                return parsed
        elif n is not None and not (isinstance(n, float) and pd.isna(n)):
            try:
                return float(n)
            except (TypeError, ValueError):
                continue
    return None


def normalize_vapor_row(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    out = dict(row)
    info: Dict[str, Any] = {"metric": None, "wvp": False, "wvtr": False}
    raw_u = out.get("water_vapor_permeability_raw_unit") or out.get("water_vapor_permeability_std_unit")
    metric = infer_vapor_metric(out.get("water_vapor_metric"), raw_u)
    info["metric"] = metric
    out["water_vapor_metric_inferred"] = metric

    num = _row_number(out)
    out["wvp_normalized"] = pd.NA
    out["wvtr_normalized"] = pd.NA
    if num is None:
        return out, info

    if metric == "wvp":
        conv = convert_to_wvp(num, raw_u)
        if conv is not None:
            out["wvp_normalized"] = conv
            out["wvp_normalized_unit"] = WVP_CANONICAL_UNIT
            info["wvp"] = True
    elif metric == "wvtr":
        conv = convert_to_wvtr(num, raw_u)
        if conv is not None:
            out["wvtr_normalized"] = conv
            out["wvtr_normalized_unit"] = WVTR_CANONICAL_UNIT
            info["wvtr"] = True
    else:
        # Try both from unit shape
        wvp = convert_to_wvp(num, raw_u)
        wvtr = convert_to_wvtr(num, raw_u)
        if wvp is not None and wvtr is None:
            out["wvp_normalized"] = wvp
            out["wvp_normalized_unit"] = WVP_CANONICAL_UNIT
            out["water_vapor_metric_inferred"] = "wvp"
            info["wvp"] = True
        elif wvtr is not None and wvp is None:
            out["wvtr_normalized"] = wvtr
            out["wvtr_normalized_unit"] = WVTR_CANONICAL_UNIT
            out["water_vapor_metric_inferred"] = "wvtr"
            info["wvtr"] = True

    return out, info


def normalize_vapor_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    records = df.to_dict(orient="records")
    n_wvp = n_wvtr = 0
    for i, rec in enumerate(records):
        new_rec, info = normalize_vapor_row(rec)
        records[i] = new_rec
        if info.get("wvp"):
            n_wvp += 1
        if info.get("wvtr"):
            n_wvtr += 1
    out = pd.DataFrame.from_records(records)
    for col in df.columns:
        if col not in out.columns:
            out[col] = df[col]
    stats = {
        "wvp_normalized_n": n_wvp,
        "wvtr_normalized_n": n_wvtr,
        "wvp_canonical_unit": WVP_CANONICAL_UNIT,
        "wvtr_canonical_unit": WVTR_CANONICAL_UNIT,
    }
    return out, stats
