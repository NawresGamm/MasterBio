"""Normalize numeric property columns to canonical SI-ish units for ML."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from extraction.value_units import (  # noqa: E402
    PROPERTY_SPECS,
    canonicalize_unit,
    convert_value,
    parse_raw_number_and_unit,
)

# Extra mechanical unit aliases used in expert CSVs / papers.
_EXTRA_UNIT_ALIASES = {
    "pa": "Pa",
    "n/m2": "Pa",
    "n/m²": "Pa",
    "kg/cm2": "kgf/cm2",
    "kg/cm²": "kgf/cm2",
    "kgf/cm2": "kgf/cm2",
    "kgf/cm²": "kgf/cm2",
    "psi": "psi",
    "n/mm2": "MPa",
    "n/mm²": "MPa",
}


def _canon_unit(unit: Any) -> str | None:
    if unit is None or (isinstance(unit, float) and pd.isna(unit)):
        return None
    text = str(unit).strip()
    if not text:
        return None
    low = text.lower().replace(" ", "")
    if low in _EXTRA_UNIT_ALIASES:
        return _EXTRA_UNIT_ALIASES[low]
    return canonicalize_unit(text)


def _convert_to_mpa(value: float, unit: str | None) -> Tuple[float | None, str | None]:
    ru = _canon_unit(unit)
    if ru in (None, "MPa"):
        return float(value), "MPa"
    if ru == "kPa":
        return float(value) / 1000.0, "MPa"
    if ru == "GPa":
        return float(value) * 1000.0, "MPa"
    if ru == "Pa":
        return float(value) / 1_000_000.0, "MPa"
    if ru == "kgf/cm2":
        return float(value) * 0.0980665, "MPa"
    if ru == "psi":
        return float(value) * 0.00689476, "MPa"
    # Already handled by value_units.convert_value for MPa family
    converted, used = convert_value(value, ru, "MPa")
    return converted, used


def _to_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    parsed_n, _ = parse_raw_number_and_unit(str(value))
    return parsed_n


def normalize_row_units(row: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Return updated row and list of fields converted."""
    out = dict(row)
    converted_fields: List[str] = []

    for base, spec in PROPERTY_SPECS.items():
        std_field = spec["std_field"]
        target_unit = spec["std_unit"]
        if not target_unit or target_unit == "as_reported":
            continue
        if std_field not in out and f"{base}_raw_value" not in out:
            continue

        raw_v = out.get(f"{base}_raw_value")
        raw_u = out.get(f"{base}_raw_unit")
        std_v = out.get(std_field)
        std_u = out.get(f"{base}_std_unit")

        # Seed raw from std if needed
        if (raw_v is None or (isinstance(raw_v, float) and pd.isna(raw_v))) and std_v is not None:
            if isinstance(std_v, str):
                n, u = parse_raw_number_and_unit(std_v)
                if n is not None:
                    raw_v = n
                    if not raw_u and u:
                        raw_u = u
            else:
                raw_v = _to_float(std_v)

        # Parse unit embedded in numeric-looking strings
        if isinstance(std_v, str) and std_v.strip():
            n, u = parse_raw_number_and_unit(std_v)
            if n is not None:
                raw_v = raw_v if raw_v is not None else n
                raw_u = raw_u or u

        num = _to_float(raw_v)
        if num is None:
            num = _to_float(std_v)
        if num is None:
            continue

        # Prefer original measurement (raw_value + raw_unit) to avoid double-converting
        # rows where *_mpa was already converted but std_unit still says kg/cm2.
        unit = raw_u if raw_u not in (None, "") and not (
            isinstance(raw_u, float) and pd.isna(raw_u)
        ) else std_u

        if target_unit == "MPa":
            new_val, used = _convert_to_mpa(num, unit)
        else:
            new_val, used = convert_value(num, _canon_unit(unit), target_unit)

        if new_val is None:
            continue

        prev = _to_float(out.get(std_field))
        out[std_field] = new_val
        if used:
            out[f"{base}_std_unit"] = used
        if prev is None or abs(prev - new_val) > 1e-9:
            converted_fields.append(std_field)

        # Keep raw_* as reported when possible
        if out.get(f"{base}_raw_value") is None or (
            isinstance(out.get(f"{base}_raw_value"), float) and pd.isna(out.get(f"{base}_raw_value"))
        ):
            out[f"{base}_raw_value"] = num
        if unit and (
            out.get(f"{base}_raw_unit") is None
            or (isinstance(out.get(f"{base}_raw_unit"), float) and pd.isna(out.get(f"{base}_raw_unit")))
        ):
            out[f"{base}_raw_unit"] = unit

    return out, converted_fields


def normalize_units_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convert property columns to canonical units (MPa, mm, °C, h, %, deg)
    using raw_unit / std_unit companions when available.
    """
    records = df.to_dict(orient="records")
    n_rows_touched = 0
    field_counts: Dict[str, int] = {}
    for i, rec in enumerate(records):
        new_rec, changed = normalize_row_units(rec)
        records[i] = new_rec
        if changed:
            n_rows_touched += 1
            for f in changed:
                field_counts[f] = field_counts.get(f, 0) + 1

    out = pd.DataFrame.from_records(records)
    # Preserve original column order + any new cols at end
    for col in df.columns:
        if col not in out.columns:
            out[col] = df[col]
    out = out[[c for c in df.columns if c in out.columns] + [c for c in out.columns if c not in df.columns]]

    stats = {
        "rows_with_unit_conversion": n_rows_touched,
        "conversions_by_field": field_counts,
        "canonical_targets": {
            k: v["std_unit"] for k, v in PROPERTY_SPECS.items() if v.get("std_unit")
        },
    }
    return out, stats
