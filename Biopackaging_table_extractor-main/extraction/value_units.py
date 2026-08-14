"""
Raw + standardized values/units for extracted properties, and constituent name cleanup.

For each measurable property we keep:
  - {base}_raw_value / {base}_raw_unit   (as reported in the article)
  - standardized value column (legacy name, e.g. tensile_strength_mpa)
  - {base}_std_unit                       (canonical unit after conversion)

Also splits plasticizer/feedstock labels so the name column never contains
concentrations or units (e.g. "glycerol %v/v" -> name=Glycerol, unit=%v/v).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Property specs: base key -> legacy std field + canonical unit
# ---------------------------------------------------------------------------

PROPERTY_SPECS: Dict[str, Dict[str, str]] = {
    "tensile_strength": {
        "std_field": "tensile_strength_mpa",
        "std_unit": "MPa",
    },
    "young_modulus": {
        "std_field": "young_modulus_mpa",
        "std_unit": "MPa",
    },
    "elongation_at_break": {
        "std_field": "elongation_at_break_percent",
        "std_unit": "%",
    },
    "water_vapor_permeability": {
        "std_field": "water_vapor_permeability",
        # Heterogeneous units — keep numeric; leave std_unit empty until convertible.
        "std_unit": "",
    },
    "oxygen_permeability": {
        "std_field": "oxygen_permeability",
        "std_unit": "",
    },
    "uv_transmittance": {
        "std_field": "uv_transmittance_percent",
        "std_unit": "%",
    },
    "contact_angle": {
        "std_field": "contact_angle_deg",
        "std_unit": "deg",
    },
    "film_thickness": {
        "std_field": "film_thickness_mm",
        "std_unit": "mm",
    },
    "drying_temperature": {
        "std_field": "drying_temperature_c",
        "std_unit": "C",
    },
    "drying_time": {
        "std_field": "drying_time_h",
        "std_unit": "h",
    },
    "water_solubility": {
        "std_field": "water_solubility_percent",
        "std_unit": "%",
    },
    "moisture_content": {
        "std_field": "moisture_content_percent",
        "std_unit": "%",
    },
    "biodegradation": {
        "std_field": "biodegradation_percent",
        "std_unit": "%",
    },
    "conditioning_relative_humidity": {
        "std_field": "conditioning_relative_humidity_percent",
        "std_unit": "%",
    },
    "measurement_temperature": {
        "std_field": "measurement_temperature_c",
        "std_unit": "C",
    },
    "measurement_humidity": {
        "std_field": "measurement_humidity_percent",
        "std_unit": "%",
    },
    "DPPH": {"std_field": "DPPH", "std_unit": ""},
    "ABTS": {"std_field": "ABTS", "std_unit": ""},
    "FRAP": {"std_field": "FRAP", "std_unit": ""},
    "TPC": {"std_field": "TPC", "std_unit": ""},
    "TFC": {"std_field": "TFC", "std_unit": ""},
    "opacity": {"std_field": "opacity", "std_unit": ""},
    "pH": {"std_field": "pH", "std_unit": "-"},
    "active_agent_inclusion_time": {
        "std_field": "active_agent_inclusion_time_h",
        "std_unit": "h",
    },
}


def property_raw_std_field_names() -> List[str]:
    """All raw/std companion columns to add to the export schema."""
    names: List[str] = []
    for base in PROPERTY_SPECS:
        names.extend([
            f"{base}_raw_value",
            f"{base}_raw_unit",
            f"{base}_std_unit",
        ])
    return names


def schema_property_extensions() -> List[str]:
    """Flat list of companion fields (raw/std unit) for SCHEMA_FIELDS."""
    return property_raw_std_field_names()


# ---------------------------------------------------------------------------
# Unit parsing / conversion
# ---------------------------------------------------------------------------

_UNIT_ALIASES = {
    "mpa": "MPa",
    "kpa": "kPa",
    "gpa": "GPa",
    "n/mm2": "MPa",
    "n/mm²": "MPa",
    "n·mm-2": "MPa",
    "n.mm-2": "MPa",
    "mm": "mm",
    "µm": "um",
    "um": "um",
    "μm": "um",
    "nm": "nm",
    "cm": "cm",
    "°c": "C",
    "c": "C",
    "°f": "F",
    "f": "F",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "min": "min",
    "mins": "min",
    "minutes": "min",
    "%": "%",
    "deg": "deg",
    "°": "deg",
    "w/v": "%w/v",
    "%w/v": "%w/v",
    "v/v": "%v/v",
    "%v/v": "%v/v",
    "w/w": "%w/w",
    "%w/w": "%w/w",
}


def canonicalize_unit(unit: Optional[str]) -> Optional[str]:
    if unit is None:
        return None
    u = str(unit).strip()
    if not u:
        return None
    key = u.lower().replace("°", "").strip()
    # keep % prefixes
    low = u.lower().replace(" ", "")
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
    if key in _UNIT_ALIASES:
        return _UNIT_ALIASES[key]
    return u


def convert_value(value: float, raw_unit: Optional[str], std_unit: str) -> Tuple[Optional[float], Optional[str]]:
    """Convert numeric value to std_unit when possible. Returns (std_value, std_unit_used)."""
    if value is None:
        return None, None
    ru = canonicalize_unit(raw_unit)
    # Empty / legacy "as_reported": keep numeric, no verified standardized unit.
    if not std_unit or std_unit == "as_reported":
        return float(value), None
    if std_unit == "-":
        return float(value), "-"

    if std_unit == "MPa":
        if ru in (None, "MPa"):
            return float(value), "MPa"
        if ru == "kPa":
            return float(value) / 1000.0, "MPa"
        if ru == "GPa":
            return float(value) * 1000.0, "MPa"
        return None, None  # unknown mechanical unit

    if std_unit == "mm":
        if ru in (None, "mm"):
            return float(value), "mm"
        if ru == "um":
            return float(value) / 1000.0, "mm"
        if ru == "nm":
            return float(value) / 1_000_000.0, "mm"
        if ru == "cm":
            return float(value) * 10.0, "mm"
        return None, None

    if std_unit == "C":
        if ru in (None, "C"):
            return float(value), "C"
        if ru == "F":
            return (float(value) - 32.0) * 5.0 / 9.0, "C"
        return None, None

    if std_unit == "h":
        if ru in (None, "h"):
            return float(value), "h"
        if ru == "min":
            return float(value) / 60.0, "h"
        return None, None

    if std_unit == "%":
        if ru in (None, "%", "%w/v", "%v/v", "%w/w"):
            # Do NOT auto-convert 0–1 fractions to percent (0.85 may be %, fraction,
            # absorbance, etc.). Only the LLM/prompt may do that with explicit context.
            return float(value), "%"
        return float(value), "%"

    if std_unit == "deg":
        return float(value), "deg"

    return float(value), std_unit


_NUMBER_RE = re.compile(
    r"([<>≈~]?\s*)"
    r"([+-]?\d+(?:[.,]\d+)?(?:\s*[eE][+-]?\d+)?(?:\s*[×x]\s*10\s*\^?\s*[+-]?\d+)?)",
)
_UNIT_IN_TEXT_RE = re.compile(
    r"(?P<unit>"
    r"%\s*[wv]/[wv]|%\s*w/w|%|"
    r"GPa|MPa|kPa|N\s*/\s*mm\s*²|N\s*/\s*mm2|"
    r"µm|um|μm|nm|mm|cm|"
    r"°\s*[CcFf]|deg(?:rees)?|"
    r"hours?|hrs?|h\b|minutes?|mins?|"
    r"w/v|v/v|w/w"
    r")",
    re.IGNORECASE,
)


def parse_raw_number_and_unit(text: Any) -> Tuple[Optional[float], Optional[str]]:
    """Extract first number + optional unit from a cell/string."""
    if text is None:
        return None, None
    if isinstance(text, (int, float)):
        return float(text), None
    s = str(text).strip()
    if not s or s.lower() in {"nan", "none", "null", "-"}:
        return None, None

    # scientific notation like 1.8×10^-10
    sci = re.search(
        r"([+-]?\d+(?:[.,]\d+)?)\s*[×x]\s*10\s*\^?\s*([+-]?\d+)",
        s,
        re.IGNORECASE,
    )
    if sci:
        base = float(sci.group(1).replace(",", "."))
        exp = int(sci.group(2))
        num = base * (10 ** exp)
    else:
        m = _NUMBER_RE.search(s)
        if not m:
            return None, None
        num = float(m.group(2).replace(",", ".").replace(" ", ""))

    um = _UNIT_IN_TEXT_RE.search(s)
    unit = canonicalize_unit(um.group("unit")) if um else None
    return num, unit


# ---------------------------------------------------------------------------
# Constituent name vs concentration/unit
# ---------------------------------------------------------------------------

_CONCENTRATION_TAIL = re.compile(
    r"[\s,;:]*"
    r"(?:"
    r"\d+(?:[.,]\d+)?\s*"
    r")?"
    r"(?:%\s*[wv]/[wv]|%\s*w/w|%|w/v|v/v|w/w|g(?:/L|/100\s*mL)?|mg(?:/mL)?)\s*$",
    re.IGNORECASE,
)
_LEADING_AMOUNT = re.compile(
    r"^\s*(?P<num>\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>%\s*[wv]/[wv]|%\s*w/w|%|w/v|v/v|w/w)?\s+"
    r"(?P<name>.+)$",
    re.IGNORECASE,
)
_NAME_THEN_AMOUNT = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<num>\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>%\s*[wv]/[wv]|%\s*w/w|%|w/v|v/v|w/w|g|mg)?\s*$",
    re.IGNORECASE,
)
_NAME_THEN_UNIT_ONLY = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<unit>%\s*[wv]/[wv]|%\s*w/w|%|w/v|v/v|w/w)\s*$",
    re.IGNORECASE,
)


def split_constituent_label(raw: Any) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """
    Split 'glycerol %v/v', 'sorbitol w/v', 'glycerol 5%', '5% glycerol'
    into (name, value, unit). Name has no concentration/unit suffix.
    """
    if raw is None:
        return None, None, None
    text = str(raw).strip()
    if not text:
        return None, None, None

    m = _LEADING_AMOUNT.match(text)
    if m:
        name = m.group("name").strip(" ,;-")
        num = float(m.group("num").replace(",", "."))
        unit = canonicalize_unit(m.group("unit")) if m.group("unit") else "%"
        return name or None, num, unit

    m = _NAME_THEN_AMOUNT.match(text)
    if m:
        name = m.group("name").strip(" ,;-")
        num = float(m.group("num").replace(",", "."))
        unit = canonicalize_unit(m.group("unit")) if m.group("unit") else None
        return name or None, num, unit

    m = _NAME_THEN_UNIT_ONLY.match(text)
    if m:
        name = m.group("name").strip(" ,;-")
        unit = canonicalize_unit(m.group("unit"))
        return name or None, None, unit

    # Strip trailing unit-only noise: "glycerol %v/v"
    cleaned = _CONCENTRATION_TAIL.sub("", text).strip(" ,;-")
    if cleaned and cleaned != text:
        unit_m = _UNIT_IN_TEXT_RE.search(text)
        unit = canonicalize_unit(unit_m.group("unit")) if unit_m else None
        return cleaned, None, unit

    return text, None, None


# ---------------------------------------------------------------------------
# Text category harmonization (casting, etc.)
# ---------------------------------------------------------------------------

FILM_FORMATION_ALIASES = {
    "casting": "Solution casting",
    "solution casting": "Solution casting",
    "solution-casting": "Solution casting",
    "solvent casting": "Solution casting",
    "cast": "Solution casting",
    "film casting": "Solution casting",
    "extrusion": "Extrusion",
    "thermoforming": "Thermoforming",
    "compression molding": "Compression molding",
    "compression moulding": "Compression molding",
    "hot pressing": "Hot pressing",
    "electrospinning": "Electrospinning",
}


def harmonize_film_formation(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and str(value) == "nan"):
        return None
    text = str(value).strip()
    if not text:
        return None
    key = re.sub(r"\s+", " ", text.lower())
    if key in FILM_FORMATION_ALIASES:
        return FILM_FORMATION_ALIASES[key]
    # title-case unknown methods for light consistency
    return text[:1].upper() + text[1:] if text else text


# ---------------------------------------------------------------------------
# Record enrichment
# ---------------------------------------------------------------------------

def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not str(v).strip())


def clean_plasticizer_and_feedstock_names(record: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure name columns hold only the constituent name."""
    out = record

    if not _blank(out.get("plasticizer_type")):
        name, num, unit = split_constituent_label(out["plasticizer_type"])
        if name:
            out["plasticizer_type"] = name
        if num is not None and _blank(out.get("plasticizer_raw_value")):
            out["plasticizer_raw_value"] = num
        if unit and _blank(out.get("plasticizer_raw_unit")):
            out["plasticizer_raw_unit"] = unit
        if (
            num is not None
            and unit in ("%", "%w/v", "%v/v", "%w/w")
            and _blank(out.get("plasticizer_percent_normalized"))
        ):
            out["plasticizer_percent_normalized"] = num

    if not _blank(out.get("feedstock")):
        name, num, unit = split_constituent_label(out["feedstock"])
        if name:
            out["feedstock"] = name
        if num is not None and _blank(out.get("feedstock_raw_value")):
            out["feedstock_raw_value"] = num
        if unit and _blank(out.get("feedstock_raw_unit")):
            out["feedstock_raw_unit"] = unit
        if (
            num is not None
            and unit in ("%", "%w/v", "%v/v", "%w/w")
            and _blank(out.get("feedstock_percent_normalized"))
        ):
            out["feedstock_percent_normalized"] = num

    if not _blank(out.get("active_agent")):
        name, num, unit = split_constituent_label(out["active_agent"])
        if name:
            out["active_agent"] = name
        if num is not None and _blank(out.get("active_agent_raw_value")):
            out["active_agent_raw_value"] = num
        if unit and _blank(out.get("active_agent_raw_unit")):
            out["active_agent_raw_unit"] = unit
        if (
            num is not None
            and unit in ("%", "%w/v", "%v/v", "%w/w")
            and _blank(out.get("active_agent_percent_normalized"))
        ):
            out["active_agent_percent_normalized"] = num

    return out


def enrich_property_raw_std(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    For each property: ensure raw_value/raw_unit exist (from std cell or text),
    then (re)compute standardized value + std_unit when conversion is possible.
    Never overwrite an existing raw_* with a converted value.
    """
    for base, spec in PROPERTY_SPECS.items():
        std_field = spec["std_field"]
        target_unit = spec["std_unit"]
        raw_v_key = f"{base}_raw_value"
        raw_u_key = f"{base}_raw_unit"
        std_u_key = f"{base}_std_unit"

        std_val = record.get(std_field)
        raw_val = record.get(raw_v_key)
        raw_unit = record.get(raw_u_key)

        # If only std cell filled historically, seed raw from it (unit = std if unknown).
        if _blank(raw_val) and not _blank(std_val):
            if isinstance(std_val, str):
                parsed_n, parsed_u = parse_raw_number_and_unit(std_val)
                if parsed_n is not None:
                    record[raw_v_key] = parsed_n
                    if _blank(raw_unit):
                        record[raw_u_key] = parsed_u or (
                            target_unit if target_unit and target_unit != "as_reported" else None
                        )
            else:
                try:
                    record[raw_v_key] = float(std_val)
                except (TypeError, ValueError):
                    pass
                if _blank(raw_unit) and target_unit and target_unit != "as_reported":
                    record[raw_u_key] = target_unit

        # If std cell is a string with unit, prefer parsing into raw then convert.
        if isinstance(std_val, str) and std_val.strip():
            parsed_n, parsed_u = parse_raw_number_and_unit(std_val)
            if parsed_n is not None:
                if _blank(record.get(raw_v_key)):
                    record[raw_v_key] = parsed_n
                if parsed_u and _blank(record.get(raw_u_key)):
                    record[raw_u_key] = parsed_u

        raw_val = record.get(raw_v_key)
        raw_unit = record.get(raw_u_key)

        if raw_val is None:
            continue
        try:
            raw_num = float(raw_val)
        except (TypeError, ValueError):
            continue

        converted, used_unit = convert_value(raw_num, raw_unit, target_unit)
        if converted is not None:
            record[std_field] = converted
            if used_unit:  # only if verified
                record[std_u_key] = used_unit
            elif f"{base}_std_unit" in record and _blank(raw_unit):
                record[std_u_key] = None
        elif not _blank(std_val) and _blank(record.get(std_u_key)):
            if target_unit and target_unit != "as_reported":
                record[std_u_key] = target_unit
            # else: leave empty (no reliable conversion target)

    return record


def enrich_record_units_and_names(record: Dict[str, Any]) -> Dict[str, Any]:
    """Full post-extraction enrichment: names, then property raw/std pairs."""
    clean_plasticizer_and_feedstock_names(record)
    if not _blank(record.get("film_formation_method")):
        record["film_formation_method"] = harmonize_film_formation(
            record["film_formation_method"]
        )
    enrich_property_raw_std(record)
    return record
