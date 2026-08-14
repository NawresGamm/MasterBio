"""Post-extraction data-quality enrichment (WVP/WVTR, units, stats, roles, provenance)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

CRITICAL_PROVENANCE_PROPS = [
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",
    "water_vapor_permeability",
    "film_thickness_mm",
]

QUANT_PROPS_FOR_STD_N = [
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",
    "water_vapor_permeability",
    "oxygen_permeability",
    "film_thickness_mm",
    "drying_temperature_c",
    "drying_time_h",
    "contact_angle_deg",
    "water_solubility_percent",
    "moisture_content_percent",
    "uv_transmittance_percent",
    "opacity",
    "DPPH",
    "ABTS",
    "FRAP",
    "TPC",
    "TFC",
    "biodegradation_percent",
]

_WVTR_UNIT_RE = re.compile(
    r"g\s*[·\.]?\s*(?:m\s*[\u00b2\u00b2²2]|m2|m\^2)\s*[/\-]?\s*(?:day|d|24\s*h)",
    re.I,
)
_WVP_UNIT_RE = re.compile(
    r"(?:mm|µm|um).*(?:k?pa|pa|mmhg|atm)|(?:k?pa|pa|mmhg).*(?:mm|µm|um)",
    re.I,
)
_OTR_UNIT_RE = re.compile(
    r"(?:cm\s*3|cm3|cm\^3|ml|mL).*(?:m\s*[\u00b2\u00b2²2]|m2|m\^2).*(?:day|d|24\s*h)",
    re.I,
)

_MEAN_STD_RE = re.compile(
    r"(?P<mean>[-+]?\d+(?:[.,]\d+)?)\s*(?:±|\+/-|\+/\-)\s*(?P<std>[-+]?\d+(?:[.,]\d+)?)",
)
_N_RE = re.compile(r"(?:\(\s*)?n\s*=\s*(?P<n>\d+)", re.I)

_NANO_RE = re.compile(r"nano|cnc|cnf|mmt|montmorillonite|graphene|clay|filler|reinforc", re.I)
_EMUL_RE = re.compile(r"emulsif|tween|span|lecithin|surfactant", re.I)
_XLINK_RE = re.compile(r"cross.?link|glutaraldehyde|genipin|cacl2|ca\s*cl", re.I)
_SECOND_POLY_RE = re.compile(r"\b(blend|co-?polymer|second polymer|with\s+\w+\s+and\s+\w+)\b", re.I)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _norm_unit(u: Optional[str]) -> str:
    if not u:
        return ""
    s = (
        str(u)
        .replace("²", "2")
        .replace("⁻", "-")
        .replace("·", " ")
        .replace("/", " ")
        .lower()
    )
    s = re.sub(r"m\s*-\s*2", "m2", s)
    s = re.sub(r"day\s*-\s*1", "day", s)
    return s


def classify_water_vapor_metric(
    raw_unit: Optional[str], label_hint: Optional[str] = None
) -> str:
    u = _norm_unit(raw_unit)
    hint = (label_hint or "").lower()
    # Permeability: thickness + driving force markers
    if u and (_WVP_UNIT_RE.search(u) or ("kpa" in u or "pa" in u) and ("mm" in u or "um" in u)):
        return "wvp"
    if u and ("g" in u) and ("m2" in u or "m 2" in u) and ("day" in u or " d" in u or "24" in u):
        if "kpa" not in u and "pa" not in u and "mmhg" not in u:
            return "wvtr"
    if "wvtr" in hint or "transmission" in hint:
        return "wvtr"
    if re.search(r"\bwvp\b", hint) or "permeability" in hint:
        return "wvp"
    if not u and not hint:
        return "unknown"
    return "unknown"


def classify_oxygen_metric(
    raw_unit: Optional[str], label_hint: Optional[str] = None
) -> str:
    """Distinguish OP (permeability) vs OTR (transmission rate)."""
    u = _norm_unit(raw_unit)
    # Normalize common superscripts left after _norm_unit
    u = (
        u.replace("³", "3")
        .replace("²", "2")
        .replace("¹", "1")
        .replace("\u00b3", "3")
        .replace("\u00b2", "2")
    )
    hint = (label_hint or "").lower()
    if "otr" in hint or "transmission" in hint:
        return "otr"
    if re.search(r"\bop\b", hint) or ("oxygen" in hint and "permeab" in hint):
        return "op"
    has_thickness = "mm" in u or "um" in u or "µm" in u
    has_pressure = "kpa" in u or ("pa" in u and "kpa" not in u) or "atm" in u or "mmhg" in u
    has_volume = "cm3" in u or "cm 3" in u or "ml" in u
    has_area_time = ("m2" in u or "m 2" in u) and ("day" in u or " d" in u or "24" in u)
    if has_volume and has_area_time and (has_thickness or has_pressure):
        return "op"
    if u and _OTR_UNIT_RE.search(u):
        if not has_thickness and not has_pressure:
            return "otr"
    if has_volume and has_area_time:
        return "otr"
    if not u and not hint:
        return "unknown"
    return "unknown"


def apply_unit_policy(record: Dict[str, Any]) -> Dict[str, Any]:
    for base in QUANT_PROPS_FOR_STD_N:
        std_field = base
        raw_u = record.get(f"{base}_raw_unit")
        std_u = record.get(f"{base}_std_unit")
        val = record.get(std_field)
        raw_v = record.get(f"{base}_raw_value")
        has_val = not _blank(val) or not _blank(raw_v)
        if has_val and _blank(raw_u):
            record[f"{base}_raw_unit"] = None
            record[f"{base}_std_unit"] = None
            record["unit_system_verified"] = False
        elif not _blank(std_u) and str(std_u).strip().lower() == "as_reported":
            # as_reported is not a verified conversion
            record[f"{base}_std_unit"] = None
            record["unit_system_verified"] = False
    return record


def parse_mean_std_n(text: str) -> Tuple[Optional[float], Optional[float], Optional[int], str]:
    raw = str(text).strip()
    mean = std = None
    n = None
    m = _MEAN_STD_RE.search(raw.replace(",", "."))
    if m:
        mean = float(m.group("mean").replace(",", "."))
        std = float(m.group("std").replace(",", "."))
    else:
        try:
            mean = float(re.search(r"[-+]?\d+(?:[.,]\d+)?", raw).group(0).replace(",", "."))
        except Exception:
            mean = None
    nm = _N_RE.search(raw)
    if nm:
        n = int(nm.group("n"))
    return mean, std, n, raw


def infer_constituent_roles(record: Dict[str, Any]) -> Tuple[Optional[str], str]:
    roles: List[str] = []
    if not _blank(record.get("polymer_matrix")) or not _blank(record.get("feedstock")):
        roles.append("polymer_matrix")
    additives = str(record.get("additives") or "")
    matrix = str(record.get("polymer_matrix") or "")
    if _SECOND_POLY_RE.search(additives + " " + matrix) or (
        not _blank(record.get("polymer_matrix")) and not _blank(record.get("feedstock"))
        and str(record.get("polymer_matrix")).lower() != str(record.get("feedstock")).lower()
    ):
        if "second_polymer" not in roles:
            roles.append("second_polymer")
    if not _blank(record.get("plasticizer_type")) or not _blank(record.get("plasticizer_raw_value")):
        roles.append("plasticizer")
    if _NANO_RE.search(additives):
        roles.append("nanoparticle_reinforcement")
    if not _blank(record.get("active_agent")) or not _blank(record.get("active_agent_raw_value")):
        roles.append("active_agent")
    if _EMUL_RE.search(additives):
        roles.append("emulsifier")
    if _XLINK_RE.search(additives):
        roles.append("crosslinker")
    # de-dupe preserve order
    seen = set()
    ordered = []
    for r in roles:
        if r not in seen:
            seen.add(r)
            ordered.append(r)
    primary = ordered[0] if ordered else None
    return primary, ";".join(ordered)


def merge_provenance(record: Dict[str, Any], provenance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    prov = provenance or {}
    for k in ("source_page", "source_table_or_figure", "value_source"):
        if k in prov and not _blank(prov[k]):
            record[k] = prov[k]
        elif k not in record:
            record[k] = None
    # property overrides only if provided and different from formulation meta
    overrides = prov.get("property_overrides") or {}
    for prop, ov in overrides.items():
        if prop not in CRITICAL_PROVENANCE_PROPS or not isinstance(ov, dict):
            continue
        for suffix, key in (
            ("_source_page", "source_page"),
            ("_source_table_or_figure", "source_table_or_figure"),
            ("_value_source", "value_source"),
        ):
            val = ov.get(key)
            if _blank(val):
                continue
            if val == record.get(key):
                continue
            record[f"{prop}{suffix}"] = val
    return record


def _apply_stats_for_props(record: Dict[str, Any]) -> None:
    for base in QUANT_PROPS_FOR_STD_N:
        candidates = [
            record.get(f"{base}_raw_value"),
            record.get(base),
        ]
        text = None
        for c in candidates:
            if isinstance(c, str) and ("±" in c or "+/-" in c or "+/-" in c or "n=" in c.lower()):
                text = c
                break
        if text is None:
            continue
        mean, std, n, raw = parse_mean_std_n(text)
        if mean is not None:
            record[base] = mean
        record[f"{base}_raw_value"] = raw
        if std is not None:
            record[f"{base}_std"] = std
        if n is not None:
            record[f"{base}_n"] = n


def enrich_record(record: Dict[str, Any], *, provenance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        _apply_stats_for_props(record)
        apply_unit_policy(record)
        hint = record.get("_water_vapor_label_hint")
        record["water_vapor_metric"] = classify_water_vapor_metric(
            record.get("water_vapor_permeability_raw_unit"),
            hint if isinstance(hint, str) else None,
        )
        o2_hint = record.get("_oxygen_label_hint")
        # Prefer LLM-provided metric when already set to a known value.
        existing_o2 = record.get("oxygen_metric")
        if _blank(existing_o2) or str(existing_o2).strip().lower() == "unknown":
            record["oxygen_metric"] = classify_oxygen_metric(
                record.get("oxygen_permeability_raw_unit"),
                o2_hint if isinstance(o2_hint, str) else None,
            )
        primary, present = infer_constituent_roles(record)
        record["constituent_role"] = primary
        record["constituent_roles_present"] = present
        merge_provenance(record, provenance)
    except Exception as e:
        print(f"  [WARN] data_quality.enrich_record ignore ({e})")
    return record
