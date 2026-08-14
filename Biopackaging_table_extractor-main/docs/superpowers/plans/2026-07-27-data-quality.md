# Data Quality Enrichment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Post-extraction enrichment that separates WVP/WVTR via `water_vapor_metric`, enforces raw-unit honesty, preserves mean±std/n, adds hybrid provenance, and tags constituent roles.

**Architecture:** Pure helpers in `extraction/data_quality.py` mutate records after `value_units.enrich_record_units_and_names`. Wire into `process_record`, tighten `enrich_property_raw_std` so `_std_unit` is never invented, update schema/export/prompts and table provenance.

**Tech Stack:** Python 3, pytest, existing extraction pipeline (`agentfusion`, `value_units`, `table_parser`, `column_detector`, `export_formulations`).

## Global Constraints

- Keep single numeric field `water_vapor_permeability` + add `water_vapor_metric` ∈ {`wvp`, `wvtr`, `unknown`}
- Missing raw unit → keep value; leave `_raw_unit`/`_std_unit` empty; `unit_system_verified=False`
- Never fill `_std_unit` unless conversion was verified (no auto-`as_reported`)
- Provenance hybrid: formulation `source_page` / `source_table_or_figure` / `value_source` + critical-property overrides
- Mean in numeric field; `_raw_value` keeps reported text; add `{prop}_std` and `{prop}_n`
- Keep existing composition columns; add `constituent_role` + `constituent_roles_present`
- Fail-open on enrichment errors; never invent page/table/figure ids
- Paths under: `Biopackaging_table_extractor-main/extraction/`
- Spec: `docs/superpowers/specs/2026-07-27-data-quality-design.md`

## File map

| File | Responsibility |
|---|---|
| Create: `extraction/data_quality.py` | Classify WVP/WVTR, unit policy, ±/n parse, roles, provenance merge, `enrich_record` |
| Create: `extraction/test_data_quality.py` | Unit tests (no NVIDIA) |
| Modify: `extraction/value_units.py` | Stop writing fake `_std_unit` for `as_reported` |
| Modify: `extraction/agentfusion.py` | Schema, prompts, call `enrich_record` in `process_record` |
| Modify: `extraction/column_detector.py` | Return WVP vs WVTR label hints |
| Modify: `extraction/table_parser.py` | Attach table provenance to records |
| Modify: `extraction/export_formulations.py` | Prefer new CSV columns |

---

### Task 1: Pure `data_quality` helpers + tests

**Files:**
- Create: `Biopackaging_table_extractor-main/extraction/data_quality.py`
- Create: `Biopackaging_table_extractor-main/extraction/test_data_quality.py`

**Interfaces:**
- Produces:
  - `classify_water_vapor_metric(raw_unit: str | None, label_hint: str | None = None) -> str`
  - `apply_unit_policy(record: dict) -> dict`
  - `parse_mean_std_n(text: str) -> tuple[float | None, float | None, int | None, str]`
  - `infer_constituent_roles(record: dict) -> tuple[str | None, str]`
  - `merge_provenance(record: dict, provenance: dict | None = None) -> dict`
  - `enrich_record(record: dict, *, provenance: dict | None = None) -> dict`
  - `CRITICAL_PROVENANCE_PROPS: list[str]` = tensile / YM / EAB / WVP / thickness bases
  - `QUANT_PROPS_FOR_STD_N: list[str]` — quantitative bases that get `_std` / `_n`

- [ ] **Step 1: Write failing tests**

Create `extraction/test_data_quality.py`:

```python
from data_quality import (
    classify_water_vapor_metric,
    apply_unit_policy,
    parse_mean_std_n,
    infer_constituent_roles,
    enrich_record,
)


def test_classify_water_vapor_metric():
    assert classify_water_vapor_metric("g/m²/day") == "wvtr"
    assert classify_water_vapor_metric("g m-2 day-1") == "wvtr"
    assert classify_water_vapor_metric("g·mm·m⁻²·day⁻¹·kPa⁻¹") == "wvp"
    assert classify_water_vapor_metric("g mm / m2 day kPa") == "wvp"
    assert classify_water_vapor_metric(None) == "unknown"
    assert classify_water_vapor_metric("", "WVTR") == "wvtr"
    assert classify_water_vapor_metric("", "WVP") == "wvp"


def test_apply_unit_policy_missing_raw_unit():
    rec = {
        "water_vapor_permeability": 1.2,
        "water_vapor_permeability_raw_value": 1.2,
        "water_vapor_permeability_raw_unit": None,
        "water_vapor_permeability_std_unit": "as_reported",
        "unit_system_verified": True,
    }
    out = apply_unit_policy(rec)
    assert out["water_vapor_permeability"] == 1.2
    assert not out.get("water_vapor_permeability_raw_unit")
    assert not out.get("water_vapor_permeability_std_unit")
    assert out["unit_system_verified"] is False


def test_parse_mean_std_n():
    mean, std, n, raw = parse_mean_std_n("12.5 ± 0.3 (n=5)")
    assert mean == 12.5
    assert std == 0.3
    assert n == 5
    assert "12.5" in raw and "0.3" in raw


def test_infer_constituent_roles_matrix_and_plasticizer():
    primary, present = infer_constituent_roles({
        "polymer_matrix": "chitosan",
        "plasticizer_type": "glycerol",
        "plasticizer_raw_value": 30,
    })
    assert primary == "polymer_matrix"
    assert "polymer_matrix" in present
    assert "plasticizer" in present


def test_enrich_record_sets_metric_and_stats():
    rec = {
        "water_vapor_permeability": "1.2 +/- 0.1 (n=3)",
        "water_vapor_permeability_raw_unit": "g/m2/day",
        "polymer_matrix": "starch",
    }
    out = enrich_record(rec, provenance={"source_page": 4, "value_source": "table",
                                         "source_table_or_figure": "Table 2"})
    assert out["water_vapor_metric"] == "wvtr"
    assert out["water_vapor_permeability"] == 1.2
    assert out["water_vapor_permeability_std"] == 0.1
    assert out["water_vapor_permeability_n"] == 3
    assert out["source_page"] == 4
    assert out["value_source"] == "table"
```

- [ ] **Step 2: Run tests — expect FAIL**

```powershell
cd Biopackaging_table_extractor-main\extraction
..\..\venv\Scripts\python.exe -m pytest test_data_quality.py -v
```

Expected: `ModuleNotFoundError: No module named 'data_quality'` (or import errors).

- [ ] **Step 3: Implement `data_quality.py`**

```python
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
    return (
        str(u)
        .replace("²", "2")
        .replace("⁻", "-")
        .replace("·", " ")
        .replace("/", " ")
        .lower()
    )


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
        primary, present = infer_constituent_roles(record)
        record["constituent_role"] = primary
        record["constituent_roles_present"] = present
        merge_provenance(record, provenance)
    except Exception as e:
        print(f"  [WARN] data_quality.enrich_record ignore ({e})")
    return record
```

Implementer may tighten `_WVTR_UNIT_RE` / `_WVP_UNIT_RE` until `test_classify_water_vapor_metric` passes; keep the public signatures above.

- [ ] **Step 4: Run tests — expect PASS**

```powershell
..\..\venv\Scripts\python.exe -m pytest test_data_quality.py -v
```

Expected: all tests PASSED.

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/data_quality.py Biopackaging_table_extractor-main/extraction/test_data_quality.py
git commit -m "Add data_quality helpers for WVP/WVTR metric, units, stats, and roles."
```

---

### Task 2: Strict `_std_unit` in `value_units`

**Files:**
- Modify: `Biopackaging_table_extractor-main/extraction/value_units.py`
- Test: `Biopackaging_table_extractor-main/extraction/test_data_quality.py` (extend) or new assert via small unit test in same file importing `enrich_property_raw_std`

**Interfaces:**
- Consumes: existing `enrich_property_raw_std`, `convert_value`
- Produces: `_std_unit` written only when conversion is verified (not `as_reported` passthrough)

- [ ] **Step 1: Write failing test**

Append to `test_data_quality.py`:

```python
from value_units import enrich_property_raw_std


def test_enrich_property_raw_std_no_as_reported_std_unit():
    rec = {
        "water_vapor_permeability": 1.2,
        "water_vapor_permeability_raw_value": 1.2,
        "water_vapor_permeability_raw_unit": "g/m2/day",
    }
    out = enrich_property_raw_std(rec)
    # as_reported must NOT populate std_unit as if converted
    assert not out.get("water_vapor_permeability_std_unit")
```

- [ ] **Step 2: Run test — expect FAIL** (current code sets `as_reported` or canonicalized raw)

```powershell
..\..\venv\Scripts\python.exe -m pytest test_data_quality.py::test_enrich_property_raw_std_no_as_reported_std_unit -v
```

- [ ] **Step 3: Patch `convert_value` / `enrich_property_raw_std`**

In `convert_value`, when `std_unit == "as_reported"`:

```python
if std_unit == "as_reported":
    return float(value), None  # no verified std unit
```

In `enrich_property_raw_std`, replace the block that sets `std_u_key` so that:

```python
converted, used_unit = convert_value(raw_num, raw_unit, target_unit)
if converted is not None:
    record[std_field] = converted
    if used_unit:  # only if verified
        record[std_u_key] = used_unit
    elif f"{base}_std_unit" in record and _blank(raw_unit):
        record[std_u_key] = None
elif not _blank(std_val) and _blank(record.get(std_u_key)):
    if target_unit != "as_reported":
        record[std_u_key] = target_unit
    # else: leave empty
```

Also stop seeding `raw_unit` from `as_reported` target.

- [ ] **Step 4: Run tests — expect PASS**

```powershell
..\..\venv\Scripts\python.exe -m pytest test_data_quality.py -v
```

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/value_units.py Biopackaging_table_extractor-main/extraction/test_data_quality.py
git commit -m "Stop writing unverified as_reported std units."
```

---

### Task 3: Schema, prompts, and `process_record` wiring

**Files:**
- Modify: `Biopackaging_table_extractor-main/extraction/agentfusion.py`
- Modify: `Biopackaging_table_extractor-main/extraction/export_formulations.py`

**Interfaces:**
- Consumes: `enrich_record` from `data_quality`
- Produces: new FLAT/SCHEMA fields exported; `process_record` calls enrichment

- [ ] **Step 1: Add fields to schema lists**

In `SCHEMA_FIELDS` / `FLAT_FIELDS` (and string fields list), add:

```python
"water_vapor_metric",
"constituent_role", "constituent_roles_present",
"source_page", "source_table_or_figure", "value_source",
# after water_vapor_permeability_* :
"water_vapor_permeability_std", "water_vapor_permeability_n",
"tensile_strength_mpa_std", "tensile_strength_mpa_n",
"young_modulus_mpa_std", "young_modulus_mpa_n",
"elongation_at_break_percent_std", "elongation_at_break_percent_n",
"film_thickness_mm_std", "film_thickness_mm_n",
# critical provenance overrides
"tensile_strength_mpa_source_page", "tensile_strength_mpa_source_table_or_figure", "tensile_strength_mpa_value_source",
"young_modulus_mpa_source_page", "young_modulus_mpa_source_table_or_figure", "young_modulus_mpa_value_source",
"elongation_at_break_percent_source_page", "elongation_at_break_percent_source_table_or_figure", "elongation_at_break_percent_value_source",
"water_vapor_permeability_source_page", "water_vapor_permeability_source_table_or_figure", "water_vapor_permeability_value_source",
"film_thickness_mm_source_page", "film_thickness_mm_source_table_or_figure", "film_thickness_mm_value_source",
```

Mirror the same names into `export_formulations.PREFERRED_FIELDS` next to related columns.

- [ ] **Step 2: Update prompts**

Replace synonym line that collapses WVTR→WVP with:

```
WVP / water vapor permeability -> water_vapor_permeability + water_vapor_metric=wvp
WVTR / water vapor transmission rate -> water_vapor_permeability + water_vapor_metric=wvtr
Never treat g/m²/day WVTR as permeability (g·mm·m⁻²·day⁻¹·kPa⁻¹).
```

Replace:

```
Mean +/- std: 12.5 +/- 0.3 -> 12.5
```

with:

```
Mean +/- std: keep mean in the numeric field; put full text in {prop}_raw_value;
also fill {prop}_std and {prop}_n when available (e.g. 12.5 +/- 0.3 (n=5)).
Never invent raw units. Leave {prop}_std_unit empty unless a real unit conversion was applied.
```

- [ ] **Step 3: Wire `process_record`**

```python
from data_quality import enrich_record

def process_record(record, provenance=None):
    validate_moisture_context(record)
    enrich_record_units_and_names(record)
    enrich_record(record, provenance=provenance)
    ...
```

Update call sites of `process_record` to pass provenance when known; default `None` OK.

- [ ] **Step 4: Smoke import**

```powershell
..\..\venv\Scripts\python.exe -c "from data_quality import enrich_record; from agentfusion import process_record; print('ok')"
```

Expected: `ok` (may load embeddings — wait).

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/agentfusion.py Biopackaging_table_extractor-main/extraction/export_formulations.py
git commit -m "Wire data_quality enrichment into fusion schema and process_record."
```

---

### Task 4: Table / column provenance + WVP-WVTR label hints

**Files:**
- Modify: `Biopackaging_table_extractor-main/extraction/column_detector.py`
- Modify: `Biopackaging_table_extractor-main/extraction/table_parser.py`

**Interfaces:**
- Consumes: `detect_column` patterns
- Produces: records with `_water_vapor_label_hint` and formulation provenance from tables

- [ ] **Step 1: Split detector patterns**

In `COLUMN_PATTERNS`, keep mapping both to field `water_vapor_permeability`, but change `detect_column` (or add `detect_column_with_hint`) so WVTR-like headers set hint:

```python
def water_vapor_label_hint(header: str) -> str | None:
    h = header.lower()
    if "wvtr" in h or "transmission" in h:
        return "WVTR"
    if "wvp" in h or "permeability" in h:
        return "WVP"
    return None
```

When assigning WVP field from a header, set `record["_water_vapor_label_hint"] = water_vapor_label_hint(header)`.

Prefer: remove `"wvtr"` from being treated as identical without hint — still map to same numeric field, but always attach hint.

- [ ] **Step 2: Attach table provenance in `parse_tables`**

Where each table `i` is parsed into records, after building a record:

```python
record.setdefault("value_source", "table")
record.setdefault("source_table_or_figure", f"Table {i+1}")
# if dataframe/table meta has page:
if page is not None:
    record.setdefault("source_page", page)
```

If `TableExtractor` already exposes page numbers, thread them through; if not, leave `source_page` empty (do not invent).

- [ ] **Step 3: Ensure table path calls enrichment**

If table records skip `process_record`, call:

```python
from data_quality import enrich_record
enrich_record(record, provenance={
    "value_source": record.get("value_source"),
    "source_table_or_figure": record.get("source_table_or_figure"),
    "source_page": record.get("source_page"),
})
```

after unit enrichment (or rely on fusion `process_record` if all table rows go through it — prefer single path).

- [ ] **Step 4: Run unit tests**

```powershell
..\..\venv\Scripts\python.exe -m pytest test_data_quality.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/column_detector.py Biopackaging_table_extractor-main/extraction/table_parser.py
git commit -m "Propagate table provenance and WVP/WVTR label hints."
```

---

### Task 5: Manual verification checklist (no code)

**Files:** none

- [ ] **Step 1: Confirm export headers**

After a short run or by inspecting `PREFERRED_FIELDS`, verify CSV will include:
`water_vapor_metric`, `constituent_role`, `constituent_roles_present`, `source_page`, `source_table_or_figure`, `value_source`, `*_std`, `*_n`.

- [ ] **Step 2: Confirm non-goals untouched**

No Self-RAG B1 grid; no new ML target rename; no separate `water_vapor_transmission_rate` numeric column.

- [ ] **Step 3: Commit nothing** (docs-only note optional)

If desired, append a short “Implemented” note to the spec status line only after all tasks pass review.

---

## Spec coverage check

| Spec requirement | Task |
|---|---|
| `water_vapor_metric` routing | Task 1 + 4 |
| Raw unit required / unverified flag | Task 1 `apply_unit_policy` |
| No fake `_std_unit` | Task 2 |
| Mean±std / n | Task 1 + Task 3 prompts |
| Provenance hybrid | Task 1 `merge_provenance` + Task 4 |
| Constituent roles | Task 1 |
| Schema / export | Task 3 |
| Fail-open | Task 1 `enrich_record` try/except |
| Never invent page/table | Task 4 |

## Placeholder / consistency review

- Fixed: `convert_value(... as_reported)` returns `used_unit=None` consistently with unit policy.
- Fixed: WVTR still stored in `water_vapor_permeability` numeric field per locked decision B.
- Note: implementer must ensure `process_record` signature change remains backward compatible (`provenance=None`).
