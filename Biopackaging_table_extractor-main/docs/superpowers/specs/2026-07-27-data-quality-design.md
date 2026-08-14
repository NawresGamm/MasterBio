# Data Quality Design — WVP/WVTR, Units, Provenance, Stats, Constituent Roles

**Date:** 2026-07-27  
**Status:** Approved (brainstorming)  
**Approach:** Post-extraction enrichment layer (`extraction/data_quality.py`)

## Goals

1. Separate **WVP** (permeability) from **WVTR** (transmission rate) via a metric tag — do not mix unit families.
2. Treat **raw unit as required metadata**: values without raw unit stay, but are marked unverified; never invent std units.
3. Do **not** fill `_std_unit` unless a conversion was actually verified.
4. Add **traceability**: page, table/figure id, source type (`text` | `table` | `figure`), hybrid formulation + property overrides.
5. Preserve **mean ± std** and **n replicates** when available.
6. Improve **constituent classification** with explicit roles while keeping existing composition columns.

## Non-goals

- Self-RAG B1 grid search (separate track)
- Full SI conversion of WVP/WVTR families
- Replacing feedstock / polymer_matrix / plasticizer / additives columns with a normalized ingredient table
- Changing ML training targets in this iteration (may keep using `water_vapor_permeability` numeric; filter by `water_vapor_metric` later)

## Decisions locked

| Topic | Choice |
|---|---|
| Constituents | Keep current columns + `constituent_role` (+ `constituent_roles_present`) |
| Missing raw unit | Keep value; leave `_raw_unit` / `_std_unit` empty; `unit_system_verified=False` |
| WVP vs WVTR | Single numeric field + `water_vapor_metric` ∈ {`wvp`, `wvtr`, `unknown`} |
| Mean / std / n | Mean in numeric field; full text in `_raw_value`; add `_std` and `_n` |
| Provenance | Formulation-level meta + per-property overrides when different |
| Architecture | Post-extraction module (not prompt-only) |

---

## Architecture

```
table_parser / LLM fusion
        ↓
  raw formulation record
        ↓
  value_units.enrich_property_raw_std  (strict: no fake std unit)
        ↓
  data_quality.enrich_record(...)
        ├─ classify water_vapor_metric
        ├─ enforce raw-unit / verified flags
        ├─ parse ± and n → _std, _n
        ├─ map constituent_role(+s_present)
        └─ attach provenance (formulation + overrides)
        ↓
  export CSV / JSONL
```

### New module

**File:** `extraction/data_quality.py`

Public entry point:

```python
def enrich_record(record: dict, *, provenance: dict | None = None) -> dict:
    """Mutate/return record with data-quality fields applied."""
```

Helpers (pure, unit-tested):

- `classify_water_vapor_metric(raw_unit: str | None, label_hint: str | None) -> str`
- `apply_unit_policy(record: dict) -> dict`
- `parse_mean_std_n(text: str) -> tuple[float | None, float | None, int | None, str]`
- `infer_constituent_roles(record: dict) -> tuple[str | None, str]`
- `merge_provenance(record: dict, provenance: dict | None) -> dict`

---

## §1 — WVP / WVTR + units

### Fields

Keep:

- `water_vapor_permeability`
- `water_vapor_permeability_raw_value`
- `water_vapor_permeability_raw_unit`
- `water_vapor_permeability_std_unit`

Add:

- `water_vapor_metric` ∈ {`wvp`, `wvtr`, `unknown`}

### Routing rules

| Signal | Metric |
|---|---|
| Unit looks like `g/m²/day`, `g·m⁻²·d⁻¹`, `g/m2/24h`, `g m-2 day-1` (no thickness×Δp factors) | `wvtr` |
| Unit looks like `g·mm·m⁻²·day⁻¹·kPa⁻¹` or equivalent permeability (includes thickness and driving force) | `wvp` |
| Label/header clearly WVTR / WVP when unit ambiguous | prefer label |
| Otherwise | `unknown` |

Stop mapping WVTR synonyms onto WVP as if identical (update `agentfusion` / `column_detector` prompts and synonym tables to set metric, not collapse meaning).

### Unit policy

- If a quantitative property has a numeric value but empty `_raw_unit`:
  - keep the numeric value
  - leave `_raw_unit` and `_std_unit` empty
  - set `unit_system_verified=False`
- Fill `_std_unit` **only** when `convert_value()` performed a verified conversion to a canonical unit.
- For WVP/WVTR with `std_unit="as_reported"` and no real conversion: leave `_std_unit` empty (do not auto-write `as_reported` as if verified).

---

## §2 — Mean / std / n

For quantitative properties:

| Field | Content |
|---|---|
| `{prop}` (canonical numeric) | mean only |
| `{prop}_raw_value` | reported text, e.g. `12.5 ± 0.3` |
| `{prop}_std` | std-dev if present |
| `{prop}_n` | replicate count if present |

Parser accepts variants: `±`, `+/-`, `±`, `(n=5)`, `n = 5`.

Prompt change in `agentfusion.py`: remove “Mean +/- std → keep mean only”; instruct to preserve uncertainty and n when available. Post-processor still recovers from strings if the LLM only fills the mean.

Scope: quantitative schema properties (mechanical, barrier, thickness, drying, humidity, bioactivity metrics, etc.). Not identity/text fields.

---

## §3 — Provenance (hybrid)

### Formulation-level (always present in schema)

- `source_page`
- `source_table_or_figure` — e.g. `Table 2`, `Fig. 3`, or empty
- `value_source` ∈ {`text`, `table`, `figure`}

### Property-level overrides (only when different from formulation meta)

For critical properties: tensile strength, young modulus, elongation, water vapor field, film thickness:

- `{prop}_source_page`
- `{prop}_source_table_or_figure`
- `{prop}_value_source`

### Fill rules

| Branch | Default `value_source` | Page / table |
|---|---|---|
| Docling tables | `table` | page if available; table index/caption if available |
| Text RAG / parents | `text` | parent chunk page |
| Figure | `figure` | only when explicitly indicated — never invent |

---

## §4 — Constituent roles

Keep existing columns (`feedstock`, `polymer_matrix`, `plasticizer_*`, `active_agent`, `additives`, …).

Add:

- `constituent_role` — primary focus role for the row, enum:
  - `polymer_matrix`
  - `second_polymer`
  - `plasticizer`
  - `nanoparticle_reinforcement`
  - `active_agent`
  - `emulsifier`
  - `crosslinker`
- `constituent_roles_present` — `;`-separated list of all roles detected in the formulation

Heuristic mapping (deterministic post-process + optional LLM hint later):

- Dominant biopolymer / `polymer_matrix` / feedstock → include `polymer_matrix`
- Clear second polymer in blend → include `second_polymer`
- Plasticizer fields → include `plasticizer`
- Nano/filler keywords in additives → `nanoparticle_reinforcement`
- Active agent fields → `active_agent`
- Emulsifier / crosslinker keywords → respective roles
- If primary role ambiguous → leave `constituent_role` empty (do not invent)

---

## Integration points

| File | Change |
|---|---|
| `extraction/data_quality.py` | **Create** — enrichment helpers + `enrich_record` |
| `extraction/value_units.py` | Stop writing `_std_unit` without verified conversion |
| `extraction/agentfusion.py` | Schema/prompts; call `enrich_record`; stop WVTR→WVP collapse; provenance from parents |
| `extraction/column_detector.py` | Distinguish WVP vs WVTR labels for metric hints |
| `extraction/table_parser.py` | Pass page/table provenance into records |
| `extraction/export_formulations.py` | Add new fields to `PREFERRED_FIELDS` |
| `extraction/test_data_quality.py` | **Create** — unit tests for routing, units, ±/n, roles |

## Testing

Minimum unit tests:

1. `g/m²/day` → `wvtr`; `g·mm·m⁻²·day⁻¹·kPa⁻¹` → `wvp`; empty unit → `unknown`
2. Value without raw unit → value kept, units empty, `unit_system_verified=False`
3. `12.5 ± 0.3 (n=5)` → mean 12.5, std 0.3, n 5, raw text preserved
4. Record with matrix+glycerol → roles include `polymer_matrix` and `plasticizer`

## Error handling

- Fail-open: enrichment errors log a warning and return the record unchanged except where partial fields were already safely set.
- Never invent page/table/figure identifiers.

## Out of scope for follow-ups

- Retrain ML models on `water_vapor_metric` splits
- Self-RAG B1 parameter grid
- Full bibliographic figure caption OCR pipeline
