"""
table_parser.py

Universal Table Parser
for Scientific Biopackaging Articles

Auteur : Nawres Gammoudi
"""

from __future__ import annotations

import re
import pandas as pd
from typing import List, Dict

from column_detector import (
    normalize_columns,
    detect_column,
    COLUMN_PATTERNS,
    extract_header_unit,
    ingredient_name_from_header,
    water_vapor_label_hint,
    _fix_empty_header,
)
from value_units import (
    PROPERTY_SPECS,
    enrich_record_units_and_names,
    split_constituent_label,
)
from data_quality import enrich_record

##############################################################
# DATASET FIELDS
##############################################################

STR_FIELDS = [

    # article
    "article_title",
    "year",
    "doi",

    # formulation
    "formulation_id",
    "is_control",

    # composition
    "feedstock",
    "feedstock_variation",

    "polymer_matrix",

    "plasticizer_type",
    "plasticizer_raw_value",
    "plasticizer_raw_unit",

    "additives",

]

NUM_FIELDS = [

    # Mechanical

    "tensile_strength_mpa",

    "young_modulus_mpa",

    "elongation_at_break_percent",

    # Barrier

    "water_vapor_permeability",

    "oxygen_permeability",

    # Physical

    "film_thickness_mm",

    "water_solubility_percent",

    "moisture_content_percent",

    "opacity",

    "contact_angle"

]

##############################################################
# EMPTY RECORD
##############################################################

def empty_record():

    rec = {}

    for f in STR_FIELDS:
        rec[f] = None

    for f in NUM_FIELDS:
        rec[f] = None

    for f in COLUMN_PATTERNS:
        if f not in rec:
            rec[f] = None

    return rec


##############################################################
# TEXT CLEANING
##############################################################

def clean_text(text):

    if text is None:
        return ""

    text = str(text)

    text = text.replace("\n", " ")

    text = text.replace("_", " ")

    text = text.replace("-", " ")

    text = text.lower()

    text = re.sub(r"\([^)]*\)", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


##############################################################
# NUMBER PARSER
##############################################################

def parse_number(value):

    if value is None:
        return None

    value = str(value)

    value = value.replace(",", ".")

    m = re.search(r"-?\d+(\.\d+)?", value)

    if not m:
        return None

    try:

        return float(m.group())

    except:

        return None


##############################################################
# EMPTY CELL ?
##############################################################

def is_empty(value):

    if value is None:
        return True

    if isinstance(value, float):
        if pd.isna(value):
            return True

    value = str(value).strip()

    return value == ""


##############################################################
# SAFE CELL ACCESS
##############################################################

def get_value(row, column):

    if column not in row.index:

        return None

    value = row[column]

    if is_empty(value):

        return None

    return str(value).strip()

##############################################################
# COLUMN CATEGORIES
##############################################################

FORMULATION_COLUMNS = {
    "formulation_id",
    "sample", "samples",
    "film", "films",
    "code", "group", "treatment", "formulation",
    "compound",
}

SKIP_WIDE_COLUMNS = {
    "assay", "sig", "compound", "formulation_id", "formulation id", "property",
}

def _should_skip_wide_column(col) -> bool:
    low = clean_text(col)
    if low.startswith("sig"):
        return True
    if low in SKIP_WIDE_COLUMNS:
        return True
    if "assay" in low and "extract" not in low:
        return True
    return False

COMPOSITION_COLUMNS = {

    "feedstock",

    "polymer_matrix",

    "plasticizer_type",

    "additives",

    "active_agent",

}

MECHANICAL_COLUMNS = {

    "tensile_strength_mpa",

    "young_modulus_mpa",

    "elongation_at_break_percent"

}

BARRIER_COLUMNS = {

    "water_vapor_permeability",

    "oxygen_permeability"

}

PHYSICAL_COLUMNS = {

    "film_thickness_mm",

    "water_solubility_percent",

    "moisture_content_percent",

    "opacity",

    "contact_angle"

}


##############################################################
# DETECT FORMULATION COLUMN
##############################################################

COMPOSITION_FIELDS = {"feedstock", "polymer_matrix", "plasticizer_type", "additives", "active_agent"}


def _blank(value):
    return value is None or (isinstance(value, str) and value.strip() == "")


def _fmt_num(num):
    """Affichage propre d'un nombre (2.0 -> '2', 2.5 -> '2.5')."""
    try:
        if float(num) == int(num):
            return str(int(num))
    except (TypeError, ValueError):
        pass
    return str(num)


def _append_additive(record, name, amount_text):
    """Ajoute un ingrédient (avec sa quantité) au champ texte additives, sans doublon."""
    name = clean_text(name) if name else ""
    amount_text = str(amount_text).strip() if amount_text not in (None, "") else ""
    entry = f"{name} {amount_text}".strip() if name else amount_text
    if not entry:
        return
    existing = record.get("additives")
    if _blank(existing):
        record["additives"] = entry
    elif entry.lower() not in str(existing).lower():
        record["additives"] = f"{existing}; {entry}"


def route_composition(record, field, ingredient, unit, value):
    """
    Route une valeur de colonne de composition vers le bon champ, en distinguant
    le TYPE d'ingrédient (texte) de la QUANTITÉ (numérique) et en captant l'unité.

    Remplit les champs existants du schéma :
      - plasticizer_type / plasticizer_variation / plasticizer_raw_value / _raw_unit / _percent_normalized
      - feedstock / feedstock_variation / feedstock_raw_value / _raw_unit / _percent_normalized
      - polymer_matrix / polymer_matrix_percent
      - additives (catch-all pour ZnO, extraits, huiles essentielles, nanoparticules...)
    """
    num = parse_number(value)
    raw = str(value).strip()

    if field == "plasticizer_type":
        if num is not None:
            if _blank(record.get("plasticizer_type")) and ingredient and parse_number(ingredient) is None:
                name, _, unit_from_name = split_constituent_label(ingredient)
                record["plasticizer_type"] = clean_text(name or ingredient)
                if unit_from_name and _blank(record.get("plasticizer_raw_unit")):
                    record["plasticizer_raw_unit"] = unit_from_name
            record["plasticizer_variation"] = raw
            record["plasticizer_raw_value"] = num
            if unit:
                record["plasticizer_raw_unit"] = unit
            if unit == "%":
                record["plasticizer_percent_normalized"] = num
        else:
            name, parsed_num, parsed_unit = split_constituent_label(value)
            record["plasticizer_type"] = clean_text(name or value)
            if parsed_num is not None and _blank(record.get("plasticizer_raw_value")):
                record["plasticizer_raw_value"] = parsed_num
            if parsed_unit and _blank(record.get("plasticizer_raw_unit")):
                record["plasticizer_raw_unit"] = parsed_unit
        return True

    if field == "feedstock":
        if num is not None:
            if _blank(record.get("feedstock")) and ingredient and parse_number(ingredient) is None:
                name, _, unit_from_name = split_constituent_label(ingredient)
                record["feedstock"] = clean_text(name or ingredient)
                if unit_from_name and _blank(record.get("feedstock_raw_unit")):
                    record["feedstock_raw_unit"] = unit_from_name
            record["feedstock_variation"] = raw
            record["feedstock_raw_value"] = num
            if unit:
                record["feedstock_raw_unit"] = unit
            if unit == "%":
                record["feedstock_percent_normalized"] = num
        else:
            name, parsed_num, parsed_unit = split_constituent_label(value)
            record["feedstock"] = clean_text(name or value)
            if parsed_num is not None and _blank(record.get("feedstock_raw_value")):
                record["feedstock_raw_value"] = parsed_num
            if parsed_unit and _blank(record.get("feedstock_raw_unit")):
                record["feedstock_raw_unit"] = parsed_unit
        return True

    if field == "polymer_matrix":
        if num is not None:
            record["polymer_matrix_percent"] = num
            if _blank(record.get("polymer_matrix")) and ingredient and parse_number(ingredient) is None:
                record["polymer_matrix"] = clean_text(ingredient)
        else:
            record["polymer_matrix"] = clean_text(value)
        return True

    if field == "additives":
        if num is not None:
            amount = f"{_fmt_num(num)}{unit}" if unit else _fmt_num(num)
            name = ingredient or "additive"
            _append_additive(record, name, amount)
            # Promote to active_agent when the header looks bioactive
            if _blank(record.get("active_agent")) and ingredient:
                record["active_agent"] = clean_text(ingredient)
            if _blank(record.get("active_agent_raw_value")):
                record["active_agent_raw_value"] = num
                if unit:
                    record["active_agent_raw_unit"] = unit
                if unit == "%":
                    record["active_agent_percent_normalized"] = num
                record["active_agent_variation"] = raw
        else:
            name, parsed_num, parsed_unit = split_constituent_label(value)
            _append_additive(record, name, None if parsed_num is None else f"{_fmt_num(parsed_num)}{parsed_unit or ''}")
            if name and _blank(record.get("active_agent")):
                record["active_agent"] = clean_text(name)
            if parsed_num is not None and _blank(record.get("active_agent_raw_value")):
                record["active_agent_raw_value"] = parsed_num
                if parsed_unit:
                    record["active_agent_raw_unit"] = parsed_unit
        return True

    if field == "active_agent":
        if num is not None:
            if _blank(record.get("active_agent")) and ingredient and parse_number(ingredient) is None:
                name, _, _ = split_constituent_label(ingredient)
                record["active_agent"] = clean_text(name or ingredient)
            record["active_agent_variation"] = raw
            record["active_agent_raw_value"] = num
            if unit:
                record["active_agent_raw_unit"] = unit
            if unit == "%":
                record["active_agent_percent_normalized"] = num
            amount = f"{_fmt_num(num)}{unit}" if unit else _fmt_num(num)
            _append_additive(record, record.get("active_agent") or ingredient or "active agent", amount)
        else:
            name, parsed_num, parsed_unit = split_constituent_label(value)
            record["active_agent"] = clean_text(name or value)
            if parsed_num is not None:
                record["active_agent_raw_value"] = parsed_num
            if parsed_unit:
                record["active_agent_raw_unit"] = parsed_unit
            _append_additive(record, record["active_agent"], None)
        return True

    return False


def assign_field(record, col_name, value):
    """Map a column header to a record field, unit/quantity aware."""
    field = detect_column(col_name)
    unit = extract_header_unit(col_name)
    ingredient = ingredient_name_from_header(col_name)

    if field in COMPOSITION_FIELDS:
        return route_composition(record, field, ingredient, unit, value)

    if field not in record:
        # Ingrédient inconnu du schéma mais avec unité + quantité -> additif
        num = parse_number(value)
        if num is not None and unit and ingredient and parse_number(ingredient) is None:
            _append_additive(record, ingredient, f"{_fmt_num(num)}{unit}")
            return True
        return False

    if field in STR_FIELDS:
        record[field] = clean_text(value)
        return True

    num = parse_number(value)
    if num is not None:
        record[field] = num
        if field == "water_vapor_permeability":
            hint = water_vapor_label_hint(col_name)
            if hint:
                record["_water_vapor_label_hint"] = hint
        # Also store raw value/unit for measurable properties when header has a unit.
        for base, spec in PROPERTY_SPECS.items():
            if spec["std_field"] == field:
                raw_v = f"{base}_raw_value"
                raw_u = f"{base}_raw_unit"
                if _blank(record.get(raw_v)):
                    record[raw_v] = num
                if unit and _blank(record.get(raw_u)):
                    record[raw_u] = unit
                break
        # Inclusion-time aliases mapped via detect_column
        if field == "active_agent_inclusion_time_h":
            if _blank(record.get("active_agent_inclusion_time_raw_value")):
                record["active_agent_inclusion_time_raw_value"] = num
            if unit and _blank(record.get("active_agent_inclusion_time_raw_unit")):
                record["active_agent_inclusion_time_raw_unit"] = unit
        return True
    return False


def infer_index_column(df):
    """Use the first column as formulation_id when it contains text identifiers."""
    if df.empty or len(df.columns) == 0:
        return None

    first = df.columns[0]
    low = clean_text(first)

    if low in FORMULATION_COLUMNS or low in {"formulation id", "column 0", "column_0"}:
        return first

    texts = []
    for _, row in df.iterrows():
        val = get_value(row, first)
        if val:
            texts.append(val)

    if not texts:
        return None

    non_numeric = 0
    for text in texts:
        stripped = str(text).strip()
        if parse_number(stripped) is None or re.search(r"[a-zA-Z]", stripped):
            non_numeric += 1

    if non_numeric >= max(1, len(texts) * 0.4):
        return first

    return None


def detect_formulation_column(df):
    """
    Recherche automatiquement la colonne contenant
    les identifiants des formulations.
    """
    for col in df.columns:
        low = clean_text(col)
        if low in FORMULATION_COLUMNS or low == "formulation id":
            return col

    for col in df.columns:
        low = clean_text(col)
        for word in FORMULATION_COLUMNS:
            if word in low:
                return col

    return infer_index_column(df)


def infer_composition_from_header(record, header):
    """Infer feedstock / matrix from a wide-table column header."""
    h = clean_text(header)
    if "lemon" in h and "extract" in h:
        record["feedstock"] = "lemon extract"
    elif "tomato" in h and "extract" in h:
        record["feedstock"] = "tomato extract"
    if re.search(r"\bgp\b", h) or h.endswith(" gp"):
        record["polymer_matrix"] = record.get("polymer_matrix") or "gelatin"
    if "pla" in h:
        record["polymer_matrix"] = "PLA"
    if "ldpe" in h:
        existing = record.get("additives")
        record["additives"] = f"{existing}; LDPE" if existing else "LDPE"


def is_wide_formulation_table(df):
    """
    Detect tables where each column (except the first) is a formulation
    (e.g. 'lemon extract.gp' | 'tomato extract.gp' | 'control').

    Heuristique basée sur les EN-TÊTES D'ORIGINE : dans un tableau wide, les
    colonnes de données ne correspondent PAS à des champs du schéma (ce sont des
    noms de formulations). Dans un tableau de composition horizontal classique,
    au contraire, les colonnes correspondent à des ingrédients/propriétés connus.
    """
    prepared = _prepare_headers(df)
    if len(prepared.columns) < 3:
        return False

    schema_fields = empty_record()
    known = 0
    unknown = 0
    for col in prepared.columns[1:]:
        if _should_skip_wide_column(col):
            continue
        field = detect_column(col)
        if field in schema_fields:
            known += 1
        else:
            unknown += 1

    return unknown >= 2 and unknown >= known


##############################################################
# DETECT TABLE TYPE
##############################################################

_PROPERTY_FIELDS_FOR_VERTICAL = {
    "tensile_strength_mpa", "young_modulus_mpa", "elongation_at_break_percent",
    "water_vapor_permeability", "oxygen_permeability", "uv_transmittance_percent",
    "contact_angle_deg", "water_solubility_percent", "moisture_content_percent",
    "opacity", "film_thickness_mm", "DPPH", "ABTS", "FRAP", "TPC", "TFC",
    "biodegradation_percent",
}


def looks_like_vertical(df):
    """
    Vrai tableau vertical (Parameter | Unit | Value) : la 1re colonne contient
    des NOMS DE PROPRIÉTÉS (tensile strength, elongation, WVP...), pas des
    identifiants de formulation. À distinguer d'un tableau de formulation à 2-3
    colonnes (Sample | ingrédient | propriété).
    """
    if df.shape[1] > 3:
        return False

    prepared = _prepare_headers(df)
    if prepared.empty or len(prepared.columns) == 0:
        return False

    first = prepared.columns[0]
    prop_hits = 0
    total = 0
    for _, row in prepared.iterrows():
        val = get_value(row, first)
        if not val:
            continue
        total += 1
        if detect_column(val) in _PROPERTY_FIELDS_FOR_VERTICAL:
            prop_hits += 1

    return total > 0 and prop_hits >= max(1, total * 0.5)


def detect_table_type(df):
    """
    Détermine automatiquement le type du tableau.
    """

    cols = set(df.columns)

    mech = len(cols & MECHANICAL_COLUMNS)

    barrier = len(cols & BARRIER_COLUMNS)

    physical = len(cols & PHYSICAL_COLUMNS)

    composition = len(cols & COMPOSITION_COLUMNS)

    scores = {

        "composition": composition,

        "mechanical": mech,

        "barrier": barrier,

        "physical": physical

    }

    best = max(scores, key=scores.get)

    if scores[best] == 0:

        return "unknown"

    return best


##############################################################
# NORMALIZE TABLE
##############################################################

def prepare_dataframe(df):
    """
    Nettoyage complet avant parsing.
    """

    df = normalize_columns(df)

    df.columns = [

        clean_text(c)

        for c in df.columns

    ]

    df = df.fillna("")

    return df
##############################################################
# PARTIE 3 — DATAFRAME → RECORDS (CORE ENGINE)
##############################################################

def _prepare_headers(df):
    """
    Corrige les en-têtes vides (Docling) et rend les noms de colonnes uniques,
    SANS remplacer les en-têtes par les noms de champs détectés : on garde ainsi
    le libellé d'origine (ex: 'Glycerol (%)') pour extraire l'unité et l'ingrédient.
    """
    df = df.copy()
    seen = {}
    new_cols = []
    for i, col in enumerate(df.columns):
        fixed = _fix_empty_header(col, i)
        if fixed in seen:
            seen[fixed] += 1
            fixed = f"{fixed}__{seen[fixed]}"
        else:
            seen[fixed] = 0
        new_cols.append(fixed)
    df.columns = new_cols
    df = df.fillna("")
    return df


def dataframe_to_records(df):
    """
    Convertit un DataFrame scientifique en liste de formulations structurées.

    - détecte formulation_id
    - extrait propriétés mécaniques / physiques / barrières
    - capte les variations de composition (quantités d'ingrédients + unités)
      dans les champs existants (feedstock_*, plasticizer_*, additives...)
    - propage les valeurs de composition d'une ligne à l'autre
    """

    df = _prepare_headers(df)

    formulation_col = detect_formulation_column(df)

    if formulation_col is None:
        print("⚠️ Aucune colonne formulation détectée")
        return []

    print(f"  -> Formulation column : {formulation_col}")

    records = []

    # mémoire pour propagation verticale (composition partagée entre lignes)
    current = {
        "feedstock": None,
        "polymer_matrix": None,
        "plasticizer_type": None,
        "additives": None,
    }

    for _, row in df.iterrows():

        fid = get_value(row, formulation_col)

        if fid is None:
            continue

        record = empty_record()
        record["formulation_id"] = clean_text(fid)

        for col in df.columns:

            if col == formulation_col:
                continue

            value = get_value(row, col)

            if value is None:
                continue

            # assign_field est conscient de l'unité et de la distinction
            # type/quantité (voir route_composition).
            assign_field(record, col, value)

        # propagation verticale : réutilise la dernière composition connue
        for key in current:
            if not _blank(record.get(key)):
                current[key] = record[key]
            elif current[key] is not None:
                record[key] = current[key]

        records.append(record)

    return records


def parse_wide_formulation_table(df):
    """
    Parse wide tables where each column represents a formulation
    (e.g. lemon extract.gp | lemon extract.pla | tomato extract.gp).
    """
    df = _prepare_headers(df)
    if df.empty or len(df.columns) < 2:
        return []

    prop_col = df.columns[0]
    records = []

    for fcol in df.columns[1:]:
        if _should_skip_wide_column(fcol):
            continue

        record = empty_record()
        record["formulation_id"] = clean_text(fcol)
        infer_composition_from_header(record, fcol)

        for _, row in df.iterrows():
            prop_name = get_value(row, prop_col)
            val = get_value(row, fcol)
            if val is None:
                continue
            if prop_name:
                assign_field(record, prop_name, val)
            assign_field(record, fcol, val)

        if record.get("formulation_id"):
            records.append(record)

    return records


def parse_single_row_table(df):
    """Parse small tables where each row may hold property values without a clear sample column."""
    df = _prepare_headers(df)
    records = []

    formulation_col = detect_formulation_column(df)

    for idx, row in df.iterrows():
        record = empty_record()
        if formulation_col:
            record["formulation_id"] = get_value(row, formulation_col) or f"F{idx + 1}"
        else:
            record["formulation_id"] = f"F{idx + 1}"

        filled = False
        for col in df.columns:
            if col == formulation_col:
                continue
            val = get_value(row, col)
            if val and assign_field(record, col, val):
                filled = True

        if filled:
            records.append(record)

    return records


# =========================================================
# PARTIE 4 : PARSING SIMPLIFIÉ (fallback Docling brut)
# Utilisé quand la Partie 3 ne produit aucun record.
# =========================================================

def dataframe_to_records_docling(df):
    """
    Fallback parser : keyword matching sur les noms de colonnes Docling bruts.
    Utilisé uniquement si dataframe_to_records (Partie 3) ne trouve aucun record.
    """

    df = _prepare_headers(df)
    records = []

    formulation_col = detect_formulation_column(df)

    for idx, row in df.iterrows():
        record = empty_record()

        if formulation_col:
            val = row.get(formulation_col)
            if pd.notna(val):
                record["formulation_id"] = clean_text(val)

        if record["formulation_id"] is None:
            for col in df.columns:
                low = clean_text(col)
                if any(k in low for k in ("sample", "film", "code", "compound", "formulation")):
                    val = row[col]
                    if pd.notna(val):
                        record["formulation_id"] = clean_text(val)
                        break

        if record["formulation_id"] is None:
            record["formulation_id"] = f"F{idx + 1}"

        for col in df.columns:
            val = row[col]
            if pd.isna(val) or is_empty(val):
                continue
            assign_field(record, col, val)
            infer_composition_from_header(record, col)

        if record["formulation_id"] is not None:
            records.append(record)

    return records

# =========================================================
# PARTIE 5 : ULTRA PARSER V2 (ROBUSTE SCIENTIFIQUE)
# =========================================================

def convert_vertical_table(df):
    """
    Gère les tables du type :

    parameters | units | values
    tensile strength | MPa | 12.5
    elongation | % | 30

    => transforme en record unique intelligent
    """

    record = empty_record()

    for _, row in df.iterrows():

        param = clean_text(row.iloc[0]) if len(row) > 0 else ""
        value = row.iloc[-1] if len(row) > 0 else None
        
        if pd.isna(value):
            continue

        param_low = param.lower()

        # -------------------------
        # Mechanical
        # -------------------------
        if "tensile" in param_low:
            record["tensile_strength_mpa"] = parse_number(value)

        elif "young" in param_low or "modulus" in param_low:
            record["young_modulus_mpa"] = parse_number(value)

        elif "elongation" in param_low or "eab" in param_low:
            record["elongation_at_break_percent"] = parse_number(value)

        # -------------------------
        # Barrier
        # -------------------------
        elif (
            "wvp" in param_low
            or "wvtr" in param_low
            or "water vapor" in param_low
            or "water vapour" in param_low
        ):
            record["water_vapor_permeability"] = parse_number(value)
            hint = water_vapor_label_hint(param)
            if hint:
                record["_water_vapor_label_hint"] = hint

        elif "oxygen" in param_low:
            record["oxygen_permeability"] = parse_number(value)

        elif "solubility" in param_low:
            record["water_solubility_percent"] = parse_number(value)

        elif "thickness" in param_low:
            record["film_thickness_mm"] = parse_number(value)

    return [record]


def _is_missing(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _record_signature(record):
    """Build a stable key to merge rows coming from different parsed tables."""
    formulation_id = record.get("formulation_id")
    if not _is_missing(formulation_id):
        return ("formulation_id", str(formulation_id).strip().lower())

    signature_fields = [
        "feedstock",
        "feedstock_variation",
        "polymer_matrix",
        "plasticizer_type",
        "plasticizer_raw_value",
        "plasticizer_raw_unit",
        "additives",
    ]
    values = []
    for field in signature_fields:
        value = record.get(field)
        values.append("" if _is_missing(value) else str(value).strip().lower())
    return ("composition", tuple(values))


def _merge_two_records(base, incoming):
    merged = dict(base)
    for key, value in incoming.items():
        if _is_missing(value):
            continue
        if key not in merged or _is_missing(merged.get(key)):
            merged[key] = value
        elif key == "additives" and str(value) not in str(merged[key]):
            merged[key] = f"{merged[key]}; {value}"
    return merged


def merge_records(records):
    """
    Merge partial records extracted from multiple tables.

    Priority rule: keep the first non-null value and fill missing fields from
    later tables. This avoids overwriting high-confidence table values while
    still combining composition, processing and property tables.
    """
    merged_by_key = {}
    order = []

    for record in records:
        if not record:
            continue
        key = _record_signature(record)
        if key not in merged_by_key:
            merged_by_key[key] = dict(record)
            order.append(key)
        else:
            merged_by_key[key] = _merge_two_records(merged_by_key[key], record)

    return [merged_by_key[key] for key in order]


def _unwrap_table(item):
    """Return (dataframe, source_page) from a DataFrame or optional metadata wrapper."""
    if isinstance(item, pd.DataFrame):
        page = item.attrs.get("source_page") if getattr(item, "attrs", None) else None
        return item, page
    if isinstance(item, dict):
        df = item.get("dataframe") or item.get("df")
        page = item.get("source_page") or item.get("page")
        return df, page
    return item, None


def _attach_table_provenance(record, table_index, page=None):
    record.setdefault("value_source", "table")
    record.setdefault("source_table_or_figure", f"Table {table_index + 1}")
    if page is not None:
        record.setdefault("source_page", page)


def _finalize_table_record(record):
    enrich_record_units_and_names(record)
    enrich_record(record, provenance={
        "value_source": record.get("value_source"),
        "source_table_or_figure": record.get("source_table_or_figure"),
        "source_page": record.get("source_page"),
    })
    return record


def parse_tables(dataframes):

    all_records = []

    for i, item in enumerate(dataframes):

        print(f"\nTable {i+1}")

        try:

            df, page = _unwrap_table(item)

            if df is None or df.empty:
                continue

            records = []

            if looks_like_vertical(df):
                print("  [Partie 5] Vertical parser")
                records = convert_vertical_table(df)
            elif is_wide_formulation_table(df):
                print("  [Wide] Column-as-formulation parser")
                records = parse_wide_formulation_table(df)
            else:
                print("  [Partie 3] Horizontal parser with propagation")
                records = dataframe_to_records(df)

            if not records:
                print("  [Partie 4] Fallback Docling keyword parser")
                records = dataframe_to_records_docling(df)

            if not records:
                print("  [Wide fallback] Column-as-formulation parser")
                records = parse_wide_formulation_table(df)

            if not records and len(df) <= 5:
                print("  [Single-row] Property row parser")
                records = parse_single_row_table(df)

            for record in records:
                _attach_table_provenance(record, i, page)

            all_records.extend(records)

        except Exception as e:

            import traceback

            traceback.print_exc()

            raise

    final = merge_records(all_records)
    return [_finalize_table_record(r) for r in final]