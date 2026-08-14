"""
column_detector.py

Détection intelligente des colonnes des tableaux scientifiques.
"""

import re

###############################################################
# Synonymes
###############################################################
COLUMN_PATTERNS = {

    # ==========================================================
    # FORMULATION
    # ==========================================================

    "formulation_id": [
        "sample", "samples", "film", "films", "film code",
        "code", "group", "treatment", "formulation",
        "run", "id", "specimen", "formula", "compound"
    ],

    "is_control": [
        "control", "ctrl", "blank", "reference"
    ],

    "feedstock": [
        "feedstock", "source", "raw material",
        "starch", "cassava", "corn", "maize",
        "potato", "rice", "banana", "pea",
        "seaweed", "alginate", "cellulose",
        "gelatin", "protein", "chitosan",
        "agar", "pectin"
    ],

    "feedstock_variation": [
        "feedstock variation",
        "source variation",
        "variety",
        "cultivar"
    ],

    "feedstock_raw_value": [
        "feedstock amount",
        "feedstock content",
        "feedstock concentration"
    ],

    "feedstock_raw_unit": [
        "feedstock unit"
    ],

    "feedstock_percent_normalized": [
        "feedstock %",
        "feedstock wt%",
        "feedstock weight percent"
    ],

    "polymer_matrix": [
        "polymer matrix",
        "matrix",
        "matrix polymer",
        "matrix material"
    ],

    "polymer_matrix_percent": [
        "matrix %",
        "polymer matrix %",
        "matrix wt%"
    ],

    "plasticizer_type": [
        "plasticizer",
        "plasticiser",
        "glycerol",
        "glycerin",
        "glycerine",
        "sorbitol",
        "peg",
        "polyethylene glycol",
        "xylitol",
        "ethylene glycol"
    ],

    "plasticizer_variation": [
        "plasticizer variation"
    ],

    "plasticizer_raw_value": [
        "plasticizer amount",
        "plasticizer concentration",
        "plasticizer content"
    ],

    "plasticizer_raw_unit": [
        "plasticizer unit"
    ],

    "plasticizer_percent_normalized": [
        "plasticizer %",
        "plasticizer wt%",
        "glycerol %",
        "peg %"
    ],

    "additives": [
        "additive",
        "additives",
        "filler",
        "reinforcement",
        "cnf",
        "cnc",
        "nanocellulose",
        "nanofiber",
        "nanoclay",
        "clay",
        "zno",
        "tio2",
        "agnps",
        "essential oil",
        "eo",
        "teo",
        "ceo",
        "extract",
        "plant extract",
        "fiber",
        "fibre",
        "surfactant",
        "crosslinker",
        "cross-linking",
        "nanoparticle",
        "active compound",
        "active agent",
    ],

    "active_agent": [
        "active agent",
        "active compound",
        "bioactive",
        "essential oil",
        "eo concentration",
        "plant extract",
        "antimicrobial agent",
        "nanoparticle",
    ],

    "active_agent_raw_value": [
        "eo %",
        "essential oil %",
        "extract %",
        "active agent %",
        "incorporation rate",
        "additive %",
    ],

    "active_agent_inclusion_time_h": [
        "inclusion time",
        "incorporation time",
        "mixing time",
        "stirring time",
        "homogenization time",
        "dispersion time",
        "sonication time",
        "after addition",
        "stirred for",
    ],

    "biopolymer_percent": [
        "biopolymer %",
        "polymer %",
        "biopolymer content"
    ],

    # ==========================================================
    # CHEMICAL COMPOSITION
    # ==========================================================

    "cellulose_percent": [
        "cellulose"
    ],

    "hemicellulose_percent": [
        "hemicellulose"
    ],

    "lignin_percent": [
        "lignin"
    ],

    "protein_percent": [
        "protein"
    ],

    "lipid_percent": [
        "lipid",
        "fat"
    ],

    # ==========================================================
    # PROCESSING CONDITIONS
    # ==========================================================

    "film_formation_method": [
        "casting",
        "solution casting",
        "extrusion",
        "compression molding",
        "blow molding",
        "film formation"
    ],

    "drying_temperature_c": [
        "drying temperature",
        "dry temperature",
        "drying temp"
    ],

    "drying_time_h": [
        "drying time",
        "dry time"
    ],

    "pH": [
        "ph"
    ],

    "conditioning_relative_humidity_percent": [
        "conditioning rh",
        "conditioning humidity",
        "relative humidity"
    ],

    "measurement_temperature_c": [
        "measurement temperature",
        "testing temperature",
        "t g",
        "tg",
        "t cold",
        "t m",
    ],

    "measurement_humidity_percent": [
        "measurement humidity",
        "testing humidity"
    ],

    "film_thickness_mm": [
        "film thickness",
        "thickness"
    ],

    # ==========================================================
    # MECHANICAL
    # ==========================================================

    "tensile_strength_mpa": [
        "ts",
        "tensile strength",
        "tensile",
        "tensile stress",
        "stress at break",
        "maximum stress",
        "ultimate tensile strength",
        "uts",
        "breaking strength",
        "break strength",
        "tensile strength mpa",
        "tensile strength (mpa)",
        "σb",
        "sigma b",
    ],

    "young_modulus_mpa": [
        "young modulus",
        "young's modulus",
        "youngs modulus",
        "elastic modulus",
        "modulus of elasticity",
        "modulus",
        "ym",
        "e modulus",
        "stiffness",
    ],

    "elongation_at_break_percent": [
        "elongation",
        "elongation at break",
        "elongation (%)",
        "% elongation",
        "percent elongation",
        "strain at break",
        "eab",
        "eb",
        "εb",
        "break elongation",
        "extension at break",
    ],

    # ==========================================================
    # BARRIER
    # ==========================================================

    "water_vapor_permeability": [
        "wvp",
        "wvtr",
        "water vapor permeability",
        "water vapour permeability",
        "water vapor transmission",
        "water vapour transmission",
        "moisture vapor permeability",
        "moisture vapour permeability",
    ],

    "oxygen_permeability": [
        "oxygen permeability",
        "oxygen transmission rate",
        "otr",
        "op"
    ],

    "uv_transmittance_percent": [
        "uv transmittance",
        "uv transmission",
        "uv blocking"
    ],

    "contact_angle_deg": [
        "contact angle"
    ],

    # ==========================================================
    # FUNCTIONAL
    # ==========================================================

    "water_solubility_percent": [
        "water solubility",
        "solubility"
    ],

    "antimicrobian_activity": [
        "antimicrobial",
        "antibacterial",
        "inhibition zone",
        "zone of inhibition",
        "inhibition diameter"
    ],

    "moisture_content_percent": [
        "moisture content",
        "moisture"
    ],

    "moisture_content_reference": [
        "initial moisture",
        "reference moisture"
    ],

    "biodegradation_percent": [
        "biodegradation",
        "biodegradation rate",
        "weight loss",
        "mass loss"
    ],

    "DPPH": [
        "dpph",
        "dpph scavenging",
        "dpph radical"
    ],

    "ABTS": [
        "abts",
        "abts scavenging",
        "teac"
    ],

    "FRAP": [
        "frap",
        "ferric reducing antioxidant power"
    ],

    "TPC": [
        "tpc",
        "total phenolic content"
    ],

    "TFC": [
        "tfc",
        "total flavonoid content"
    ],

    "opacity": [
        "opacity"
    ],

    # ==========================================================
    # SIMULATION
    # ==========================================================

    "binding_energy_kcal_mol": [
        "binding energy",
        "interaction energy",
        "adsorption energy",
        "docking score"
    ],

    # ==========================================================
    # DATA QUALITY
    # ==========================================================

    "unit_system_verified": [
        "unit verified"
    ]
}
###############################################################
# PRIORITÉ DE DÉTECTION
###############################################################

COLUMN_PRIORITY = [

    # ---------- Functional (très spécifiques)
    "DPPH",
    "ABTS",
    "FRAP",
    "TPC",
    "TFC",
    "antimicrobian_activity",
    "biodegradation_percent",
    "water_solubility_percent",
    "moisture_content_percent",
    "opacity",

    # ---------- Barrier
    "water_vapor_permeability",
    "oxygen_permeability",
    "uv_transmittance_percent",
    "contact_angle_deg",

    # ---------- Mechanical
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",

    # ---------- Processing
    "film_thickness_mm",
    "drying_temperature_c",
    "drying_time_h",
    "active_agent_inclusion_time_h",
    "measurement_temperature_c",
    "measurement_humidity_percent",
    "conditioning_relative_humidity_percent",
    "film_formation_method",
    "pH",

    # ---------- Chemical composition
    "cellulose_percent",
    "hemicellulose_percent",
    "lignin_percent",
    "protein_percent",
    "lipid_percent",

    # ---------- Formulation
    "plasticizer_type",
    "plasticizer_percent_normalized",
    "plasticizer_raw_value",
    "plasticizer_raw_unit",

    "polymer_matrix",
    "polymer_matrix_percent",

    "feedstock",
    "feedstock_variation",
    "feedstock_percent_normalized",
    "feedstock_raw_value",
    "feedstock_raw_unit",

    "biopolymer_percent",

    "active_agent",
    "active_agent_raw_value",
    "active_agent_inclusion_time_h",

    # Toujours en dernier (très générique)
    "additives",

    "formulation_id",
    "is_control",

    # ---------- Simulation
    "binding_energy_kcal_mol",

    # ---------- Quality
    "unit_system_verified",
]

###############################################################
# nettoyage
###############################################################

def clean_header(text):

    text = str(text)

    text = text.lower()

    text = text.replace("\n", " ")

    text = text.replace(".", " ")

    text = re.sub(r"\([^)]*\)", "", text)

    text = re.sub(r"[\-]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Unités de composition rencontrées dans les en-têtes (Glycerol (g), ZnO (wt%)...)
_UNIT_RE = re.compile(
    r"(?<![a-z])(wt\.?\s*%|w/w|w/v|v/v|%|mg/ml|mg/g|g/100\s*g|g/l|ppm|mg|µg|ug|kg|ml|g)(?![a-z])",
    re.IGNORECASE,
)


def extract_header_unit(header):
    """
    Extrait l'unité d'un en-tête de colonne de composition.
    Ex: 'Glycerol (g)' -> 'g' | 'ZnO (wt%)' -> '%' | 'Extract (%)' -> '%'
    Retourne None si aucune unité claire.
    """
    text = str(header)
    inside = " ".join(re.findall(r"\(([^)]*)\)", text))
    for source in (inside, text):
        if not source:
            continue
        m = _UNIT_RE.search(source)
        if m:
            unit = m.group(1).replace(" ", "").lower()
            if "%" in unit or unit in ("w/w", "w/v", "v/v"):
                return "%"
            return unit
    return None


def ingredient_name_from_header(header):
    """
    Nom lisible de l'ingrédient à partir d'un en-tête, sans la parenthèse d'unité.
    Ex: 'Glycerol (g)' -> 'Glycerol' | 'ZnO (wt%)' -> 'ZnO'
    """
    text = re.sub(r"\([^)]*\)", " ", str(header))
    text = text.replace("\n", " ").replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def water_vapor_label_hint(header: str) -> str | None:
    h = header.lower()
    if "wvtr" in h or "transmission" in h:
        return "WVTR"
    if "wvp" in h or "permeability" in h:
        return "WVP"
    return None


def detect_column(header):

    header = clean_header(header)

    if re.match(r"^compound\s+compound$", header):
        return "property"

    # Recherche selon la priorité
    for target in COLUMN_PRIORITY:

        if target not in COLUMN_PATTERNS:
            continue

        for keyword in COLUMN_PATTERNS[target]:

            keyword = clean_header(keyword)

            # Correspondance exacte
            if header == keyword:
                return target

            # Correspondance partielle (mots entiers pour éviter t g -> extract gp)
            if len(keyword) >= 4 and keyword in header:
                return target
            if len(keyword) <= 3 and re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", header):
                return target

    return header
###############################################################
# normalisation dataframe
###############################################################

def _fix_empty_header(header, index: int) -> str:
    """Docling often exports the first column with an empty or Unnamed header."""
    text = str(header).strip()
    low = text.lower()
    if text in ("", "nan", "None") or low.startswith("unnamed"):
        return "sample" if index == 0 else f"column_{index}"
    return text


def normalize_columns(df):
    cols = []
    seen = {}
    for i, c in enumerate(df.columns):
        fixed = _fix_empty_header(c, i)
        new = detect_column(fixed)
        if new in seen:
            seen[new] += 1
            new = f"{new}_{seen[new]}"
        else:
            seen[new] = 0
        cols.append(new)
    df.columns = cols
    return df