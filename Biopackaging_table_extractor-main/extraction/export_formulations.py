"""
Export formulations from incremental progress JSONL -> CSV (+ JSON).
Instant: does NOT load BGE / Docling / agentfusion.

Examples:
  python export_formulations.py --jsonl ../output/_incremental/progress_fusion_meta_llama-3_1-70b-instruct.jsonl
  python export_formulations.py --model llama-70b
  python test_extraction_agent.py --export --model llama-70b
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
OUTPUT_DIR = _ROOT / "output"
INCREMENTAL_DIR = OUTPUT_DIR / "_incremental"

MODEL_ALIASES = {
    "llama-70b": "meta/llama-3.1-70b-instruct",
    "qwen-80b": "qwen/qwen3-next-80b-a3b-instruct",
    "qwen-122b": "qwen/qwen3.5-122b-a10b",
}

# Preferred column order (matches agentfusion schema)
PREFERRED_FIELDS = [
    "article_id", "pdf_name", "extraction_status",
    "article_title", "year", "doi",
    "formulation_id", "is_control",
    "feedstock", "feedstock_variation", "feedstock_raw_value",
    "feedstock_raw_unit", "feedstock_percent_normalized",
    "polymer_matrix", "polymer_matrix_percent",
    "plasticizer_type", "plasticizer_variation", "plasticizer_raw_value",
    "plasticizer_raw_unit", "plasticizer_percent_normalized",
    "additives",
    "constituent_role", "constituent_roles_present",
    "active_agent", "active_agent_variation",
    "active_agent_raw_value", "active_agent_raw_unit",
    "active_agent_percent_normalized",
    "active_agent_inclusion_time_h",
    "active_agent_inclusion_time_raw_value",
    "active_agent_inclusion_time_raw_unit",
    "active_agent_inclusion_time_std_unit",
    "biopolymer_percent",
    "cellulose_percent", "hemicellulose_percent", "lignin_percent",
    "protein_percent", "lipid_percent",
    "film_formation_method",
    "drying_temperature_c", "drying_temperature_raw_value",
    "drying_temperature_raw_unit", "drying_temperature_std_unit",
    "drying_time_h", "drying_time_raw_value", "drying_time_raw_unit", "drying_time_std_unit",
    "pH", "pH_raw_value", "pH_raw_unit", "pH_std_unit",
    "conditioning_relative_humidity_percent",
    "conditioning_relative_humidity_raw_value",
    "conditioning_relative_humidity_raw_unit",
    "conditioning_relative_humidity_std_unit",
    "measurement_temperature_c", "measurement_temperature_raw_value",
    "measurement_temperature_raw_unit", "measurement_temperature_std_unit",
    "measurement_humidity_percent", "measurement_humidity_raw_value",
    "measurement_humidity_raw_unit", "measurement_humidity_std_unit",
    "film_thickness_mm", "film_thickness_raw_value",
    "film_thickness_raw_unit", "film_thickness_std_unit",
    "film_thickness_mm_std", "film_thickness_mm_n",
    "film_thickness_mm_source_page", "film_thickness_mm_source_table_or_figure", "film_thickness_mm_value_source",
    "tensile_strength_mpa", "tensile_strength_raw_value",
    "tensile_strength_raw_unit", "tensile_strength_std_unit",
    "tensile_strength_mpa_std", "tensile_strength_mpa_n",
    "tensile_strength_mpa_source_page", "tensile_strength_mpa_source_table_or_figure", "tensile_strength_mpa_value_source",
    "young_modulus_mpa", "young_modulus_raw_value",
    "young_modulus_raw_unit", "young_modulus_std_unit",
    "young_modulus_mpa_std", "young_modulus_mpa_n",
    "young_modulus_mpa_source_page", "young_modulus_mpa_source_table_or_figure", "young_modulus_mpa_value_source",
    "elongation_at_break_percent", "elongation_at_break_raw_value",
    "elongation_at_break_raw_unit", "elongation_at_break_std_unit",
    "elongation_at_break_percent_std", "elongation_at_break_percent_n",
    "elongation_at_break_percent_source_page", "elongation_at_break_percent_source_table_or_figure", "elongation_at_break_percent_value_source",
    "water_vapor_permeability", "water_vapor_permeability_raw_value",
    "water_vapor_permeability_raw_unit", "water_vapor_permeability_std_unit",
    "water_vapor_permeability_std", "water_vapor_permeability_n",
    "water_vapor_metric",
    "water_vapor_permeability_source_page", "water_vapor_permeability_source_table_or_figure", "water_vapor_permeability_value_source",
    "oxygen_permeability", "oxygen_permeability_raw_value",
    "oxygen_permeability_raw_unit", "oxygen_permeability_std_unit",
    "oxygen_metric",
    "uv_transmittance_percent", "uv_transmittance_raw_value",
    "uv_transmittance_raw_unit", "uv_transmittance_std_unit",
    "contact_angle_deg", "contact_angle_raw_value",
    "contact_angle_raw_unit", "contact_angle_std_unit",
    "water_solubility_percent", "water_solubility_raw_value",
    "water_solubility_raw_unit", "water_solubility_std_unit",
    "antimicrobian_activity",
    "moisture_content_percent", "moisture_content_raw_value",
    "moisture_content_raw_unit", "moisture_content_std_unit",
    "moisture_content_reference",
    "biodegradation_percent", "biodegradation_raw_value",
    "biodegradation_raw_unit", "biodegradation_std_unit",
    "DPPH", "DPPH_raw_value", "DPPH_raw_unit", "DPPH_std_unit",
    "ABTS", "ABTS_raw_value", "ABTS_raw_unit", "ABTS_std_unit",
    "FRAP", "FRAP_raw_value", "FRAP_raw_unit", "FRAP_std_unit",
    "TPC", "TPC_raw_value", "TPC_raw_unit", "TPC_std_unit",
    "TFC", "TFC_raw_value", "TFC_raw_unit", "TFC_std_unit",
    "opacity", "opacity_raw_value", "opacity_raw_unit", "opacity_std_unit",
    "binding_energy_kcal_mol",
    "source_page", "source_table_or_figure", "value_source",
    "unit_system_verified",
    "validation_status",
]


def model_suffix(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model)


def resolve_jsonl_path(jsonl: str | None, model: str | None) -> Path:
    if jsonl:
        path = Path(jsonl)
        if not path.is_absolute():
            path = (_ROOT / path).resolve()
        return path

    resolved = MODEL_ALIASES.get(model or "llama-70b", model or "llama-70b")
    return INCREMENTAL_DIR / f"progress_fusion_{model_suffix(resolved)}.jsonl"


def load_records_from_jsonl(jsonl_path: Path) -> tuple[list[str], list[dict]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {jsonl_path}")

    pdfs: list[str] = []
    records: list[dict] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            pdf_name = entry.get("pdf_name")
            if pdf_name:
                pdfs.append(pdf_name)

            status = entry.get("status", "ok")
            for rec in entry.get("records", []):
                row = dict(rec)
                row.setdefault("pdf_name", pdf_name)
                row.setdefault("extraction_status", status)
                records.append(row)

    return pdfs, records


def build_fieldnames(records: list[dict]) -> list[str]:
    seen = set()
    fields: list[str] = []
    for name in PREFERRED_FIELDS:
        if any(name in r for r in records):
            fields.append(name)
            seen.add(name)
    for rec in records:
        for key in rec:
            if key.endswith("_confidence") or key in seen:
                continue
            fields.append(key)
            seen.add(key)
    return fields


def export_jsonl_to_csv(jsonl_path: Path, output_dir: Path | None = None) -> dict:
    pdfs, records = load_records_from_jsonl(jsonl_path)

    out_dir = output_dir or OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = jsonl_path.stem.replace("progress_fusion_", "")
    csv_path = out_dir / f"formulations_from_progress_{stem}.csv"
    json_path = out_dir / f"formulations_from_progress_{stem}.json"

    if records:
        fieldnames = build_fieldnames(records)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            f.write("pdf_name,extraction_status,message\n")
            for pdf in pdfs:
                f.write(f"{pdf},processed,no formulations yet\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Source JSONL   : {jsonl_path}")
    print(f"PDFs vus       : {len(pdfs)}")
    print(f"Formulations   : {len(records)} ligne(s)")
    print(f"CSV exporte    : {csv_path}")
    print(f"JSON exporte   : {json_path}")

    return {
        "jsonl_path": str(jsonl_path),
        "n_records": len(records),
        "n_pdfs": len(pdfs),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convertir progress_fusion_*.jsonl en CSV (rapide, sans relancer l'extraction)",
    )
    parser.add_argument(
        "--jsonl",
        default=None,
        help="Chemin vers progress_fusion_*.jsonl",
    )
    parser.add_argument(
        "--model",
        default="llama-70b",
        help="Alias modele si --jsonl non fourni (default: llama-70b)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Dossier de sortie (default: output/)",
    )
    args = parser.parse_args()

    jsonl_path = resolve_jsonl_path(args.jsonl, args.model)
    out_dir = Path(args.output_dir) if args.output_dir else None
    result = export_jsonl_to_csv(jsonl_path, out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
