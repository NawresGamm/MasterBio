"""Extraction Agent: Adaptive RAG + Docling tables + table parser."""

from __future__ import annotations

import csv
import json
import re

from langchain_core.tools import tool

from shared.agentic_config import OUTPUT_DIR, ensure_dirs


def _model_suffix(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model)


def save_extraction_dataset(records: list, model: str) -> dict:
    """
    Always write the extraction agent export files:
      - output/dataset_extraction_agent_{model}.csv
      - output/formulations_extraction_agent_{model}.json
    """
    from agentfusion import FLAT_FIELDS

    ensure_dirs()
    suffix = _model_suffix(model)
    csv_path = OUTPUT_DIR / f"dataset_extraction_agent_{suffix}.csv"
    json_path = OUTPUT_DIR / f"formulations_extraction_agent_{suffix}.json"
    fieldnames = ["article_id"] + FLAT_FIELDS

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"[Extraction Agent] CSV  : {csv_path}  ({len(records)} ligne(s))")
    print(f"[Extraction Agent] JSON : {json_path}")

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


@tool
def extraction_agent_tool(model: str = "llama-70b", fresh: bool = False) -> str:
    """Run the PDF extraction agent and return the generated dataset path."""
    from agentfusion import AVAILABLE_MODELS, run_single_model

    ensure_dirs()
    resolved_model = AVAILABLE_MODELS.get(model, model)

    try:
        records = run_single_model(resolved_model, resume=not fresh)
    except Exception as e:
        print(f"[Extraction Agent] Erreur run_single_model : {e}")
        records = []

    export_paths = save_extraction_dataset(records, resolved_model)

    return json.dumps({
        "agent": "extraction",
        "dataset_path": export_paths["csv_path"],
        "json_path": export_paths["json_path"],
        "n_records": len(records),
        "model": resolved_model,
        "status": "ok" if records else "empty",
    }, ensure_ascii=False)
