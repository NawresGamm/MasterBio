"""Orchestrator for the LangChain agentic biopackaging pipeline.

The agents are intentionally split into separate files:
  - literature_search_agent.py: OpenAlex search, OA PDF download, catalog
  - extraction_agent.py: RAG + Docling + table_parser dataset extraction
  - prediction_agent.py: mechanical property prediction
  - xai_shap_agent.py: SHAP explainability and recommendation report

LangSmith: set LANGSMITH_API_KEY (+ optional LANGCHAIN_PROJECT) in .env
then open https://smith.langchain.com/ to inspect traces.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from langsmith import traceable

from shared.agentic_config import ensure_dirs, latest_dataset_path
from shared.langsmith_setup import configure_langsmith
from literature.literature_search_agent import literature_search_agent_tool
from extraction.extraction_agent import extraction_agent_tool
from prediction.prediction_agent import prediction_agent_tool
from xai_shap.xai_shap_agent import xai_shap_agent_tool

logger = logging.getLogger(__name__)


@traceable(name="biopackaging_agentic_pipeline", run_type="chain")
def run_agentic_pipeline(
    model: str,
    fresh: bool,
    skip_extraction: bool,
    dataset_path: Optional[str],
    skip_literature: bool = False,
    literature_only: bool = False,
    preset: str = "default",
    reset_literature_seen: bool = False,
    literature_max_results: int = 100,
) -> Dict[str, Any]:
    ensure_dirs()

    literature_result: Optional[Dict[str, Any]] = None
    if not skip_literature:
        try:
            literature_result = json.loads(literature_search_agent_tool.invoke({
                "preset_id": preset,
                "max_results": literature_max_results,
                "download_pdfs": True,
                "reset_seen": reset_literature_seen,
            }))
        except Exception as exc:
            logger.warning("Literature search failed: %s", exc)
            literature_result = {"error": str(exc), "failed": True}
        if literature_only:
            return {"literature_agent": literature_result}

    if skip_extraction:
        dataset = Path(dataset_path) if dataset_path else latest_dataset_path()
        if not dataset:
            raise RuntimeError("Aucun dataset trouve. Lance sans --skip-extraction ou passe --dataset.")
        extraction_result = {"agent": "extraction", "dataset_path": str(dataset), "skipped": True}
    else:
        extraction_result = json.loads(extraction_agent_tool.invoke({
            "model": model,
            "fresh": fresh,
        }))

    prediction_result = json.loads(prediction_agent_tool.invoke({
        "dataset_path": extraction_result["dataset_path"],
    }))

    xai_result = json.loads(xai_shap_agent_tool.invoke({
        "model_path": prediction_result["model_path"],
        "predictions_path": prediction_result["predictions_path"],
    }))

    return {
        "literature_agent": literature_result,
        "extraction_agent": extraction_result,
        "prediction_agent": prediction_result,
        "xai_shap_agent": xai_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain Agentic AI pipeline for biopackaging datasets")
    parser.add_argument("--model", default="llama-70b", help="Model alias or provider model name for extraction")
    parser.add_argument("--fresh", action="store_true", help="Reprocess PDFs from scratch")
    parser.add_argument("--skip-extraction", action="store_true", help="Use an existing dataset CSV")
    parser.add_argument("--dataset", default=None, help="Path to an existing dataset CSV")
    parser.add_argument("--skip-literature", action="store_true", help="Skip literature search and PDF acquisition")
    parser.add_argument("--literature-only", action="store_true", help="Run literature search only, then exit")
    parser.add_argument("--preset", default="default", help="Literature search preset id from query_presets.yaml")
    parser.add_argument(
        "--reset-literature-seen",
        action="store_true",
        help="Clear seen DOI memory so the next literature search can repeat earlier papers",
    )
    parser.add_argument(
        "--literature-max-results",
        type=int,
        default=100,
        help="Target number of NEW papers to consider per literature run (default 100)",
    )
    parser.add_argument(
        "--langsmith-project",
        default=None,
        help=(
            "LangSmith project name (default: biopackaging-luna for --model luna, "
            "biopackaging-deepseek for --model deepseek, "
            "else LANGCHAIN_PROJECT / biopackaging-agentic)"
        ),
    )
    args = parser.parse_args()

    project = args.langsmith_project
    if not project:
        try:
            from extraction.agentfusion import langsmith_project_for_model

            project = langsmith_project_for_model(args.model)
        except Exception:
            project = None
    configure_langsmith(project=project)

    result = run_agentic_pipeline(
        model=args.model,
        fresh=args.fresh,
        skip_extraction=args.skip_extraction,
        dataset_path=args.dataset,
        skip_literature=args.skip_literature,
        literature_only=args.literature_only,
        preset=args.preset,
        reset_literature_seen=args.reset_literature_seen,
        literature_max_results=args.literature_max_results,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
