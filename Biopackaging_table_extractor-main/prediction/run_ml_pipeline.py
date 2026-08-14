"""CLI entrypoint for the ML preprocessing + benchmark pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prediction.cli_output import print_preprocessing_report, print_training_metrics
from prediction.prediction_agent import prediction_agent_tool
from shared.agentic_config import latest_dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nettoyage, feature engineering, benchmark ML (TS / WVP)"
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Chemin CSV (defaut: dernier dataset dans output/)",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Afficher uniquement le JSON final",
    )
    args = parser.parse_args()
    path = args.dataset or str(latest_dataset_path())
    if not path:
        raise SystemExit("Aucun dataset trouve dans output/.")
    payload = json.loads(prediction_agent_tool.invoke({"dataset_path": path}))
    metrics = payload["metrics"]
    if not args.json_only:
        print_preprocessing_report(metrics["preprocessing"], metrics["features"])
        print_training_metrics(metrics)
        print("\n" + "=" * 60)
        print("FICHIERS")
        print("=" * 60)
        print(f"Modele      : {payload['model_path']}")
        print(f"Predictions : {payload['predictions_path']}")
        print(f"Rapport     : {payload['training_report_path']}")
    print("\nJSON:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
