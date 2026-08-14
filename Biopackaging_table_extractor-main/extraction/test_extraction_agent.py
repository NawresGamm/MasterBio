"""Reusable test runner for extraction_agent.py.

Examples:
  python test_extraction_agent.py --list-pdfs
  python test_extraction_agent.py --pdf foodcontrol.pdf --fresh --model llama-70b
  python test_extraction_agent.py --all --fresh --model llama-70b

The --pdf mode copies one PDF into output/_test_extraction_pdfs and temporarily
points agentfusion.PDF_FOLDER to that folder. This lets you test and correct the
extraction agent on one document at a time without changing the real pdfs folder.
"""

from __future__ import annotations

import sys
import argparse
import json
import shutil
from pathlib import Path
from typing import Optional

# Make intra-extraction imports and cross-package imports available when run directly
_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
for _p in (_DIR, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extraction_agent import extraction_agent_tool


BASE_DIR = Path(__file__).resolve().parent.parent   # extraction/ → project root
PDF_DIR = BASE_DIR / "pdfs"
TEST_PDF_DIR = BASE_DIR / "output" / "_test_extraction_pdfs"


def list_pdfs() -> list[Path]:
    return sorted(PDF_DIR.glob("*.pdf"))


def resolve_pdf(pdf_arg: str) -> Path:
    candidate = Path(pdf_arg)
    if candidate.exists():
        return candidate.resolve()

    candidate = PDF_DIR / pdf_arg
    if candidate.exists():
        return candidate.resolve()

    available = "\n".join(f"- {p.name}" for p in list_pdfs()) or "(no PDF found)"
    raise FileNotFoundError(
        f"PDF not found: {pdf_arg}\n\nAvailable PDFs in {PDF_DIR}:\n{available}"
    )


def prepare_single_pdf_test_folder(pdf_path: Path) -> Path:
    TEST_PDF_DIR.mkdir(parents=True, exist_ok=True)
    for old_pdf in TEST_PDF_DIR.glob("*.pdf"):
        old_pdf.unlink()

    target = TEST_PDF_DIR / pdf_path.name
    shutil.copy2(pdf_path, target)
    return TEST_PDF_DIR


def run_test(model: str, fresh: bool, pdf: Optional[str], all_pdfs: bool) -> dict:
    if pdf:
        import agentfusion

        pdf_path = resolve_pdf(pdf)
        test_dir = prepare_single_pdf_test_folder(pdf_path)

        # Always force fresh in single-PDF mode: the incremental progress file
        # from a previous run would otherwise skip this PDF or mix results.
        if not fresh:
            print("[TEST] --fresh forcé automatiquement en mode --pdf (évite les conflits incrémentaux)")
        fresh = True

        agentfusion.PDF_FOLDER = str(test_dir)
        print(f"[TEST] Single PDF mode : {pdf_path.name}")
        print(f"[TEST] Dossier PDF temporaire : {test_dir}")
    elif all_pdfs:
        pdfs = list_pdfs()
        if not pdfs:
            raise RuntimeError(f"No PDFs found in {PDF_DIR}")
        print(f"[TEST] All PDFs mode: {len(pdfs)} PDF(s)")
    else:
        raise ValueError("Choose --pdf <file> or --all")

    raw = extraction_agent_tool.invoke({"model": model, "fresh": fresh})
    return json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test runner for the extraction agent")
    parser.add_argument("--model", default="llama-70b", help="Model alias or full NVIDIA model name")
    parser.add_argument("--fresh", action="store_true", help="Ignore saved progress and reprocess")
    parser.add_argument("--pdf", default=None, help="Test one PDF by filename or full path")
    parser.add_argument("--all", action="store_true", help="Run extraction on all PDFs in ./pdfs")
    parser.add_argument("--list-pdfs", action="store_true", help="List available PDFs and exit")
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export formulations from saved progress (no re-extraction)",
    )
    args = parser.parse_args()

    if args.export:
        from export_formulations import export_jsonl_to_csv, resolve_jsonl_path
        jsonl_path = resolve_jsonl_path(None, args.model)
        result = export_jsonl_to_csv(jsonl_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.list_pdfs:
        pdfs = list_pdfs()
        if not pdfs:
            print(f"No PDFs found in {PDF_DIR}")
            return
        for pdf in pdfs:
            print(pdf.name)
        return

    result = run_test(
        model=args.model,
        fresh=args.fresh,
        pdf=args.pdf,
        all_pdfs=args.all,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
