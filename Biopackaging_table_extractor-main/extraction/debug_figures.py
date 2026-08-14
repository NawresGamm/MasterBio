"""Debug CLI: harvest + OCR figures from one PDF (no full fusion).

Usage (from project root):
  ..\\venv\\Scripts\\python.exe extraction/debug_figures.py pdfs/applsci-13-08205.pdf
  ..\\venv\\Scripts\\python.exe extraction/debug_figures.py pdfs/foo.pdf --out output/fig_debug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from figure_extractor import (
    build_figure_ocr_context,
    harvest_figures_from_pdf,
    ocr_figures,
)


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Debug figure OCR on one PDF")
    p.add_argument("pdf", type=str, help="Path to PDF")
    p.add_argument("--out", type=str, default="", help="Directory to save cropped figure PNGs")
    p.add_argument("--max-chars", type=int, default=4000)
    args = p.parse_args()

    pdf = Path(args.pdf)
    if not pdf.is_file():
        print(f"PDF introuvable: {pdf}")
        return 1

    out_dir = args.out or str(Path("output") / "fig_debug" / pdf.stem)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print(f"PDF: {pdf}")
    print(f"Images -> {out_dir}")
    raw = harvest_figures_from_pdf(str(pdf), out_dir=out_dir)
    print(f"Harvested: {len(raw)}")
    for i, f in enumerate(raw, 1):
        print(f"  [{i}] {f.fig_id} p.{f.page} caption={(f.caption or '')[:100]!r}")

    cands = ocr_figures(raw)
    print(f"\nCandidates (keyword/OCR): {len(cands)}")
    for c in cands:
        print("---")
        print(c.get("fig_id"), "page", c.get("page"), "score", round(float(c.get("score") or 0), 3))
        print("caption:", (c.get("caption") or "")[:160])
        print("OCR:", (c.get("ocr_text") or "")[:400].replace("\n", " "))

    ctx = build_figure_ocr_context(cands, max_chars=args.max_chars)
    print("\n==== FIGURE_OCR_CONTEXT ====")
    print(ctx if ctx else "(empty)")
    print(f"\nchars={len(ctx)} | PNGs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
