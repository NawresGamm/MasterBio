"""Harvest PDF figures, filter candidates, OCR text for fusion context."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import fitz  # PyMuPDF

# Caption / OCR keyword gate (hybrid candidate pass)
FIGURE_KEYWORDS_RE = re.compile(
    r"(?:"
    r"dpph|abts|frap|tpc|tfc|antioxidant|antimicrobial|antimicrobian|"
    r"wvp|wvtr|\botr\b|\bop\b|oxygen|water\s*vapor|water\s*vapour|"
    r"tensile|\beab\b|elongation|young(?:'s)?\s*modulus|"
    r"solubility|contact\s*angle|opacity|biodegrad|moisture|transmittance|"
    r"barrier|scaveng"
    r")",
    re.IGNORECASE,
)

_CAPTION_RE = re.compile(
    r"(?:fig(?:ure)?\.?\s*(\d+[a-z]?))\s*[\.\:\—\-\–]?\s*(.*)",
    re.IGNORECASE,
)


def _env_flag(name: str, default: str = "1") -> bool:
    return (os.getenv(name) or default).strip().lower() in {"1", "true", "yes", "on"}


def figure_ocr_enabled() -> bool:
    return _env_flag("BIOPACK_FIGURE_OCR", "1")


def is_figure_candidate(caption: Optional[str], ocr_text: str = "") -> bool:
    blob = f"{caption or ''}\n{ocr_text or ''}"
    if not blob.strip():
        return False
    return bool(FIGURE_KEYWORDS_RE.search(blob))


@dataclass
class FigureItem:
    fig_id: str
    page: int  # 1-based
    caption: str = ""
    image_path: Optional[str] = None
    ocr_text: str = ""
    ocr_score: float = 0.0
    score: float = 0.0  # priority for vision
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "fig_id": self.fig_id,
            "page": self.page,
            "caption": self.caption,
            "image_path": self.image_path,
            "ocr_text": self.ocr_text,
            "ocr_score": self.ocr_score,
            "score": self.score,
        }


def _guess_caption(page: fitz.Page, img_rect: fitz.Rect) -> str:
    """Pick text block nearest below/above the image as caption."""
    blocks = page.get_text("blocks") or []
    best = ""
    best_dist = 1e9
    for b in blocks:
        if len(b) < 5:
            continue
        x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], str(b[4] or "")
        t = text.strip()
        if not t or len(t) < 5:
            continue
        # Prefer blocks that look like figure captions near the image
        cy = (y0 + y1) / 2
        # Distance to bottom of image (typical caption placement)
        dist = abs(y0 - img_rect.y1)
        if y1 < img_rect.y0:
            dist = abs(img_rect.y0 - y1)
        if "fig" in t.lower()[:12] or FIGURE_KEYWORDS_RE.search(t):
            dist *= 0.3
        if dist < best_dist and dist < 120:
            best_dist = dist
            best = t.replace("\n", " ").strip()
    return best[:500]


def _fig_id_from_caption(caption: str, fallback_idx: int) -> str:
    m = _CAPTION_RE.match(caption.strip()) if caption else None
    if m:
        return f"Fig. {m.group(1)}"
    m2 = re.search(r"fig(?:ure)?\.?\s*(\d+[a-z]?)", caption or "", re.I)
    if m2:
        return f"Fig. {m2.group(1)}"
    return f"Fig. {fallback_idx}"


def _save_pixmap(pix: fitz.Pixmap, img_path: Path) -> bool:
    """Save pixmap as PNG; convert exotic colorspaces via PIL if needed."""
    try:
        if pix.n >= 5 or pix.alpha:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(str(img_path))
        return True
    except Exception:
        try:
            from PIL import Image
            import io

            if pix.n >= 5:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            mode = "RGBA" if pix.alpha else "RGB"
            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
            if mode == "RGBA":
                img = img.convert("RGB")
            img.save(str(img_path), format="PNG")
            return True
        except Exception as e:
            print(f"  [WARN] pixmap save failed: {e}")
            return False


def harvest_figures_from_pdf(
    pdf_path: str,
    *,
    out_dir: Optional[str] = None,
    min_width: int = 80,
    min_height: int = 80,
    render_caption_regions: bool = True,
    render_dpi: float = 144.0,
) -> List[FigureItem]:
    """Extract embedded images + nearby captions; also render regions above Fig. captions."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(path)

    work = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="biopack_figs_"))
    work.mkdir(parents=True, exist_ok=True)

    items: List[FigureItem] = []
    doc = fitz.open(str(path))
    fig_counter = 0
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_num = page_index + 1
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.width < min_width or pix.height < min_height:
                        continue
                    fig_counter += 1
                    img_name = f"p{page_num}_xref{xref}.png"
                    img_path = work / img_name
                    if not _save_pixmap(pix, img_path):
                        continue
                    rects = page.get_image_rects(xref) or [
                        fitz.Rect(0, 0, pix.width, pix.height)
                    ]
                    caption = _guess_caption(page, rects[0])
                    fig_id = _fig_id_from_caption(caption, fig_counter)
                    items.append(
                        FigureItem(
                            fig_id=fig_id,
                            page=page_num,
                            caption=caption,
                            image_path=str(img_path),
                        )
                    )
                except Exception as e:
                    print(f"  [WARN] figure harvest skip xref={xref}: {e}")

            if not render_caption_regions:
                continue
            # Vector figures: render page strip above "Figure N" caption lines
            blocks = page.get_text("blocks") or []
            page_h = page.rect.height
            page_w = page.rect.width
            for b in blocks:
                if len(b) < 5:
                    continue
                x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], str(b[4] or "")
                t = text.strip().replace("\n", " ")
                if not re.match(r"(?i)^fig(?:ure)?\.?\s*\d+", t):
                    continue
                # Region above caption (~45% page height, capped)
                top = max(0, y0 - min(page_h * 0.45, 420))
                clip = fitz.Rect(0, top, page_w, min(y1 + 8, page_h))
                if clip.height < 60:
                    continue
                fig_counter += 1
                fig_id = _fig_id_from_caption(t, fig_counter)
                img_path = work / f"p{page_num}_caption_{fig_counter}.png"
                try:
                    mat = fitz.Matrix(render_dpi / 72.0, render_dpi / 72.0)
                    pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
                    pix.save(str(img_path))
                    items.append(
                        FigureItem(
                            fig_id=fig_id,
                            page=page_num,
                            caption=t[:500],
                            image_path=str(img_path),
                        )
                    )
                except Exception as e:
                    print(f"  [WARN] caption-region render skip: {e}")
    finally:
        doc.close()
    return items


_ocr_engine = None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
        return _ocr_engine
    except Exception:
        try:
            from rapidocr import RapidOCR

            _ocr_engine = RapidOCR()
            return _ocr_engine
        except Exception as e:
            print(f"  [WARN] RapidOCR unavailable ({e})")
            _ocr_engine = False
            return None


def ocr_image(image_path: str) -> tuple[str, float]:
    """Return (text, mean_confidence). Empty if OCR fails / unavailable."""
    engine = _get_ocr_engine()
    if not engine:
        return "", 0.0
    try:
        result = engine(image_path)
        # New RapidOCR API: RapidOCROutput(txts=..., scores=...)
        if hasattr(result, "txts"):
            txts = list(result.txts or ())
            scores = [float(s) for s in (result.scores or ()) if s is not None]
            text = " ".join(t.strip() for t in txts if t and str(t).strip())
            mean = sum(scores) / len(scores) if scores else (0.5 if text else 0.0)
            return text, mean
        # Legacy: (rows, elapse) where rows = [[box, text, score], ...]
        if isinstance(result, tuple) and len(result) >= 1:
            rows = result[0]
        else:
            rows = result
        if not rows:
            return "", 0.0
        texts = []
        scores = []
        for row in rows:
            if len(row) >= 3:
                texts.append(str(row[1]))
                try:
                    scores.append(float(row[2]))
                except (TypeError, ValueError):
                    pass
            elif len(row) == 2:
                texts.append(str(row[1]))
        text = " ".join(t.strip() for t in texts if t and str(t).strip())
        mean = sum(scores) / len(scores) if scores else (0.5 if text else 0.0)
        return text, mean
    except Exception as e:
        print(f"  [WARN] OCR failed on {image_path}: {e}")
        return "", 0.0


def ocr_figures(
    figures: Sequence[FigureItem | Dict[str, Any]],
    *,
    min_score: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run OCR on figure images; keep candidates with usable text or caption keywords."""
    if min_score is None:
        try:
            min_score = float(os.getenv("BIOPACK_OCR_TEXT_SCORE") or "0.5")
        except ValueError:
            min_score = 0.5

    out: List[Dict[str, Any]] = []
    for fig in figures:
        d = fig.as_dict() if isinstance(fig, FigureItem) else dict(fig)
        path = d.get("image_path")
        text, score = ("", 0.0)
        if path and Path(path).exists():
            text, score = ocr_image(str(path))
        d["ocr_text"] = text
        d["ocr_score"] = score
        caption = d.get("caption") or ""
        if not is_figure_candidate(caption, text):
            continue
        if not (text or "").strip():
            # Caption-only candidate: keep for vision priority but skip OCR context later
            d["ocr_text"] = ""
            d["score"] = 0.5 if is_figure_candidate(caption) else 0.0
            out.append(d)
            continue
        if score and score < min_score and len(text) < 8:
            continue
        d["score"] = max(score, 0.6 if FIGURE_KEYWORDS_RE.search(text) else score)
        out.append(d)
    return out


def build_figure_ocr_context(
    figures: Sequence[Dict[str, Any]],
    *,
    max_chars: int = 6000,
) -> str:
    """Assemble bounded FIGURE_OCR_CONTEXT for the fusion prompt."""
    parts: List[str] = []
    used = 0
    for fig in figures:
        text = (fig.get("ocr_text") or "").strip()
        if not text:
            continue
        fig_id = fig.get("fig_id") or "Fig. ?"
        page = fig.get("page")
        caption = (fig.get("caption") or "").strip()
        header = f"[{fig_id} | Page {page}]"
        if caption:
            header += f" caption: {caption[:200]}"
        block = f"{header}\nOCR: {text}\n"
        if used + len(block) > max_chars:
            remain = max_chars - used
            if remain < 80:
                break
            block = block[:remain]
            parts.append(block)
            used = max_chars
            break
        parts.append(block)
        used += len(block)
    return "".join(parts).strip()


def extract_figure_ocr_context(
    pdf_path: str,
    *,
    max_chars: int = 6000,
) -> tuple[str, List[Dict[str, Any]]]:
    """
    Full V1 OCR path: harvest → OCR → filter → context string.
    Returns (context, candidate_figure_dicts).
    """
    if not figure_ocr_enabled():
        return "", []
    try:
        raw = harvest_figures_from_pdf(pdf_path)
        print(f"  → Figures harvest : {len(raw)} image(s)")
        candidates = ocr_figures(raw)
        print(f"  → Figures candidates (keyword/OCR) : {len(candidates)}")
        ctx = build_figure_ocr_context(candidates, max_chars=max_chars)
        if ctx:
            print(f"  → FIGURE_OCR_CONTEXT : {len(ctx)} car.")
        return ctx, candidates
    except Exception as e:
        print(f"  [WARN] figure OCR pipeline failed: {e}")
        return "", []
