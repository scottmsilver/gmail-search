import logging
from pathlib import Path
from typing import Any

import fitz  # pymupdf

from gmail_search.extract import ExtractResult
from gmail_search.extract.ocr import ocr_images

logger = logging.getLogger(__name__)

RENDER_DPI = 150
# Longest side of a rendered page image. A 52 x 35 inch poster page at a
# fixed 150 DPI became a 27,115 x 18,154 px (492 Mpx) PNG that the
# embedding API rejected on every pass (issue #12).
MAX_RENDER_SIDE_PX = 4000


def _ocr_pdf_images(images: list[Path], config: dict[str, Any]) -> str | None:
    result = ocr_images(images, config)
    return result.text if result is not None else None


def _render_matrix(page) -> "fitz.Matrix":
    """150 DPI, scaled down so the longest side fits MAX_RENDER_SIDE_PX."""
    scale = RENDER_DPI / 72
    longest_pt = max(page.rect.width, page.rect.height)
    if longest_pt * scale > MAX_RENDER_SIDE_PX:
        scale = MAX_RENDER_SIDE_PX / longest_pt
    return fitz.Matrix(scale, scale)


def extract_pdf(file_path: Path, config: dict[str, Any]) -> ExtractResult | None:
    max_pages = config.get("max_pdf_pages", 20)

    try:
        doc = fitz.open(str(file_path))
    except Exception as e:
        logger.warning(f"Failed to open PDF {file_path}: {e}")
        return None

    if doc.is_encrypted:
        logger.warning(f"Skipping encrypted PDF: {file_path}")
        doc.close()
        return None

    max_text_pages = max_pages * 5  # extract text from more pages than images
    text_parts: list[str] = []
    for i in range(min(len(doc), max_text_pages)):
        try:
            page = doc[i]
            text = page.get_text()
            if text.strip():
                text_parts.append(text.strip())
        except Exception as e:
            logger.warning(f"Failed to extract text from page {i} of {file_path}: {e}")

    full_text = "\n\n".join(text_parts) if text_parts else None

    images: list[Path] = []
    images_dir = file_path.parent / f"{file_path.stem}_pages"
    images_dir.mkdir(exist_ok=True)

    for i in range(min(len(doc), max_pages)):
        try:
            page = doc[i]
            pix = page.get_pixmap(matrix=_render_matrix(page))
            img_path = images_dir / f"page_{i + 1:04d}.png"
            pix.save(str(img_path))
            images.append(img_path)
        except Exception as e:
            logger.warning(f"Failed to render page {i} of {file_path}: {e}")

    if len(doc) > max_pages:
        logger.info(f"Reached page limit ({max_pages}), skipped {len(doc) - max_pages} pages for image rendering")

    render_complete = len(images) == min(len(doc), max_pages)
    doc.close()
    if full_text is None and images and render_complete:
        full_text = _ocr_pdf_images(images, config)
    return ExtractResult(text=full_text, images=images)
