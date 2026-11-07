import logging
from pathlib import Path
from typing import Any

from gmail_search.extract import ExtractResult
from gmail_search.extract.ocr import ocr_images

logger = logging.getLogger(__name__)


def extract_image(file_path: Path, config: dict[str, Any]) -> ExtractResult:
    """OCR standard images while preserving the original embedding source."""
    result = ocr_images([file_path], config, describe=True)
    return ExtractResult(
        text=result.text if result is not None else None,
        images=[file_path],
        description=result.description if result is not None else None,
    )


def extract_heic(file_path: Path, config: dict[str, Any]) -> ExtractResult | None:
    """Convert HEIC/HEIF (iPhone photos) to JPEG for embedding."""
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
        from PIL import Image

        img = Image.open(file_path)
        jpeg_path = file_path.with_suffix(".jpg")
        img.convert("RGB").save(jpeg_path, "JPEG", quality=85)
        img.close()
        return extract_image(jpeg_path, config)
    except Exception as e:
        logger.warning(f"Failed to convert HEIC {file_path}: {e}")
        return None
