"""Bounded, owner-scoped OCR backfill, independent of image embedding state."""

import logging
from pathlib import Path
from typing import Any

from gmail_search.store.db import get_connection

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
IMAGE_MIMES = (
    "image/jpeg", "image/jpg", "image/png", "image/gif", "image/webp", "image/tiff", "image/heic", "image/heif",
)


def _pending_images(conn, user_id: str, attachment_ids: tuple[int, ...], limit: int, before_id: int | None):
    ids_sql = " AND a.id = ANY(%s)" if attachment_ids else ""
    cursor_sql = " AND a.id < %s" if before_id is not None else ""
    params = (user_id, list(IMAGE_MIMES)) + ((list(attachment_ids),) if attachment_ids else ())
    params += ((before_id,) if before_id is not None else ()) + (limit,)
    return conn.execute(
        "SELECT a.id, a.mime_type, a.raw_path, a.image_path FROM attachments a "
        "JOIN messages m ON m.id = a.message_id AND m.user_id = a.user_id "
        "WHERE a.user_id = %s AND (a.extracted_text IS NULL OR a.image_description IS NULL) "
        "AND (a.raw_path IS NOT NULL OR a.image_path IS NOT NULL) "
        "AND (lower(trim(split_part(a.mime_type, ';', 1))) = ANY(%s) "
        "OR (a.mime_type = 'application/octet-stream' AND "
        "(a.image_path IS NOT NULL OR a.filename ~* '\\.(png|jpe?g|gif|webp|tiff?|heic|heif)$')))"
        + ids_sql + cursor_sql + " ORDER BY a.id DESC LIMIT %s",
        params,
    ).fetchall()


def _local_source(row) -> tuple[str, Path] | None:
    from gmail_search.extract import _sniff_mime_from_filename

    for column in ("raw_path", "image_path"):
        if row[column] and Path(row[column]).is_file():
            mime = row["mime_type"] if column == "raw_path" else "application/octet-stream"
            path = Path(row[column])
            if mime.partition(";")[0].strip().lower() == "application/octet-stream":
                if _sniff_mime_from_filename(path) not in IMAGE_MIMES:
                    continue
            return mime, path
    return None


def _persist_ocr(conn, attachment_id: int, user_id: str, updates: dict[str, str]) -> bool:
    row = conn.execute(
        "UPDATE attachments SET extracted_text = COALESCE(extracted_text, %s), "
        "image_description = COALESCE(image_description, %s), image_path = COALESCE(image_path, %s) "
        "WHERE id = %s AND user_id = %s AND (extracted_text IS NULL OR image_description IS NULL) RETURNING id",
        (updates["extracted_text"], updates["image_description"], updates.get("image_path"), attachment_id, user_id),
    ).fetchone()
    conn.commit()
    return row is not None


def backfill_image_ocr(
    db_path: Path,
    config: dict[str, Any],
    *,
    user_id: str,
    attachment_ids=(),
    limit: int = DEFAULT_LIMIT,
    before_id: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fill missing transcription/caption fields; failures retain NULL for retry."""
    from gmail_search.extract import dispatch, extraction_updates

    if not user_id:
        raise ValueError("An explicit image OCR owner is required")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    if before_id is not None and before_id < 1:
        raise ValueError("before_id must be a positive attachment ID")
    stats = {"selected": 0, "success": 0, "empty": 0, "failed": 0, "skipped": 0}
    conn = get_connection(db_path)
    try:
        rows = _pending_images(conn, user_id, tuple(attachment_ids), limit, before_id)
        conn.commit()  # no transaction held while waiting for provider responses
        stats["selected"] = len(rows)
        stats["attachment_ids"] = [row["id"] for row in rows]
        stats["next_before_id"] = rows[-1]["id"] if rows else None
        if dry_run:
            return stats
        for row in rows:
            source = _local_source(row)
            if source is None:
                stats["skipped"] += 1
                continue
            mime, path = source
            try:
                result = dispatch(mime, path, config)
            except Exception as exc:
                logger.warning("Image OCR failed for attachment %s: %s", row["id"], exc)
                stats["failed"] += 1
                continue
            if result is None or result.text is None or result.description is None:
                stats["failed"] += 1
                continue
            if not _persist_ocr(conn, row["id"], user_id, extraction_updates(result)):
                stats["skipped"] += 1
                continue
            stats["success" if result.text else "empty"] += 1
    finally:
        conn.close()
    return stats
