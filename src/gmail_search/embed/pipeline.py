import logging
from pathlib import Path
from typing import Any

from gmail_search.auth.write_user import resolve_write_user_id
from gmail_search.embed.client import (
    GeminiEmbedder,
    InvalidImage,
    embedding_to_blob,
    estimate_tokens,
    format_attachment_text,
    truncate_to_token_limit,
)
from gmail_search.store.cost import check_budget, estimate_cost, record_cost
from gmail_search.store.db import get_connection
from gmail_search.store.models import EmbeddingRecord
from gmail_search.store.queries import (
    EMBED_STATUS_FAILED_PERMANENT,
    clear_image_embed_retry,
    embedding_exists,
    get_attachments_for_message,
    get_messages_without_embeddings,
    insert_embedding,
    record_image_embed_failure,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)

TEXT_BATCH_SIZE = 50  # messages per batch (each may produce multiple chunks)
MAX_INPUT_TOKENS = 8192
# Passes that may end in a retryable (5xx/429) image-embed failure before
# the attachment is marked failed_permanent. Each pass already backs off
# in-process via _retry_api_call; this caps the cross-pass repetition.
MAX_IMAGE_EMBED_ATTEMPTS = 5


# 4xx codes that are really transient: 408 request timeout, 429 quota.
_TRANSIENT_CLIENT_CODES = {408, 429}


def _is_permanent_image_error(e: BaseException) -> bool:
    """4xx (except 408/429) and local validation failures will fail the
    same way on every pass; nothing is gained by resubmitting. Walks the
    __cause__ chain because _retry_api_call wraps the last error."""
    from google.genai import errors as genai_errors

    seen: set[int] = set()
    cur: BaseException | None = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, InvalidImage):
            return True
        if isinstance(cur, genai_errors.ClientError):
            return getattr(cur, "code", None) not in _TRANSIENT_CLIENT_CODES
        cur = cur.__cause__
    return False


def _describe_image_failure(img_file: Path, e: Exception) -> str:
    """'<file>: <error>' — without repeating the name when the error
    (e.g. InvalidImage) already leads with it."""
    msg = str(e)
    return msg if msg.startswith(f"{img_file.name}:") else f"{img_file.name}: {msg}"


def _record_image_failures(
    conn, att_id: int, failures: list[tuple[Path, Exception]], *, user_id: str | None = None
) -> None:
    """One attachment, one pass, one bookkeeping write. The attachment is
    only marked permanent when EVERY failed image failed permanently —
    a page that hit a 503 may still succeed next pass, so the attachment
    must stay selectable (at the cost of re-trying the bad page too)."""
    permanent = all(_is_permanent_image_error(e) for _, e in failures)
    error = "; ".join(_describe_image_failure(f, e) for f, e in failures[:3])
    status = record_image_embed_failure(
        conn, att_id, error, permanent=permanent, max_attempts=MAX_IMAGE_EMBED_ATTEMPTS, user_id=user_id
    )
    outcome = "permanent" if status == EMBED_STATUS_FAILED_PERMANENT else "will retry"
    level = logger.warning if outcome == "permanent" else logger.info
    level(
        f"Failed to embed {len(failures)} image(s) of attachment {att_id} ({outcome}): {error}"
    )


def _retry_api_call(fn, *args, max_retries=5, **kwargs):
    """Retry an API call with exponential backoff on transient errors."""
    import time as _time

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            err = str(e)
            if any(
                code in err
                for code in ["503", "429", "UNAVAILABLE", "rateLimitExceeded", "500"]
            ):
                last_err = e
                wait = 2 ** (attempt + 1)
                logger.warning(
                    f"API error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait}s..."
                )
                _time.sleep(wait)
            else:
                raise
    # Keep the underlying cause: the pipeline records this message as
    # attachments.embed_error, and "failed after 5 retries" alone says nothing.
    raise RuntimeError(
        f"API call failed after {max_retries} retries: {last_err}"
    ) from last_err


def run_embedding_pipeline(
    db_path: Path,
    config: dict[str, Any],
    embedder: GeminiEmbedder | Any = None,
    *,
    user_id: str | None = None,
    limit: int | None = None,
) -> int:
    """Embed pending messages and attachments for one resolved mailbox owner."""
    conn = get_connection(db_path)
    user_id = resolve_write_user_id(conn, user_id=user_id)
    model = config["embedding"]["model"]
    max_budget = config["budget"]["max_usd"]
    att_config = config.get("attachments", {})

    if embedder is None:
        embedder = GeminiEmbedder(config)

    # Use larger batches for Batch API (designed for bulk, small jobs waste queue time)
    from gmail_search.embed.client import BatchGeminiEmbedder

    batch_size = 1000 if isinstance(embedder, BatchGeminiEmbedder) else TEXT_BATCH_SIZE

    # Phase 1: Embed messages
    messages = get_messages_without_embeddings(
        conn, model=model, user_id=user_id, limit=limit
    )
    logger.info(f"{len(messages)} messages to embed (batch_size={batch_size})")

    total_embedded = 0

    for i in range(0, len(messages), batch_size):
        ok, spent, remaining = check_budget(conn, max_budget, user_id=user_id)
        if not ok:
            logger.warning(
                f"Budget limit ${max_budget:.2f} reached (${spent:.2f} spent). Stopping."
            )
            break

        from gmail_search.embed.client import chunk_long_text  # noqa: F811
        from gmail_search.embed.client import strip_quoted_replies

        batch = messages[i : i + batch_size]

        # Build chunks: each message may produce 1+ chunks
        all_texts: list[str] = []
        chunk_owners: list[tuple] = []  # (msg, chunk_index, chunk_text)

        for msg in batch:
            metadata_prefix = f"From: {msg.from_addr} | To: {msg.to_addr} | Date: {msg.date.strftime('%Y-%m-%d')} | Subject: {msg.subject} | "
            body = strip_quoted_replies(msg.body_text)
            full_text = metadata_prefix + body
            chunks = chunk_long_text(full_text, max_chunk_tokens=500)

            for ci, chunk in enumerate(chunks):
                chunk = truncate_to_token_limit(chunk, MAX_INPUT_TOKENS)
                # Prepend metadata to non-first chunks so they have context
                if ci > 0 and not chunk.startswith("From:"):
                    chunk = f"From: {msg.from_addr} | Subject: {msg.subject} | {chunk}"
                all_texts.append(chunk)
                chunk_owners.append((msg, ci, chunk))

        if not all_texts:
            continue

        # Embed in sub-batches of 100 (Gemini API limit per call)
        vectors = []
        for sub_i in range(0, len(all_texts), 100):
            sub_batch = all_texts[sub_i : sub_i + 100]
            sub_vectors = _retry_api_call(embedder.embed_texts_batch, sub_batch)
            vectors.extend(sub_vectors)

        total_tokens = sum(estimate_tokens(t) for t in all_texts)
        cost = estimate_cost(input_tokens=total_tokens)
        record_cost(
            conn,
            operation="embed_text",
            model=model,
            input_tokens=total_tokens,
            image_count=0,
            estimated_cost_usd=cost,
            message_id=f"batch_{i}",
            user_id=user_id,
        )

        for (msg, ci, chunk_text), vector in zip(chunk_owners, vectors):
            chunk_type = "message" if ci == 0 else f"message_chunk_{ci}"
            insert_embedding(
                conn,
                EmbeddingRecord(
                    id=None,
                    message_id=msg.id,
                    attachment_id=None,
                    chunk_type=chunk_type,
                    chunk_text=chunk_text[:500],
                    embedding=embedding_to_blob(vector),
                    model=model,
                ),
                user_id=user_id,
            )
            total_embedded += 1

    # Prioritize the MESSAGE backlog. If Phase 1 filled its whole `limit`,
    # there are almost certainly more unembedded messages — so defer the
    # (much slower, ~4.7s each) attachment pass and come back for it once
    # messages are caught up. Otherwise a single cycle stalls for hours in
    # attachment embedding while the searchable-message count (what /admin
    # shows) sits still. No `limit` (a full one-shot reindex) does both.
    if limit is not None and len(messages) >= limit:
        logger.info(
            "embed: %d messages embedded; message backlog remains — deferring attachment pass",
            len(messages),
        )
        conn.close()
        return total_embedded

    # Phase 2: Embed attachments. Scope to the active user when given
    # — same OOM concern as Phase 1.
    # Only messages with an attachment STILL needing an embedding — not every
    # message. The old "SELECT id FROM messages" pulled all 413k rows every
    # call and did a per-message attachment lookup (~80 min at ~86/s), which
    # dominated the embed cycle and starved the crawl/reindex after it. This
    # filters to real work and honors the same `limit` as Phase 1.
    # An image attachment is work when it has no image embedding yet, or
    # when a retry is pending (embed_error set, not permanent): one embedded
    # page must not hide a sibling page that hit a 503.
    _att_lim = " LIMIT %s" if limit is not None else ""
    _att_where = (
        "((a.extracted_text IS NOT NULL AND a.extracted_text <> '' AND NOT EXISTS (SELECT 1 FROM embeddings e "
        "WHERE e.attachment_id = a.id AND e.user_id = a.user_id AND e.chunk_type = 'attachment_text' AND e.model = %s)) "
        "OR (a.image_description IS NOT NULL AND a.image_description <> '' AND NOT EXISTS (SELECT 1 FROM embeddings e "
        "WHERE e.attachment_id = a.id AND e.user_id = a.user_id AND e.chunk_type = 'attachment_description' AND e.model = %s)) "
        "OR (a.image_path IS NOT NULL AND a.embed_status IS DISTINCT FROM %s "
        "AND (a.embed_error IS NOT NULL OR NOT EXISTS (SELECT 1 FROM embeddings e "
        "WHERE e.attachment_id = a.id AND e.user_id = a.user_id AND e.chunk_type LIKE 'attachment_image%%' AND e.model = %s))))"
    )
    _scope_sql, _scope_params = "m.user_id = %s AND ", (user_id,)
    _p = (
        _scope_params
        + (model, model, EMBED_STATUS_FAILED_PERMANENT, model)
        + ((limit,) if limit is not None else ())
    )
    all_messages = conn.execute(
        "SELECT DISTINCT m.id, m.subject FROM messages m JOIN attachments a ON a.message_id = m.id AND a.user_id = m.user_id "
        "WHERE " + _scope_sql + _att_where + " ORDER BY m.id" + _att_lim,
        _p,
    ).fetchall()
    max_images_per_msg = att_config.get("max_images_per_message", 10)

    for row in tqdm(all_messages, desc="Processing attachments"):
        msg_id = row["id"]
        msg_subject = row["subject"]
        attachments = get_attachments_for_message(conn, msg_id, user_id=user_id)

        for att in attachments:
            for chunk_type, transcript, description in (
                ("attachment_text", att.extracted_text, None),
                ("attachment_description", None, att.image_description),
            ):
                if not (transcript or description) or embedding_exists(
                    conn, msg_id, att.id, chunk_type, model, user_id=user_id
                ):
                    continue
                ok, spent, remaining = check_budget(conn, max_budget, user_id=user_id)
                if not ok:
                    logger.warning("Budget limit reached. Stopping.")
                    conn.close()
                    return total_embedded

                text = format_attachment_text(
                    att.filename, msg_subject, transcript, description
                )
                text = truncate_to_token_limit(text, MAX_INPUT_TOKENS)
                vector = _retry_api_call(embedder.embed_texts_batch, [text])[0]

                tokens = estimate_tokens(text)
                cost = estimate_cost(input_tokens=tokens)
                record_cost(
                    conn,
                    operation="embed_text",
                    model=model,
                    input_tokens=tokens,
                    image_count=0,
                    estimated_cost_usd=cost,
                    message_id=msg_id,
                    user_id=user_id,
                )

                insert_embedding(
                    conn,
                    EmbeddingRecord(
                        id=None,
                        message_id=msg_id,
                        attachment_id=att.id,
                        chunk_type=chunk_type,
                        chunk_text=text[:500],
                        embedding=embedding_to_blob(vector),
                        model=model,
                    ),
                    user_id=user_id,
                )
                total_embedded += 1

            if att.image_path and att.embed_status != EMBED_STATUS_FAILED_PERMANENT:
                image_path = Path(att.image_path)
                if image_path.is_dir():
                    image_files = sorted(image_path.glob("*.png"))[:max_images_per_msg]
                elif image_path.is_file():
                    image_files = [image_path]
                else:
                    image_files = []

                failures: list[tuple[Path, Exception]] = []
                for img_idx, img_file in enumerate(image_files):
                    chunk_key = f"attachment_image_{img_idx}"
                    # Check both new per-image key and legacy single key
                    if embedding_exists(conn, msg_id, att.id, chunk_key, model, user_id=user_id):
                        continue
                    if img_idx == 0 and embedding_exists(
                        conn, msg_id, att.id, "attachment_image", model, user_id=user_id
                    ):
                        continue
                    ok, spent, remaining = check_budget(
                        conn, max_budget, user_id=user_id
                    )
                    if not ok:
                        logger.warning("Budget limit reached. Stopping.")
                        conn.close()
                        return total_embedded

                    try:
                        vector = _retry_api_call(embedder.embed_image, img_file)
                    except Exception as e:
                        failures.append((img_file, e))
                        continue

                    cost = estimate_cost(image_count=1)
                    record_cost(
                        conn,
                        operation="embed_image",
                        model=model,
                        input_tokens=0,
                        image_count=1,
                        estimated_cost_usd=cost,
                        message_id=msg_id,
                        user_id=user_id,
                    )

                    insert_embedding(
                        conn,
                        EmbeddingRecord(
                            id=None,
                            message_id=msg_id,
                            attachment_id=att.id,
                            chunk_type=chunk_key,
                            chunk_text=f"[Image: {img_file.name} from {att.filename}]",
                            embedding=embedding_to_blob(vector),
                            model=model,
                        ),
                        user_id=user_id,
                    )
                    total_embedded += 1

                if failures:
                    _record_image_failures(conn, att.id, failures, user_id=user_id)
                elif att.embed_error:
                    clear_image_embed_retry(conn, att.id, user_id=user_id)

    conn.close()
    logger.info(f"Embedded {total_embedded} chunks total")
    return total_embedded
