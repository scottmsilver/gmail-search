from datetime import datetime
from unittest.mock import MagicMock

from click.testing import CliRunner
from PIL import Image
import pytest

from gmail_search.store.db import get_connection
from gmail_search.store.models import Attachment, Message
from gmail_search.store.queries import upsert_attachment, upsert_message


def _attachment(conn, tmp_path, name="image", *, owner="u_test_bootstrap", text=None, description=None):
    upsert_message(conn, Message(
        id=name, thread_id=name, from_addr="sender@example.com", to_addr="test@example.com",
        subject="Attached screenshot", body_text="See attachment", body_html="", date=datetime(2026, 1, 1),
        labels=[], history_id=1, raw_json="{}",
    ), user_id=owner)
    image = tmp_path / f"{name}.png"
    Image.new("RGB", (8, 8), "white").save(image)
    return upsert_attachment(conn, Attachment(
        id=None, message_id=name, filename=image.name, mime_type="image/png", size_bytes=image.stat().st_size,
        raw_path=str(image), image_path=str(image), extracted_text=text, image_description=description,
    ), user_id=owner)


def _fake_ocr(monkeypatch, *, text="Reference 123", description="An invoice screenshot."):
    from gmail_search.extract import ExtractResult

    fake = MagicMock(side_effect=lambda mime, path, config: ExtractResult(
        text=text, images=[path], description=description,
    ))
    monkeypatch.setattr("gmail_search.extract.dispatch", fake)
    return fake


def test_backfill_persists_text_and_caption_and_is_idempotent(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)
    fake = _fake_ocr(monkeypatch, text="Reference\x00 123", description="Invoice\x00 screenshot.")

    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", limit=1)

    assert result == {"selected": 1, "success": 1, "empty": 0, "failed": 0, "skipped": 0,
                      "attachment_ids": [att_id], "next_before_id": att_id}
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT extracted_text, image_description, image_path FROM attachments WHERE id = %s", (att_id,)).fetchone()
    assert row["extracted_text"] == "Reference 123"
    assert row["image_description"] == "Invoice screenshot."
    assert row["image_path"] == str(tmp_path / "image.png")
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")["selected"] == 0
    assert fake.call_count == 1


@pytest.mark.parametrize("text,description", [("", "A photo without text."), ("", "")])
def test_backfill_successful_empty_text_is_not_retried(db_backend, tmp_path, monkeypatch, text, description):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)
    fake = _fake_ocr(monkeypatch, text=text, description=description)
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")
    assert result["empty"] == 1
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT extracted_text, image_description FROM attachments WHERE id = %s", (att_id,)).fetchone()
    assert row["extracted_text"] == ""
    assert row["image_description"] == description
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")["selected"] == 0
    assert fake.call_count == 1


def test_backfill_owner_ids_limit_and_dry_run(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO users (id, email) VALUES ('other', 'other@example.com')")
        own_a = _attachment(conn, tmp_path, "own-a")
        own_b = _attachment(conn, tmp_path, "own-b")
        foreign = _attachment(conn, tmp_path, "foreign", owner="other")
    fake = _fake_ocr(monkeypatch)
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", attachment_ids=[own_a, own_b, foreign], limit=1, dry_run=True)
    assert result["selected"] == 1
    fake.assert_not_called()
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", attachment_ids=[own_b, foreign])
    assert result["selected"] == 1
    assert result["success"] == 1
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT id, extracted_text FROM attachments ORDER BY id").fetchall()
    assert {row["id"]: row["extracted_text"] for row in rows} == {own_a: None, own_b: "Reference 123", foreign: None}


def test_backfill_failure_is_retryable(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        _attachment(conn, tmp_path)
    _fake_ocr(monkeypatch, text=None, description=None)
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")
    assert result["failed"] == 1
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", dry_run=True)["selected"] == 1


def test_backfill_fills_only_missing_fields_and_preserves_concurrent_write(db_backend, tmp_path, monkeypatch):
    from gmail_search.extract import ExtractResult
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path, text="Existing transcription")

    def ocr(mime, path, config):
        with get_connection(db_path) as conn:
            conn.execute("UPDATE attachments SET extracted_text = 'Concurrent transcription' WHERE id = %s", (att_id,))
        return ExtractResult(text="Replacement transcription", images=[path], description="New caption")

    monkeypatch.setattr("gmail_search.extract.dispatch", ocr)
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")["success"] == 1
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT extracted_text, image_description FROM attachments WHERE id = %s", (att_id,)).fetchone()
    assert row["extracted_text"] == "Concurrent transcription"
    assert row["image_description"] == "New caption"


def test_backfill_completed_concurrent_write_is_skipped(db_backend, tmp_path, monkeypatch):
    from gmail_search.extract import ExtractResult
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)

    def ocr(mime, path, config):
        with get_connection(db_path) as conn:
            conn.execute("UPDATE attachments SET extracted_text = 'Concurrent text', image_description = 'Concurrent caption' WHERE id = %s", (att_id,))
        return ExtractResult(text="Replacement", description="Replacement", images=[path])

    monkeypatch.setattr("gmail_search.extract.dispatch", ocr)
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")
    assert result["skipped"] == 1
    assert result["success"] == 0


def test_ingestion_and_on_demand_persist_empty_ocr_and_description(db_backend, tmp_path, monkeypatch):
    from gmail_search.cli import _extract_pending_attachments
    from gmail_search.store.queries import extract_attachment_on_demand

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        first = _attachment(conn, tmp_path, "first")
        second = _attachment(conn, tmp_path, "second")
        conn.execute("UPDATE attachments SET image_path = NULL")
    fake = _fake_ocr(monkeypatch, text="", description="A diagram without labels.")
    with get_connection(db_path) as conn:
        assert extract_attachment_on_demand(conn, first, config={}, user_id="u_test_bootstrap") is not None
        assert extract_attachment_on_demand(conn, first, config={}, user_id="u_test_bootstrap") is None
        assert _extract_pending_attachments(conn, {}, user_id="u_test_bootstrap") == 1
        rows = conn.execute("SELECT id, extracted_text, image_description FROM attachments ORDER BY id").fetchall()
    assert [row["id"] for row in rows] == [first, second]
    assert all(row["extracted_text"] == "" and row["image_description"] == "A diagram without labels." for row in rows)
    assert fake.call_count == 2


def test_cli_selects_explicit_account_and_exposes_bounded_filters(db_backend, tmp_path, monkeypatch):
    from gmail_search.cli import main

    with get_connection(db_backend["db_path"]) as conn:
        conn.execute("INSERT INTO users (id, email) VALUES ('selected', 'selected@example.com')")
        att_id = _attachment(conn, tmp_path, "selected-image", owner="selected")
    fake = _fake_ocr(monkeypatch)
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), "ocr-images", "--email", "selected@example.com",
                                       "--attachment-id", str(att_id), "--limit", "1", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "selected@example.com" in result.output
    assert "selected=1" in result.output
    assert f"attachment_ids={att_id}" in result.output
    assert f"next_before_id={att_id}" in result.output
    fake.assert_not_called()


def test_cli_requires_account_instead_of_implicit_owner(monkeypatch, tmp_path):
    from gmail_search.cli import main

    monkeypatch.delenv("GMS_BOOTSTRAP_EMAIL", raising=False)
    monkeypatch.setattr("gmail_search.cli._setup_context", lambda *args, **kwargs: None)
    result = CliRunner().invoke(main, ["ocr-images"])
    assert result.exit_code == 2
    assert "--email" in result.output


def test_backfill_cursor_progresses_past_failed_newer_images(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        older = _attachment(conn, tmp_path, "older")
        newer = _attachment(conn, tmp_path, "newer")
    _fake_ocr(monkeypatch, text=None, description=None)
    first = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", limit=1)
    assert first["attachment_ids"] == [newer]
    assert first["failed"] == 1
    second = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", limit=1, before_id=first["next_before_id"])
    assert second["attachment_ids"] == [older]
    assert second["failed"] == 1
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap", before_id=older)["selected"] == 0


def test_backfill_real_extractor_makes_existing_image_embedding_searchable(db_backend, tmp_path, monkeypatch):
    import json

    import httpx

    from gmail_search.ocr_images import backfill_image_ocr
    from gmail_search.store.models import EmbeddingRecord
    from gmail_search.store.queries import insert_embedding, search_fts

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)
        insert_embedding(conn, EmbeddingRecord(
            id=None, message_id="image", attachment_id=att_id, chunk_type="attachment_image_0",
            chunk_text="existing image", embedding=b"\x00" * 12, model="test-model",
        ), user_id="u_test_bootstrap")
    calls = []

    def post(self, url, **kwargs):
        calls.append(kwargs["json"])
        content = json.dumps({"text": "Sablequartz 421", "description": "A violet receipt."})
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        })

    monkeypatch.setattr("httpx.Client.post", post)
    result = backfill_image_ocr(db_path, {"openrouter_key": "fake-key"}, user_id="u_test_bootstrap")

    assert result["success"] == 1
    assert len(calls) == 1
    with get_connection(db_path) as conn:
        assert "image" in search_fts(conn, "Sablequartz", user_id="u_test_bootstrap")
        assert search_fts(conn, "Sablequartz", user_id="foreign") == {}
        assert search_fts(conn, "violet", user_id="u_test_bootstrap") == {}


def test_backfill_uses_existing_image_path_if_raw_file_is_missing(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)
        conn.execute("UPDATE attachments SET raw_path = 'missing.heic', mime_type = 'image/heic' WHERE id = %s", (att_id,))
    fake = _fake_ocr(monkeypatch)
    assert backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")["success"] == 1
    assert fake.call_args.args[0] == "application/octet-stream"
    assert fake.call_args.args[1] == tmp_path / "image.png"


def test_backfill_generic_pdf_page_directory_is_not_image_ocr_work(db_backend, tmp_path, monkeypatch):
    from gmail_search.ocr_images import backfill_image_ocr

    db_path = db_backend["db_path"]
    raw_pdf = tmp_path / "document.pdf"
    raw_pdf.write_bytes(b"%PDF-1.4")
    pages_dir = tmp_path / "document_pages"
    pages_dir.mkdir()
    with get_connection(db_path) as conn:
        att_id = _attachment(conn, tmp_path)
        conn.execute(
            "UPDATE attachments SET mime_type = 'application/octet-stream', filename = 'document.pdf', "
            "raw_path = %s, image_path = %s WHERE id = %s", (str(raw_pdf), str(pages_dir), att_id),
        )
    fake = _fake_ocr(monkeypatch)
    result = backfill_image_ocr(db_path, {}, user_id="u_test_bootstrap")
    assert result["success"] == 0
    assert result["skipped"] == 1
    fake.assert_not_called()
