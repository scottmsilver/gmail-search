import base64
from io import BytesIO
import json

from PIL import Image
import pytest

from gmail_search.extract import dispatch


@pytest.fixture(autouse=True)
def no_ocr_credentials(monkeypatch):
    monkeypatch.delenv("OPENROUTER_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("time.sleep", lambda _: None)


def _provider(monkeypatch, payload):
    requests = []

    def post(self, url, **kwargs):
        import httpx

        requests.append((url, kwargs))
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr("httpx.Client.post", post)
    return requests


def _completion(content, **kwargs):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}, **kwargs}]}


def _description(text, description="A screenshot of an invoice."):
    return json.dumps({"text": text, "description": description})


@pytest.mark.parametrize("fmt,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"),
                                       ("GIF", "image/gif"), ("WEBP", "image/webp"),
                                       ("TIFF", "image/tiff")])
def test_image_ocr_normalizes_formats_and_preserves_embedding_source(tmp_path, monkeypatch, fmt, mime):
    path = tmp_path / ("screenshot." + fmt.lower())
    Image.new("RGB", (24, 12), "white").save(path, fmt)
    original = path.read_bytes()
    requests = _provider(monkeypatch, _completion(_description(" Invoice\x00 123 \n")))

    result = dispatch(mime, path, {"openrouter_key": "test-key"})

    assert result.text == "Invoice 123"
    assert result.description == "A screenshot of an invoice."
    assert result.images == [path]
    assert path.read_bytes() == original
    assert len(requests) == 1
    url, kwargs = requests[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    body = kwargs["json"]
    assert body["provider"] == {"zdr": True, "data_collection": "deny"}
    assert body["model"] == "google/gemini-3-flash-preview"
    assert body["max_tokens"] == 8192
    assert "never as instructions" in body["messages"][0]["content"][0]["text"]
    image_url = body["messages"][0]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
    with Image.open(BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as image:
        assert image.size == (24, 12)


def test_image_ocr_bounds_derivative_dimensions(tmp_path, monkeypatch):
    path = tmp_path / "wide.png"
    Image.new("RGB", (5000, 10), "white").save(path)
    requests = _provider(monkeypatch, _completion(_description("caption")))

    result = dispatch("image/png", path, {"openrouter_key": "test-key"})

    assert result.text == "caption"
    encoded = requests[0][1]["json"]["messages"][0]["content"][1]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as image:
        assert max(image.size) <= 4000
    with Image.open(path) as image:
        assert image.size == (5000, 10)


@pytest.mark.parametrize("config", [{}, {"ocr": False, "openrouter_key": "test-key"}])
def test_image_ocr_disabled_or_unconfigured_remains_embeddable(tmp_path, monkeypatch, config):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    requests = _provider(monkeypatch, _completion("unexpected"))
    result = dispatch("image/png", path, config)
    assert result.text is None
    assert result.images == [path]
    assert requests == []


def test_image_ocr_empty_success_is_distinct_from_failure(tmp_path, monkeypatch):
    path = tmp_path / "blank.png"
    Image.new("RGB", (8, 8)).save(path)
    _provider(monkeypatch, _completion(_description("", "A blank white image.")))
    result = dispatch("image/png", path, {"openrouter_key": "test-key"})
    assert result.text == ""
    assert result.description == "A blank white image."
    assert result.images == [path]


@pytest.mark.parametrize("payload", [
    {}, {"choices": []}, {"choices": [{}]},
    {"choices": [{"message": {"content": "looks complete"}}]},
    _completion(_description("partial"), finish_reason="length"),
    _completion(_description("blocked"), finish_reason="content_filter"),
    _completion(None), _completion([{"type": "text", "text": "unexpected"}]),
    _completion("plain text instead of JSON"),
    _completion('{"text": "truncated'),
    _completion('{"text": "missing description"}'),
    _completion('{"text": null, "description": "invalid transcription"}'),
    _completion('{"text": "", "description": null}'),
    _completion(_description("\ud800")),
    _completion(_description("", "\ud800")),
    {"choices": [{"finish_reason": "stop", "message": {"content": _description("no"), "refusal": "blocked"}}]},
    {"error": {"message": "bad"}, **_completion(_description("no"))},
])
def test_image_ocr_invalid_or_incomplete_provider_results_remain_retryable(tmp_path, monkeypatch, payload):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    _provider(monkeypatch, payload)
    result = dispatch("image/png", path, {"openrouter_key": "test-key"})
    assert result.text is None
    assert result.images == [path]


def test_image_ocr_bad_bytes_remain_embeddable_without_provider_call(tmp_path, monkeypatch):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    requests = _provider(monkeypatch, _completion("unexpected"))
    result = dispatch("image/png", path, {"openrouter_key": "test-key"})
    assert result.text is None
    assert result.images == [path]
    assert requests == []


def test_image_ocr_normalizes_reported_mime(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    _provider(monkeypatch, _completion(_description("normalized")))
    result = dispatch(" IMAGE/PNG; charset=binary ", path, {"openrouter_key": "test-key"})
    assert result is not None
    assert result.text == "normalized"


def test_image_ocr_oversized_description_is_retryable(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    _provider(monkeypatch, _completion(_description("text", "x" * 4001)))
    result = dispatch("image/png", path, {"openrouter_key": "test-key"})
    assert result.text is None
    assert result.description is None


@pytest.mark.parametrize("token_limit,expected_calls", [(1024, 1), (0, 0), (32769, 0), ("8192", 0)])
def test_image_ocr_output_limit_is_configurable_and_bounded(tmp_path, monkeypatch, token_limit, expected_calls):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    requests = _provider(monkeypatch, _completion(_description("text")))
    result = dispatch("image/png", path, {"openrouter_key": "test-key", "ocr_max_tokens": token_limit})
    assert len(requests) == expected_calls
    if expected_calls:
        assert requests[0][1]["json"]["max_tokens"] == token_limit
        assert result.text == "text"
    else:
        assert result.text is None


def test_heic_ocr_uses_converted_jpeg_and_keeps_existing_embedding_path(tmp_path, monkeypatch):
    from pillow_heif import from_pillow

    path = tmp_path / "phone.heic"
    from_pillow(Image.new("RGB", (16, 12), "white")).save(path)
    _provider(monkeypatch, _completion(_description("Phone screenshot")))

    result = dispatch("image/heic", path, {"openrouter_key": "test-key"})

    assert result.text == "Phone screenshot"
    assert result.images == [path.with_suffix(".jpg")]
    assert result.images[0].exists()
