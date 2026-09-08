"""Remote parsing stays opt-in and never trusts a provider with local identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, Dict, List

import httpx
import pytest

import agent.rag.parsing.remote as remote_module
from agent.rag.parsing.models import ParseLimits, SourceAsset
from agent.rag.parsing.remote import HTTPDocumentParser


def _asset(data: bytes = b"image bytes", media_type: str = "image/png") -> SourceAsset:
    return SourceAsset(
        filename="private-patient-name.png", media_type=media_type,
        sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
        asset_id="local-asset", storage_key="assets/local-asset/original.png",
    )


def _payload() -> Dict[str, Any]:
    return {
        "parser_version": "ocr-2.1",
        "blocks": [{
            "text": "原始说明书片段：0.5 mg。", "block_type": "paragraph",
            "section_path": ["说明书", "单位示例"],
            "source_regions": [{"page": 1, "bbox": [10, 20, 100, 120]}],
            "extraction_method": "ocr",
        }],
        "warnings": ["Please verify the original source."],
    }


class _BytesStream(httpx.SyncByteStream):
    def __init__(self, chunks: List[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    def __iter__(self) -> Any:
        yield from self.chunks

    def close(self) -> None:
        self.closed = True


def _response(payload: Any, **kwargs: Any) -> httpx.Response:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return httpx.Response(
        200, headers={"Content-Type": "application/json"},
        stream=_BytesStream([body]), **kwargs,
    )


def _parser(payload: Any, **kwargs: Any) -> HTTPDocumentParser:
    return HTTPDocumentParser(
        "https://parser.example/v1", "test-key", allow_remote=True,
        transport=httpx.MockTransport(lambda request: _response(payload)), **kwargs,
    )


def test_http_json_preserves_asset_provenance_and_requires_human_review() -> None:
    payload = _payload()
    payload.update({"asset": {"asset_id": "attacker", "storage_key": "../secret"}, "requires_review": False, "metadata": {"api_key": "provider-secret"}})
    payload["blocks"][0]["block_id"] = "external-id"
    payload["blocks"][0]["metadata"] = {"path": "../secret"}
    asset = _asset()
    result = _parser(payload).parse(b"image bytes", asset)
    assert result.asset == asset
    assert result.asset is not asset
    assert result.requires_review is True
    assert set(result.metadata) == {"configuration_fingerprint"}
    assert result.blocks[0].metadata == {}
    assert result.blocks[0].block_id != "external-id"
    assert result.blocks[0].source_regions[0].page == 1
    assert result.blocks[0].source_regions[0].bbox == [10.0, 20.0, 100.0, 120.0]
    assert result.blocks[0].text == payload["blocks"][0]["text"]
    assert result.parser_name == "http_json_image"
    assert result.parser_version == "http-json-v1/ocr-2.1"
    result.validate()


def test_http_json_upload_contract_has_generic_filename_and_no_url_credentials() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(_payload())

    parser = HTTPDocumentParser(
        "https://parser.example/v1/", "test-key", endpoint="parse",
        allow_remote=True, model="ocr-small", transport=httpx.MockTransport(handler),
    )
    parser.parse(b"image bytes", _asset())
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://parser.example/v1/parse"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["Accept-Encoding"] == "identity"
    assert b'name="model"' in request.content
    assert b"ocr-small" in request.content
    assert b'name="file"; filename="source.bin"' in request.content
    assert b"Content-Type: image/png" in request.content
    assert b"private-patient-name" not in request.content
    assert b"storage_key" not in request.content
    assert set(request.extensions["timeout"].values()) == {60.0}


def test_audio_blocks_preserve_transcript_timestamps() -> None:
    data = b"audio bytes"
    payload = {"blocks": [{"text": "Transcription.", "source_regions": [{"start_seconds": 1.2, "end_seconds": 3.4}]}]}
    result = _parser(payload, media_type_family="audio").parse(data, _asset(data, "audio/wav"))
    assert result.blocks[0].block_type == "transcript"
    assert result.blocks[0].extraction_method == "asr"
    assert result.blocks[0].source_regions[0].start_seconds == 1.2
    assert result.blocks[0].source_regions[0].end_seconds == 3.4
    assert result.requires_review is True


@pytest.mark.parametrize("block_type", ["paragraph", "caption", "image"])
def test_missing_image_method_is_unverified_not_ocr(block_type: str) -> None:
    payload = {"blocks": [{"text": "Provider image description.", "block_type": block_type}]}
    result = _parser(payload).parse(b"image bytes", _asset())
    assert result.blocks[0].extraction_method == "image_unverified"
    assert any("original image" in warning for warning in result.warnings)
    assert result.requires_review is True


@pytest.mark.parametrize("block_type", ["paragraph", "caption", "image"])
def test_explicit_provider_ocr_label_is_preserved_but_still_requires_review(block_type: str) -> None:
    payload = {"blocks": [{"text": "Provider text.", "block_type": block_type, "extraction_method": "ocr"}]}
    result = _parser(payload).parse(b"image bytes", _asset())
    assert result.blocks[0].extraction_method == "ocr"
    assert result.requires_review is True
    if block_type in {"caption", "image"}:
        assert any("original image" in warning for warning in result.warnings)


def test_unverified_image_warning_is_added_once_for_many_blocks() -> None:
    payload = {"blocks": [{"text": "One description."}, {"text": "Another description."}]}
    result = _parser(payload).parse(b"image bytes", _asset())
    assert len(result.warnings) == 1


def test_configuration_fingerprint_changes_with_url_or_model_but_not_credentials() -> None:
    def fingerprint(base_url: str = "https://parser.example/v1", api_key: str = "first-secret", model: str = "first-model") -> str:
        parser = HTTPDocumentParser(
            base_url, api_key, model=model, allow_remote=True,
            transport=httpx.MockTransport(lambda request: _response(_payload())),
        )
        result = parser.parse(b"image bytes", _asset())
        assert set(result.metadata) == {"configuration_fingerprint"}
        value = result.metadata["configuration_fingerprint"]
        assert len(value) == 64
        assert all(character in "0123456789abcdef" for character in value)
        return value

    baseline = fingerprint()
    assert baseline == fingerprint(api_key="rotated-secret")
    assert baseline != fingerprint(model="second-model")
    assert baseline != fingerprint(base_url="https://second-parser.example/v1")


def test_default_remote_opt_in_rejects_before_transport() -> None:
    def forbidden(request: httpx.Request) -> httpx.Response:
        pytest.fail("Disabled remote parser attempted a request.")

    parser = HTTPDocumentParser("https://parser.example", "", transport=httpx.MockTransport(forbidden))
    with pytest.raises(ValueError, match="disabled"):
        parser.parse(b"image bytes", _asset())


@pytest.mark.parametrize("base_url,endpoint", [
    ("", "/parse"), ("https://parser.example", ""),
    ("http://parser.example", "/parse"), ("file:///tmp/file", "/parse"),
    ("https://name:secret@parser.example", "/parse"),
    ("https://parser.example?api_key=secret", "/parse"),
    ("https://parser.example#secret", "/parse"),
    ("https://parser.example:invalid", "/parse"),
    ("https://parser.example\\secret", "/parse"),
    ("https://parser.example/../other", "/parse"),
    ("https://parser.example/%2e%2e", "/parse"),
    ("https://parser.example", "//evil.example/parse"),
    ("https://parser.example", "https://evil.example/parse"),
    ("https://parser.example", "/../parse"),
    ("https://parser.example", "/%2e%2e/parse"),
    ("https://parser.example", "/parse?api_key=secret"),
    ("https://parser.example", "/parse#secret"),
    ("https://parser.example", "/parse\\other"),
    ("https://parser.example", "/"),
])
def test_unsafe_url_configuration_is_rejected_without_exposing_it(base_url: str, endpoint: str) -> None:
    with pytest.raises(ValueError) as error:
        HTTPDocumentParser(base_url, "test-key", endpoint=endpoint)
    assert "secret" not in str(error.value)
    assert "test-key" not in str(error.value)


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:8765", "http://localhost:8765", "http://[::1]:8765"])
def test_http_loopback_service_can_run_without_authentication(base_url: str) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(_payload())

    parser = HTTPDocumentParser(base_url, "", allow_remote=True, transport=httpx.MockTransport(handler))
    parser.parse(b"image bytes", _asset())
    assert "Authorization" not in requests[0].headers


@pytest.mark.parametrize("asset_change,data", [
    ({"media_type": "audio/wav"}, b"image bytes"),
    ({"media_type": "image/png\r\nsecret: x"}, b"image bytes"),
    ({"size_bytes": 2}, b"image bytes"),
    ({"sha256": "0" * 64}, b"image bytes"),
    ({"storage_key": "../secret"}, b"image bytes"),
    ({"filename": "C:/patient.png"}, b"image bytes"),
    ({}, b""),
])
def test_invalid_inputs_are_rejected_before_upload(asset_change: Dict[str, Any], data: bytes) -> None:
    def forbidden(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid input attempted a request.")

    parser = HTTPDocumentParser("https://parser.example", "", allow_remote=True, transport=httpx.MockTransport(forbidden))
    with pytest.raises(ValueError):
        parser.parse(data, replace(_asset(), **asset_change))


def test_file_byte_limit_rejects_before_upload() -> None:
    def forbidden(request: httpx.Request) -> httpx.Response:
        pytest.fail("Oversized file attempted a request.")

    parser = HTTPDocumentParser("https://parser.example", "", allow_remote=True, limits=ParseLimits(max_file_bytes=2), transport=httpx.MockTransport(forbidden))
    with pytest.raises(ValueError):
        parser.parse(b"image bytes", _asset())


@pytest.mark.parametrize("status", [301, 302, 307, 400, 401, 429, 500, 503])
def test_http_failures_are_not_retried_or_followed_and_do_not_leak_body(status: int) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, headers={"Location": "https://evil.example/secret"}, text="private-provider-secret")

    parser = HTTPDocumentParser("https://parser.example", "test-key", allow_remote=True, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError) as error:
        parser.parse(b"image bytes", _asset())
    assert len(calls) == 1
    assert "private-provider-secret" not in str(error.value)
    assert "evil.example" not in str(error.value)
    assert "test-key" not in str(error.value)


def test_transport_errors_are_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private-patient-data https://secret.example?api_key=secret", request=request)

    parser = HTTPDocumentParser("https://parser.example", "test-key", allow_remote=True, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError) as error:
        parser.parse(b"image bytes", _asset())
    assert str(error.value) == "Remote parser request failed."
    assert error.value.__suppress_context__ is True


@pytest.mark.parametrize("headers", [
    {"Content-Type": "text/html"},
    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
    {"Content-Type": "application/json", "Content-Length": "9999999999999999999999999"},
    {"Content-Type": "application/json", "Content-Length": "invalid-secret"},
])
def test_invalid_response_headers_reject_without_reading_body(headers: Dict[str, str]) -> None:
    class ForbiddenStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            pytest.fail("Rejected response body was read.")
            yield b""

    parser = HTTPDocumentParser("https://parser.example", "", allow_remote=True, transport=httpx.MockTransport(lambda request: httpx.Response(200, headers=headers, stream=ForbiddenStream())))
    with pytest.raises(RuntimeError) as error:
        parser.parse(b"image bytes", _asset())
    assert "secret" not in str(error.value)


def test_streaming_response_byte_limit_is_enforced_even_without_content_length() -> None:
    stream = _BytesStream([b"x" * 70, b"y" * 70])
    parser = HTTPDocumentParser(
        "https://parser.example", "", allow_remote=True,
        limits=ParseLimits(max_response_bytes=100),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"Content-Type": "application/json"}, stream=stream)),
    )
    with pytest.raises(RuntimeError, match="byte limit"):
        parser.parse(b"image bytes", _asset())
    assert stream.closed is True


@pytest.mark.parametrize("block_change", [
    {"text": 123}, {"text": ""}, {"text": "\ud800"}, {"text": "contains\x00null"},
    {"block_type": "unknown"}, {"section_path": "not a list"},
    {"section_path": [1]}, {"section_path": ["section"] * 33},
    {"extraction_method": "../../secret"},
    {"source_regions": [{"page": True}]}, {"source_regions": [{"page": 0}]},
    {"source_regions": [{"page": 201}]}, {"source_regions": [{"page": 1.5}]},
    {"source_regions": [{"page": 1, "bbox": [False, 0, 1, 1]}]},
    {"source_regions": [{"page": 1, "bbox": [0, 0, 1]}]},
    {"source_regions": [{"page": 1, "bbox": [1, 2, 0, 1]}]},
    {"source_regions": [{"page": 1, "bbox": [0, 0, float("inf"), 1]}]},
    {"source_regions": [{"page": 1, "bbox": [0, 0, float("nan"), 1]}]},
    {"source_regions": [{"page": 1, "bbox": [0, 0, 1e100, 1]}]},
    {"source_regions": [{"bbox": [0, 0, 1, 1]}]},
    {"source_regions": [{"start_seconds": 1}]},
    {"source_regions": [{"start_seconds": 2, "end_seconds": 1}]},
    {"source_regions": [{"start_seconds": -1, "end_seconds": 1}]},
    {"source_regions": [{"start_seconds": True, "end_seconds": 1}]},
    {"source_regions": [{}]}, {"source_regions": ["not an object"]},
])
def test_malformed_or_unbounded_facts_are_rejected_not_silently_truncated(block_change: Dict[str, Any]) -> None:
    payload = _payload()
    payload["blocks"][0].update(block_change)
    body = json.dumps(payload, ensure_ascii=True).encode("ascii")
    parser = HTTPDocumentParser("https://parser.example", "", allow_remote=True, transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"Content-Type": "application/json"}, stream=_BytesStream([body]))))
    with pytest.raises(ValueError, match="invalid or oversized"):
        parser.parse(b"image bytes", _asset())


@pytest.mark.parametrize("payload", [
    None, [], {}, {"blocks": []}, {"blocks": "not a list"},
    {"blocks": ["not an object"]},
    {"blocks": [{"text": "ok"}], "parser_version": "../../secret"},
    {"blocks": [{"text": "ok"}], "warnings": "private-secret"},
    {"blocks": [{"text": "ok"}], "warnings": [123]},
])
def test_invalid_payload_shape_is_sanitized(payload: Any) -> None:
    with pytest.raises(ValueError) as error:
        _parser(payload).parse(b"image bytes", _asset())
    assert str(error.value) == "Remote parser returned an invalid or oversized document payload."


@pytest.mark.parametrize("limits,payload", [
    (ParseLimits(max_blocks=1), {"blocks": [{"text": "a"}, {"text": "b"}]}),
    (ParseLimits(max_output_chars=3), {"blocks": [{"text": "abcd"}]}),
    (ParseLimits(max_output_chars=3), {"blocks": [{"text": "ab"}, {"text": "cd"}]}),
])
def test_output_limits_reject_whole_document(limits: ParseLimits, payload: Any) -> None:
    with pytest.raises(ValueError, match="invalid or oversized"):
        _parser(payload, limits=limits).parse(b"image bytes", _asset())


def test_environment_proxy_settings_do_not_affect_remote_parser(monkeypatch: Any) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://invalid.invalid:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://invalid.invalid:1")
    calls = []
    original = httpx.Client

    class InspectClient(original):
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "Client", InspectClient)
    _parser(_payload()).parse(b"image bytes", _asset())
    assert calls[0]["trust_env"] is False
    assert calls[0]["follow_redirects"] is False


def test_elapsed_response_deadline_is_checked_between_reads(monkeypatch: Any) -> None:
    times = iter([0.0, 61.0])
    monkeypatch.setattr(remote_module.time, "monotonic", lambda: next(times))
    with pytest.raises(RuntimeError, match="deadline"):
        _parser(_payload()).parse(b"image bytes", _asset())


def test_in_memory_transport_can_supply_a_preloaded_json_response() -> None:
    parser = HTTPDocumentParser(
        "https://parser.example", "", allow_remote=True,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_payload())),
    )
    assert parser.parse(b"image bytes", _asset()).blocks[0].text


@pytest.mark.parametrize("body", [
    b'{"blocks":[{"text":"first","text":"second"}]}',
    b'{"blocks":[{"text":"ok"}],"metadata":{"x":1e999}}',
    b'{"blocks":[{"text":"ok"}],"metadata":{"x":NaN}}',
    b'{"blocks":', b'\xff\xfeinvalid-json',
])
def test_ambiguous_or_nonfinite_json_is_rejected_without_returning_provider_text(body: bytes) -> None:
    parser = HTTPDocumentParser(
        "https://parser.example", "", allow_remote=True,
        transport=httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"Content-Type": "application/json"}, stream=_BytesStream([body]),
        )),
    )
    with pytest.raises(ValueError, match="invalid or oversized"):
        parser.parse(b"image bytes", _asset())
