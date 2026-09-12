"""Exercise the real job adapter without uploading fixtures or spending API quota."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from agent.rag.parsing.models import ParseLimits, SourceAsset
from agent.rag.parsing.paddle import PaddleOCRParser, PaddleOCRPendingJob, _table_text
from app.parsing_config import ParsingConfig
from app.rag_parsing import build_parser_registry


DATA = b"\x89PNG\r\n\x1a\nfixture"
ASSET = SourceAsset("private-original.png", "image/png", hashlib.sha256(DATA).hexdigest(), len(DATA))
HTML = "<table><tr><td>Task</td><td>Days</td></tr><tr><td>Alpha</td><td>2.5</td></tr><tr><td>Total</td><td>2.5</td></tr></table>"


def _layout():
    return [{"errorCode": 0, "result": {"layoutParsingResults": [{"prunedResult": {"parsing_res_list": [
        {"block_label": "table", "block_content": HTML, "block_bbox": [10, 20, 800, 400]},
    ]}}]}}]


def _parser(records=None, *, status=None, result_url="https://results.bcebos.com/result.jsonl?signature=hidden", limits=ParseLimits(), **kwargs):
    calls = []
    records = _layout() if records is None else records
    def handle(request):
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"code": 0, "data": {"jobId": "job-1"}})
        if request.url.path.endswith("/job-1"):
            return httpx.Response(200, json={"code": 0, "data": status or {"state": "done", "resultUrl": {"jsonUrl": result_url}}})
        return httpx.Response(200, content="\n".join(json.dumps(row) for row in records))
    return PaddleOCRParser("https://paddleocr.aistudio-app.com/api/v2/ocr/jobs", "private-token", model="PaddleOCR-VL-1.6",
                           allow_remote=True, transport=httpx.MockTransport(handle), limits=limits, **kwargs), calls


def test_job_protocol_preserves_cells_and_provenance_without_forwarding_credentials() -> None:
    parser, calls = _parser(options={"useDocUnwarping": False})
    result = parser.parse(DATA, ASSET)
    assert len(calls) == 3
    assert calls[0].url.path == "/api/v2/ocr/jobs"
    assert b"private-original" not in calls[0].content
    assert b"PaddleOCR-VL-1.6" in calls[0].content
    assert b'"useDocUnwarping": false' in calls[0].content
    assert calls[0].headers["Authorization"] == calls[1].headers["Authorization"] == "Bearer private-token"
    assert "Authorization" not in calls[2].headers
    assert "| Task | Days |" in result.blocks[0].text
    assert "| Alpha | 2.5 |" in result.blocks[0].text
    assert result.blocks[0].source_regions[0].bbox == [10, 20, 800, 400]
    assert result.asset == ASSET and result.asset is not ASSET
    assert result.requires_review
    assert "private-token" not in json.dumps(result.to_dict())
    assert "signature=" not in json.dumps(result.to_dict())


def test_registry_selects_paddleocr_and_preserves_remote_opt_in() -> None:
    config = ParsingConfig.from_env({"RAG_IMAGE_PARSER_PROVIDER": "paddleocr", "RAG_IMAGE_PARSER_BASE_URL": "https://paddleocr.aistudio-app.com",
        "RAG_IMAGE_PARSER_API_KEY": "token", "RAG_IMAGE_PARSER_MODEL": "PaddleOCR-VL-1.6"})
    registry = build_parser_registry(config)
    with pytest.raises(ValueError, match="disabled"):
        registry.parse(DATA, ASSET)


def test_timeout_keeps_job_identifier_and_never_resubmits() -> None:
    parser, calls = _parser(status={"state": "pending"}, limits=ParseLimits(timeout_seconds=0.01))
    with pytest.raises(PaddleOCRPendingJob) as error:
        parser.parse(DATA, ASSET)
    assert error.value.job_id == "job-1"
    assert sum(call.method == "POST" for call in calls) == 1


@pytest.mark.parametrize("url", ["http://results.bcebos.com/x", "https://evil.test/x", "https://user:password@results.bcebos.com/x", "https://results.bcebos.com:444/x"])
def test_untrusted_result_locations_are_rejected_without_fetch(url: str) -> None:
    parser, calls = _parser(result_url=url)
    with pytest.raises(ValueError, match="untrusted"):
        parser.parse(DATA, ASSET)
    assert len(calls) == 2


@pytest.mark.parametrize("state", ["failed", "unknown"])
def test_failed_or_unknown_jobs_do_not_publish_partial_results(state: str) -> None:
    parser, calls = _parser(status={"state": state, "errorMsg": "private-token"})
    with pytest.raises((RuntimeError, ValueError)) as error:
        parser.parse(DATA, ASSET)
    assert "private-token" not in str(error.value)
    assert len(calls) == 2


def test_bounded_response_rejects_excess_data() -> None:
    parser, _ = _parser(limits=ParseLimits(max_response_bytes=200))
    with pytest.raises(ValueError, match="max_response_bytes"):
        parser.parse(DATA, ASSET)


def test_plain_ocr_lines_are_not_promoted_to_table_cells() -> None:
    records = [{"result": {"ocrResults": [{"prunedResult": {"rec_texts": ["Alpha", "2.5"], "rec_boxes": [[0, 0, 20, 10], [40, 0, 60, 10]]}}]}}]
    parser, _ = _parser(records)
    result = parser.parse(DATA, ASSET)
    assert [block.text for block in result.blocks] == ["Alpha", "2.5"]
    assert all(block.block_type == "text" for block in result.blocks)
    assert any("not verified table" in warning for warning in result.warnings)


def test_markdown_fallback_preserves_prose_and_separate_tables() -> None:
    text = "Before.\n" + HTML + "\nBetween.\n" + HTML + "\nAfter."
    parser, _ = _parser([{"result": {"layoutParsingResults": [{"markdown": {"text": text}}]}}])
    result = parser.parse(DATA, ASSET)
    assert all(part in result.blocks[0].text for part in ("Before.", "Between.", "After."))
    assert result.blocks[0].text.count("| Task | Days |") == 2


@pytest.mark.parametrize("html", ["<table><tr><td colspan='2'>Merged</td></tr></table>", "<table><tr><td>A</td></tr>"])
def test_complex_or_incomplete_tables_are_not_silently_flattened(html: str) -> None:
    with pytest.raises(ValueError, match="table"):
        _table_text(html, [])


def test_options_change_parsing_fingerprint() -> None:
    first, _ = _parser(options={"useDocUnwarping": False})
    second, _ = _parser(options={"useDocUnwarping": True})
    assert first.parse(DATA, ASSET).metadata != second.parse(DATA, ASSET).metadata


@pytest.mark.parametrize("value", ['{"unknown":true}', '{"useDocUnwarping":"false"}', '[]', 'invalid'])
def test_invalid_preprocessing_options_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        ParsingConfig.from_env({"RAG_IMAGE_PARSER_OPTIONS": value})


def test_network_timeout_after_submission_retains_job_id() -> None:
    calls = []
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"code": 0, "data": {"jobId": "job-1"}})
        raise httpx.ReadTimeout("private-token", request=request)
    parser = PaddleOCRParser("https://paddleocr.aistudio-app.com", "private-token", model="PaddleOCR-VL-1.6",
                             allow_remote=True, transport=httpx.MockTransport(handle))
    with pytest.raises(PaddleOCRPendingJob) as error:
        parser.parse(DATA, ASSET)
    assert error.value.job_id == "job-1"
    assert "private-token" not in str(error.value)
    assert len(calls) == 2


@pytest.mark.parametrize("html", ["<table><tr><td>A<td>B</td></tr></table>", "<table><tr><td>A</td></table>"])
def test_missing_cell_or_row_closures_cannot_silently_drop_content(html: str) -> None:
    with pytest.raises(ValueError, match="table"):
        _table_text(html, [])


def test_yaml_deadline_stops_pending_jobs_even_with_long_legacy_env_timeout(tmp_path: Path) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text("ocr:\n  timeout_seconds: 0.01\n", encoding="utf-8")
    calls = []
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        data = {"jobId": "yaml-job"} if request.method == "POST" else {"state": "pending"}
        return httpx.Response(200, json={"code": 0, "data": data})
    config = ParsingConfig.from_env({
        "AGENT_CONFIG_PATH": str(path), "RAG_PARSE_TIMEOUT_SECONDS": "900", "RAG_ALLOW_REMOTE_PARSING": "1",
        "RAG_IMAGE_PARSER_PROVIDER": "paddleocr", "RAG_IMAGE_PARSER_BASE_URL": "https://paddleocr.aistudio-app.com",
        "RAG_IMAGE_PARSER_API_KEY": "fake-key", "RAG_IMAGE_PARSER_MODEL": "PaddleOCR-VL-1.6",
    })
    registry = build_parser_registry(config, transport=httpx.MockTransport(handle))
    with pytest.raises(PaddleOCRPendingJob) as error:
        registry.parse(DATA, ASSET)
    assert error.value.job_id == "yaml-job"
    assert sum(request.method == "POST" for request in calls) == 1
