from __future__ import annotations

import pytest
import hashlib
import httpx
from pathlib import Path
from app.config import OCRConfig, load_agent_config
from app.rag_parsing import build_parser_registry

from app.parsing_config import ParsingConfig


def test_parsing_defaults_are_local_and_have_no_inherited_credentials():
    config = ParsingConfig.from_env({"OPENAI_API_KEY": "unrelated-chat-secret"})
    assert config.pdf_parser == "pypdf"
    assert not config.allow_remote
    assert config.image.provider == config.audio.provider == "disabled"
    assert config.image.api_key == config.audio.api_key == ""
    assert config.limits.max_pages == 200


def test_image_audio_settings_are_independent_and_secrets_are_not_in_repr():
    config = ParsingConfig.from_env({
        "RAG_IMAGE_PARSER_PROVIDER": "http_json",
        "RAG_IMAGE_PARSER_BASE_URL": "https://image.example.test/v1",
        "RAG_IMAGE_PARSER_API_KEY": "image-secret",
        "RAG_AUDIO_PARSER_BASE_URL": "https://audio.example.test/v2",
        "RAG_AUDIO_PARSER_API_KEY": "audio-secret",
        "RAG_ALLOW_REMOTE_PARSING": "1",
    })
    assert config.allow_remote
    assert config.image.api_key == "image-secret"
    assert config.audio.api_key == "audio-secret"
    assert "secret" not in repr(config)
    assert config.image.base_url != config.audio.base_url


@pytest.mark.parametrize("key,value", [
    ("RAG_PDF_PARSER", "cloud"), ("RAG_IMAGE_PARSER_PROVIDER", "guess-api"),
    ("RAG_ALLOW_REMOTE_PARSING", "maybe"), ("RAG_PARSE_MAX_FILE_BYTES", "0"),
    ("RAG_PARSE_MAX_PAGES", "-1"), ("RAG_PARSE_TIMEOUT_SECONDS", "nan"),
])
def test_invalid_parser_configuration_is_rejected(key, value):
    with pytest.raises(ValueError):
        ParsingConfig.from_env({key: value})


def test_yaml_ocr_deadline_reaches_image_parsers_without_changing_audio(tmp_path: Path) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text("ocr:\n  timeout_seconds: 420.5\n", encoding="utf-8")
    config = ParsingConfig.from_env({
        "AGENT_CONFIG_PATH": str(path), "RAG_PARSE_TIMEOUT_SECONDS": "17", "RAG_ALLOW_REMOTE_PARSING": "1",
        "RAG_IMAGE_PARSER_PROVIDER": "http_json", "RAG_IMAGE_PARSER_BASE_URL": "https://image.example",
        "RAG_AUDIO_PARSER_PROVIDER": "http_json", "RAG_AUDIO_PARSER_BASE_URL": "https://audio.example",
    })
    from agent.rag.parsing import SourceAsset
    calls = []
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"blocks": [{"text": "Test extraction", "block_type": "paragraph"}]})
    registry = build_parser_registry(config, transport=httpx.MockTransport(handle))
    for media_type, suffix in (("image/png", "png"), ("audio/wav", "wav")):
        data = b"fixture"
        registry.parse(data, SourceAsset("fixture." + suffix, media_type, hashlib.sha256(data).hexdigest(), len(data)))
    assert set(calls[0].extensions["timeout"].values()) == {420.5}
    assert set(calls[1].extensions["timeout"].values()) == {17}
    assert config.limits.timeout_seconds == 17
    assert config.image_limits.max_file_bytes == config.limits.max_file_bytes


@pytest.mark.parametrize("value", ["0", "-1", ".nan", ".inf", "true", "null", '"300"'])
def test_invalid_yaml_ocr_timeout_fails_with_field_name(tmp_path: Path, value: str) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text("ocr:\n  timeout_seconds: " + value + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ocr.timeout_seconds"):
        load_agent_config(path)


def test_server_ocr_snapshot_does_not_reload_yaml(tmp_path: Path) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text("ocr:\n  timeout_seconds: 7\n", encoding="utf-8")
    config = ParsingConfig.from_env({"AGENT_CONFIG_PATH": str(path)}, ocr_config=OCRConfig(360))
    assert config.image_limits.timeout_seconds == 360


def test_missing_yaml_ocr_section_uses_default(tmp_path: Path) -> None:
    config = ParsingConfig.from_env({"AGENT_CONFIG_PATH": str(tmp_path / "missing.yaml"), "RAG_PARSE_TIMEOUT_SECONDS": "12"})
    assert config.image_limits.timeout_seconds == 180
