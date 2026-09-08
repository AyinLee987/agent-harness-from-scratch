from __future__ import annotations

import pytest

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
