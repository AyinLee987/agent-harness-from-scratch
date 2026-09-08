from __future__ import annotations

import json

import pytest

from agent.rag import SQLiteRAGRepository
from agent.rag.parsing.assets import LocalAssetStore
from agent.rag.parsing.base import ParserRegistry
from agent.rag.parsing.local import LocalTextParser
from agent.rag.parsing.models import ParseLimits
from app import rag_parse, rag_ingest
from app.parsing_config import ParsingConfig
from app.rag_parsing import detect_media_type, parse_file


@pytest.fixture
def parsing_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_PARSING_ASSET_DIR", str(tmp_path / "assets"))
    monkeypatch.setenv("RAG_IMAGE_PARSER_PROVIDER", "disabled")
    monkeypatch.setenv("RAG_AUDIO_PARSER_PROVIDER", "disabled")
    monkeypatch.setenv("RAG_ALLOW_REMOTE_PARSING", "0")
    monkeypatch.setattr(rag_parse, "load_dotenv", lambda: None)
    return tmp_path


def test_parse_only_saves_sources_and_json_without_constructing_embeddings(parsing_env, monkeypatch, capsys):
    source = parsing_env / "source.md"
    source.write_text("# Fixture\nOriginal source text, not medical advice.", encoding="utf-8")

    def forbidden():
        raise AssertionError("Parse-only must not construct embeddings.")

    monkeypatch.setattr(rag_ingest, "build_rag_embeddings", forbidden)
    assert rag_parse.main([str(source)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["action"] == "parsed"
    parsed_path = summary["parsed_json"]
    assert not (parsing_env / "rag.sqlite").exists()
    assert rag_parse.main([parsed_path, "--from-parsed"]) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["asset_id"] == summary["asset_id"]
    assert reused["parsed_json"] == parsed_path


def test_pdf_file_entry_saves_real_page_locations_without_network(parsing_env, monkeypatch, capsys):
    from pathlib import Path
    from test_document_parsing import _pdf

    source = parsing_env / "two-pages.pdf"
    source.write_bytes(_pdf(["First page source.", "Second page source."]))
    monkeypatch.setattr(rag_ingest, "build_rag_embeddings", lambda: pytest.fail("PDF preview must stay local"))
    assert rag_parse.main([str(source)]) == 0
    summary = json.loads(capsys.readouterr().out)
    saved = json.loads(Path(summary["parsed_json"]).read_text(encoding="ascii"))
    assert saved["parser_name"] == "pypdf"
    assert saved["requires_review"] is True
    assert [block["source_regions"][0]["page"] for block in saved["blocks"]] == [1, 2]
    assert all(block["source_regions"][0]["bbox"] is None for block in saved["blocks"])


@pytest.mark.parametrize("arguments", [["--publish"], ["--publish", "--reviewed"], ["--reviewed"]])
def test_publication_requires_explicit_review_and_identity(parsing_env, arguments):
    with pytest.raises(SystemExit):
        rag_parse.main([str(parsing_env / "missing.pdf"), *arguments])
    assert not (parsing_env / "assets").exists()


def test_reviewed_result_can_be_published_and_deduplicated_without_reparsing(parsing_env, monkeypatch, capsys):
    source = parsing_env / "fixture.md"
    source.write_text("# Fixture\nA reproducible example passage for retrieval.", encoding="utf-8")
    rag_parse.main([str(source)])
    parsed_path = json.loads(capsys.readouterr().out)["parsed_json"]

    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def close(self):
            pass

    monkeypatch.setattr(rag_ingest, "build_rag_embeddings", FakeEmbeddings)
    monkeypatch.setattr(rag_parse, "parse_file", lambda *a, **k: pytest.fail("Should reuse saved JSON"))
    db = parsing_env / "rag.sqlite"
    arguments = [parsed_path, "--from-parsed", "--publish", "--reviewed", "--logical-id", "fixture/example", "--db", str(db)]
    assert rag_parse.main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["action"] == "published"
    assert "restart" in first["online_index_notice"]
    assert rag_parse.main(arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["action"] == "skipped"
    assert second["document_id"] == first["document_id"]
    repo = SQLiteRAGRepository(db)
    try:
        assert repo.active_chunks()
        assert repo.active_chunks()[0].metadata["parsing"]["asset_id"]
    finally:
        repo.close()


def test_remote_formats_do_not_fall_back_to_network_when_disabled(parsing_env):
    source = parsing_env / "scan.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    config = ParsingConfig(asset_dir=parsing_env / "assets")
    with pytest.raises(ValueError, match="No parser is enabled"):
        parse_file(source, config=config, store=LocalAssetStore(config.asset_dir))
    assert not config.asset_dir.exists()


@pytest.mark.parametrize("filename,data", [
    ("x.pdf", b"plain text"), ("x.png", b"plain text"), ("x.wav", b"plain text"),
    ("x.exe", b"MZanything"), ("x.md", b"hello\x00binary"),
])
def test_file_signatures_reject_mislabeled_input(filename, data):
    with pytest.raises(ValueError):
        detect_media_type(filename, data)


def test_file_size_limit_precedes_parsing_and_storage(parsing_env):
    source = parsing_env / "big.txt"
    source.write_bytes(b"12345")
    limits = ParseLimits(max_file_bytes=4)
    config = ParsingConfig(asset_dir=parsing_env / "assets", limits=limits)
    with pytest.raises(ValueError, match="max_file_bytes"):
        parse_file(source, config=config, store=LocalAssetStore(config.asset_dir, limits))
    assert not config.asset_dir.exists()


def test_registry_can_be_injected_without_remote_configuration(parsing_env):
    source = parsing_env / "fixture.txt"
    source.write_text("bounded fixture", encoding="utf-8")
    config = ParsingConfig(asset_dir=parsing_env / "assets")
    result, key = parse_file(
        source, config=config, store=LocalAssetStore(config.asset_dir),
        registry=ParserRegistry({"text/plain": LocalTextParser()}),
    )
    assert result.blocks[0].text == "bounded fixture"
    assert key.endswith(".json")


@pytest.mark.parametrize("failure_phase", ["construct", "index", "close"])
def test_publication_errors_never_echo_provider_credentials(parsing_env, monkeypatch, capsys, failure_phase):
    source = parsing_env / "fixture.txt"
    source.write_text("offline fixture", encoding="utf-8")
    secret = "synthetic-provider-secret"

    class FailingEmbeddings:
        def __init__(self):
            if failure_phase == "construct":
                raise RuntimeError(secret)

        def embed_documents(self, texts):
            if failure_phase == "index":
                raise RuntimeError(secret)
            return [[1.0, 0.0] for _ in texts]

        def close(self):
            if failure_phase == "close":
                raise RuntimeError(secret)

    monkeypatch.setattr(rag_ingest, "build_rag_embeddings", FailingEmbeddings)
    with pytest.raises(SystemExit) as failure:
        rag_parse.main([str(source), "--publish", "--reviewed", "--logical-id", "fixture/errors", "--db", str(parsing_env / "rag.sqlite")])
    assert secret not in str(failure.value)
    assert "Provider details are omitted" in str(failure.value)
    assert secret not in capsys.readouterr().out
