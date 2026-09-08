from __future__ import annotations

import io
import json
import zipfile
from xml.etree import ElementTree

import pytest

from agent import DenseRetriever, MedicalParentChildChunker, RAGIngestionService
from agent.rag import DocumentStatus, InMemoryRAGRepository
from app.medical_corpus import (
    ATTRIBUTION, _official_url, ingest_prepared, main, prepare_corpus, summary_to_markdown,
)


SNAPSHOT = "2026-09-05"


def _archive(topics=None, *, member="mplus_topics_2026-09-05.xml"):
    if topics is None:
        topics = [("1", "English", "Asthma", "<h2>Symptoms</h2><p>Cough and wheezing.</p>"),
                  ("2", "Spanish", "Asma", "<p>Tos.</p>"),
                  ("3", "English", "Empty", " "),
                  ("4", "English", "Diabetes", "<h2>Symptoms</h2><ul><li>Thirst</li><li>Frequent urination</li></ul>")]
    root = ElementTree.Element("health-topics", {"date-generated": "09/05/2026 02:30:39"})
    for topic_id, language, title, summary in topics:
        topic = ElementTree.SubElement(root, "health-topic", {
            "id": topic_id, "language": language, "title": title,
            "url": f"https://medlineplus.gov/topic{topic_id}.html", "date-created": "01/01/2000",
        })
        ElementTree.SubElement(topic, "full-summary").text = summary
        ElementTree.SubElement(topic, "also-called").text = title + " alias"
        ElementTree.SubElement(topic, "site", {"url": "https://third-party.example/copyrighted"})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipped:
        entry = zipfile.ZipInfo(member, date_time=(2026, 9, 5, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        zipped.writestr(entry, ElementTree.tostring(root, encoding="utf-8"))
    return buffer.getvalue()


def test_summary_keeps_heading_paragraph_list_and_link_text_without_active_html():
    text = summary_to_markdown(
        '<h2>Symptoms</h2><p>Keep <a href="https://example.test">all text</a> &amp; facts.</p>'
        '<ul><li>Fever</li><li>Cough<ul><li>At night</li></ul></li></ul>'
        '<ol><li>Call</li><li>Wait</li></ol><script>bad()</script><style>hide</style>'
        '<img src="x" alt="ignore image"><p>Still here.</p>'
    )
    assert "## Symptoms\n\nKeep all text & facts." in text
    assert "- Fever" in text and "- Cough" in text and "  - At night" in text
    assert "1. Call" in text and "2. Wait" in text
    assert text.endswith("Still here.")
    assert "bad()" not in text and "hide" not in text and "<" not in text


def test_medical_table_rows_keep_conditions_with_all_treatments_in_one_chunk():
    html = (
        '<h3>What conditions does heart surgery treat?</h3><table><thead><tr>'
        '<th>Condition</th><th>Treatment</th></tr></thead><tbody><tr>'
        '<td>Arrhythmia - abnormal heartbeat.</td><td>Implant pacemaker or ICD.<br/><br/>'
        'Treats atrial fibrillation with Maze surgery.</td></tr><tr><td>Heart failure</td>'
        '<td>Device options:<ul><li>A biventricular pacemaker.</li><li>A ventricular assist device.</li></ul>'
        'Heart transplantation.</td></tr></tbody></table>'
    )
    markdown = summary_to_markdown(html)
    rows = [line for line in markdown.splitlines() if line.startswith("|")]
    assert len(rows) == 4
    assert rows[2].startswith("| Arrhythmia")
    assert "Implant pacemaker or ICD.; Treats atrial fibrillation with Maze surgery." in rows[2]
    assert "Heart failure" in rows[3] and "Heart transplantation." in rows[3]
    repository = InMemoryRAGRepository()
    chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=10, max_tokens=40)
    result = RAGIngestionService(repository, chunker).ingest_text(
        logical_id="table-regression", title="Heart surgery", content=markdown,
    )
    children = [chunk for chunk in result.chunks if chunk.chunk_type == "child"]
    matching = [chunk for chunk in children if "Maze surgery" in chunk.text]
    assert len(matching) == 1
    assert "Arrhythmia" in matching[0].text and "pacemaker or ICD" in matching[0].text
    assert "| Condition | Treatment |" in matching[0].text
    assert matching[0].metadata["source_format"] == "markdown_table_rows"
    assert chunker.validate(result.document, result.chunks).valid


def test_full_width_header_groups_and_headerless_tables_keep_every_row():
    html = (
        '<table><thead><tr><th colspan="2">Barrier methods</th></tr></thead>'
        '<tbody><tr><td>Condom</td><td>Barrier protection</td></tr></tbody>'
        '<thead><tr><th colspan="2">Hormonal methods</th></tr></thead>'
        '<tbody><tr><td>Pill</td><td>Hormone medication</td></tr></tbody></table>'
        '<table><tr><td>First</td><td>Second</td></tr></table>'
    )
    markdown = summary_to_markdown(html)
    assert "###### Barrier methods" in markdown and "###### Hormonal methods" in markdown
    assert markdown.count("| Column 1 | Column 2 |") == 3
    assert "| Condom | Barrier protection |" in markdown
    assert "| Pill | Hormone medication |" in markdown
    assert "| First | Second |" in markdown


def test_blank_headers_logic_column_and_pipe_characters_keep_their_positions():
    markdown = summary_to_markdown(
        '<table><thead><tr><th>Systolic</th><th></th><th>Diastolic</th></tr></thead>'
        '<tbody><tr><td>140 | greater</td><td>or</td><td>90</td></tr></tbody></table>'
    )
    assert "| Systolic | Column 2 | Diastolic |" in markdown
    assert "| 140 \\| greater | or | 90 |" in markdown


@pytest.mark.parametrize("html", [
    '<table><tr><td rowspan="2">Condition</td><td>Advice</td></tr><tr><td>More</td></tr></table>',
    '<table><tr><td colspan="2">Ambiguous</td></tr><tr><td>A</td><td>B</td></tr></table>',
    '<table><tr><td>A</td><td>B</td></tr><tr><td>Missing value</td></tr></table>',
])
def test_ambiguous_medical_tables_fail_the_topic_instead_of_misaligning_cells(tmp_path, html):
    with pytest.raises(ValueError, match="medical table|Medical table"):
        summary_to_markdown(html)
    data = _archive([("1", "English", "Ambiguous table", html),
                     ("2", "English", "Valid", "<p>Preserved medical information.</p>")])
    manifest = prepare_corpus(data, snapshot=SNAPSHOT, output=tmp_path)
    assert manifest["counts"]["failed"] == 1 and manifest["counts"]["prepared"] == 1
    assert manifest["failures"][0]["topic_id"] == "1"
    assert manifest["documents"][0]["topic_id"] == "2"


def test_prepare_filters_languages_empty_summaries_and_preserves_provenance(tmp_path):
    output = tmp_path / "corpus"
    data = _archive()
    manifest = prepare_corpus(data, snapshot=SNAPSHOT, output=output)
    assert manifest["counts"]["prepared"] == 2
    assert manifest["counts"]["skipped_empty"] == 1
    assert manifest["counts"]["skipped_language"] == 1
    assert {item.name for item in output.glob("*.md")} == {"1.md", "4.md"}
    record = manifest["documents"][0]
    assert record["logical_id"] == "medlineplus-health-topic-1"
    assert record["language"] == "en" and record["jurisdiction"] == "US"
    assert record["version"] == SNAPSHOT
    assert record["metadata"]["summary_only"] and record["metadata"]["review_required"]
    assert "reviewed_at" not in record
    assert record["metadata"]["source_created_at"] == "01/01/2000"
    assert "third-party" not in (output / "1.md").read_text(encoding="utf-8")
    assert ATTRIBUTION in (output / "1.md").read_text(encoding="utf-8")
    assert (output / manifest["archive_file"]).read_bytes() == data
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8"))["documents"] == manifest["documents"]


def test_archive_document_limits_and_unsafe_members_are_rejected_or_counted(tmp_path):
    data = _archive()
    with pytest.raises(ValueError, match="Archive exceeds"):
        prepare_corpus(data, snapshot=SNAPSHOT, output=tmp_path / "size", max_archive_bytes=1)
    with pytest.raises(ValueError, match="Uncompressed"):
        prepare_corpus(data, snapshot=SNAPSHOT, output=tmp_path / "xml", max_xml_bytes=1)
    with pytest.raises(ValueError, match="archive root"):
        prepare_corpus(_archive(member="../escape.xml"), snapshot=SNAPSHOT, output=tmp_path / "zip")
    limited = prepare_corpus(data, snapshot=SNAPSHOT, output=tmp_path / "limited", max_docs=1)
    assert limited["counts"]["prepared"] == 1
    assert limited["counts"]["skipped_limit"] == 1
    with pytest.raises(ValueError, match="generation date"):
        prepare_corpus(data, snapshot="2026-09-06", output=tmp_path / "date")


def test_prepare_rejects_startup_scanned_directory(tmp_path, monkeypatch):
    source = tmp_path / "sources"
    monkeypatch.setenv("RAG_SOURCE_DIR", str(source))
    with pytest.raises(ValueError, match="outside RAG_SOURCE_DIR"):
        prepare_corpus(_archive(), snapshot=SNAPSHOT, output=source / "nested")


@pytest.mark.parametrize("url", [
    "http://medlineplus.gov/xml/data.zip", "https://evil.test/data.zip",
    "https://medlineplus.gov.evil.test/data.zip", "https://user@medlineplus.gov/data.zip",
    "https://medlineplus.gov:444/data.zip",
])
def test_only_official_https_urls_are_allowed(url):
    with pytest.raises(ValueError, match="HTTPS URL"):
        _official_url(url)


class _Embeddings:
    def __init__(self, fail_on=""):
        self.fail_on = fail_on
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail_on and any(self.fail_on in text for text in texts):
            raise RuntimeError("embedding test failure")
        return [[1.0, 0.0] for _ in texts]


def test_ingestion_publishes_after_embeddings_and_is_idempotent(tmp_path):
    manifest = prepare_corpus(_archive(), snapshot=SNAPSHOT, output=tmp_path)
    repository = InMemoryRAGRepository()
    embeddings = _Embeddings()
    ingestion = RAGIngestionService(repository, MedicalParentChildChunker(), [DenseRetriever(repository, embeddings)])
    assert ingest_prepared(tmp_path, manifest, ingestion) == 0
    assert len(repository.list_documents(DocumentStatus.ACTIVE)) == 2
    assert embeddings.calls == 2
    second = prepare_corpus(_archive(), snapshot=SNAPSHOT, output=tmp_path)
    assert ingest_prepared(tmp_path, second, ingestion) == 0
    assert second["counts"]["skipped_existing"] == 2
    assert len(repository.list_documents()) == 2 and embeddings.calls == 2


def test_failed_embedding_does_not_publish_and_next_document_is_imported(tmp_path):
    manifest = prepare_corpus(_archive(), snapshot=SNAPSHOT, output=tmp_path)
    repository = InMemoryRAGRepository()
    ingestion = RAGIngestionService(
        repository, MedicalParentChildChunker(), [DenseRetriever(repository, _Embeddings("Asthma"))],
    )
    assert ingest_prepared(tmp_path, manifest, ingestion) == 1
    assert len(repository.list_documents(DocumentStatus.FAILED)) == 1
    active = repository.list_documents(DocumentStatus.ACTIVE)
    assert len(active) == 1 and active[0].title == "Diabetes"
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved["counts"]["failed"] == 1 and saved["counts"]["published"] == 1


def test_cross_document_prewarm_supplies_identical_texts_to_real_ingestion(tmp_path):
    class CacheEmbeddings(_Embeddings):
        def __init__(self):
            super().__init__()
            self.cached = {}
            self.miss_batches = []

        def embed_documents(self, texts):
            missing = [text for text in texts if text not in self.cached]
            if missing:
                self.miss_batches.append(missing)
                self.cached.update({text: [1.0, 0.0] for text in missing})
            return [self.cached[text] for text in texts]

    manifest = prepare_corpus(_archive(), snapshot=SNAPSHOT, output=tmp_path)
    repository = InMemoryRAGRepository()
    embeddings = CacheEmbeddings()
    ingestion = RAGIngestionService(repository, MedicalParentChildChunker(), [DenseRetriever(repository, embeddings)])
    assert ingest_prepared(tmp_path, manifest, ingestion, embeddings) == 0
    assert len(embeddings.miss_batches) == 1
    assert any("Asthma" in text for text in embeddings.miss_batches[0])
    assert any("Diabetes" in text for text in embeddings.miss_batches[0])
    assert len(repository.list_documents(DocumentStatus.ACTIVE)) == 2


def test_prepare_only_works_offline_without_embeddings_or_database(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    archive = tmp_path / "mplus_topics_compressed_2026-09-05.zip"
    archive.write_bytes(_archive())
    output, database = tmp_path / "output", tmp_path / "unused.sqlite"
    assert main(["--archive", str(archive), "--output", str(output), "--db", str(database), "--prepare-only"]) == 0
    assert not database.exists() and (output / "manifest.json").exists()


def test_modified_markdown_is_reported_and_not_ingested(tmp_path):
    manifest = prepare_corpus(_archive(), snapshot=SNAPSHOT, output=tmp_path)
    (tmp_path / "1.md").write_text("Replaced body", encoding="utf-8")
    repository = InMemoryRAGRepository()
    ingestion = RAGIngestionService(repository, MedicalParentChildChunker())
    assert ingest_prepared(tmp_path, manifest, ingestion) == 1
    assert manifest["failures"][0]["topic_id"] == "1"
    assert len(repository.list_documents(DocumentStatus.ACTIVE)) == 1
