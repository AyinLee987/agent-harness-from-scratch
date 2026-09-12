"""Import reproducible public-domain medical summaries from one official bulk archive.

The source Markdown stays outside startup-scanned folders so its provenance is
not replaced by the generic local-file ingestion defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from xml.etree import ElementTree

from dotenv import load_dotenv

from agent import DenseRetriever, MedicalParentChildChunker, RAGIngestionService, SQLiteRAGRepository
from agent.memory.embeddings import EmbeddingProvider
from agent.rag import InMemoryRAGRepository


ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine."
LICENSE_URL = "https://medlineplus.gov/about/using/usingcontent/"
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
MAX_XML_BYTES = 64 * 1024 * 1024


class _SummaryParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.lists: List[Tuple[str, int]] = []
        self.ignored: List[str] = []
        self.table: Optional[_TableParser] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self.table is not None:
            self.table.start(tag, attrs)
            return
        if tag in {"script", "style"}:
            self.ignored.append(tag)
        if self.ignored or tag == "img":
            return
        if tag == "table":
            self.table = _TableParser()
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in {"p", "div", "section", "blockquote"}:
            self.parts.append("\n\n")
        elif tag in {"ul", "ol"}:
            self.parts.append("\n")
            self.lists.append((tag, 0))
        elif tag == "li":
            depth = max(0, len(self.lists) - 1)
            marker = "- "
            if self.lists:
                kind, count = self.lists[-1]
                self.lists[-1] = (kind, count + 1)
                if kind == "ol":
                    marker = f"{count + 1}. "
            self.parts.append("\n" + "  " * depth + marker)
        elif tag in {"br", "tr"}:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.table is not None:
            if tag == "table":
                self.parts.append("\n\n" + self.table.markdown() + "\n\n")
                self.table = None
            else:
                self.table.end(tag)
            return
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
            return
        if tag in {"ul", "ol"}:
            if self.lists:
                self.lists.pop()
            self.parts.append("\n")
        elif tag in {"p", "div", "section", "blockquote"} or re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n")
        elif tag == "li":
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.table is not None:
            self.table.data(data)
        elif not self.ignored:
            self.parts.append(re.sub(r"\s+", " ", data))

    def markdown(self) -> str:
        if self.table is not None:
            raise ValueError("Unclosed HTML table in health topic summary.")
        lines = [line.rstrip() for line in "".join(self.parts).splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


@dataclass
class _TableCell:
    text: str
    header: bool
    colspan: int


@dataclass
class _TableRow:
    cells: List[_TableCell]
    in_header: bool = False


class _TableParser:
    """Keep each condition and all of its advice in one physical Markdown row."""

    def __init__(self) -> None:
        self.rows: List[_TableRow] = []
        self.row: Optional[_TableRow] = None
        self.cell: Optional[_SummaryParser] = None
        self.cell_tag = ""
        self.colspan = 1
        self.in_header = False
        self.caption = ""

    def start(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "table":
            raise ValueError("Nested medical tables require manual review.")
        if self.cell is not None:
            if tag in {"td", "th", "tr", "thead", "tbody"}:
                raise ValueError("Malformed medical table cell boundaries.")
            self.cell.handle_starttag(tag, attrs)
            return
        if tag == "thead":
            self.in_header = True
        elif tag in {"tbody", "tfoot"}:
            self.in_header = False
        elif tag == "tr":
            if self.row is not None:
                raise ValueError("Unclosed medical table row.")
            self.row = _TableRow([], self.in_header)
        elif tag in {"td", "th", "caption"}:
            values = dict(attrs)
            if int(values.get("rowspan") or "1") != 1:
                raise ValueError("Medical table rowspan requires manual review.")
            self.colspan = int(values.get("colspan") or "1")
            if self.colspan < 1:
                raise ValueError("Invalid medical table colspan.")
            if tag != "caption" and self.row is None:
                raise ValueError("Medical table cell has no row.")
            self.cell_tag = tag
            self.cell = _SummaryParser()

    def end(self, tag: str) -> None:
        if self.cell is not None:
            if tag == self.cell_tag:
                # Preserve list and paragraph boundaries inside a cell without
                # giving the chunker a newline on which to split that row.
                text = "; ".join(line.strip() for line in self.cell.markdown().splitlines() if line.strip())
                if tag == "caption":
                    self.caption = text
                else:
                    if self.row is None:
                        raise ValueError("Medical table cell has no row.")
                    self.row.cells.append(_TableCell(text, tag == "th", self.colspan))
                self.cell = None
            elif tag in {"tr", "thead", "tbody", "tfoot"}:
                raise ValueError("Unclosed medical table cell.")
            else:
                self.cell.handle_endtag(tag)
            return
        if tag == "tr":
            if self.row is None:
                raise ValueError("Medical table closing row has no opening row.")
            if self.row.cells:
                self.rows.append(self.row)
            self.row = None
        elif tag == "thead":
            self.in_header = False

    def data(self, text: str) -> None:
        if self.cell is not None:
            self.cell.handle_data(text)
        elif text.strip():
            raise ValueError("Medical table text outside cells requires manual review.")

    @staticmethod
    def _row_text(cells: List[str]) -> str:
        escaped = [text.replace("\\", "\\\\").replace("|", "\\|") for text in cells]
        return "| " + " | ".join(escaped) + " |"

    def markdown(self) -> str:
        if self.cell is not None or self.row is not None:
            raise ValueError("Unclosed medical table cell or row.")
        if not self.rows:
            return self.caption
        width = max(sum(cell.colspan for cell in row.cells) for row in self.rows)
        result: List[str] = [self.caption] if self.caption else []
        headers: Optional[List[str]] = None
        body: List[List[str]] = []

        def flush() -> None:
            nonlocal headers, body
            if headers is not None:
                result.append("\n".join([
                    self._row_text(headers), self._row_text(["---"] * width),
                    *[self._row_text(cells) for cells in body],
                ]))
            headers, body = None, []

        for row in self.rows:
            if any(cell.colspan != 1 for cell in row.cells):
                # A single full-width header is an unambiguous section title,
                # used by the official Birth Control page. Other spans can
                # change which treatment belongs to which condition.
                if len(row.cells) == 1 and row.cells[0].header and row.cells[0].colspan == width:
                    flush()
                    result.append("###### " + row.cells[0].text)
                    continue
                raise ValueError("Complex medical table colspan requires manual review.")
            if len(row.cells) != width:
                raise ValueError("Medical table row has inconsistent column count.")
            values = [cell.text for cell in row.cells]
            if row.in_header or all(cell.header for cell in row.cells):
                if headers is not None and not body:
                    raise ValueError("Multi-level medical table headers require manual review.")
                flush()
                headers = [text or f"Column {index}" for index, text in enumerate(values, 1)]
            else:
                if headers is None:
                    headers = [f"Column {index}" for index in range(1, width + 1)]
                body.append(values)
        flush()
        return "\n\n".join(result)


def summary_to_markdown(value: str) -> str:
    converter = _SummaryParser()
    converter.feed(value)
    converter.close()
    return converter.markdown()


def _official_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https" or parsed.hostname != "medlineplus.gov"
        or parsed.username or parsed.password or parsed.port not in {None, 443}
    ):
        raise ValueError("Expected an HTTPS URL on medlineplus.gov.")
    return url


class _OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _official_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_archive(snapshot: str, max_bytes: int = MAX_ARCHIVE_BYTES) -> bytes:
    date.fromisoformat(snapshot)
    url = _official_url(f"https://medlineplus.gov/xml/mplus_topics_compressed_{snapshot}.zip")
    request = Request(url, headers={"User-Agent": "MedicalRAGCorpusImporter/1.0"})
    with build_opener(_OfficialRedirects()).open(request, timeout=60) as response:
        _official_url(response.geturl())
        if int(response.headers.get("Content-Length", "0")) > max_bytes:
            raise ValueError("Official archive exceeds the configured download size limit.")
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Official archive exceeds the configured download size limit.")
    return data


def _archive_xml(data: bytes, max_xml_bytes: int = MAX_XML_BYTES) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) != 1 or not re.fullmatch(r"mplus_topics_\d{4}-\d{2}-\d{2}\.xml", entries[0].filename):
            raise ValueError("Expected one MedlinePlus topic XML file at the archive root.")
        if entries[0].file_size > max_xml_bytes:
            raise ValueError("Uncompressed topic XML exceeds the configured size limit.")
        with archive.open(entries[0]) as source:
            xml = source.read(max_xml_bytes + 1)
    if len(xml) > max_xml_bytes:
        raise ValueError("Uncompressed topic XML exceeds the configured size limit.")
    # Official files use an external DTD declaration; no external DTD is loaded.
    # Internal entity declarations are unnecessary and could expand unboundedly.
    if b"<!ENTITY" in xml.upper():
        raise ValueError("Entity declarations are not accepted in topic XML.")
    return xml


def prepare_corpus(
    archive_data: bytes,
    *,
    snapshot: str,
    output: Path,
    max_docs: int = 1200,
    max_archive_bytes: int = MAX_ARCHIVE_BYTES,
    max_xml_bytes: int = MAX_XML_BYTES,
) -> Dict[str, Any]:
    date.fromisoformat(snapshot)
    if max_docs < 1 or max_archive_bytes < 1 or max_xml_bytes < 1:
        raise ValueError("Document and size limits must be positive.")
    if len(archive_data) > max_archive_bytes:
        raise ValueError("Archive exceeds the configured size limit.")
    root = ElementTree.fromstring(_archive_xml(archive_data, max_xml_bytes))
    if root.tag != "health-topics":
        raise ValueError("Expected a MedlinePlus health-topics XML root.")
    generated = root.get("date-generated", "")
    if datetime.strptime(generated, "%m/%d/%Y %H:%M:%S").date().isoformat() != snapshot:
        raise ValueError("Archive generation date does not match --snapshot.")
    output = output.resolve()
    source_dir = Path(os.getenv("RAG_SOURCE_DIR", "data/rag_sources")).resolve()
    if output == source_dir or source_dir in output.parents:
        raise ValueError("Corpus output must stay outside RAG_SOURCE_DIR to preserve metadata.")
    output.mkdir(parents=True, exist_ok=True)
    saved_archive = output / f"mplus_topics_compressed_{snapshot}.zip"
    if saved_archive.exists() and saved_archive.read_bytes() != archive_data:
        raise ValueError("The saved archive for this snapshot has different bytes.")
    if not saved_archive.exists():
        saved_archive.write_bytes(archive_data)
    manifest: Dict[str, Any] = {
        "source": "MedlinePlus, National Library of Medicine",
        "source_archive_url": f"https://medlineplus.gov/xml/{saved_archive.name}",
        "archive_file": saved_archive.name,
        "archive_sha256": hashlib.sha256(archive_data).hexdigest(),
        "snapshot": snapshot,
        "dataset_generated_at": generated,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "license_url": LICENSE_URL,
        "attribution": ATTRIBUTION,
        "max_docs": max_docs,
        "counts": {"total_topics": len(root), "english_topics": 0, "prepared": 0, "skipped_empty": 0,
                   "skipped_language": 0, "skipped_limit": 0, "published": 0, "skipped_existing": 0,
                   "failed": 0, "warnings": 0},
        "documents": [], "excluded": [], "failures": [],
    }
    seen: set[str] = set()
    for topic in root:
        topic_id = topic.get("id", "")
        if topic.get("language") != "English":
            manifest["counts"]["skipped_language"] += 1
            continue
        manifest["counts"]["english_topics"] += 1
        try:
            if not re.fullmatch(r"[0-9]+", topic_id) or topic_id in seen:
                raise ValueError("Invalid or duplicate topic id.")
            seen.add(topic_id)
            summary = summary_to_markdown(topic.findtext("full-summary", ""))
            if not summary:
                manifest["counts"]["skipped_empty"] += 1
                manifest["excluded"].append({"topic_id": topic_id, "reason": "empty_summary"})
                continue
            if manifest["counts"]["prepared"] >= max_docs:
                manifest["counts"]["skipped_limit"] += 1
                continue
            title = " ".join(topic.get("title", "").split())
            if not title:
                raise ValueError("Health topic has no title.")
            source_url = _official_url(topic.get("url", ""))
            aliases = [value for tag in ("also-called", "see-reference")
                       for item in topic.findall(tag) if (value := " ".join("".join(item.itertext()).split()))]
            body = f"# {title}\n\n"
            if aliases:
                body += "Also called: " + "; ".join(dict.fromkeys(aliases)) + ".\n\n"
            body += summary + f"\n\n{ATTRIBUTION}\n"
            filename = f"{topic_id}.md"
            (output / filename).write_text(body, encoding="utf-8")
            manifest["documents"].append({
                "topic_id": topic_id, "logical_id": f"medlineplus-health-topic-{topic_id}",
                "file": filename, "title": title, "source_url": source_url,
                "publisher": "NLM / MedlinePlus", "document_type": "health_topic",
                "jurisdiction": "US", "language": "en", "version": snapshot,
                "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "metadata": {
                    "summary_only": True, "review_required": True, "topic_id": topic_id,
                    "license": "Public domain (U.S. federal government health topic summary)",
                    "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
                    "dataset_generated_at": generated, "source_created_at": topic.get("date-created", ""),
                    "source_archive_sha256": manifest["archive_sha256"],
                    "aliases": aliases,
                    "groups": [item.text for item in topic.findall("group") if item.text],
                    "mesh_terms": [item.text for item in topic.findall("mesh-heading/descriptor") if item.text],
                },
                "status": "prepared",
            })
            manifest["counts"]["prepared"] += 1
        except Exception as exc:
            manifest["counts"]["failed"] += 1
            manifest["failures"].append({"topic_id": topic_id, "phase": "prepare", "error": str(exc)})
        if manifest["counts"]["english_topics"] % 50 == 0:
            print(f"prepare: {manifest['counts']['english_topics']} English topics examined; "
                  f"{manifest['counts']['prepared']} documents saved", flush=True)
    write_manifest(output, manifest)
    return manifest


def write_manifest(output: Path, manifest: Dict[str, Any]) -> None:
    target = output / "manifest.json"
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def _ingestion_fields(output: Path, record: Dict[str, Any]) -> Dict[str, Any]:
    content = (output / record["file"]).read_text(encoding="utf-8")
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != record["content_sha256"]:
        raise ValueError("Prepared Markdown no longer matches its manifest checksum.")
    return {
        **{key: record[key] for key in ("logical_id", "title", "source_url", "publisher",
                                       "document_type", "jurisdiction", "language", "version", "metadata")},
        "content": content,
    }


def _warm_embeddings(
    output: Path, records: List[Dict[str, Any]], chunker: MedicalParentChildChunker, embeddings: EmbeddingProvider,
) -> None:
    preview = RAGIngestionService(InMemoryRAGRepository(), chunker)
    texts: List[str] = []
    for record in records:
        try:
            result = preview.ingest_text(**_ingestion_fields(output, record))
            texts.extend(chunk.contextual_text for chunk in result.chunks if chunk.chunk_type == "child")
        except Exception:
            # The real ingestion below records the document-level failure.
            continue
    if texts:
        try:
            embeddings.embed_documents(texts)
        except Exception as exc:
            # Successful earlier provider batches remain cached; individual
            # ingestion resumes with the missing vectors and reports failures.
            print(f"embedding prewarm incomplete; retrying per document: {exc}", flush=True)


def ingest_prepared(
    output: Path, manifest: Dict[str, Any], ingestion: RAGIngestionService,
    embeddings: Optional[EmbeddingProvider] = None,
) -> int:
    for index, record in enumerate(manifest["documents"], 1):
        if embeddings is not None and (index - 1) % 50 == 0:
            _warm_embeddings(output, manifest["documents"][index - 1:index + 49], ingestion.chunker, embeddings)
        try:
            result = ingestion.ingest_text(**_ingestion_fields(output, record))
            record["status"] = "skipped_existing" if result.skipped else "published"
            record["document_id"] = result.document.id
            record["chunks"] = len(result.chunks)
            record["warnings"] = list(result.warnings)
            manifest["counts"]["warnings"] += len(result.warnings)
            manifest["counts"][record["status"]] += 1
        except Exception as exc:
            record["status"] = "failed"
            manifest["counts"]["failed"] += 1
            manifest["failures"].append({"topic_id": record["topic_id"], "phase": "ingest", "error": str(exc)})
            print(f"failed: topic {record['topic_id']}: {exc}", flush=True)
        if index % 50 == 0 or index == len(manifest["documents"]):
            print(f"ingest: {index}/{len(manifest['documents'])}; "
                  f"published={manifest['counts']['published']} "
                  f"skipped={manifest['counts']['skipped_existing']} failed={manifest['counts']['failed']}", flush=True)
            write_manifest(output, manifest)
    return 1 if manifest["counts"]["failed"] else 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Prepare and ingest official MedlinePlus health topic summaries.")
    result.add_argument("--snapshot", help="Explicit official snapshot date, YYYY-MM-DD")
    result.add_argument("--archive", type=Path, help="Offline MedlinePlus ZIP; infer date from its official filename")
    result.add_argument("--output", type=Path, help="Default: data/medical_corpus/medlineplus-<snapshot>")
    result.add_argument("--db", type=Path, default=Path(os.getenv("RAG_DB_PATH", "data/rag.sqlite")))
    result.add_argument("--max-docs", type=int, default=1200)
    result.add_argument("--max-archive-bytes", type=int, default=MAX_ARCHIVE_BYTES)
    result.add_argument("--max-xml-bytes", type=int, default=MAX_XML_BYTES)
    result.add_argument("--prepare-only", action="store_true", help="Save archive, Markdown and manifest without embedding calls")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv()
    command = parser()
    args = command.parse_args(argv)
    snapshot = args.snapshot
    if not snapshot and args.archive:
        match = re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", args.archive.name)
        snapshot = match.group(1) if match else None
    if not snapshot:
        command.error("Provide --snapshot YYYY-MM-DD or an --archive with a dated official filename.")
    if min(args.max_docs, args.max_archive_bytes, args.max_xml_bytes) < 1:
        command.error("Document and size limits must be positive.")
    date.fromisoformat(snapshot)
    output = (args.output or Path(f"data/medical_corpus/medlineplus-{snapshot}")).resolve()
    saved_archive = output / f"mplus_topics_compressed_{snapshot}.zip"
    archive = args.archive or (saved_archive if saved_archive.exists() else None)
    if archive:
        with archive.open("rb") as source:
            archive_data = source.read(args.max_archive_bytes + 1)
    else:
        print(f"Downloading one official MedlinePlus archive for {snapshot}", flush=True)
        archive_data = download_archive(snapshot, args.max_archive_bytes)
    manifest = prepare_corpus(archive_data, snapshot=snapshot, output=output, max_docs=args.max_docs,
                              max_archive_bytes=args.max_archive_bytes, max_xml_bytes=args.max_xml_bytes)
    if args.prepare_only:
        print(json.dumps(manifest["counts"]), flush=True)
        return 1 if manifest["counts"]["failed"] else 0
    from app.rag_ingest import build_rag_embeddings

    args.db.parent.mkdir(parents=True, exist_ok=True)
    repository = SQLiteRAGRepository(args.db)
    embeddings = None
    try:
        embeddings = build_rag_embeddings()
        dense = DenseRetriever(repository, embeddings, max_input_tokens=int(os.getenv("RAG_EMBEDDING_MAX_INPUT_TOKENS", "8192")))
        ingestion = RAGIngestionService(repository, MedicalParentChildChunker(
            max_context_tokens=dense.max_input_tokens, count_context_tokens=dense.count_tokens,
        ), [dense])
        return ingest_prepared(output, manifest, ingestion, embeddings)
    finally:
        if embeddings is not None:
            embeddings.close()
        repository.close()


if __name__ == "__main__":
    raise SystemExit(main())
