"""Chinese-aware structure-first parent/child chunking."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from .limits import conservative_tokens, validate_token_limit
from .models import Chunk, Document
from .tables import TableSource, find_tables, table_cells


_HEADING_PATTERNS = (
    re.compile(r"^ {0,3}(#{1,6})\s+(.+)$"),
    re.compile(r"^(第[一二三四五六七八九十百零〇0-9]+[章节篇])\s*(.+)$"),
)
_BOUNDARIES = (
    re.compile(r"\n[ \t]*\n+|[。！？!?](?:[ \t\n]+)?|(?<!\d)\.(?=\s|$)\s*|(?<=\d)\.(?!\d)(?=\s|$)\s*"),
    re.compile(r"[；;，,、]\s*"),
    re.compile(r"\s+"),
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_SETEXT = re.compile(r"^ {0,3}(={3,}|-{3,})\s*$")


def normalize_document_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Preserve pipe-bearing source lines before compatibility normalization.
    # Normalizing a fullwidth pipe/backslash can manufacture Markdown syntax.
    text = "\n".join(
        line if "|" in unicodedata.normalize("NFKC", line) else unicodedata.normalize("NFKC", line)
        for line in text.split("\n")
    )
    # Indentation and paragraph breaks carry Markdown structure. Source
    # offsets throughout the chunker refer to this normalized representation.
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def approximate_tokens(text: str) -> int:
    chinese = len(re.findall(r"[\u3400-\u9fff]", text))
    non_chinese = re.sub(r"[\u3400-\u9fff]", "", text)
    return max(1, chinese + max(0, len(non_chinese) // 4)) if text else 0


@dataclass
class Section:
    path: List[str]
    text: str
    start: int
    end: int


@dataclass
class _TextUnit:
    text: str
    spans: List[Tuple[int, int]]

    @property
    def start(self) -> int:
        return min(start for start, _ in self.spans)

    @property
    def end(self) -> int:
        return max(end for _, end in self.spans)


@dataclass
class ChunkValidation:
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class MedicalParentChildChunker:
    def __init__(
        self,
        *,
        target_tokens: int = 250,
        min_tokens: int = 80,
        max_tokens: int = 400,
        version: str = "medical-parent-child-v5",
        max_context_tokens: int = 8192,
        count_context_tokens: Callable[[str], int] = conservative_tokens,
    ) -> None:
        for value in (target_tokens, min_tokens, max_tokens, max_context_tokens):
            validate_token_limit(value)
        if not 0 < min_tokens <= target_tokens <= max_tokens:
            raise ValueError("Require 0 < min_tokens <= target_tokens <= max_tokens.")
        if not callable(count_context_tokens):
            raise ValueError("count_context_tokens must be callable.")
        self.target_tokens = target_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.version = version
        self.max_context_tokens = max_context_tokens
        self.count_context_tokens = count_context_tokens

    def chunk(self, document: Document) -> List[Chunk]:
        sections = self._sections(document.normalized_content, document.title)
        chunks: List[Chunk] = []
        sequence = 0
        for original in sections:
            if self.count_context_tokens(self._context(document, original.path, "")) >= self.max_context_tokens:
                raise ValueError("Document metadata or section heading exhausts the embedding context budget; shorten the metadata or increase the reviewed max_context_tokens limit.")
            cursor = 0
            segments: List[Tuple[Section, Optional[TableSource]]] = []
            for table in find_tables(original.text):
                if original.text[cursor:table.start].strip():
                    plain = []
                    self._append_section(plain, document.normalized_content, document.title, [], original.start + cursor, original.start + table.start)
                    for section in plain:
                        section.path = original.path
                        segments.append((section, None))
                segments.append((original, table))
                cursor = table.end
            if original.text[cursor:].strip():
                plain = []
                self._append_section(plain, document.normalized_content, document.title, [], original.start + cursor, original.end)
                for section in plain:
                    section.path = original.path
                    segments.append((section, None))
            for section, table in segments:
                if table is not None:
                    table_chunks = self._table_chunks(document, section, table, sequence)
                    chunks.extend(table_chunks)
                    sequence += len(table_chunks)
                    continue
                plain_chunks = self._plain_chunks(document, section, sequence)
                chunks.extend(plain_chunks)
                sequence += len(plain_chunks)
        for child in (item for item in chunks if item.chunk_type == "child"):
            if self.count_context_tokens(child.contextual_text) > self.max_context_tokens:
                raise ValueError("A child chunk with its metadata exceeds the embedding context budget (max_context_tokens).")
        return chunks

    def _plain_chunks(self, document: Document, section: Section, sequence: int) -> List[Chunk]:
        chunks: List[Chunk] = []
        parent_id = self._id(document.id, "parent", sequence, section.text)
        parent = Chunk(
            id=parent_id,
            document_id=document.id,
            text=section.text,
            contextual_text=self._context(document, section.path, section.text),
            section_path=section.path,
            sequence=sequence,
            chunk_type="parent",
            char_start=section.start,
            char_end=section.end,
            token_count=approximate_tokens(section.text),
            content_hash=hashlib.sha256(section.text.encode("utf-8")).hexdigest(),
            metadata={"chunker_version": self.version, "source_format": "plain_text", "core_spans_version": 1},
        )
        chunks.append(parent)
        sequence += 1
        children = self._children(section, document)
        for index, child in enumerate(children):
            child_text = child.text
            context_start = children[max(0, index - 1)].start
            context_end = children[min(len(children) - 1, index + 1)].end
            source_spans = [
                {"start": section.start + start, "end": section.start + end}
                for start, end in child.spans
            ]
            metadata = {
                "chunker_version": self.version, "source_format": "plain_text",
                "core_spans_version": 1, "source_spans": source_spans,
                "context_spans": [{
                    "start": section.start + context_start,
                    "end": section.start + context_end,
                }],
                # Retrieval labels describe nearby text, not clinical eligibility.
                "context_populations": self._populations(section.text[context_start:context_end]),
            }
            chunk = Chunk(
                id=self._id(document.id, "child", sequence, child_text),
                document_id=document.id,
                parent_chunk_id=parent_id,
                text=child_text,
                contextual_text=self._context(document, section.path, child_text),
                section_path=section.path,
                sequence=sequence,
                chunk_type="child",
                char_start=section.start + child.start,
                char_end=section.start + child.end,
                token_count=approximate_tokens(child_text),
                evidence_grade=self._evidence_grade(child_text),
                population=self._populations(child_text),
                content_hash=hashlib.sha256(child_text.encode("utf-8")).hexdigest(),
                metadata=metadata,
            )
            chunks.append(chunk)
            sequence += 1
        return chunks

    def _table_chunks(
        self, document: Document, section: Section, table: TableSource, sequence: int,
    ) -> List[Chunk]:
        source = section.text
        full_text = source[table.start:table.end]
        table_id = self._id(document.id, "table", sequence, full_text)
        title = table.caption or section.path[-1]
        header = source[slice(*table.header)]
        qualifiers = "\n".join(source[start:end] for start, end in sorted(table.qualifiers))

        def body(rows: List[Tuple[int, int]]) -> str:
            if rows == table.rows:
                return full_text
            return "\n".join(source[start:end] for start, end in table.spans(rows))

        groups: List[List[Tuple[int, int]]] = []
        current: List[Tuple[int, int]] = []
        for row in table.rows:
            if approximate_tokens(body([row])) > self.max_tokens:
                raise ValueError("A table row with its header and qualifiers exceeds max_tokens; shorten the source or increase the reviewed table budget before ingestion.")
            if current and approximate_tokens(body(current + [row])) > self.max_tokens:
                groups.append(current)
                current = []
            current.append(row)
        if current or not groups:
            groups.append(current)
        if any(approximate_tokens(body(rows)) > self.max_tokens for rows in groups):
            raise ValueError("Table headers or qualifiers exceed max_tokens; review the source before ingestion.")

        parent = Chunk(
            id=table_id, document_id=document.id, text=full_text,
            contextual_text=self._context(document, section.path, full_text),
            section_path=section.path, sequence=sequence, chunk_type="parent",
            char_start=section.start + table.start, char_end=section.start + table.end,
            token_count=approximate_tokens(full_text),
            content_hash=hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
            metadata={"chunker_version": self.version, "table_id": table_id,
                      "table_row_count": len(table.rows), "table_warnings": table.warnings},
        )
        chunks = [parent]
        row_start = 1
        for rows in groups:
            sequence += 1
            text = body(rows)
            spans = [{"start": section.start + start, "end": section.start + end} for start, end in table.spans(rows)]
            # Row identifiers preserve entity lookup without embedding every value.
            labels = [next((cell for cell in table_cells(source[start:end]) if cell), "(empty row)") for start, end in rows]
            search_text = f"Table: {title}\nTable header: {header}\nRow identifiers: " + "; ".join(labels)
            if qualifiers:
                search_text += "\n" + qualifiers
            row_end = row_start + len(rows) - 1
            chunks.append(Chunk(
                id=self._id(document.id, "child", sequence, text), document_id=document.id,
                parent_chunk_id=table_id, text=text,
                contextual_text=self._context(document, section.path, search_text),
                section_path=section.path, sequence=sequence, chunk_type="child",
                char_start=min(span["start"] for span in spans), char_end=max(span["end"] for span in spans),
                token_count=approximate_tokens(text), content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                population=self._populations(text), evidence_grade=self._evidence_grade(text),
                metadata={"chunker_version": self.version, "source_format": "markdown_table",
                          "source_spans": spans, "table_id": table_id, "table_title": title,
                          "table_row_start": row_start if rows else 0, "table_row_end": row_end,
                          "table_row_count": len(table.rows), "table_complete": len(groups) == 1,
                          "table_warnings": table.warnings},
            ))
            row_start = row_end + 1
        return chunks

    def validate(self, document: Document, chunks: Sequence[Chunk]) -> ChunkValidation:
        errors: List[str] = []
        warnings: List[str] = []
        parents = {chunk.id: chunk for chunk in chunks if chunk.chunk_type == "parent"}
        children = [chunk for chunk in chunks if chunk.chunk_type == "child"]
        if not children:
            errors.append("Document produced no child chunks.")
        for chunk in chunks:
            plain_core = chunk.metadata.get("source_format") == "plain_text" and chunk.metadata.get("core_spans_version") == 1
            if not chunk.text or (not plain_core and not chunk.text.strip()):
                errors.append(f"Chunk {chunk.id} is empty.")
            if chunk.document_id != document.id:
                errors.append(f"Chunk {chunk.id} has the wrong document id.")
            if chunk.chunk_type == "child":
                parent = parents.get(chunk.parent_chunk_id)
                if parent is None or parent.document_id != document.id:
                    errors.append(f"Chunk {chunk.id} has no valid parent.")
                elif not parent.char_start <= chunk.char_start < chunk.char_end <= parent.char_end:
                    errors.append(f"Chunk {chunk.id} falls outside its parent.")
            if not 0 <= chunk.char_start < chunk.char_end <= len(document.normalized_content):
                errors.append(f"Chunk {chunk.id} has invalid source offsets.")
            elif chunk.metadata.get("source_format") in {"markdown_table_rows", "markdown_table"}:
                spans = chunk.metadata.get("source_spans", [])
                if not spans or any(
                    not chunk.char_start <= span["start"] < span["end"] <= chunk.char_end
                    or document.normalized_content[span["start"]:span["end"]] not in chunk.text
                    for span in spans
                ):
                    errors.append(f"Chunk {chunk.id} has invalid table source spans.")
            elif document.normalized_content[chunk.char_start:chunk.char_end] != chunk.text:
                errors.append(f"Chunk {chunk.id} does not match its source offsets.")
            if chunk.chunk_type == "child":
                if plain_core and approximate_tokens(chunk.text) > self.max_tokens:
                    errors.append(f"Plain core chunk {chunk.id} exceeds max_tokens.")
                elif chunk.token_count > self.max_tokens:
                    warnings.append(f"Atomic medical/table chunk {chunk.id} exceeds max_tokens; preserved intact.")
                if plain_core and chunk.token_count != approximate_tokens(chunk.text):
                    errors.append(f"Plain core chunk {chunk.id} has an incorrect token count.")
                if plain_core and self.count_context_tokens(chunk.contextual_text) > self.max_context_tokens:
                    errors.append(f"Plain core chunk {chunk.id} exceeds the embedding context budget.")
            warnings.extend(warning for warning in chunk.metadata.get("table_warnings", []) if warning not in warnings)
        for parent in parents.values():
            if parent.metadata.get("source_format") == "plain_text" and parent.metadata.get("core_spans_version") == 1:
                siblings = sorted((item for item in children if item.parent_chunk_id == parent.id), key=lambda item: item.sequence)
                expected = parent.char_start
                for index, child in enumerate(siblings):
                    if child.char_start != expected or child.char_end <= child.char_start:
                        errors.append(f"Plain parent {parent.id} has missing, overlapping, or unordered core spans.")
                    if (
                        child.metadata.get("source_format") != "plain_text"
                        or child.metadata.get("core_spans_version") != 1
                        or child.metadata.get("source_spans") != [{"start": child.char_start, "end": child.char_end}]
                    ):
                        errors.append(f"Plain core chunk {child.id} has invalid source spans.")
                    window = [{
                        "start": siblings[max(0, index - 1)].char_start,
                        "end": siblings[min(len(siblings) - 1, index + 1)].char_end,
                    }]
                    if child.metadata.get("context_spans") != window:
                        errors.append(f"Plain core chunk {child.id} has an invalid neighbor window.")
                    expected = child.char_end
                if expected != parent.char_end or "".join(item.text for item in siblings) != parent.text:
                    errors.append(f"Plain parent {parent.id} has incomplete core coverage.")
                continue
            if "table_id" not in parent.metadata:
                continue
            expected = 1
            for child in sorted((item for item in children if item.parent_chunk_id == parent.id), key=lambda item: item.sequence):
                start, end = child.metadata.get("table_row_start"), child.metadata.get("table_row_end")
                if parent.metadata["table_row_count"] == 0 and start == end == 0:
                    continue
                if start != expected or not isinstance(end, int) or end < start:
                    errors.append(f"Table {parent.id} has missing, overlapping, or unordered row groups.")
                    break
                expected = end + 1
            if expected != parent.metadata["table_row_count"] + 1:
                errors.append(f"Table {parent.id} has incomplete row coverage.")
        return ChunkValidation(not errors, errors, warnings)

    def _sections(self, text: str, title: str) -> List[Section]:
        headings: List[Tuple[int, str]] = []
        sections: List[Section] = []
        lines = text.splitlines(keepends=True)
        cursor = 0
        section_start = 0
        index = 0
        fence: Optional[str] = None
        while index < len(lines):
            line = lines[index]
            fence_match = _FENCE.match(line.rstrip("\n"))
            heading = None
            consumed = len(line)
            if fence is not None:
                if self._closes_fence(line, fence):
                    fence = None
            elif fence_match:
                fence = fence_match.group(1)
            else:
                heading = self._heading(line.rstrip("\n"))
                underline = _SETEXT.match(lines[index + 1]) if index + 1 < len(lines) else None
                if heading is None and underline and line.strip() and not re.match(
                    r"^(?: {4}|\t|\s*(?:[-+*>]|\d+[.)])\s)", line
                ) and "|" not in line:
                    heading = (1 if underline.group(1).startswith("=") else 2, line.strip())
                    consumed += len(lines[index + 1])
                    index += 1
            if heading:
                self._append_section(sections, text, title, headings, section_start, cursor)
                level, name = heading
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, name))
                section_start = cursor + consumed
            cursor += consumed
            index += 1
        self._append_section(sections, text, title, headings, section_start, len(text))
        if not sections:
            self._append_section(sections, text, title, [], 0, len(text))
        return sections

    @staticmethod
    def _append_section(
        sections: List[Section], text: str, title: str,
        headings: Sequence[Tuple[int, str]], start: int, end: int,
    ) -> None:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            return
        names = [name for _, name in headings]
        if names and normalize_document_text(names[0]) == normalize_document_text(title):
            names = names[1:]
        sections.append(Section([title] + names, text[start:end], start, end))

    def _children(self, section: Section, document: Document) -> List[_TextUnit]:
        fits_context = lambda value: self.count_context_tokens(
            self._context(document, section.path, value)
        ) <= self.max_context_tokens
        return self._paragraph_units(section.text, 0, len(section.text), fits_context=fits_context)

    def _paragraph_units(
        self, text: str, start: int, end: int, *,
        fits_context: Callable[[str], bool],
    ) -> List[_TextUnit]:
        # Core spans partition the normalized parent, including its whitespace.
        # Neighbors are references, not repeated embedding text or semantic guarantees.
        units: List[_TextUnit] = []
        while start < end:
            hard_end = self._fitting_end(text, start, end, self.max_tokens, fits_context)
            if hard_end == start:
                raise ValueError("The embedding context budget cannot fit a source character after document metadata.")
            if hard_end == end:
                stop = end
            else:
                preferred_end = self._fitting_end(text, start, hard_end, self.target_tokens, fits_context)
                stop = (
                    self._boundary_end(text, start, preferred_end)
                    or self._boundary_end(text, start, hard_end)
                    or hard_end
                )
            units.append(_TextUnit(text[start:stop], [(start, stop)]))
            start = stop
        if len(units) > 1 and approximate_tokens(units[-1].text) < self.min_tokens:
            merged = text[units[-2].start:units[-1].end]
            if approximate_tokens(merged) <= self.max_tokens and fits_context(merged):
                units[-2:] = [_TextUnit(merged, [(units[-2].start, units[-1].end)])]
        return units

    @staticmethod
    def _fitting_end(
        text: str, start: int, end: int, token_limit: int,
        fits_context: Callable[[str], bool],
    ) -> int:
        low, high = start, min(end, start + token_limit * 4 + 3)
        while low < high:
            middle = (low + high + 1) // 2
            value = text[start:middle]
            if approximate_tokens(value) <= token_limit and fits_context(value):
                low = middle
            else:
                high = middle - 1
        return low

    @staticmethod
    def _boundary_end(text: str, start: int, end: int) -> Optional[int]:
        lower = start + (end - start) // 2
        for pattern in _BOUNDARIES:
            choices: List[int] = []
            for match in pattern.finditer(text, start, end):
                if match.end() < lower:
                    continue
                if text[match.start()] == ".":
                    if match.start() + 1 < len(text) and not text[match.start() + 1].isspace():
                        continue
                    word = re.search(r"([A-Za-z]+)$", text[start:match.start()])
                    if word and (len(word.group(1)) == 1 or word.group(1).lower() in {
                        "dr", "mr", "mrs", "ms", "prof", "vs", "etc",
                    }):
                        continue
                choices.append(match.end())
            if choices:
                return choices[-1]
        return None

    @staticmethod
    def _closes_fence(line: str, fence: str) -> bool:
        return re.fullmatch(r" {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*", line) is not None

    @staticmethod
    def _heading(line: str) -> Optional[Tuple[int, str]]:
        # Bare numbered lines are ambiguous: "1 型糖尿病" and dosing-list
        # entries are clinical content, not headings to remove from the body.
        for index, pattern in enumerate(_HEADING_PATTERNS):
            match = pattern.match(line)
            if match:
                level = len(match.group(1)) if index == 0 else 2
                name = re.sub(r"\s+#+\s*$", "", match.group(2)).strip() if index == 0 else match.group(2).strip()
                return level, name
        return None

    @staticmethod
    def _context(document: Document, path: Sequence[str], text: str) -> str:
        return (
            f"Document: {document.title}\nPublisher: {document.publisher}\n"
            f"Version: {document.version}\nSection: {' > '.join(path)}\nContent: {text}"
        )

    @staticmethod
    def _id(document_id: str, kind: str, sequence: int, text: str) -> str:
        value = f"{document_id}\0{kind}\0{sequence}\0{text}".encode("utf-8")
        return hashlib.sha256(value).hexdigest()[:16]

    @staticmethod
    def _evidence_grade(text: str):
        match = re.search(r"证据等级\s*[:：]?\s*([A-DⅠⅡⅢIV1-4]+)", text, re.I)
        return match.group(1) if match else None

    @staticmethod
    def _populations(text: str) -> List[str]:
        mappings = {"儿童": "pediatric", "老年": "elderly", "妊娠": "pregnancy", "哺乳": "lactation", "成人": "adult"}
        return [value for term, value in mappings.items() if term in text]
