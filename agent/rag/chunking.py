"""Chinese-aware structure-first parent/child chunking."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .models import Chunk, Document


_HEADING_PATTERNS = (
    re.compile(r"^ {0,3}(#{1,6})\s+(.+)$"),
    re.compile(r"^(第[一二三四五六七八九十百零〇0-9]+[章节篇])\s*(.+)$"),
)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?])\s*|(?<=[.])\s+(?=[A-Z0-9])")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_SETEXT = re.compile(r"^ {0,3}(={3,}|-{3,})\s*$")
_PROTECTED_MARKERS = (
    "推荐意见", "推荐强度", "证据等级", "适应证", "禁忌", "用法用量",
    "剂量", "特殊人群", "警告", "注意事项", "不良反应",
    "contraindicat", "dosage", "adverse reaction", "warning", "precaution",
    "pregnan", "breastfeed", "side effect",
)
_QUALIFIER = re.compile(r"^(?:证据等级|推荐强度|evidence grade|strength of recommendation)\s*[:：]", re.I)


def normalize_document_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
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
    transformed: bool = False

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
        version: str = "medical-parent-child-v2",
    ) -> None:
        if not 0 < min_tokens <= target_tokens <= max_tokens:
            raise ValueError("Require 0 < min_tokens <= target_tokens <= max_tokens.")
        self.target_tokens = target_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.version = version

    def chunk(self, document: Document) -> List[Chunk]:
        sections = self._sections(document.normalized_content, document.title)
        chunks: List[Chunk] = []
        sequence = 0
        for section in sections:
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
                metadata={"chunker_version": self.version},
            )
            chunks.append(parent)
            sequence += 1
            for child in self._children(section):
                child_text = child.text
                source_spans = [
                    {"start": section.start + start, "end": section.start + end}
                    for start, end in child.spans
                ]
                metadata = {"chunker_version": self.version, "source_spans": source_spans}
                if child.transformed:
                    # A repeated table header is not contiguous with every row.
                    # char_start/end enclose the sources; spans identify them.
                    metadata["source_format"] = "markdown_table_rows"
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

    def validate(self, document: Document, chunks: Sequence[Chunk]) -> ChunkValidation:
        errors: List[str] = []
        warnings: List[str] = []
        parents = {chunk.id: chunk for chunk in chunks if chunk.chunk_type == "parent"}
        children = [chunk for chunk in chunks if chunk.chunk_type == "child"]
        if not children:
            errors.append("Document produced no child chunks.")
        for chunk in chunks:
            if not chunk.text.strip():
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
            elif chunk.metadata.get("source_format") == "markdown_table_rows":
                spans = chunk.metadata.get("source_spans", [])
                if not spans or any(
                    not chunk.char_start <= span["start"] < span["end"] <= chunk.char_end
                    or document.normalized_content[span["start"]:span["end"]] not in chunk.text
                    for span in spans
                ):
                    errors.append(f"Chunk {chunk.id} has invalid table source spans.")
            elif document.normalized_content[chunk.char_start:chunk.char_end] != chunk.text:
                errors.append(f"Chunk {chunk.id} does not match its source offsets.")
            if chunk.chunk_type == "child" and chunk.token_count > self.max_tokens:
                warnings.append(f"Atomic medical/table chunk {chunk.id} exceeds max_tokens; preserved intact.")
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

    def _children(self, section: Section) -> List[_TextUnit]:
        units = self._units(section.text, protected=any(self._protected(name) for name in section.path[1:]))
        groups: List[List[_TextUnit]] = []
        current: List[_TextUnit] = []
        for unit in units:
            protected = unit.transformed or self._protected(unit.text)
            projected = approximate_tokens(self._merge_units(section.text, current + [unit]).text)
            if current and projected > self.max_tokens:
                groups.append(current)
                current = []
            current.append(unit)
            if protected or approximate_tokens(self._merge_units(section.text, current).text) >= self.target_tokens:
                groups.append(current)
                current = []
        if current:
            if (
                groups
                and approximate_tokens(self._merge_units(section.text, current).text) < self.min_tokens
                and approximate_tokens(self._merge_units(section.text, groups[-1] + current).text) <= self.max_tokens
            ):
                groups[-1].extend(current)
            else:
                groups.append(current)
        return [self._merge_units(section.text, group) for group in groups]

    @staticmethod
    def _merge_units(text: str, units: Sequence[_TextUnit]) -> _TextUnit:
        if any(unit.transformed for unit in units):
            return _TextUnit(
                "\n".join(unit.text for unit in units),
                [span for unit in units for span in unit.spans], True,
            )
        start, end = units[0].start, units[-1].end
        return _TextUnit(text[start:end], [(start, end)])

    def _units(self, text: str, *, protected: bool = False) -> List[_TextUnit]:
        lines = list(re.finditer(r"[^\n]+(?:\n|$)|\n", text))
        units: List[_TextUnit] = []
        paragraph_start: Optional[int] = None
        index = 0
        while index < len(lines):
            match = lines[index]
            line = match.group().rstrip("\n")
            fence = _FENCE.match(line)
            table = (
                index + 1 < len(lines)
                and self._is_table_header(line, lines[index + 1].group())
            )
            if not line.strip() or fence or table:
                if paragraph_start is not None:
                    units.extend(self._paragraph_units(text, paragraph_start, match.start(), protected=protected))
                    paragraph_start = None
                if fence:
                    end_index = index + 1
                    while end_index < len(lines) and not self._closes_fence(lines[end_index].group(), fence.group(1)):
                        end_index += 1
                    end_index = min(end_index, len(lines) - 1)
                    units.extend(self._paragraph_units(text, match.start(), lines[end_index].end()))
                    index = end_index + 1
                    continue
                if table:
                    header = self._source_unit(text, match.start(), match.end())
                    row_index = index + 2
                    while row_index < len(lines):
                        row_match = lines[row_index]
                        row = row_match.group().strip()
                        if not row or "|" not in row or len(self._table_cells(row)) != len(self._table_cells(line)):
                            break
                        if row_index + 1 < len(lines) and self._is_table_header(row, lines[row_index + 1].group()):
                            break
                        source = self._source_unit(text, row_match.start(), row_match.end())
                        units.append(_TextUnit(
                            f"表头: {header.text}\n表行: {source.text}", header.spans + source.spans, True,
                        ))
                        row_index += 1
                    if row_index == index + 2:
                        units.extend(self._paragraph_units(text, match.start(), lines[index + 1].end(), protected=protected))
                    index = row_index
                    continue
            elif paragraph_start is None:
                paragraph_start = match.start()
            index += 1
        if paragraph_start is not None:
            units.extend(self._paragraph_units(text, paragraph_start, len(text), protected=protected))
        qualified: List[_TextUnit] = []
        for unit in units:
            if qualified and _QUALIFIER.match(unit.text):
                qualified[-1] = self._merge_units(text, [qualified[-1], unit])
            else:
                qualified.append(unit)
        return qualified

    def _paragraph_units(
        self, text: str, start: int, end: int, *, protected: bool = False,
    ) -> List[_TextUnit]:
        unit = self._source_unit(text, start, end)
        if not unit.text:
            return []
        # Clinical conditions often qualify a dose in the next sentence or
        # after a semicolon. A protected paragraph is atomic even when large;
        # validation reports the soft-limit exception for manual source review.
        if protected or self._protected(unit.text) or approximate_tokens(unit.text) <= self.max_tokens:
            return [unit]
        units: List[_TextUnit] = []
        cursor = unit.start
        for boundary in _SENTENCE_SPLIT.finditer(unit.text):
            sentence_end = unit.start + boundary.start()
            units.extend(self._bounded_units(text, cursor, sentence_end))
            cursor = unit.start + boundary.end()
        units.extend(self._bounded_units(text, cursor, unit.end))
        return units

    def _bounded_units(self, text: str, start: int, end: int) -> List[_TextUnit]:
        units: List[_TextUnit] = []
        while start < end:
            while start < end and text[start].isspace():
                start += 1
            if start == end:
                break
            low, high = start + 1, min(end, start + self.max_tokens * 4 + 4)
            while low < high:
                middle = (low + high + 1) // 2
                if approximate_tokens(text[start:middle]) <= self.max_tokens:
                    low = middle
                else:
                    high = middle - 1
            stop = low
            if stop < end:
                separators = list(re.finditer(r"\s+|[，、,]", text[start:stop]))
                if separators and separators[-1].end() >= (stop - start) // 2:
                    stop = start + separators[-1].end()
            unit = self._source_unit(text, start, stop)
            if unit.text:
                units.append(unit)
            start = stop
        return units

    @staticmethod
    def _source_unit(text: str, start: int, end: int) -> _TextUnit:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return _TextUnit(text[start:end], [(start, end)])

    @staticmethod
    def _table_cells(line: str) -> List[str]:
        return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]

    def _is_table_header(self, header: str, separator: str) -> bool:
        cells = self._table_cells(separator)
        return (
            "|" in header and "|" in separator
            and len(self._table_cells(header)) == len(cells)
            and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)
        )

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
    def _protected(text: str) -> bool:
        return any(marker in text.lower() for marker in _PROTECTED_MARKERS) or bool(
            re.search(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:mg|g|μg|ug|ml|mmol|IU|单位)(?![a-z])", text, re.I)
        )

    @staticmethod
    def _context(document: Document, path: Sequence[str], text: str) -> str:
        return (
            f"文档: {document.title}\n发布方: {document.publisher}\n"
            f"版本: {document.version}\n章节: {' > '.join(path)}\n正文: {text}"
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
