"""Recognize Markdown tables without destroying empty cells or source locations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple


_CAPTION = re.compile(r"^(?:Table(?:\s+\d+)?\s*[:.：-]|表\s*\d*\s*[:：])", re.I)
_SCOPE = re.compile(r"^(?:Scope|Applies only to|Applicable population|Units?|适用范围|适用人群|单位)\s*(?:[:：]|\b)", re.I)
_NOTE = re.compile(r"^(?:Notes?|Footnotes?|注|备注|脚注)\s*[:：]|^\[\^[^\]]+\]:", re.I)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def table_cells(line: str) -> List[str]:
    """Remove at most one unescaped outer delimiter; retain empty edge cells."""
    value = line.strip()
    cells: List[str] = []
    start = 0
    backslashes = 0
    for index, char in enumerate(value):
        if char == "|" and backslashes % 2 == 0:
            cells.append(value[start:index].strip())
            start = index + 1
        backslashes = backslashes + 1 if char == "\\" else 0
    cells.append(value[start:].strip())
    if value.startswith("|"):
        cells.pop(0)
    if start == len(value) and value.endswith("|"):
        cells.pop()
    return cells


def is_table_header(header: str, separator: str) -> bool:
    cells = table_cells(separator)
    return bool(
        "|" in header and "|" in separator and cells
        and len(table_cells(header)) == len(cells)
        and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)
    )


@dataclass
class TableSource:
    start: int
    end: int
    header: Tuple[int, int]
    separator: Tuple[int, int]
    rows: List[Tuple[int, int]]
    qualifiers: List[Tuple[int, int]]
    caption: str
    warnings: List[str]

    def spans(self, rows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return sorted(self.qualifiers + [self.header, self.separator] + rows)


def find_tables(text: str) -> List[TableSource]:
    lines = list(re.finditer(r"[^\n]+(?:\n|$)|\n", text))

    def line(index: int) -> str:
        return lines[index].group().rstrip("\n")

    def span(index: int) -> Tuple[int, int]:
        match = lines[index]
        raw = match.group().rstrip("\n")
        return match.start(), match.start() + len(raw)

    tables: List[TableSource] = []
    index = 0
    fence = ""
    while index < len(lines):
        value = line(index)
        if fence:
            if re.fullmatch(r" {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*", value):
                fence = ""
            index += 1
            continue
        marker = _FENCE.match(value)
        if marker:
            fence = marker.group(1)
        if marker or value.startswith(("    ", "\t")) or index + 1 == len(lines) or not is_table_header(value, line(index + 1)):
            index += 1
            continue
        header, separator = span(index), span(index + 1)
        qualifiers: List[Tuple[int, int]] = []
        caption = ""
        previous = index - 1
        # Only explicitly labelled, adjacent lines are associated with a table.
        if previous >= 0 and not line(previous).strip():
            previous -= 1
        lower_bound = tables[-1].end if tables else 0
        while previous >= 0 and lines[previous].start() >= lower_bound:
            candidate = line(previous).strip()
            if not (_CAPTION.match(candidate) or _SCOPE.match(candidate)):
                break
            qualifiers.append(span(previous))
            if _CAPTION.match(candidate):
                caption = candidate
            previous -= 1
        rows: List[Tuple[int, int]] = []
        warnings: List[str] = []
        cursor = index + 2
        width = len(table_cells(value))
        while cursor < len(lines):
            candidate = line(cursor)
            if not candidate.strip() or "|" not in candidate or _FENCE.match(candidate) or _NOTE.match(candidate.strip()):
                break
            if cursor + 1 < len(lines) and is_table_header(candidate, line(cursor + 1)):
                break
            rows.append(span(cursor))
            if len(table_cells(candidate)) != width:
                warnings.append(f"Table row {len(rows)} has a different column count; original cells were preserved. Review column alignment.")
            cursor += 1
        following = cursor
        if following < len(lines) and not line(following).strip():
            following += 1
        while following < len(lines) and _NOTE.match(line(following).strip()):
            note_start, note_end = span(following)
            following += 1
            while following < len(lines) and line(following).startswith(("    ", "\t")) and line(following).strip():
                note_end = span(following)[1]
                following += 1
            qualifiers.append((note_start, note_end))
            cursor = following
        spans = qualifiers + [header, separator] + rows
        tables.append(TableSource(min(s[0] for s in spans), max(s[1] for s in spans), header, separator, rows, qualifiers, caption, warnings))
        index = cursor
    return tables
