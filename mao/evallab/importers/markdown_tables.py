"""Parse GitHub-style Markdown tables by header, row by row, with line numbers.

A table is a header row, a delimiter row (``|---|:--:|``) and body rows. Cells are split on ``|``
outside inline code spans and not escaped as ``\\|``. A body row whose cell count differs from the
header's is UNPARSED: it is returned in ``unparsed`` with its line number and reason, never padded
or merged, so the import manifest can report it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_DELIM = re.compile(r"\A\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*\Z")


@dataclass
class Table:
    index: int
    heading: str
    header: list[str]
    header_line: int
    rows: list[tuple[int, list[str]]] = field(default_factory=list)
    unparsed: list[dict[str, object]] = field(default_factory=list)


def split_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_tables(text: str) -> list[Table]:
    lines = text.splitlines()
    tables: list[Table] = []
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.strip().startswith("|") and i + 1 < len(lines) and _DELIM.match(lines[i + 1].strip()):
            table = Table(len(tables), heading, split_row(line), i + 1)
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = split_row(lines[j])
                if len(cells) == len(table.header):
                    table.rows.append((j + 1, cells))
                else:
                    table.unparsed.append({"line": j + 1, "reason": f"{len(cells)} cells, header has "
                                                                      f"{len(table.header)}", "raw": lines[j]})
                j += 1
            tables.append(table)
            i = j
            continue
        i += 1
    return tables


__all__ = ["Table", "parse_tables", "split_row"]
