"""Read a release test's RESULT.md: one row of its bars table, and the landmark trials it names. Text in, text out.

Used by the bundle builder and by ``public_check``, so a reader re-derives a value the way it was made. Anything but
exactly one match is refused.
"""
from __future__ import annotations

import re

LANDMARK_HEADING = "## Fresh-set landmarks"
_NAMED = re.compile(r"([^();,:]+?) \(E\d\d\)")


def table_row(text: str, prefix: str) -> dict[str, object]:
    """The result and pass cells of the one table row that starts with *prefix*, emphasis removed, and its line."""
    lines = text.splitlines()
    hits = [i for i, line in enumerate(lines, start=1) if line.startswith(prefix)]
    if len(hits) != 1:
        raise LookupError(f"table row {prefix!r} found {len(hits)} times, need exactly 1")
    cells = [c.strip().replace("**", "") for c in lines[hits[0] - 1].strip().strip("|").split("|")]
    if len(cells) != 3 or not cells[1]:
        raise LookupError(f"table row {prefix!r} has {len(cells)} cells, need a name, a result and a pass")
    return {"result": cells[1], "passed": cells[2], "line": hits[0]}


def _names(part: str) -> list[str]:
    """Trial names in "A and B (E01); C (E02)": a name may stand for two trials joined by "and"."""
    out = []
    for chunk in _NAMED.findall(part):
        chunk = re.sub(r"^(?:and |the )+", "", chunk.strip(" \n-"))
        out += [name.strip() for name in chunk.split(" and ")]
    return out


def landmarks(text: str) -> dict[str, list[str]]:
    """The landmark trials RESULT.md lists as shown and as not shown."""
    _, found, section = text.partition(LANDMARK_HEADING)
    if not found:
        raise LookupError("no landmark section")
    section = section.split("\n## ", 1)[0]
    parts = re.split(r"(?im)^(?:\*\*|- )(shown|not shown):(?:\*\*)?", section)
    lists = {parts[i].lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    if set(lists) != {"shown", "not shown"}:
        raise LookupError("the landmark section needs one list of trials shown and one not shown")
    # the list ends at the first full stop or the next bold line; what follows is comment on it
    shown, missing = (_names(re.split(r"\.(?:\s|$)|\n\*\*", lists[k], maxsplit=1)[0]) for k in ("shown", "not shown"))
    if not shown or not missing:
        raise LookupError("a landmark list is empty")
    return {"shown": shown, "missing": missing}


__all__ = ["LANDMARK_HEADING", "landmarks", "table_row"]
