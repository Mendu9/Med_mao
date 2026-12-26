"""A form field whose value was not found, on a page nobody will see (OPEN_ISSUES A27, rulings of 2026-12-24).

A PDF's text can come out with its labels in one place and their values in another. The scrubber then hides what it can
pair and has no way to know about the rest, so a name may stay readable while the page looks clean. An uploaded report is
therefore refused when a name, birth date or address field

* has no value beside it or right under it (rule R; an empty field counts too, until real documents show the cost), or
* is one of more name fields than names were hidden (rule A), which also sees a value stuck to its label.

This only ever adds a refusal. Nothing it reads is changed, and its report carries lines and field kinds, never text.
"""
from __future__ import annotations

import re

from .ambiguity import Ambiguity, AmbiguityReport, AmbiguousDocument
from .fields import FieldType, find_labels
from .values import is_clinical_phrase

#: What the visitor reads (senior reviewer, 2026-12-24).
MESSAGE = ("We could not read this file safely, because a label such as the name has no value beside it. "
           "Please type your question instead, without names.")
_NEEDED = {FieldType.NAME, FieldType.DOB, FieldType.ADDRESS}
_HIDDEN = re.compile(r"\[[A-Z_]+\]")
#: A label with its value stuck to it: "Patient NameHarold".
_GLUED = re.compile(r"(?i:\b(?:patient name|surname|forename|family name|given name|next of kin|consultant|name))(?=[A-Z][a-z])")
_LINES = re.compile(r"\r\n|\r|\n")


class UnreadFields(AmbiguousDocument):
    """An uploaded page with a field whose value was not found."""

    message = MESSAGE


def _written_as_a_field(line: str, start: int, end: int) -> bool:
    """Whether the label stands as a form's, and not as a word of a sentence ("the consultant reviewed her")."""
    after = line[end:].lstrip()
    if after[:1] in (":", "=", "|"):
        return True
    if not line[start].isupper() or re.match(r"[a-z]", after):
        return False
    before = re.search(r"([^\W\d_]+)\s$", line[:start])
    return before is None or not before[1].islower()


def _fields(line: str) -> list[FieldType]:
    """The kinds of field *line* carries. A line of nothing but medical words ("Carer Strain Index") carries none, unless
    the label is all it says ("Next of kin:")."""
    words = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", line)]
    labels = find_labels(line)
    alone = any(not re.search(r"\w", line[:start] + line[end:]) for start, end, _ in labels)
    if len(words) > 1 and not alone and is_clinical_phrase(line, words):
        return []
    found = [kind for start, end, kind in labels if _written_as_a_field(line, start, end)]
    return found + [FieldType.NAME] * len(_GLUED.findall(line))


def unread_fields(text: str, hidden: str) -> AmbiguityReport:
    """The fields of *text* whose values were not found, given *hidden*, the same text after hiding."""
    report = AmbiguityReport()
    after = _LINES.split(hidden)
    for number, line in enumerate(after):
        kinds = _NEEDED.intersection(_fields(line))
        under = after[number + 1].strip() if number + 1 < len(after) else ""
        if kinds and not _HIDDEN.search(line) and not _HIDDEN.match(under):
            report.items.append(_item(number, min(kinds, key=str), "no value stands beside it or under it"))
    named = [n for n, line in enumerate(_LINES.split(text)) for kind in _fields(line) if kind is FieldType.NAME]
    if len(named) > hidden.count("[NAME]"):
        listed = {item.line for item in report.items}
        report.items += [_item(n, FieldType.NAME, "more name fields than names were found") for n in dict.fromkeys(named) if n not in listed]
    return report


def _item(line: int, kind: FieldType, reason: str) -> Ambiguity:
    return Ambiguity(line=line, words=0, label=str(kind.value), reason=reason)
