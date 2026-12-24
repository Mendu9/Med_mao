r"""Where a known field label is glued to the text before it.

## The narrow repair (owner ruling, 2026-12-19)

A label is a word, so `fields._LABEL_RE` will not start one inside a token. PDF
extraction does not respect that: a line break or a column gap disappears and
the label lands against whatever preceded it:

    'Seen at the appointment.Hospital Number: LDS9931C'
    'Patient Name\nHarold NkemdirimMRN RGT/44219/B'

Neither label is found, so neither value is removed. An earlier fix removed
the word boundary altogether, and its privacy review measured that as both a
leak (a later rule took the tail of an earlier identifier) and as damage to
clinical words. It was reverted. This module restores ONE boundary: before a
known label, written in its canonical case, glued on its left to a lower-case
letter, a digit or a full stop, or to a capital where the label is title case,
or to a capital where the run before it carries a digit or a value of the
label's own type follows it. Nothing is glued on the right, and no other rule
changes.

## How it is used

`glue_points` only reports positions. `pii_scrubber` builds a second match view
with a space inserted at each one (an insertion maps to an empty source range,
so it can never be written over anything), runs the same detectors on it, and
takes the UNION of both views' removals. The glued view can therefore only add
removals: everything the plain view removed is still removed.

## Cost

Candidates are capitals preceded by a letter, a digit or a full stop, found
by one linear scan, and each is tried against only the label spellings that
share its initial, anchored at that position. An earlier version tried every
spelling case-insensitively at every character and took 17 seconds on 60 KB.
"""
from __future__ import annotations

import re
from bisect import bisect_right

from mao.core.deident.fields import _BY_LENGTH, FieldType, address_spans, type_of
from mao.core.deident.values import value_at

__all__ = ["glue_points"]

_CANDIDATE = re.compile(r"(?<=[A-Za-z0-9.])[A-Z]")


def _by_initial() -> dict[str, re.Pattern[str]]:
    groups: dict[str, list[str]] = {}
    for spelling, field_type in _BY_LENGTH:
        if field_type is FieldType.STRUCTURAL:
            continue
        groups.setdefault(spelling[0], []).append(spelling)
    return {
        initial: re.compile(rf"(?:{'|'.join(spellings)})(?![A-Za-z0-9])", re.IGNORECASE)
        for initial, spellings in groups.items()
    }


_BY_INITIAL = _by_initial()
_SEPARATOR = re.compile(r"[ \t]*[:#\-]?[ \t]*")


def glue_points(text: str) -> list[int]:
    """Offsets in `text` before which a space restores a glued label's boundary."""
    addresses = address_spans(text) if ("@" in text or "://" in text) else []
    address_starts = [span[0] for span in addresses]
    points: list[int] = []
    for candidate in _CANDIDATE.finditer(text):
        position = candidate.start()
        pattern = _BY_INITIAL.get(text[position].lower())
        if pattern is None:
            continue
        label = pattern.match(text, position)
        if label is None or not _canonical(label.group()):
            continue
        if addresses:
            index = bisect_right(address_starts, position) - 1
            if index >= 0 and position < addresses[index][1]:
                continue
        if _glued_left(text, position, label):
            points.append(position)
    return points


def _canonical(label: str) -> bool:
    """`MRN` or `Hospital Number`, never `mRN` or `HOspital`."""
    return all(
        word.isupper()
        or word.islower()
        or not any(character.isupper() for character in word[1:])
        for word in label.split()
    )


def _glued_left(text: str, position: int, label: re.Match[str]) -> bool:
    before = text[position - 1]
    if before.islower() or before.isdigit() or before == ".":
        return True
    if not before.isupper():
        return False
    if not label.group().isupper():
        return True
    start = position
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    if any(character.isdigit() for character in text[start:position]):
        return True
    field_type = type_of(label.group())
    if field_type is None or field_type is FieldType.NAME:
        return False
    after = _SEPARATOR.match(text, label.end())
    return value_at(field_type, text, after.end() if after else label.end()) is not None
