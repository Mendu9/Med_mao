"""The third population of generated pages: refused because a field's value was not found (A27, 2026-12-25).

The upload path refuses a page for two reasons, and the two are kept apart. An *ambiguous* page is one where the end of a
name could not be established (`mao.core.deident.ambiguity`); the size guard watches how many there are. An *unread* page
has a name, birth date or address field with no value beside it (`mao.core.deident.unread_fields`), which happens when a
PDF gives its labels in one place and their values in another. Nobody sees an unread page, so "no identifier stays
visible" is asserted on the pages that are neither; the unread ones have their own tests in
`tests/trust/test_refusal_integrity.py`, so that this refusal cannot be a place to hide failures in either.
"""
from __future__ import annotations

from typing import Any

from mao.core.deident.unread_fields import unread_fields
from mao.core.pii_scrubber import scrub_pii

_WHY = "the page prints this number beside a label of another kind; it is hidden, under that label's name"
#: The three expected failures that are left of 1,417 (A27). Each is a page that is seen, whose number is hidden: only the
#: kind named in the placeholder is wrong. Strict, so the entry has to go when the kind comes out right.
NAMED_BY_ANOTHER_LABEL = {
    f"national-labels_then_values-{shape}-trail_none": _WHY
    for shape in ("colon-label_first-orphan2-clinical_interleaved-lf", "colon-label_first-orphan2-clinical_interleaved-bom",
                  "none-label_first-orphan2-clinical_interleaved-bom")}


def is_unread(document: Any) -> bool:
    return bool(unread_fields(document.extracted, scrub_pii(document.extracted)).items)
