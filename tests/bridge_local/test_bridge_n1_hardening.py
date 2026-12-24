"""N-1 bridge hardening candidate (ratification ruling s.7; owner ruling "Phase-3 foundation integration and next safety
gates" s.5): bridge free text refuses control, format and separator characters and is length-capped; ``license_url``
must be an https URL of printable ASCII. Refusal only - no normalisation: accepted text round-trips byte-identically.

Local-only (tests/bridge/** is the frozen exportable suite). Synthetic data only."""
from __future__ import annotations

import copy

import pytest

from mao.bridge import research as B

PROVENANCE = {
    "source": "ncbi-efetch-pmc", "source_revision": "2026-10-20", "sha256": "a" * 64, "license_id": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/", "redistributable": True,
    "attribution": {"authors": ["Doe J"], "title": "A synthetic title", "journal": "J Synth", "year": "2020"},
}
CAPS = {"title": 1000, "journal": 500, "authors": 300, "source": 200, "source_revision": 200}
BAD = {"NUL": "\x00", "BEL": "\x07", "ESC": "\x1b", "TAB": "\t", "LF": "\n", "RLO": "‮", "ZWSP": "​",
       "LINE SEP": " ", "PARA SEP": " ", "BOM": "﻿", "unassigned": "\U000e0080"}


def _record(field: str | None = None, value: object = None) -> dict:
    prov = copy.deepcopy(PROVENANCE)
    if field in ("title", "journal"):
        prov["attribution"][field] = value
    elif field == "authors":
        prov["attribution"]["authors"] = value
    elif field is not None:
        prov[field] = value
    return {"schema": B.BRIDGE_SCHEMA, "trust_class": B.PUBLIC_TRUST_CLASS,
            "identity": {"pmcid": "PMC1234567"}, "provenance": prov}


def _text(field: str, text: str) -> object:
    return [text] if field == "authors" else text


@pytest.mark.parametrize("char", sorted(BAD), ids=sorted(BAD))
@pytest.mark.parametrize("field", sorted(CAPS))
def test_free_text_with_a_control_format_or_separator_character_is_refused(field: str, char: str) -> None:
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record(field, _text(field, f"Synthetic{BAD[char]}value")))


@pytest.mark.parametrize("field", sorted(CAPS))
def test_free_text_at_its_cap_is_accepted_and_one_over_is_refused(field: str) -> None:
    B.PublicResearchRecord.from_dict(_record(field, _text(field, "x" * CAPS[field])))
    with pytest.raises(B.BridgeError) as refused:
        B.PublicResearchRecord.from_dict(_record(field, _text(field, "x" * (CAPS[field] + 1))))
    assert len(str(refused.value)) < 300, "a refusal must not echo the oversized value"


def test_the_author_list_is_capped() -> None:
    B.PublicResearchRecord.from_dict(_record("authors", ["Doe J"] * 1000))
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record("authors", ["Doe J"] * 1001))


@pytest.mark.parametrize("url", ["http://creativecommons.org/licenses/by/4.0/", "javascript:alert(1)",
                                 "file:///etc/passwd", "data:text/html,x", "https://", "https://exa mple.org/x",
                                 "https://example.org/é", "HTTPS://example.org/x", "https://example.org/" + "a" * 2048])
def test_a_licence_url_must_be_https_printable_ascii_and_bounded(url: str) -> None:
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record("license_url", url))


@pytest.mark.parametrize("url", ["", "https://creativecommons.org/licenses/by-nc/4.0/",
                                 "https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/"])
def test_an_empty_or_https_licence_url_is_accepted(url: str) -> None:
    B.PublicResearchRecord.from_dict(_record("license_url", url))


@pytest.mark.parametrize(("field", "text"), [
    ("title", "β-amyloid and tau in Alzheimer’s disease — a cohort (n = 412)"),
    ("authors", "Müller J"), ("authors", "Đặng T"), ("journal", "J Neurol Sci ©"),
    ("title", "Effects of donepezil 5–10 mg/day: a “randomised” trial")])
def test_legitimate_unicode_scholarly_text_is_accepted_and_round_trips_unchanged(field: str, text: str) -> None:
    raw = _record(field, _text(field, text))
    record = B.PublicResearchRecord.from_dict(raw)
    assert record.to_dict() == raw


def test_the_wire_schema_label_is_unchanged() -> None:
    assert B.BRIDGE_SCHEMA == "mao.bridge.research/0.1.0"


# --- reproducible validation codes (owner directive "Close critical Phase-3 boundaries" s.6) -----------------------


@pytest.mark.parametrize(("field", "value", "code"), [
    ("title", "x" * 1001, "N1_TEXT_TOO_LONG"),
    ("title", "A\x07title", "N1_TEXT_FORBIDDEN_CHARACTER"),
    ("title", "Persian می‌خواهم", "N1_TEXT_UNSUPPORTED_JOINER"),
    ("authors", ["Family‍Name"], "N1_TEXT_UNSUPPORTED_JOINER"),
    ("title", "   ", "N1_TEXT_REQUIRED"),
    ("authors", ["Doe J"] * 1001, "N1_TOO_MANY_AUTHORS"),
    ("license_url", "http://creativecommons.org/licenses/by/4.0/", "N1_LICENSE_URL_INVALID"),
])
def test_every_n1_refusal_carries_a_reproducible_code(field: str, value: object, code: str) -> None:
    raw = _record(field, value)
    for _ in range(2):                                   # reproducible: the same input, the same code
        with pytest.raises(B.BridgeError) as refused:
            B.PublicResearchRecord.from_dict(copy.deepcopy(raw))
        assert refused.value.code == code


def test_an_existing_refusal_keeps_the_generic_code() -> None:
    with pytest.raises(B.BridgeError) as refused:
        B.PublicResearchRecord.from_dict({**_record(), "trust_class": "PATIENT"})
    assert refused.value.code == "BRIDGE_INVALID"


def test_a_refusal_is_raised_never_a_silent_skip() -> None:
    """A rejected paper is reported to its producer (an exception with a code), never treated as nonexistent:
    from_dict has no path that returns None or drops the record."""
    with pytest.raises(B.BridgeError):
        B.PublicResearchRecord.from_dict(_record("authors", ["Doe J"] * 1001))
