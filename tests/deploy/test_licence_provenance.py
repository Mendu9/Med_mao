"""P04 step 7 / MEDIUM-6: the Apache-2.0 text's provenance must be recorded, and true.

Step 7 asked for the URL the licence text came from and the sha256 of that text. `LICENSE` was
added byte-verbatim but the record was never written, so nothing tied the committed bytes to
apache.org. A recorded digest that does not match the committed file would be worse than no
record at all, so the digest in `LICENSES.md` is checked against `LICENSE` here rather than
merely being present.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LICENCE = REPO / "LICENSE"
LICENCES_MD = REPO / "LICENSES.md"

LICENCE_URL = "https://www.apache.org/licenses/LICENSE-2.0.txt"


def _recorded_digest() -> str:
    text = LICENCES_MD.read_text(encoding="utf-8")
    match = re.search(r"sha256\s+`?([0-9a-f]{64})`?", text)
    assert match, "LICENSES.md must record the sha256 of the Apache-2.0 text"
    return match.group(1)


def test_licenses_md_records_where_the_licence_text_came_from() -> None:
    assert LICENCE_URL in LICENCES_MD.read_text(encoding="utf-8"), (
        f"LICENSES.md must record the licence text's source URL, {LICENCE_URL}"
    )


def test_the_recorded_digest_is_the_digest_of_the_committed_licence() -> None:
    """The record is only worth having if it is checked against the bytes it describes."""
    actual = hashlib.sha256(LICENCE.read_bytes()).hexdigest()
    assert _recorded_digest() == actual, (
        f"LICENSES.md records sha256 {_recorded_digest()} but LICENSE hashes to {actual}"
    )


def test_the_licence_is_the_apache_2_0_text_and_not_a_pointer() -> None:
    text = LICENCE.read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert len(text) > 10_000, "LICENSE must carry the full text, not a reference to it"


def test_a_fresh_windows_checkout_keeps_the_recorded_bytes() -> None:
    """Owner, 2026-12-13: with core.autocrlf=true a checkout used to write LICENSE with CRLF, so the recorded
    digest held only on LF machines. `LICENSE -text` in .gitattributes keeps the bytes; this asks git for exactly
    the bytes such a checkout writes, from the committed blob."""
    import subprocess

    out = subprocess.run(["git", "-c", "core.autocrlf=true", "-c", "core.eol=crlf", "cat-file", "--filters",
                          "HEAD:LICENSE"], cwd=REPO, capture_output=True, check=True).stdout
    assert b"\r\n" not in out
    assert hashlib.sha256(out).hexdigest() == _recorded_digest()
    attrs = subprocess.run(["git", "check-attr", "text", "--", "LICENSE"], cwd=REPO, capture_output=True,
                           text=True, check=True).stdout
    assert attrs.strip().endswith("text: unset")
