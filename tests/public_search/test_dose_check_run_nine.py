"""The ninth run, E03 (PMID 31318627): the automatic dose check flagged "6.8%, [marker]" in "TNK dosing was [marker] in
6.8%, [marker] in 24.6%, and [marker] in 68.6%". The figure is the share of patients given a hidden dose, not part of an
amount. A per-cent figure just after "in" is a share of people; a strength or a count just before a marker is still
flagged. Corrected test-first after the run output was committed (reports/p11_release9/PROTOCOL.md)."""

from __future__ import annotations

import pytest

from mao.public_search.doses import MARKER
from tests.public_search.no_dose import amounts

M = MARKER


@pytest.mark.parametrize("text", [
    f"TNK dosing was {M} in 6.8%, {M} in 24.6%, and {M} in 68.6%.",
    f"The dose was {M} in 12%, {M} in 40% and {M} in the rest.",
    f"Doses were reduced in 30%; {M} was given to the others.",
])
def test_a_share_of_people_before_a_marker_is_not_a_dose(text):
    assert amounts(text) == [], text


@pytest.mark.parametrize("text", [
    f"Lidocaine 0.5%, {M} or 2% was injected.",
    f"Patients received 2.5, {M} daily.",
    f"Bupivacaine at 0.25% {M} was used.",
    f"The strength was 5%, {M}.",
])
def test_a_figure_before_a_marker_is_still_flagged(text):
    assert amounts(text), text
