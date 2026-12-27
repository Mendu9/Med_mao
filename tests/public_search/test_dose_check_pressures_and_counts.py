"""S9 point 9: the automatic dose check reads a blood pressure ("130/80 mm Hg") and a count of medicines of a class ("all
four new oral anticoagulants") as no dose, now that the mask shows them. What can be a dose is still flagged."""
from __future__ import annotations

import pytest

from mao.public_search.doses import MARKER as M
from tests.public_search.no_dose import amounts


@pytest.mark.parametrize("text", [
    f"Amlodipine {M} kept pressures less than 130 mm Hg.", f"With amlodipine {M} the target was below 130/80 mm Hg.",
    f"Amlodipine {M}: it fell by 5 to 10 mm Hg.", f"Amlodipine {M}; a goal of less than 120 vs less than 140 mm Hg.",
    f"Data for all four new oral anticoagulants, apixaban {M} among them.",
])
def test_a_pressure_and_a_count_of_medicines_are_no_dose(text) -> None:
    assert amounts(text) == []


@pytest.mark.parametrize("text", [
    f"Amlodipine 10 to 130 mm Hg, then {M}.", f"Amlodipine 5/160 mm Hg, then {M}.", f"The dose was 10 or 120 mm Hg, then {M}.",
    f"They took two new drugs, then {M}.", f"Two new tablets, then {M}.", f"Two drugs daily, then {M}.",
])
def test_what_may_be_a_dose_is_still_flagged(text) -> None:
    assert amounts(text)
