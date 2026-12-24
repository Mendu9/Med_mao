"""The tenth run: the automatic dose check flagged eleven figures, none a dose amount (reports/p11_release10/RESULT.md).
Corrected test-first after the run output was committed (reports/p11_release10/PROTOCOL.md):

* E09: "NCT02[marker]", a trial registry id ("NCT02993-406") whose tail the masker hid as a range;
* E12 (PMID 33078867): "3.04; [marker]", the upper bound of a 95% CI, before a hidden count ("1 study");
* E25 (PMID 12383060): "59% ([marker])" and five more, shares whose intervals were hidden ("59% (57-60)"), and "76"
  in "Out of 76 eligible clinical trials", a count of studies.

A strength, a figure after a word of giving or beside a medicine, and a count after a medicine are still flagged."""

from __future__ import annotations

import pytest

from mao.public_search.doses import MARKER
from tests.public_search.no_dose import amounts

M = MARKER


@pytest.mark.parametrize("text", [
    f"A trial (Evaluation of Major Cardiovascular Events [CLEAR Outcomes], NCT02{M}) is underway.",
    f"for any CVD event RD was less than -1% (OR 0.66, 95% CI 0.14 to 3.04; {M} study, 218 participants; very "
    "low-certainty evidence)",
    f"The figures for sumatriptan {M}, the most widely prescribed oral triptan, are 59% ({M}) for 2 h headache "
    f"response; 29% ({M}) for 2 h pain free; 20% ({M}) for sustained pain free, and 67% ({M}) for consistency.",
    f"Placebo-subtracted proportions with at least one adverse event (AE) are 13% ({M}), for at least one central "
    f"nervous system AE 6% ({M}), and for at least one chest AE 1.9% ({M}). Compared with these data: rizatriptan {M}"
    " shows better efficacy.",
    f"20% ({M}) for sustained pain free (pain free by 2 h and no headache recurrence or use of rescue medication {M} h "
    f"post-dose), and 67% ({M}) for consistency.",
    f"Out of 76 eligible clinical trials, {M} ({M} not yet published) involving {M} patients met the criteria for "
    f"inclusion; sumatriptan {M} was the reference.",
])
def test_the_tenth_runs_figures_are_not_doses(text):
    assert amounts(text) == [], text


@pytest.mark.parametrize("text", [
    f"Lidocaine 2% ({M}) was injected.",
    f"The dose was 5% ({M}).",
    f"Each dose, 5% ({M}), was given.",
    f"The cream was applied at 5% ({M}).",
    f"Patients took sumatriptan 50% ({M}) of the time at 100 {M}.",
    f"Patients received 2.5; {M} daily.",
    f"aspirin 81{M} daily",
    f"The dose was 3.04; {M} daily.",
    f"Sumatriptan 76 eligible trials {M} daily",
])
def test_a_strength_or_a_dose_before_a_marker_is_still_flagged(text):
    assert amounts(text), text
