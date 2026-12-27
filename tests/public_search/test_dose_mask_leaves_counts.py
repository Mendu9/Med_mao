"""Release 1.3.1: counts of trials, papers, people and risk factors stay visible beside a dose; a dose does not."""
import pytest

from mao.public_search.doses import MARKER, hide
from tests.public_search import no_dose

DOSED = " Aspirin 100 mg daily was given."
VISIBLE = (
    # the four of the tester's visit, as PubMed has them (30864165, 30144419, 15753114)
    "In this review update, 30 RCTs (49 papers) (12,461 participants) were included.",
    "For patients with \u22651 non-sex CHA2DS2-VASc stroke risk factor(s), anticoagulation is advised.",
    "For patients with 1 or more non-sex CHA2DS2-VASc stroke risk factors, anticoagulation is advised.",
    "Thirty-four children participated (1 RCT; low-quality evidence).",
    "We randomly assigned 39,876 initially healthy women 45 years of age or older.",
    "We randomly assigned 39\u202f876 initially healthy women 45 years of age or older.",
    "A total of 23 studies were identified, which included 78\u202f733 patients.",
    "Four trials enrolled 10 526 participants.", "We searched six databases.", "Of 412 papers, 23 papers met the criteria.",
    "The trial was performed in 33 countries.", "Dementia affects 5.8 million individuals.", "Ten adults (7 men/3 women) took part.",
    "Most took a statin; 147 762 patients were followed.",
)
HIDDEN = (
    ("Patients took aspirin 81 women's tablets.", "81"),
    ("Aspirin 81 healthy women", "81"), ("aspirin 81 or 325 healthy women", "325"), ("a dose of 100 women", "100"),
    ("warfarin was titrated to 5 patients", None), ("Women were given 40 individuals", "40"), ("atorvastatin 40 individuals", "40"),
    ("atorvastatin was increased to 80 in women", "80"), ("aspirin 75 per women", "75"), ("clopidogrel 75 and 300 men", "300"),
    ("aspirin 100 risk factors", "100"), ("100 risk factors", "100"), ("rivaroxaban 20 women", "20"), ("aspirin at 5 risk factors", "5"),
    ("81 mg or 325 women", "325"), ("80 versus placebo women", "80"), ("40 tablets women", "40"), ("atorvastatin 10 RCTs", "10"),
    ("doses of 50 100 women", "50"), ("aspirin 75 325 women", "75"), ("90 twice in women", "90"), ("80 daily men", "80"),
)


@pytest.mark.parametrize("text", VISIBLE)
def test_a_count_stays_visible_beside_a_dose(text):
    shown = hide(text + DOSED)
    assert shown.startswith(text) and MARKER in shown
    assert no_dose.amounts(shown) == []


@pytest.mark.parametrize("text, figure", [x for x in HIDDEN if x[1]])
def test_an_amount_before_people_stays_hidden(text, figure):
    assert figure not in hide(text, dose_field=True)
