"""P3-GLUED-F1-R1 candidate (design PROPOSED_P3_PRIVACY_DESIGNS.v0.1.0, R1): a registered identifier split by a
glyph that PDF extraction substitutes for an undrawable character is refused at egress, at every sink.

Detection side only: the egress assertion's ``_visible`` drops a closed set of substitution glyphs before matching.
The document is never rewritten and nothing is removed differently, so de-identified output and every registered
corpus are unchanged. Synthetic data only."""
from __future__ import annotations

import pytest

from mao.api.protected_input import protect_chat_request
from mao.trust.egress import sinks
from mao.trust.egress.gateway import EgressRefused, protected_request

#: U+FFFD replacement character, U+25A0/U+25A1/U+25AF the black, white and vertical squares a font substitutes for a
#: missing glyph, U+FFFC the object replacement character.
GLYPHS = ["�", "■", "□", "▯", "￼"]

FIELDS = {"patient_name": "Harold Nkemdirim", "nhs_number": "943 476 5919", "mrn": "RX12345",
          "telephone": "020 7946 1000", "date_of_birth": "12/03/1948"}
#: (registered value, the same value with a glyph inside it at {g})
SPLIT = [("Harold Nkemdirim", "Harold Nkem{g}dirim"), ("943 476 5919", "943 47{g}6 5919"), ("RX12345", "RX12{g}345"),
         ("020 7946 1000", "020 79{g}46 1000"), ("12/03/1948", "12/0{g}3/1948")]

SINKS = {"web_search": lambda text: sinks.authorise_web_search(text),
         "scholarly_api": lambda text: sinks.authorise_scholarly(text),
         "vector_store": lambda text: sinks.authorise_vector_query([text]),
         "memory_write": lambda text: sinks.authorise_memory_write([text])}


def _protection():
    return protect_chat_request(query="Summarise.", chat_history=[], metadata={"patient_fields": FIELDS},
                                trace_id="t").protection


@pytest.mark.parametrize("glyph", GLYPHS, ids=[f"U+{ord(g):04X}" for g in GLYPHS])
@pytest.mark.parametrize(("value", "split"), SPLIT, ids=[v for v, _ in SPLIT])
def test_a_registered_value_split_by_a_substitution_glyph_is_flagged(glyph: str, value: str, split: str) -> None:
    assert _protection().leaked_in(f"Collateral history: {split.format(g=glyph)}.") != []


@pytest.mark.parametrize("sink", sorted(SINKS))
@pytest.mark.parametrize("glyph", GLYPHS, ids=[f"U+{ord(g):04X}" for g in GLYPHS])
def test_every_sink_refuses_a_name_split_by_a_substitution_glyph(sink: str, glyph: str) -> None:
    with protected_request(_protection()), pytest.raises(EgressRefused):
        SINKS[sink](f"donepezil bradycardia in Harold Nkem{glyph}dirim")


@pytest.mark.parametrize("text", ["■ MMSE 21/30 ■ donepezil 5 mg once daily ■ review in 6 weeks",
                                  "Table: dose � 5 mg � 10 mg after four weeks",
                                  "□ atrial fibrillation □ falls ▯ object￼placeholder"])
def test_glyph_bullets_in_clinical_text_are_not_refused(text: str) -> None:
    """The false-refusal control: substitution glyphs as bullets or table rules, with no registered value."""
    assert _protection().leaked_in(text) == []
    with protected_request(_protection()):
        sinks.authorise_web_search(text)
