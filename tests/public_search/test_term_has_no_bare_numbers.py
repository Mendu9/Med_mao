"""Owner GO, 2026-12-23: no digit-only word of a question reaches the PubMed term.

An unlabelled number the scrubber cannot recognise must still never leave the machine. A digit INSIDE a recognised
vocabulary phrase ("type 2 diabetes") is the vocabulary's own spelling, not the visitor's word.
"""
from __future__ import annotations

import re

import pytest

from mao.public_search.pubmed import search_term

NUMBERS = ["1234567", "120348", "4857773456", "12 34 56", "98765-43210", "98765 43210", "12/03/48", "12.03.48",
           "485.777.3456", "4111 1111 1111 1111", "(01632) 960001", "+91 98765 43210", "12,345,678", "1948",
           "４８５７７７３４５６", "'1234567'", "123456-", "٤٨٥٧٧٧٣٤٥٦"]
QUESTIONS = ["does metformin help dementia {}", "{} statins and stroke", "asthma {} in children", "{}",
             "type 2 diabetes {} and aspirin"]


@pytest.mark.parametrize("number", NUMBERS)
@pytest.mark.parametrize("question", QUESTIONS)
def test_no_digit_only_word_reaches_the_term(question: str, number: str) -> None:
    term = search_term(question.format(number))
    outside_phrases = re.sub(r'"[^"]*"', " ", term)
    words = re.findall(r"[^\s()\[\]]+", outside_phrases)
    assert not [w for w in words if any(c.isdigit() for c in w) and not any(c.isalpha() for c in w)], term
    for run in re.findall(r"\d{3,}", number):
        assert run not in term
