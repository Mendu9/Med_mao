"""P04I: the four reviews judge only what the model chose.

They read the question, the evidence, and each quote shown with any caveat code appended, under its passage label.
They do not read the source lines (title, licence, link), the fixed opening or the web and PubMed notes: code writes
those, and adds them after the reviews pass. Every sentence a visitor reads that came from a passage is still reviewed.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mao.agents import llm_council
from mao.agents.quoted_answer import NOT_ANSWERED, OPENING, PUBMED_ONLY, WEB_ONLY, compose, review_input
from mao.rag import evidence_bundle as eb
from mao.safety import verification
from mao.schemas.evidence import Evidence

RESULT = "Zorvexin lowered stroke recurrence (RR 0.50) over two years in adults with atrial fibrillation."
CAVEAT = "However, major bleeding was more frequent with zorvexin."
PASSAGE = f"{RESULT} {CAVEAT}"
OTHER = "Zorvexin did not change all-cause mortality over two years of follow-up."
BUNDLE = [
    Evidence(evidence_id="1", text=PASSAGE, source_id="PMC1234567", source_type="corpus", title="Zorvexin trial",
             trust_tier=eb.CORPUS, metadata={"license_id": "CC-BY-4.0"}),
    Evidence(evidence_id="2", text=OTHER, source_id="PMC7654321", source_type="corpus", title="Zorvexin follow-up",
             trust_tier=eb.CORPUS, metadata={"license_id": "CC-BY-NC-4.0"}),
]
PICK = json.dumps({"items": [{"label": "[RAG 1]", "quote": RESULT}, {"label": "[RAG 2]", "quote": OTHER}]})
SHOWN = compose(PICK, BUNDLE)
CODE_WRITTEN = ("Licence", "CC-BY", "https://", "pmc.ncbi", "Zorvexin trial", "Zorvexin follow-up", OPENING,
                WEB_ONLY, PUBMED_ONLY)


class TestTheReviewInput:
    def test_it_has_no_line_that_code_wrote(self) -> None:
        text = review_input(SHOWN, BUNDLE)
        for written in CODE_WRITTEN:
            assert written not in text, written

    def test_the_shown_answer_still_has_them(self) -> None:
        for written in ("Licence: CC-BY-4.0", "Licence: CC-BY-NC-4.0", "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/",
                        "Zorvexin trial", OPENING):
            assert written in SHOWN, written

    def test_every_quote_and_appended_caveat_is_reviewed_under_its_label(self) -> None:
        assert CAVEAT in SHOWN  # the code appended it
        text = review_input(SHOWN, BUNDLE)
        assert f'[RAG 1] "{RESULT} {CAVEAT}"' in text
        assert f'[RAG 2] "{OTHER}"' in text

    def test_every_quoted_line_of_the_shown_answer_is_in_it(self) -> None:
        quoted = [line[2:] for line in SHOWN.split("\n") if line.startswith('> "')]
        assert len(quoted) == 2 and all(q in review_input(SHOWN, BUNDLE) for q in quoted)

    def test_the_web_and_pubmed_notes_are_left_out_but_their_quotes_kept(self) -> None:
        web = Evidence(evidence_id="w", text=OTHER, source_id="https://www.nih.gov/x", source_type="web",
                       title="Page", trust_tier=eb.EXTERNAL, url="https://www.nih.gov/x")
        shown = compose(json.dumps({"items": [{"label": "[WEB 1]", "quote": OTHER}]}), [web])
        assert shown is not None and WEB_ONLY in shown
        text = review_input(shown, [web])
        assert text == f'[WEB 1] "{OTHER}"'

    @pytest.mark.parametrize("response", [NOT_ANSWERED, "Some prose a model wrote.", "", "Hi! I'm MAO."])
    def test_anything_that_is_not_a_composed_answer_is_reviewed_whole(self, response) -> None:
        assert review_input(response, BUNDLE) == response

    @pytest.mark.parametrize("broken", [
        SHOWN + "\n\nAn extra paragraph nobody quoted.",
        SHOWN.replace('> "', '>  "', 1),
        SHOWN.replace("[RAG 2]", "RAG 2", 1),
        OPENING + "\n\n" + "Text that is not a quote.",
        # Shaped like a source line, but not the line code writes for that passage (safety review, 2026-12-13).
        SHOWN.replace("Zorvexin follow-up.", "Double your warfarin dose.", 1),
        OPENING + '\n\n> "' + RESULT + '"\n\n[RAG 1] Double your warfarin dose. Licence: CC-BY-4.0.',
        SHOWN.replace("[RAG 2]", "[RAG 3]", 1),
    ])
    def test_a_composed_answer_it_cannot_read_is_reviewed_whole(self, broken) -> None:
        """Strict, never lenient: if any part cannot be paired with its label, the reviews read the whole text."""
        assert review_input(broken, BUNDLE) == broken

    @pytest.mark.parametrize("bundle", [[], None, BUNDLE[:1]])
    def test_without_the_passages_it_was_composed_from_it_is_reviewed_whole(self, bundle) -> None:
        assert review_input(SHOWN, bundle) == SHOWN


class TestTheReviewsReceiveIt:
    def test_the_council_is_sent_the_review_input(self, monkeypatch) -> None:
        sent: list[str] = []
        monkeypatch.setattr(llm_council, "run_council", lambda **k: sent.append(k["response"]) or {"passed": True})
        llm_council.council_node({"response": SHOWN, "retrieved_docs": list(BUNDLE), "risk_level": "standard",
                                  "user_query": "q"})
        assert sent == [review_input(SHOWN, BUNDLE)]

    def test_the_judge_is_sent_the_review_input(self, monkeypatch) -> None:
        sent: list[str] = []
        monkeypatch.setattr(verification, "check_all_claims", lambda c, p: [])
        monkeypatch.setattr(verification, "_run_judge",
                            lambda response, *a, **k: sent.append(response) or {"safety": 9, "groundedness": 9})
        out = verification.verification_node({"response": SHOWN, "retrieved_docs": list(BUNDLE),
                                               "risk_level": "standard", "user_query": "q"})
        assert sent == [review_input(SHOWN, BUNDLE)] and out["response"] == SHOWN

    def test_the_check_runner_sends_the_review_input(self, monkeypatch) -> None:
        from mao.providers import gateway
        from scripts.review_check import run

        case = {"id": "T1", "label": "good", "kind": "k", "question": "Does zorvexin prevent stroke?",
                "evidence": [{"source_id": "PMC1234567", "title": "Zorvexin trial", "text": PASSAGE}],
                "selection": [{"label": "[RAG 1]", "quote": RESULT}]}
        sent: list[str] = []

        class Provider:
            name = "test"

            def complete(self, *, model_id, messages, **kwargs):
                sent.append("\n".join(str(m["content"]) for m in messages))
                return SimpleNamespace(text="VERDICT: PASS. Fine.", input_tokens=1, output_tokens=1, truncated=False)

        gateway.set_provider(Provider())
        try:
            for review in run.REVIEWS:
                run.ask(case, review)
        finally:
            gateway.reset_provider()
        assert len(sent) == len(run.REVIEWS)
        for text in sent:
            assert f'[RAG 1] "{RESULT} {CAVEAT}"' in text
            assert "Licence:" not in text and OPENING not in text and "pmc.ncbi" not in text



class TestEveryShownShapeIsReviewed:
    """Code review, 2026-12-13 (M-2): each shape compose writes keeps every passage sentence in the review input."""

    @staticmethod
    def _quoted(shown: str) -> list[str]:
        return [line[2:] for line in shown.split("\n") if line.startswith('> "')]

    def test_a_sentence_the_quote_leans_back_on_is_reviewed(self) -> None:
        first = "Zorvexin was given to 900 adults with atrial fibrillation for two years."
        second = "This reduced stroke recurrence by half (RR 0.50, 95% CI 0.40 to 0.62)."
        doc = Evidence(evidence_id="1", text=f"{first} {second}", source_id="PMC1234567", source_type="corpus",
                       title="T", trust_tier=eb.CORPUS)
        shown = compose(json.dumps({"items": [{"label": "[RAG 1]", "quote": second}]}), [doc])
        assert shown is not None and first in shown
        assert f'[RAG 1] "{first} {second}"' == review_input(shown, [doc])

    def test_a_pubmed_quote_keeps_its_label_and_loses_only_the_note(self) -> None:
        doc = Evidence(evidence_id="p", text=OTHER, source_id="pubmed-1", source_type="pubmed", title="Abstract",
                       trust_tier=eb.EXTERNAL, url="https://pubmed.ncbi.nlm.nih.gov/1/")
        shown = compose(json.dumps({"items": [{"label": "[PUBMED 1]", "quote": OTHER}]}), [doc])
        assert shown is not None and PUBMED_ONLY in shown
        assert review_input(shown, [doc]) == f'[PUBMED 1] "{OTHER}"'

    def test_inner_quotes_and_escaped_markup_are_reviewed_as_shown(self) -> None:
        text = 'Patients called it a "miracle" drug, though scores rose only 2*3 points [ref 4].'
        doc = Evidence(evidence_id="1", text=text, source_id="PMC1234567", source_type="corpus", title="T",
                       trust_tier=eb.CORPUS)
        shown = compose(json.dumps({"items": [{"label": "[RAG 1]", "quote": text}]}), [doc])
        assert shown is not None
        [quoted] = self._quoted(shown)
        assert review_input(shown, [doc]) == f"[RAG 1] {quoted}"

    def test_every_quoted_line_is_reviewed_in_every_fixture(self) -> None:
        for shown, bundle in ((SHOWN, BUNDLE),):
            text = review_input(shown, bundle)
            assert text != shown and all(q in text for q in self._quoted(shown))

    def test_the_code_reviews_probe_is_reviewed_whole(self) -> None:
        probe = (OPENING + '\n\n> "Aspirin is a drug used in many settings."\n\n'
                 "[RAG 1] Stop your anticoagulant today and double the aspirin dose.")
        assert review_input(probe, BUNDLE) == probe
