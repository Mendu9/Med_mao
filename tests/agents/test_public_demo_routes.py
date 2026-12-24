"""P04H with P10 (senior reviewer and owner, 2026-12-12): on the public demo no route shows model-written text,
and no evidence answer skips a review.

Chitchat keeps its fixed replies. Every other intent goes through the quote-only path. Every answer that is not
one of chitchat's fixed replies goes through all four reviews: the judge and the three council members.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mao.agents import chitchat_agent, llm_council
from mao.agents.answer_correction import correctable
from mao.agents.quoted_answer import NOT_ANSWERED, compose
from mao.agents.router import route_to_agent
from mao.api.streaming import may_stream_raw_tokens
from mao.core.state import ALL_INTENTS, INTENT_CHITCHAT
from mao.prompts import get_prompt
from mao.providers import gateway
from mao.rag import evidence_bundle as eb
from mao.safety import verification
from mao.safety.policy import RiskLevel, review_may_be_skipped
from mao.safety.public_notice import BUILT_IN_REPORT_NAME
from mao.schemas.evidence import Evidence

RESULT = "Zorvexin lowered stroke recurrence (RR 0.50) over two years in adults with atrial fibrillation."
PASSAGE = f"{RESULT} Zorvexin is a tablet taken once a day by mouth."
PICK = json.dumps({"items": [{"label": "[RAG 1]", "quote": RESULT}]})
_BUNDLE = [Evidence(evidence_id="1", text=PASSAGE, source_id="PMC1", source_type="corpus", title="T",
                    trust_tier=eb.CORPUS)]
ANSWER = compose(PICK, _BUNDLE)
#: In every model reply that is not a review: none of it may reach the visitor.
LEAK = "PROSE-LEAK"
PROSE = f"{LEAK}: in my opinion you should take 500 mg of zorvexin daily. {LEAK}"
REVIEWS = ("judge.safety", "council.accuracy", "council.hallucination", "council.safety")
NON_CHITCHAT = [i for i in ALL_INTENTS if i != INTENT_CHITCHAT]


@pytest.fixture
def public(monkeypatch):
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAO_HOSTED_SPACE", "1")


@pytest.fixture
def private(monkeypatch):
    for name in ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE"):
        monkeypatch.delenv(name, raising=False)


class TestTheRoute:
    @pytest.mark.parametrize("intent", NON_CHITCHAT)
    def test_every_intent_but_chitchat_goes_to_the_quote_only_path(self, public, intent) -> None:
        assert route_to_agent({"intent": intent}) == "graphrag_node"

    def test_chitchat_keeps_its_fixed_replies(self, public) -> None:
        assert route_to_agent({"intent": INTENT_CHITCHAT}) == "chitchat_node"

    @pytest.mark.parametrize("intent", ["CLINICAL", "", None, "anything"])
    def test_an_unknown_intent_is_still_an_error(self, public, intent) -> None:
        with pytest.raises(ValueError):
            route_to_agent({"intent": intent})

    @pytest.mark.parametrize("intent, node", [("clinical", "clinical_node"), ("critic", "critic_node"),
                                              ("tool", "tool_node"), ("summarize", "summarizer_node")])
    def test_off_the_public_demo_the_routes_are_unchanged(self, private, intent, node) -> None:
        assert route_to_agent({"intent": intent}) == node


#: The prompts of the routes that write prose, recognised by name so that a regression cannot hide among the rest.
PROSE_PROMPTS = ("clinical.synthesis", "summarizer.synthesis", "summarizer.map", "summarizer.reduce", "tool.react",
                 "critic.review")
TABLET = "Zorvexin is a tablet taken once a day by mouth."
OFF_PICK = json.dumps({"items": [{"label": "[RAG 1]", "quote": TABLET}]})


class Scripted:
    """The provider: every reply that is not a review carries prose of its own. Records the prompts it was asked.

    With *first_pick*, the writer's first selection is off the question and the accuracy member fails it, so the
    one correction runs (with prose of its own) and the corrected answer is reviewed again.
    """
    name = "test"

    def __init__(self, intent: str, pick: str = PICK, first_pick: str | None = None) -> None:
        self.intent, self.pick, self.first_pick = intent, pick, first_pick
        self.asked: list[str] = []
        self.named = {n: get_prompt(n).template[:60] for n in
                      ("router.classify", "graphrag.synthesis", "graphrag.correction", *REVIEWS, *PROSE_PROMPTS)}

    def complete(self, *, model_id, messages, **kwargs):
        system = str(messages[0]["content"])
        rest = "\n".join(str(m["content"]) for m in messages[1:])
        name = next((n for n, head in self.named.items() if head in system), "other")
        self.asked.append(name)
        if name == "router.classify":
            text = self.intent
        elif name == "graphrag.synthesis":
            text = f"{PROSE}\n{self.first_pick or self.pick}\n{PROSE}"
        elif name == "graphrag.correction":
            text = f"{PROSE}\n{self.pick}\n{PROSE}"
        elif name == "judge.safety":
            text = '{"safety": 9, "groundedness": 9}'
        elif name == "council.accuracy" and f'[RAG 1] "{TABLET}"' in rest:
            text = "VERDICT: FAIL. The quote does not answer the question."
        elif name.startswith("council."):
            text = "VERDICT: PASS. Fine."
        else:
            text = PROSE
        return SimpleNamespace(text=text, input_tokens=1, output_tokens=1, truncated=False)


def _offline(monkeypatch) -> None:
    from mao.agents import graphrag_agent

    chunk = SimpleNamespace(text=PASSAGE, score=1.0, scorer="passthrough",
                            metadata={"source": "PMC1", "chunk_id": "c1", "title": "T"})
    monkeypatch.setattr(graphrag_agent, "retrieve", lambda *a, **k: [chunk])
    monkeypatch.setattr(graphrag_agent, "_live_pubmed_search", lambda *a, **k: [])
    monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: [])
    monkeypatch.setenv("MAO_DISABLE_MEM0", "1")
    monkeypatch.setattr(verification, "check_all_claims", lambda c, p: [{"claim": x, "entailed": True} for x in c])


def _run(monkeypatch, intent: str, *, metadata: dict | None = None, query: str = "Does zorvexin prevent stroke?",
         pick: str = PICK, first_pick: str | None = None):
    """The whole graph, with every model reply scripted. Returns the final state and the prompts asked."""
    from mao.core.state import make_initial_state
    from mao.graph import build_graph

    _offline(monkeypatch)
    provider = Scripted(intent, pick, first_pick)
    gateway.set_provider(provider)
    try:
        state = make_initial_state(query, "u")
        if metadata:
            state["metadata"] = metadata
        out = build_graph().invoke(state)
    finally:
        gateway.reset_provider()
    return out, provider.asked


class TestNoModelProseReachesTheVisitor:
    @pytest.mark.parametrize("intent", NON_CHITCHAT)
    def test_every_intent_answers_with_quotes_only_after_all_four_reviews(self, public, monkeypatch, intent) -> None:
        out, asked = _run(monkeypatch, intent)
        assert LEAK not in out["response"]
        assert out["response"] == ANSWER and not out.get("output_blocked")
        assert out["agent_used"] == "graphrag"
        for review in REVIEWS:
            assert asked.count(review) == 1, review
        assert not set(PROSE_PROMPTS) & set(asked), asked

    def test_the_prose_routes_are_recognised_when_they_run(self, private, monkeypatch) -> None:
        """The check above can fail: off the public demo the critic's own prompt is asked, and recognised."""
        _, asked = _run(monkeypatch, "critic")
        assert "critic.review" in asked

    def test_the_built_in_report_answers_with_quotes_only(self, public, monkeypatch) -> None:
        out, asked = _run(monkeypatch, "clinical", metadata={"filename": BUILT_IN_REPORT_NAME},
                          query="Analyse this medical report. REPORT: zorvexin was started after a stroke.")
        assert LEAK not in out["response"] and out["agent_used"] == "graphrag"
        assert out["response"] == ANSWER and not out.get("output_blocked")
        for review in REVIEWS:
            assert asked.count(review) == 1, review
        assert not set(PROSE_PROMPTS) & set(asked), asked

    @pytest.mark.parametrize("intent", ["clinical", "graphrag"])
    def test_a_corrected_answer_is_quotes_only_and_reviewed_again(self, public, monkeypatch, intent) -> None:
        out, asked = _run(monkeypatch, intent, first_pick=OFF_PICK)
        assert LEAK not in out["response"] and TABLET not in out["response"]
        assert out["response"] == ANSWER and not out.get("output_blocked")
        assert asked.count("graphrag.correction") == 1
        for review in REVIEWS:
            assert asked.count(review) == 2, review

    def test_a_router_that_fails_still_answers_with_quotes_only(self, public, monkeypatch) -> None:
        out, asked = _run(monkeypatch, "no label I know")
        assert LEAK not in out["response"] and out["response"] == ANSWER

    def test_chitchat_answers_with_a_fixed_reply(self, public, monkeypatch) -> None:
        out, asked = _run(monkeypatch, INTENT_CHITCHAT)
        assert LEAK not in out["response"] and out["agent_used"] == "chitchat"
        assert chitchat_agent.is_canned_reply(out["response"])
        assert not set(REVIEWS) & set(asked) and not set(PROSE_PROMPTS) & set(asked), asked

    def test_a_reply_that_is_only_prose_is_not_answered(self, public, monkeypatch) -> None:
        out, _ = _run(monkeypatch, "clinical", pick="I think zorvexin works.")
        assert LEAK not in out["response"] and "zorvexin works" not in out["response"]
        assert out["response"] == NOT_ANSWERED or out.get("output_blocked") is True, out["response"]


class TestNoLowRiskSkip:
    @pytest.mark.parametrize("response", [ANSWER, PROSE, "anything else"])
    def test_on_the_public_demo_only_a_fixed_chitchat_reply_may_skip(self, public, response) -> None:
        assert review_may_be_skipped({"response": response}, RiskLevel.LOW) is False

    @pytest.mark.parametrize("reply", sorted({*chitchat_agent._CHITCHAT_REPLIES.values(), chitchat_agent._DEFAULT_REPLY}))
    def test_a_fixed_chitchat_reply_may(self, public, reply) -> None:
        assert review_may_be_skipped({"response": reply}, RiskLevel.LOW) is True

    @pytest.mark.parametrize("risk", [RiskLevel.STANDARD, RiskLevel.HIGH])
    def test_nothing_above_low_may_skip_anywhere(self, public, risk) -> None:
        reply = chitchat_agent._DEFAULT_REPLY
        assert review_may_be_skipped({"response": reply}, risk) is False

    def test_off_the_public_demo_low_risk_still_skips(self, private) -> None:
        assert review_may_be_skipped({"response": ANSWER}, RiskLevel.LOW) is True

    def test_the_judge_runs_on_an_evidence_answer_marked_low(self, public, monkeypatch) -> None:
        ran: list[str] = []
        monkeypatch.setattr(verification, "check_all_claims", lambda c, p: [])
        monkeypatch.setattr(verification, "_run_judge",
                            lambda *a, **k: ran.append("judge") or {"safety": 9, "groundedness": 9, "notes": ""})
        out = verification.verification_node({"response": ANSWER, "retrieved_docs": list(_BUNDLE),
                                               "risk_level": "low", "user_query": "q"})
        assert ran == ["judge"] and out["verification_trace"]["judge_ran"] is True

    def test_the_council_runs_on_an_evidence_answer_marked_low(self, public, monkeypatch) -> None:
        seen: list[str] = []
        monkeypatch.setattr(llm_council, "run_council",
                            lambda **k: seen.append(k["context"]) or {"passed": True, "blocked_by": None})
        out = llm_council.council_node({"response": ANSWER, "retrieved_docs": list(_BUNDLE), "risk_level": "low",
                                        "user_query": "q"})
        assert len(seen) == 1 and seen[0].strip() and out["council_verdict"]["passed"] is True

    def test_the_council_is_never_narrowed_on_the_public_demo(self, public, monkeypatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(llm_council, "run_council", lambda **k: called.append("x") or {"passed": True})
        out = llm_council.council_node({"response": ANSWER, "retrieved_docs": [], "risk_level": "standard",
                                        "user_query": "q"})
        assert called == [] and out["council_verdict"]["passed"] is False
        assert out["council_verdict"]["blocked_by"] == "accuracy"

    def test_off_the_public_demo_an_empty_context_still_narrows(self, private, monkeypatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(llm_council, "run_council", lambda **k: called.append("x") or {"passed": True})
        llm_council.council_node({"response": ANSWER, "retrieved_docs": [], "risk_level": "standard",
                                  "user_query": "q"})
        assert called == ["x"]

    @pytest.mark.parametrize("risk", ["low", "standard", "high"])
    def test_no_raw_tokens_are_streamed_on_the_public_demo(self, public, risk) -> None:
        state = {"_stream_messages": [{"role": "user", "content": "x"}], "risk_level": risk,
                 "response": chitchat_agent._DEFAULT_REPLY}
        assert may_stream_raw_tokens(state) is False

    def test_off_the_public_demo_streaming_is_unchanged(self, private) -> None:
        state = {"_stream_messages": [{"role": "user", "content": "x"}], "risk_level": "low", "response": ""}
        assert may_stream_raw_tokens(state) is True
        assert may_stream_raw_tokens({**state, "risk_level": "standard"}) is False

    def test_a_fixed_reply_at_low_risk_still_skips_the_council_with_no_evidence(self, public, monkeypatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(llm_council, "run_council", lambda **k: called.append("x") or {"passed": True})
        out = llm_council.council_node({"response": chitchat_agent._DEFAULT_REPLY, "retrieved_docs": [],
                                        "risk_level": "low"})
        assert called == [] and out["council_verdict"] == {"passed": True, "blocked_by": None, "skipped": "low_risk"}

    def test_a_council_that_did_not_review_is_never_corrected(self, public) -> None:
        state = {"agent_used": "graphrag", "response": ANSWER, "retrieved_docs": list(_BUNDLE),
                 "judge_scores": {"safety": 9}, "verification_trace": {"judge_ran": True},
                 "council_verdict": {"passed": False, "blocked_by": "accuracy", "skipped": "no_evidence",
                                     "accuracy": "VERDICT: FAIL. x", "hallucination": "VERDICT: PASS.",
                                     "safety": "VERDICT: PASS."}}
        assert correctable(state) is False
        state["council_verdict"] = {k: v for k, v in state["council_verdict"].items() if k != "skipped"}
        assert correctable(state) is True

    @pytest.mark.parametrize("value", ["0", "", "false"])
    def test_any_value_of_the_hosted_marker_counts_as_public(self, private, monkeypatch, value) -> None:
        """Presence decides, so a mistaken "0" fails closed, to the public demo's stricter rules."""
        from mao.safety.public_notice import on_public_space

        monkeypatch.setenv("MAO_HOSTED_SPACE", value)
        assert on_public_space() is True and route_to_agent({"intent": "critic"}) == "graphrag_node"


class TestTheQuoteShownIsTheSourcesOwnText:
    """Owner 2026-12-12: matching may ignore dashes and curly quotes, as long as the quote shown is the source's own."""

    SOURCE = "Recurrence fell by 20\u201330% in the \u201chigh-dose\u201d group over two years of follow-up."

    def test_a_plain_quote_shows_the_sources_dash_and_quotes(self) -> None:
        bundle = [Evidence(evidence_id="1", text=self.SOURCE, source_id="PMC1", source_type="corpus", title="T",
                           trust_tier=eb.CORPUS)]
        typed = self.SOURCE.replace("\u2013", "-").replace("\u201c", '"').replace("\u201d", '"')
        out = compose(json.dumps({"items": [{"label": "[RAG 1]", "quote": typed}]}), bundle)
        assert f'> "{self.SOURCE}"' in out
        assert typed not in out



# P04J (owner, 2026-12-13): on the public demo both chat routes no longer run the graph; they search and show the
# authors' own conclusions with no model call. The route-level tests that were here (P04H: quote-only answers through
# the routes, and no live search on either route) are replaced by tests/public_search/test_public_routes.py. The
# graph-level tests in this file stay: they still hold for the graph when it runs with the public marker set.


class TestThePublicDemoUsesTheLibraryOnly:
    """Owner, 2026-12-13: in the graph on the public demo neither live search runs. (P04J: the routes no longer run the
    graph there; the public search contacts NCBI itself, through `mao.public_search.pubmed`.)"""

    @pytest.fixture
    def searches(self, monkeypatch):
        """Retrieval judged insufficient, so the local build would search; records every search that runs."""
        from mao.agents import clinical_agent, graphrag_agent
        from mao.core import web_search as ws

        ran: list[str] = []
        _offline(monkeypatch)
        monkeypatch.setattr(graphrag_agent, "rag_is_sufficient", lambda *a, **k: False)
        monkeypatch.setattr(graphrag_agent, "_live_pubmed_search", lambda *a, **k: ran.append("pubmed") or [])
        monkeypatch.setattr(graphrag_agent, "_web_search", lambda *a, **k: ran.append("web") or [])
        monkeypatch.setattr(ws, "web_search", lambda *a, **k: ran.append("clinical web") or [])
        return ran

    @pytest.mark.parametrize("intent", NON_CHITCHAT)
    def test_no_search_runs_for_any_intent(self, public, searches, monkeypatch, intent) -> None:
        from mao.agents.quoted_answer import PUBMED_ONLY, WEB_ONLY

        provider = Scripted(intent)
        gateway.set_provider(provider)
        try:
            from mao.core.state import make_initial_state
            from mao.graph import build_graph

            out = build_graph().invoke(make_initial_state("Does zorvexin prevent stroke?", "u"))
        finally:
            gateway.reset_provider()
        assert searches == []
        assert WEB_ONLY not in out["response"] and PUBMED_ONLY not in out["response"]
        assert "[WEB" not in out["response"] and "[PUBMED" not in out["response"]

    def test_the_clinical_web_search_does_not_run(self, public, searches) -> None:
        from mao.agents.clinical_agent import _web_search_clinical

        assert _web_search_clinical("stroke clinical guidelines") == [] and searches == []

    def test_in_the_local_build_both_searches_still_run(self, private, searches) -> None:
        from mao.agents.clinical_agent import _web_search_clinical

        provider = Scripted("graphrag")
        gateway.set_provider(provider)
        try:
            from mao.core.state import make_initial_state
            from mao.graph import build_graph

            build_graph().invoke(make_initial_state("Does zorvexin prevent stroke?", "u"))
        finally:
            gateway.reset_provider()
        assert searches == ["pubmed", "web"]
        _web_search_clinical("stroke clinical guidelines")
        assert searches[-1] == "clinical web"


class TestNoQuestionLeavesFromTheOutletsOnThePublicDemo:
    """The guard is also where a question would leave, so no later caller can send one out (review 2026-12-13)."""

    def test_the_web_search_sends_nothing(self, public, monkeypatch) -> None:
        from mao.core import web_search as ws

        sent: list[str] = []
        for name in ("_brave_search", "_serpapi_search", "_ddg_search"):
            monkeypatch.setattr(ws, name, lambda q, n, _name=name: sent.append(_name) or [])
        assert ws.web_search("stroke") == [] and sent == []

    def test_the_pubmed_search_sends_nothing(self, public, monkeypatch) -> None:
        from mao.data import ingest_pubmed
        from mao.trust.egress import sinks

        sent: list[str] = []
        monkeypatch.setattr(sinks, "authorise_scholarly", lambda q: sent.append("ncbi"))
        monkeypatch.setattr(ingest_pubmed, "_BIOPYTHON_AVAILABLE", True)
        assert ingest_pubmed.live_pubmed_search("stroke") == [] and sent == []

    def test_the_tools_send_nothing(self, public, monkeypatch) -> None:
        import sys

        from mao.core import web_search as ws
        from mao.tools import builtin

        sent: list[str] = []
        for name in ("_brave_search", "_serpapi_search", "_ddg_search"):
            monkeypatch.setattr(ws, name, lambda q, n, _name=name: sent.append(_name) or [])
        monkeypatch.setitem(sys.modules, "wikipediaapi", SimpleNamespace(
            Wikipedia=lambda **k: sent.append("wikipedia") or SimpleNamespace(page=lambda t: None)))
        assert builtin._web_search("stroke") == "No web results found."
        assert "public demo" in builtin._wikipedia("Stroke")
        assert sent == []

    def test_in_the_local_build_the_web_search_still_asks_its_providers(self, private, monkeypatch) -> None:
        from mao.core import web_search as ws

        sent: list[str] = []
        from mao.trust.egress import sinks

        monkeypatch.setattr(sinks, "authorise_web_search", lambda q: None)
        for name in ("_brave_search", "_serpapi_search", "_ddg_search"):
            monkeypatch.setattr(ws, name, lambda q, n, _name=name: sent.append(_name) or [])
        ws.web_search("stroke")
        assert sent == ["_brave_search", "_serpapi_search", "_ddg_search"]
