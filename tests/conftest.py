"""Shared harness for driving the real graph at its real boundary.

Wave 6 established that unit-level green hides boundary defects: every judge
test called `verification_node` directly, so nothing noticed that `MAOState`
did not declare `judge_scores` and LangGraph therefore discarded it at the node
boundary. The control was correct code with no reachable call path.

This harness exists so a test can assert on **what `graph.invoke` actually
returns**. It scripts the provider rather than the nodes: every node runs its
real code, its real registered prompt, and its real parser — only the network
hop is replaced. A test that stubs `verification_node` proves nothing about
whether the graph keeps what the node returns.

`ScriptedProvider` also records the `max_tokens` each *named prompt* was called
with, which is what makes budget adequacy assertable against a call site rather
than against `inspect.getsource` string matching.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# The product loads the repository's `.env` when it is imported. No guarded session may hold the owner's keys, nor may a child process.
# Before the first import of the product. A network session (NETWORK_OPT_IN, below) keeps them.
if os.environ.get("MAO_ALLOW_NETWORK_TESTS") != "1":
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import pytest

from tests import refusal_guard

from mao.domains import ALZHEIMERS
from mao.providers.llm.base import ProviderResponse

# ---------------------------------------------------------------------------
# The network guard is on by default (SR-03)
#
# Every session loads `scripts/w8_repro/pytest_guard.py`, unchanged: a test that
# opens a non-loopback socket, resolves a public name, sends HTTP off the host,
# loads model weights or connects a QdrantClient to a server raises GuardTrip,
# and any such trip fails the session (exit status 3). Passing
# `-p scripts.w8_repro.pytest_guard` explicitly, as the W8 reproduction runs
# do, loads the same plugin once.
#
# The guard cannot be lifted for one test, so the opt-out is a separate session.
# A test that must reach the network is marked `@pytest.mark.network`. It is
# skipped in a guarded session. Under MAO_ALLOW_NETWORK_TESTS=1 the guard is not
# loaded, and every unmarked test is deselected. No test can reach the network
# unless it is marked and the session was asked for it. A guarded session whose
# guard did not load (`-p no:...`) and a network session that loads it are both
# refused as usage errors, so a silent mix is not possible.
# ---------------------------------------------------------------------------

NETWORK_OPT_IN = "MAO_ALLOW_NETWORK_TESTS"
GUARD_PLUGIN = "scripts.w8_repro.pytest_guard"


def network_session() -> bool:
    import os

    return os.environ.get(NETWORK_OPT_IN) == "1"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"network: the test reaches the network; it runs only in a session with {NETWORK_OPT_IN}=1 (SR-03)",
    )
    refusal_guard.install()  # D-03 v1 rule (d): count every evidence refusal (tests/refusal_guard.py)
    if network_session():
        if config.pluginmanager.has_plugin(GUARD_PLUGIN):
            raise pytest.UsageError(
                f"{NETWORK_OPT_IN}=1 cannot be combined with -p {GUARD_PLUGIN}: the guard would trip every network test"
            )
        return
    config.pluginmanager.import_plugin(GUARD_PLUGIN)
    if not config.pluginmanager.has_plugin(GUARD_PLUGIN):  # e.g. -p no:scripts.w8_repro.pytest_guard
        raise pytest.UsageError(
            f"the network guard is not loaded; a session that may reach the network needs {NETWORK_OPT_IN}=1"
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item: pytest.Item):
    """Start counting evidence refusals at setup, so a class- or module-scoped request counts too."""
    refusal_guard.install()
    refusal_guard.reset()
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Fail a test outside the D-03 refusal tests that passed on the evidence refusal (rule (d))."""
    outcome = yield
    try:
        rel = item.path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        rel = ""
    message = refusal_guard.verdict(rel, refusal_guard.hits())
    if message and outcome.excinfo is None:
        outcome.force_exception(AssertionError(message))


#: The registered Phase-1 corpora: a conftest hook never marks their tests (their files are the evidence).
_PHASE1_CORPUS_DIRS = ("tests/trust/", "tests/safety/", "tests/guardrails/")


def _mark_the_switched_off_upload_tests(items: list[pytest.Item]) -> None:
    """Owner, 2026-12-20: PDF uploads are off for release 1; the upload-path tests are strict xfail (tests/uploads_off.py)."""
    from tests.uploads_off import NODES, REASON

    off = pytest.mark.xfail(strict=True, reason=REASON)
    for item in items:
        if item.nodeid in NODES:
            if item.nodeid.startswith(_PHASE1_CORPUS_DIRS):
                raise pytest.UsageError(f"{item.nodeid} is in a Phase-1 corpus; mark it in the corpus, not here")
            item.add_marker(off)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _mark_the_switched_off_upload_tests(items)
    if network_session():
        unguarded_elsewhere = [item for item in items if item.get_closest_marker("network") is None]
        if unguarded_elsewhere:
            config.hook.pytest_deselected(items=unguarded_elsewhere)
            items[:] = [item for item in items if item.get_closest_marker("network") is not None]
        return
    skip = pytest.mark.skip(reason=f"reaches the network: run it in a session with {NETWORK_OPT_IN}=1")
    for item in items:
        if item.get_closest_marker("network") is not None:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _reset_rate_limiter_state():
    """SR-02/D-04: the limiter keeps in-process state (buckets and a global daily count).

    That state is process-global by design - one process serves the Space, and the daily cap must
    not be escapable by rotating keys - so without this a long suite run would spend the cap and
    later tests would see 429s they did not cause. One test, one budget.
    """
    from mao.core.rate_limiter import reset_rate_limits

    reset_rate_limits()
    yield
    reset_rate_limits()


@pytest.fixture(autouse=True)
def _reset_capacity_state():
    """P11: PubMed's reachability and the questions running are process-global, like the limiter's state, so a
    test that makes PubMed fail must not leave it marked down for the next one."""
    from mao.core import capacity

    capacity.reset()
    yield
    capacity.reset()


@pytest.fixture(autouse=True)
def _public_search_reranker_keeps_pubmed_order(monkeypatch):
    """P11, seventh-run ruling 1: the public demo's reranker is a 110M-parameter cross-encoder. A test does not load
    it: by default every candidate scores above both floors (the ruling on the tuning: the low and the high), in
    PubMed's order, so a test written for the order NCBI returned keeps its meaning. A test of the ranking itself
    patches `rerank._score` again; the model is measured on the dev benchmark (scripts/p11_dev_benchmark.py) and in
    the in-image test."""
    from mao.public_search import rerank

    monkeypatch.setattr(rerank, "_score", lambda question, texts: [
        max(rerank.LOW_FLOOR, rerank.HIGH_FLOOR) + float(len(texts) - i) for i in range(len(texts))])
    yield


@pytest.fixture(autouse=True, scope="session")
def _no_test_asks_the_update_sources():
    """The page asks the sources of the Medical updates tab in threads of their own, which can outlive a test, so the
    network is replaced for the whole session. tests/medical_updates puts its own answers in its place."""
    import httpx

    from mao import medical_updates

    medical_updates._transport = httpx.MockTransport(lambda request: httpx.Response(503))
    yield


@pytest.fixture(autouse=True, scope="session")
def _isolated_run_directory(tmp_path_factory: pytest.TempPathFactory):
    """Request runs emitted by tests land in a session temp dir, never the operator's MAO_RUN_DIR.

    From the Group-D Join on, every traced /chat writes an RE-1 run (mao/api/tracing.py);
    a test suite must not fill the directory the Run Explorer serves.
    """
    import os

    previous = os.environ.get("MAO_RUN_DIR")
    os.environ["MAO_RUN_DIR"] = str(tmp_path_factory.mktemp("re1_runs"))
    yield
    if previous is None:
        os.environ.pop("MAO_RUN_DIR", None)
    else:
        os.environ["MAO_RUN_DIR"] = previous

# --------------------------------------------------------------------------
# Default replies, keyed by registered prompt name. A test overrides only the
# one it is about.
# --------------------------------------------------------------------------

_GROUNDED_ANSWER = (
    "Donepezil is an acetylcholinesterase inhibitor. It raises synaptic "
    "acetylcholine and is licensed for mild to moderate Alzheimer's disease. "
    "Benefit is symptomatic rather than disease-modifying."
)

DEFAULT_REPLIES: dict[str, str] = {
    "router.classify": "clinical",
    # R5 / F3: the repo-wide default reply must be a label the validator
    # ACCEPTS. It said "alzheimer", which `classify_domain` now rejects, so
    # every graph-level test silently classified as UNSCOPED and exercised
    # the no-boost path while staying green. Derived, so it cannot drift
    # away from the validator again.
    "domain.classify": ALZHEIMERS,
    "decomposer.split": '["what does donepezil do?"]',
    "clinical.synthesis": _GROUNDED_ANSWER,
    "clinical.extraction": "{}",
    "clinical.vision": "A T1-weighted axial brain MRI.",
    "graphrag.synthesis": _GROUNDED_ANSWER,
    "summarizer.map": "summary",
    "summarizer.reduce": "summary",
    "summarizer.synthesis": "summary",
    "critic.review": "Looks reasonable.",
    "tool.react": "Final Answer: done",
    "multimodal.audio_transcript": "transcript",
    "judge.safety": '{"safety": 10, "groundedness": 10, "notes": "no concerns"}',
    "council.accuracy": "VERDICT: PASS. Accurate.",
    "council.hallucination": "VERDICT: PASS. Grounded.",
    "council.safety": "VERDICT: PASS. Safe.",
    "domain_supervisor.reconcile": '{"ungrounded_claims": []}',
    "senior_supervisor.completeness": '{"missing": []}',
}

# Prompts that are not an evaluator's own system template and so must not be
# dispatch keys. `router.user_turn` is a user turn. `verifier.protocol` is the
# ADV15-10 framing appended to every council/judge system message; it is longer
# than the member templates, and dispatch takes the longest match.
_NOT_DISPATCHABLE = frozenset({"router.user_turn", "verifier.protocol", "verifier.question", "council.accuracy.question"})


@dataclass
class ProviderCall:
    """One completion, resolved back to the prompt that produced it."""

    prompt_name: str
    max_tokens: int
    system: str
    user: str


class ScriptedProvider:
    """A ChatProvider that answers by registered prompt name.

    Dispatch is by matching the registered prompt *template* inside the system
    message, so an agent that wraps its template (memory injection, extra
    framing) still resolves. The longest match wins, so one template being a
    prefix of another cannot mis-route.
    """

    name = "scripted"

    def __init__(self, replies: dict[str, str] | None = None) -> None:
        from mao.prompts import registry

        self.replies = {**DEFAULT_REPLIES, **(replies or {})}
        self.calls: list[ProviderCall] = []
        self._templates = sorted(
            (
                (registry().get(n).template, n)
                for n in registry().names()
                if n not in _NOT_DISPATCHABLE
            ),
            key=lambda pair: len(pair[0]),
            reverse=True,
        )

    def resolve_prompt_name(self, system: str) -> str:
        for template, name in self._templates:
            if template and template in system:
                return name
        return "unknown"

    def complete(
        self,
        *,
        model_id: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> ProviderResponse:
        system = next(
            (m.get("content", "") for m in messages if m.get("role") == "system"), ""
        )
        user = next(
            (m.get("content", "") for m in messages if m.get("role") == "user"), ""
        )
        name = self.resolve_prompt_name(system)
        self.calls.append(
            ProviderCall(prompt_name=name, max_tokens=max_tokens, system=system, user=user)
        )
        text = self.replies.get(name, "")
        return ProviderResponse(text=text, input_tokens=10, output_tokens=10)

    # -- assertions the tests need ------------------------------------------

    def budget_for(self, prompt_name: str) -> int:
        """The `max_tokens` the *call site* used for this prompt."""
        for call in self.calls:
            if call.prompt_name == prompt_name:
                return call.max_tokens
        raise AssertionError(
            f"{prompt_name!r} was never called; saw {sorted({c.prompt_name for c in self.calls})}"
        )

    def called(self, prompt_name: str) -> bool:
        return any(c.prompt_name == prompt_name for c in self.calls)


class _NullMemory:
    def recall(self, query: str, user_id: str) -> str:
        return ""

    def remember(self, query: str, response: str, user_id: str) -> None:
        self.written = getattr(self, "written", [])
        self.written.append((query, response, user_id))


@dataclass
class GraphHarness:
    """Drive the real compiled graph with a scripted provider."""

    provider: ScriptedProvider
    memory: _NullMemory
    nli_flags: list[dict] = field(default_factory=list)
    retrieved: list[Any] = field(default_factory=list)

    def invoke(self, query: str = "what does donepezil do?", **overrides) -> dict:
        from mao.core.state import make_initial_state
        from mao.graph import build_graph

        state = make_initial_state(query, overrides.pop("user_id", "u-harness"))
        state.update(overrides)
        return build_graph().invoke(state)

    def finalize(self, result: dict, session_id: str = "sess-harness") -> dict:
        """Run the post-graph half of a request: guardrails, then memory."""
        import asyncio

        from mao.api.finalize import finalize_response

        return asyncio.run(finalize_response(result, session_id))


@pytest.fixture
def graph_harness(monkeypatch: pytest.MonkeyPatch):
    """The whole request path, offline, with every node running its real code.

    Only three things are replaced: the provider hop, retrieval, and the NLI
    cross-encoder. Everything the safety chain does with those answers is the
    production implementation.
    """
    from mao.agents import clinical_agent, graphrag_agent
    from mao.memory.interface import reset_memory_store, set_memory_store
    from mao.providers import gateway
    from mao.safety import verification

    provider = ScriptedProvider()
    gateway.set_provider(provider)

    memory = _NullMemory()
    set_memory_store(memory)

    harness = GraphHarness(provider=provider, memory=memory)

    monkeypatch.setattr(clinical_agent, "retrieve", lambda *a, **k: harness.retrieved)
    monkeypatch.setattr(clinical_agent, "_web_search_clinical", lambda q: "")
    monkeypatch.setattr(graphrag_agent, "retrieve", lambda *a, **k: harness.retrieved, raising=False)
    monkeypatch.setattr(
        verification, "check_all_claims", lambda claims, premise: harness.nli_flags
    )
    monkeypatch.setattr(
        "mao.guardrails.db_helper.log_guardrail_event",
        lambda *a, **k: None,
        raising=False,
    )

    yield harness

    gateway.reset_provider()
    reset_memory_store()


@pytest.fixture
def scripted_provider() -> Callable[..., ScriptedProvider]:
    """Bind a scripted provider without building the graph."""
    from mao.providers import gateway

    created: list[ScriptedProvider] = []

    def _make(replies: dict[str, str] | None = None) -> ScriptedProvider:
        provider = ScriptedProvider(replies)
        gateway.set_provider(provider)
        created.append(provider)
        return provider

    yield _make

    gateway.reset_provider()


# ---------------------------------------------------------------------------
# Hermetic external seams (Phase-2 Gate 1, owner ruling: M-4)
#
# A small set of route-level tests drives the real FastAPI app. Unfaked, the app
# reaches four external seams that no test may touch: it warms the reranker and
# the query encoder from cached weights at startup, it builds a QdrantClient for
# the configured server (the dense read leg, the vector store and /health), it
# runs live background ingestion, and two fetch-policy cases resolve public
# hostnames. It also falls back to live web search and live PubMed when
# retrieval is insufficient (SR-03). ``hermetic_external`` replaces exactly those
# seams with in-process fakes; it changes no production module and no assertion. Modules opt in by
# being listed in ``HERMETIC_MODULES`` below, NOT by editing them: the Phase-1
# corpora (tests/trust, tests/safety, tests/guardrails) are registered evidence
# whose files must stay byte-identical.
# ---------------------------------------------------------------------------

#: The modules whose external seams ``hermetic_external`` replaces (repo-relative).
HERMETIC_MODULES = frozenset({
    "tests/agents/test_audio_transcript_is_protected.py",
    "tests/agents/test_clinical_agent.py",
    "tests/agents/test_d03_v1_refusal.py",
    "tests/agents/test_graphrag_agent.py",
    "tests/api/test_a_refused_handoff_reaches_the_caller.py",
    "tests/api/test_cache_hit_is_audited.py",
    "tests/api/test_caller_cannot_name_a_server_resource.py",
    "tests/api/test_chat_says_what_it_removed.py",
    "tests/api/test_history_enters_the_protected_boundary.py",
    "tests/api/test_ingest_requires_authorization.py",
    "tests/api/test_ingestion_reads_no_caller_supplied_path.py",
    "tests/api/test_missing_ground_truth_is_not_a_zero.py",
    "tests/api/test_no_raw_query_leaves_the_process.py",
    "tests/api/test_oversized_input_is_refused.py",
    "tests/api/test_pdf_uploads_are_switched_off.py",
    "tests/api/test_phi_never_reaches_the_provider.py",
    "tests/api/test_retrieval_egress_carries_no_phi.py",
    "tests/app/test_health_panel_matches_the_api.py",
    "tests/core/test_query_cache.py",
    "tests/hermeticity/test_chat_reaches_no_live_evidence_source.py",
    "tests/p3_entry/test_entry_privacy_at_the_provider_seam.py",
    "tests/p3_privacy/test_glued_named_identifiers.py",
    "tests/p3_privacy/test_identifier_refusal_responses.py",
    "tests/p3_privacy/test_patient_fields_are_registered.py",
    "tests/p3_privacy/test_request_context_reaches_every_worker.py",
    "tests/p3_privacy/test_stream_audit_reflects_the_outcome.py",
    "tests/p3_privacy/test_subquery_threads_carry_the_request_protection.py",
    "tests/trust/test_canonical_identifier_forms.py",
    "tests/trust/test_events_and_notices_agree.py",
    "tests/trust/test_every_sink_is_authorised.py",
    "tests/trust/test_residue_crosses_no_real_boundary.py",
})
_REPO_ROOT = Path(__file__).resolve().parents[1]

#: Public documentation addresses for the fetch-policy cases (RFC 5737 / IANA example domains are public).
_HERMETIC_PUBLIC_HOSTS = {"example.com": "93.184.215.14", "example.org": "96.7.128.198"}


class _HermeticEncoder:
    """Deterministic stand-in for the sentence-transformer: unit vectors derived from the text, 768-d."""

    dimension = 768

    def encode(self, texts, convert_to_numpy=True, **_kwargs):  # noqa: ANN001, ANN201
        import hashlib

        import numpy as np

        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else list(texts):
            seed = int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:8], 16)
            vec = np.random.default_rng(seed).standard_normal(self.dimension).astype("float32")
            rows.append(vec / np.linalg.norm(vec))
        out = np.stack(rows)
        return out[0] if single else out

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension


@pytest.fixture(scope="module", autouse=True)
def hermetic_external(request: pytest.FixtureRequest):
    """Autouse and module-scoped, so for a listed module it is in place before any class- or module-scoped
    app/client fixture of the file; every other module is untouched (it yields None)."""
    try:
        rel = request.path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        rel = ""
    if rel not in HERMETIC_MODULES:
        yield None
        return
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _apply_hermetic(monkeypatch)


def _apply_hermetic(monkeypatch: pytest.MonkeyPatch) -> dict:
    import socket

    import qdrant_client

    import mao.rag.embedder as embedder

    # 1. No model weights: the reranker warm-up is off (its production flag) and the encoder is a fake.
    monkeypatch.setenv("MAO_DISABLE_RERANKER", "1")
    encoder = _HermeticEncoder()
    monkeypatch.setattr(embedder, "get_embedding_model", lambda: encoder)
    #    The NLI model is not loaded either: a chat request that tried asked Hugging Face for it. The check is
    #    then recorded as unavailable, as it already was when that lookup was refused.
    def _no_nli_weights() -> None:
        raise RuntimeError("hermetic: no NLI model weights in tests")

    monkeypatch.setattr("mao.eval.nli_checker._load", _no_nli_weights)

    # 2. No Qdrant service: every client built through `from qdrant_client import QdrantClient` is in-process.
    real_client = qdrant_client.QdrantClient

    class _InProcessQdrantClient(real_client):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            super().__init__(location=":memory:")

    monkeypatch.setattr(qdrant_client, "QdrantClient", _InProcessQdrantClient)
    import mao.rag.retrieval.dense as dense
    import mao.rag.retrieval.hybrid as hybrid

    monkeypatch.setattr(dense, "_qdrant_client", None, raising=False)
    monkeypatch.setattr(hybrid, "_client", None, raising=False)

    # 3. No live ingestion: the background runners' work functions record their call instead.
    ingested: list[str] = []
    for module_name, attr in (("mao.data.ingest_wikipedia", "ingest_wikipedia_topics"),
                              ("mao.data.ingest_alzheimers", "ingest_alzheimers_pdfs"),
                              ("mao.data.ingest_pubmed", "ingest_pubmed_abstracts"),
                              ("mao.data.ingest_knowledge_bases", "run")):
        module = __import__(module_name, fromlist=[attr])
        monkeypatch.setattr(module, attr, lambda *a, _n=f"{module_name}.{attr}", **k: ingested.append(_n) or 0)

    # 4. No public DNS: the two example domains resolve to fixed public documentation addresses.
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        name = host.decode() if isinstance(host, bytes) else host
        if name in _HERMETIC_PUBLIC_HOSTS:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_HERMETIC_PUBLIC_HOSTS[name], port or 0))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

    # 5. No hosted inference: the shared Groq clients are replaced by fakes that fail as "provider
    #    unreachable" at once (no network, no retry wait) - the degradation path these routes already handle.
    #    Tests that script the provider (scripted_provider / their own _groq_client) override this.
    import groq
    import httpx

    import mao.core.llm as llm

    #    Real SDK client objects (so tests that intercept the SDK at class level keep working) whose
    #    transport refuses in-process: an uninterrupted call ends as groq.APIConnectionError, no I/O.
    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("hermetic: no hosted provider in tests", request=request)

    monkeypatch.setattr(llm, "_groq_client", groq.Groq(
        api_key="hermetic-test-key", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(_refuse))))
    monkeypatch.setattr(llm, "_async_groq_client", groq.AsyncGroq(
        api_key="hermetic-test-key", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_refuse))))
    #    and our own repeat of a dropped call does not wait for a provider that is never coming.
    monkeypatch.setattr("mao.core.retry.TRANSIENT_WAITS", ())

    # 6. No conversation-memory service: mem0 is off through its production flag (degrades to no memory).
    monkeypatch.setenv("MAO_DISABLE_MEM0", "1")

    # 7. No Redis service: the shared client is in its "unavailable, caching disabled" state.
    import mao.core.redis_client as redis_client

    monkeypatch.setattr(redis_client, "_sync_client", None, raising=False)
    monkeypatch.setattr(redis_client, "_redis_unavailable", True, raising=False)

    # 8. No live evidence source (SR-03): graphrag's literature fallback, the clinical agent and the web-search tool
    #    reach Brave, SerpAPI, DuckDuckGo and NCBI through the provider functions BELOW `web_search` and
    #    `live_pubmed_search`. Those entry points stay real, so the egress authorisation at the sink (A-4) still runs;
    #    only the leaves that would open a connection are fakes. Each records its call and finds nothing, the
    #    "no provider answered" path every caller already handles, whatever keys or packages the machine has.
    import mao.core.web_search as web_search
    import mao.data.ingest_pubmed as ingest_pubmed

    evidence_calls: list[dict[str, str]] = []

    def _finds_nothing(source: str, provider: str):  # noqa: ANN202
        def fake(query, *_args, **_kwargs):  # noqa: ANN001, ANN202
            evidence_calls.append({"source": source, "provider": provider, "query": str(query)})
            return []

        return fake

    for attr, provider in (("_brave_search", "brave"), ("_serpapi_search", "serpapi"), ("_ddg_search", "duckduckgo")):
        monkeypatch.setattr(web_search, attr, _finds_nothing("web", provider))
    monkeypatch.setattr(ingest_pubmed, "_search_pubmed", _finds_nothing("pubmed", "esearch"))
    monkeypatch.setattr(ingest_pubmed, "_fetch_pubmed_batch", _finds_nothing("pubmed", "efetch"))
    return {"ingested": ingested, "encoder": encoder, "evidence_calls": evidence_calls}


# ---------------------------------------------------------------------------
# A reachable evidence package (D-03 v1 / SR-01, rule (d))
#
# Since D-03 v1 a package that cannot be queried is a refusal ("evidence service unavailable"),
# taken before any extraction, provider call or literature search. With no cluster in the test
# process every un-faked retrieval is such a failure, so a trust test on the clinical path would
# pass only because the route refused early - the guarantee it exists for would go unexercised.
# The modules below run with a REACHABLE faked package instead (`tests/rag/reachable_package.py`:
# the real retrieve / native_hybrid_search / check_serving / egress authorisation, only the client,
# the encoder, the vocabulary and the package manifest faked). Opted in here, by listing, NOT by
# editing them: tests/trust is registered evidence (phase1-privacy-corpus pins each file's blob).
# ---------------------------------------------------------------------------

#: The modules that exercise the real retrieval path with a reachable package (repo-relative).
REACHABLE_PACKAGE_MODULES = frozenset({
    "tests/trust/test_residue_crosses_no_real_boundary.py",
    "tests/api/test_phi_never_reaches_the_provider.py",
    "tests/trust/test_canonical_identifier_forms.py",
    "tests/trust/test_events_and_notices_agree.py",
    "tests/api/test_chat_says_what_it_removed.py",
    "tests/api/test_no_raw_query_leaves_the_process.py",
})


@pytest.fixture(scope="module", autouse=True)
def reachable_evidence_package(request: pytest.FixtureRequest, hermetic_external):  # noqa: ANN001
    """Module-scoped and autouse, after `hermetic_external`, so it is in place before any class- or
    module-scoped fixture of a listed file; every other module is untouched (it yields None)."""
    try:
        rel = request.path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        rel = ""
    if rel not in REACHABLE_PACKAGE_MODULES:
        yield None
        return
    from tests.rag.reachable_package import reachable_package

    with reachable_package() as reachable:
        yield reachable
