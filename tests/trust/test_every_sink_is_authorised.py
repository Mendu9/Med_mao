r"""ADV16-3 and A-4, at the boundaries that failed.

Two reviews found two non-overlapping halves of one root cause, and the union
is what this file asserts.

    A-4      the gateway was wired to 1 of its 7 declared destinations. Three
             `authorise()` call sites existed, all MODEL_PROVIDER, all in
             `mao/providers/gateway.py`. Web search, the scholarly API, the
             vector store and external memory reached the network with no
             `authorise()` call at all, so the `(EXTERNAL_MEMORY, MEMORY_WRITE)`
             row and the three `EVIDENCE_SEARCH` rows were rows nothing read.

    ADV16-3  `mao/api/main.py` fired `_score_response_async` on the /chat
             REQUEST path, reaching `ragas_evaluator`, which imports
             `langchain_groq.ChatGroq` - and `ChatGroq.validate_environment`
             constructs its OWN `groq.Groq` and `groq.AsyncGroq`. Measured on
             one ordinary /chat: 45 SDK `create()` calls against 8 `authorise()`
             calls, reproduced at 36/44, 39/47 and 37/45, with the sync count
             equal to the authorise count exactly and every async call
             unauthorised.

The table lookup is not the part that matters most. `authorise()` is also where
the run-scoped `RequestProtection.leaked_in` assertion runs - the control
`gateway` calls "the one that closes the class of defect the previous six waves
kept reopening". On every bypassing path that second wall did not exist, so a
de-identification defect that put a patient's name into a retrieval query was
refused on its way to the synthesis model and sent to the web-search provider
and to NCBI without comment.

Why the phase's own tests could not see ADV16-3: the route-level PHI tests bind
a recorder at the provider seam the GATEWAY uses. A client built inside a
third-party library is a different object, so an assertion bound to
`mao.providers` cannot observe it. The counter below is therefore installed at
CLASS level on `groq.resources.chat.completions`, which catches every instance
including one a library builds for itself.
"""
from __future__ import annotations

import ast
import pathlib
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from mao.trust.classes import InputChannel
from mao.trust.egress.gateway import (
    EgressRefused,
    RequestProtection,
    protected_request,
)


@pytest.fixture()
def unowned_sdk_calls(monkeypatch):
    """Every provider call the EgressGateway does not own, counted.

    The design matters, because the obvious version of this test cannot run on
    this host. Counting raw SDK calls and comparing them against `authorise()`
    calls - the reviewer's measurement, 45 against 8 - needs a working provider:
    stub the SDK to raise and the graph degrades, produces no sources, never
    reaches the branch that carried the unauthorised client, and the counter
    reports a comfortable zero on an unfixed build.

    So the two seams are separated instead of counted against each other. A
    `RecordingProvider` is bound at `gateway.set_provider`, which is where every
    AUTHORISED call goes, and it never touches the groq SDK. The groq SDK is
    then instrumented at CLASS level on both `Completions.create` and
    `AsyncCompletions.create`, so it captures every client instance including
    one a third-party library builds for itself.

    Anything arriving at the SDK is therefore, by construction, a client the
    gateway does not own. The assertion is that there are none - which is the
    same property the reviewer measured, stated in a form that does not depend
    on a populated vector store or a reachable provider.
    """
    calls: list[str] = []

    import groq.resources.chat.completions as completions_module

    def _sync(self, **kwargs):
        calls.append("sync")
        raise RuntimeError("an unowned provider client reached the SDK")

    async def _async(self, **kwargs):
        calls.append("async")
        raise RuntimeError("an unowned provider client reached the SDK")

    monkeypatch.setattr(completions_module.Completions, "create", _sync)
    monkeypatch.setattr(completions_module.AsyncCompletions, "create", _async)
    return calls


@pytest.fixture()
def gateway_provider():
    """The real gateway seam, recording. Authorised calls end here."""
    from mao.providers import gateway

    from .recorders import RecordingProvider

    recorder = RecordingProvider()
    gateway.set_provider(recorder)
    try:
        yield recorder
    finally:
        gateway.reset_provider()


@pytest.fixture()
def retrieval_returns_sources(monkeypatch):
    """Make the request produce `sources`, which is what ADV16-3 needs.

    `main.py` fired the scorer only `if contexts:`, and `contexts` is built
    from `metadata["sources"]`. On a host with no vector store retrieval
    returns nothing, so the branch never runs and a counter bound to it passes
    while measuring nothing at all. The reviewer's run had a populated store;
    this fixture is how that condition is reproduced here rather than assumed.
    """
    from mao.agents import clinical_agent, graphrag_agent

    class _Chunk:
        text = "NICE NG97 advises an ECG before starting a cholinesterase inhibitor."
        score = 0.9
        metadata: ClassVar[dict[str, str]] = {"source": "NG97", "chunk_id": "c1"}

    for module in (clinical_agent, graphrag_agent):
        if hasattr(module, "retrieve"):
            monkeypatch.setattr(module, "retrieve", lambda *a, **k: [_Chunk()])
    return _Chunk


def _chat(client: TestClient):
    return client.post(
        "/chat", json={"query": "Is donepezil safe in bradycardia?", "user_id": "t"}
    )


class TestNoProviderCallEscapesTheGateway:
    def test_no_unowned_client_reaches_the_provider_on_a_chat_request(
        self, unowned_sdk_calls, gateway_provider, retrieval_returns_sources
    ) -> None:
        from mao.api.main import app

        with TestClient(app) as client:
            _chat(client)

        assert unowned_sdk_calls == [], (
            f"{len(unowned_sdk_calls)} provider call(s) reached the groq SDK "
            f"from a client the gateway does not own ({set(unowned_sdk_calls)}). "
            "Such a client has no destination, no purpose, no trust class, and "
            "no run-scoped identifier assertion."
        )

    def test_the_same_holds_on_the_streaming_route(
        self, unowned_sdk_calls, gateway_provider, retrieval_returns_sources
    ) -> None:
        """`/chat` and `/chat/stream` have drifted apart twice already."""
        from mao.api.main import app

        with TestClient(app) as client:
            client.post(
                "/chat/stream",
                json={"query": "Is donepezil safe in bradycardia?", "user_id": "t"},
            )

        assert unowned_sdk_calls == []

    def test_the_request_really_exercised_the_gateway(
        self, unowned_sdk_calls, gateway_provider, retrieval_returns_sources
    ) -> None:
        """Non-vacuity. If the request made no provider call at all, the
        assertions above would pass on any build, fixed or not."""
        from mao.api.main import app

        with TestClient(app) as client:
            _chat(client)

        assert gateway_provider.calls, (
            "no call reached the gateway seam either - this probe is not "
            "exercising the request path"
        )

    def test_the_counter_can_see_a_client_built_inside_a_library(
        self, unowned_sdk_calls
    ) -> None:
        """The other half of non-vacuity, and the ADV16-3 mechanism itself.

        `langchain_groq.ChatGroq.validate_environment` constructs its OWN
        `groq.Groq` and `groq.AsyncGroq`. Those are not
        `mao.core.llm._get_groq_client`, do not go through
        `mao.providers.gateway`, and are invisible to any recorder bound at
        `mao.providers` - which is precisely why the phase's own route-level
        PHI tests were green while 37 of 45 calls bypassed the gateway.

        This proves the class-level hook DOES see such a client, so the empty
        lists above are a fact about the request path rather than about the
        instrument.
        """
        pytest.importorskip("langchain_groq")
        from langchain_groq import ChatGroq

        with pytest.raises(Exception):  # noqa: B017 - the stub raises by design
            ChatGroq(api_key="x", model="openai/gpt-oss-20b", temperature=0).invoke(
                "hello"
            )

        assert unowned_sdk_calls, (
            "a client built inside langchain_groq did NOT reach the counter, "
            "so this file cannot detect the ADV16-3 bypass at all"
        )


class TestRagasIsNotOnTheRequestPath:
    """ADV16-4: the module asserts this about itself in source, and it was
    false. A claim about the CALLER must be verified from the caller."""

    def test_no_request_route_reaches_the_ragas_evaluator(self) -> None:
        source = pathlib.Path("mao/api/main.py").read_text(encoding="utf-8")
        offending = [
            line
            for line in source.splitlines()
            if "ragas" in line.lower() and not line.strip().startswith("#")
        ]
        assert offending == [], (
            "mao/api/main.py still reaches the ragas evaluator, which builds "
            f"its own provider client outside the gateway: {offending}"
        )

    def test_the_double_scrub_is_closed_by_the_caller_not_by_the_scrub(self) -> None:
        """The residual the adversarial review folded into ADV16-3, closed in
        the direction that does not weaken anything.

        At b63311d this module was the last reachable site where text that had
        already been through the protected boundary was scrubbed a second time,
        because `main.py` passed `safe_query` into it on the request path. A
        second pass can over-redact a clinical line, which is the whole reason
        `boundary.py` says "there is no second pass".

        Deleting `scrub_pii` from this module would also close it, and would be
        wrong: the scrub is a CONTRACT on a parameter that previously
        documented itself as "the user's original question", and an offline
        caller may pass raw text for which it is the only control. What makes
        the second pass unreachable is that the already-protected caller is
        gone, which is asserted above.
        """
        source = pathlib.Path("mao/eval/ragas_evaluator.py").read_text(
            encoding="utf-8"
        )
        live = [
            line
            for line in source.splitlines()
            if "scrub_pii(" in line and not line.strip().startswith("#")
        ]
        assert live, (
            "the module-level de-identification contract was removed. The "
            "double-scrub is closed by removing the request-path caller, not "
            "by removing this."
        )


class TestTheSearchSinksAreBehindTheWall:
    """A-4. Authorised at the SINK, not at the agent: `_web_search_clinical` is
    one caller of `web_search`, and an authorise() there would leave the next
    caller unguarded - the "missing call site on a second channel" shape this
    phase exists to end."""

    def test_web_search_refuses_a_query_carrying_a_removed_identifier(self) -> None:
        from mao.core.web_search import web_search

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                web_search("bradycardia in Harold Nkemdirim", num_results=1)

    def test_pubmed_refuses_a_query_carrying_a_removed_identifier(self) -> None:
        from mao.data.ingest_pubmed import live_pubmed_search

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("MRN", "RGT/44219/B", InputChannel.REPORT)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                live_pubmed_search("donepezil RGT/44219/B", max_results=1)

    def test_a_clean_web_query_is_authorised_and_recorded(self, monkeypatch) -> None:
        """Non-vacuity: the guard must pass traffic it should pass, and the
        decision must be visible in the trace."""
        from mao.core import web_search as module

        monkeypatch.setattr(module, "_ddg_search", lambda q, n: [])
        monkeypatch.setattr(module, "_brave_search", lambda q, n: [])
        monkeypatch.setattr(module, "_serpapi_search", lambda q, n: [])

        protection = RequestProtection(trace_id="t")
        with protected_request(protection):
            module.web_search("donepezil bradycardia", num_results=1)

        assert ("web_search", "evidence_search", "safe_derived_text") in (
            protection.authorised
        )


class TestTheVectorStoreIsBehindTheWall:
    def test_a_query_carrying_a_removed_identifier_is_refused(self) -> None:
        from mao.rag import retriever

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                retriever._vector_search("Harold Nkemdirim bradycardia", 1)

    def test_an_entity_search_is_authorised_too(self) -> None:
        from mao.rag import retriever

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                retriever._entity_search(["Harold Nkemdirim"], 1)

    def test_a_clean_query_records_the_authorisation(self) -> None:
        from mao.rag import retriever

        protection = RequestProtection(trace_id="t")
        with protected_request(protection):
            try:
                retriever._vector_search("donepezil bradycardia", 1)
            except Exception:  # noqa: BLE001 - a store outage is not the subject
                pass
        assert any(row[0] == "vector_store" for row in protection.authorised), (
            "the vector store call was not authorised"
        )


class TestThePromotedHybridQueryIsBehindTheWall:
    """G7-7: the promoted request path's only vector sink, driven through the real gateway."""

    @pytest.fixture()
    def promoted(self, monkeypatch):
        from mao.rag.retrieval import hybrid, pipeline
        from mao.rag.retrieval_package import parse_package
        from tests.rag.test_promoted_retrieval import _native_body

        touched: list[str] = []
        monkeypatch.setattr(pipeline, "_package", parse_package(_native_body()))
        monkeypatch.setattr(pipeline, "_expand_query", lambda q: q)
        monkeypatch.setattr(hybrid, "_read_client", lambda: touched.append("client"))
        monkeypatch.setattr(hybrid, "embed_query", lambda q: touched.append("embed"))
        monkeypatch.setattr(hybrid, "_package_vocabulary", lambda pkg: touched.append("vocabulary") or {})
        return hybrid, pipeline, touched

    def test_the_hybrid_query_carrying_a_removed_identifier_is_refused_before_any_io(self, promoted) -> None:
        hybrid, _, touched = promoted
        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                hybrid.native_hybrid_search("Harold Nkemdirim bradycardia", hybrid_package(promoted), depth=5)
        assert touched == []

    def test_retrieve_refuses_it_too(self, promoted) -> None:
        _, pipeline, touched = promoted
        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                pipeline.retrieve("Harold Nkemdirim bradycardia")
        assert touched == []


def hybrid_package(promoted):
    return promoted[1]._package


class TestExternalMemoryIsBehindTheWall:
    """ADV15-9/G-8c is closed - the content written IS protected text - but the
    architecture review carried a caveat into A-4: the write was not routed
    through authorise(), so the policy row was never consulted and the
    identifier assertion never ran on this sink."""

    def test_a_write_carrying_a_removed_identifier_is_refused(self) -> None:
        from mao.memory.interface import Mem0MemoryStore

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                Mem0MemoryStore().remember(
                    "Summarise the plan for Harold Nkemdirim", "ok", "u"
                )

    def test_a_read_carrying_a_removed_identifier_is_refused(self) -> None:
        """There was no policy row for a read at b63311d, so this call could
        not have been authorised even by a call site that wanted to be."""
        from mao.memory.interface import Mem0MemoryStore

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("NAME", "Harold Nkemdirim", InputChannel.QUERY)
        with protected_request(protection):
            with pytest.raises(EgressRefused):
                Mem0MemoryStore().recall("what about Harold Nkemdirim", "u")

    def test_a_clean_read_records_the_authorisation(self) -> None:
        from mao.memory.interface import Mem0MemoryStore

        protection = RequestProtection(trace_id="t")
        with protected_request(protection):
            try:
                Mem0MemoryStore().recall("donepezil", "u")
            except Exception:  # noqa: BLE001 - mem0 may be unconfigured here
                pass
        assert any(row[1] == "memory_read" for row in protection.authorised)


def _production_symbols() -> tuple[set[str], set[str]]:
    """What production code outside `trust/egress/` actually CALLS and NAMES.

    Returns `(called_function_names, named_purposes)`.

    AST, not a text grep — and the difference is load-bearing. The grep version
    of the two tests below concatenated every file's source and asked whether a
    marker string appeared anywhere in it. A marker named only in an import, a
    comment or a DOCSTRING satisfied that, so a row whose call site had been
    deleted stayed "covered" by the sentence describing it. `mao/corpus/ncbi.py`
    made that concrete: its module docstring names
    `authorise_corpus_acquisition`, so deleting the call left the grep green.

    A call is a call. `ast.Call` gives the names a module invokes, and an
    `EgressPurpose.X` attribute access gives the purposes it names — neither
    can be satisfied by prose.
    """
    called: set[str] = set()
    purposes: set[str] = set()
    for path in sorted(pathlib.Path("mao").rglob("*.py")):
        if "trust/egress/" in path.as_posix():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    called.add(func.id)
                elif isinstance(func, ast.Attribute):
                    called.add(func.attr)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "EgressPurpose":
                    purposes.add(f"EgressPurpose.{node.attr}")
    return called, purposes


class TestThePolicyTableDocumentsOnlyCoverageTheCodeHas:
    """A-4's deeper finding: "Recorded: yes. Enforced: for one destination of
    seven." A row nothing reads documents coverage the code does not have, and
    nothing could tell."""

    def test_every_destination_with_a_row_has_a_production_call_site(self) -> None:
        """Deliberately excludes `egress/` itself.

        A first version of this test scanned all of `mao/` and passed, because
        `sinks.py` NAMES every destination - so a module that declares wrappers
        nobody calls satisfied it exactly as the unenforced policy rows had.
        The question is whether something OUTSIDE the egress package reaches
        each destination, so the egress package is not allowed to answer it.

        Reads CALLS via `_production_symbols`, not source text: the text
        version was satisfied by an import or a docstring mentioning a wrapper
        it never invoked.
        """
        from mao.trust.egress.policy import named_flows

        called, purposes = _production_symbols()

        # A prefix, for the two destinations whose wrappers are a family.
        prefix_for = {
            "vector_store": "authorise_vector_",
            "external_memory": "authorise_memory_",
        }
        exact_for = {
            "web_search": "authorise_web_search",
            "scholarly_api": "authorise_scholarly",
        }

        def reached(destination_value: str) -> bool:
            if destination_value == "model_provider":
                return bool(purposes)
            if destination_value in exact_for:
                return any(
                    name == exact_for[destination_value]
                    or name.startswith(exact_for[destination_value] + "_")
                    for name in called
                )
            if destination_value in prefix_for:
                return any(name.startswith(prefix_for[destination_value]) for name in called)
            return False

        unenforced = sorted(
            {
                destination.value
                for destination, _purpose, _classes in named_flows()
                if not reached(destination.value)
            }
        )
        assert unenforced == [], (
            f"the policy table declares rows for {unenforced} that no call "
            "site outside the egress package consults. A row nothing reads "
            "documents coverage the code does not have."
        )

    def test_every_flow_with_a_row_has_a_production_call_site(self) -> None:
        """AR17-5b / ADV17-4 — the test above is DESTINATION-granular, and the
        policy table is (destination, purpose)-granular.

        Both reviews found `authorise_vector_embedding` with zero call sites and
        both noted why removing the wrapper alone would have made things worse:
        the `(VECTOR_STORE, EMBEDDING)` row would have survived with nothing
        consulting it, and the check above keys on the PREFIX
        `authorise_vector_`, which `authorise_vector_query` already satisfies.
        So the destination stayed "covered" while one of its two purposes was
        not — the gap was structurally undetectable at that granularity.

        This asserts the missing half: a row is coverage the code has only if
        something outside the egress package names that PURPOSE. Otherwise the
        table documents a flow the application cannot make, which is the exact
        A-4 finding ("Recorded: yes. Enforced: for one destination of seven.")
        one level down.
        """
        from mao.trust.egress.policy import Destination, named_flows

        called, purposes = _production_symbols()

        # The ONE symbol that can trigger each flow. A sink wrapper names its
        # own purpose internally, so for those the wrapper IS the marker and the
        # prefix must not be shared — `authorise_vector_query` and
        # `authorise_vector_embedding` are two flows, not one.
        # MODEL_PROVIDER has no wrapper: its call sites pass the purpose
        # directly, so the purpose itself is the marker.
        trigger = {
            ("web_search", "evidence_search"): "authorise_web_search",
            ("scholarly_api", "evidence_search"): "authorise_scholarly",
            # P2-1-1. A SECOND purpose on the same destination, which is the
            # case this test was made (destination, purpose)-granular for: the
            # destination was already "covered" by `authorise_scholarly`, and
            # the build-time corpus flow had no authorise() call anywhere.
            ("scholarly_api", "corpus_acquisition"): "authorise_corpus_acquisition",
            ("vector_store", "evidence_search"): "authorise_vector_query",
            ("external_memory", "memory_write"): "authorise_memory_write",
            ("external_memory", "memory_read"): "authorise_memory_read",
        }

        unread, unmapped = [], []
        for destination, purpose, _classes in named_flows():
            flow = (destination.value, purpose.value)
            if destination is Destination.MODEL_PROVIDER:
                marker = f"EgressPurpose.{purpose.name}"
            elif flow in trigger:
                marker = trigger[flow]
            else:
                unmapped.append("/".join(flow))
                continue
            reached = marker in purposes if marker.startswith("EgressPurpose.") else marker in called
            if not reached:
                unread.append("/".join(flow))

        assert unmapped == [], (
            f"{sorted(unmapped)} is a policy row this test does not know how to "
            "trigger. Add its wrapper here — an unmapped row is an unchecked row."
        )
        assert sorted(unread) == [], (
            f"the policy table declares rows for {sorted(unread)} that nothing "
            "outside the egress package can trigger. A row nothing reads "
            "documents coverage the code does not have."
        )

    def test_the_wrapper_check_would_notice_a_missing_caller(self) -> None:
        """Non-vacuity for the test above: the strings it looks for are the
        ones the wrappers are actually named, so a typo in this map would make
        it fail rather than silently pass."""
        from mao.trust.egress import sinks

        for name in (
            "authorise_web_search",
            "authorise_scholarly",
            "authorise_corpus_acquisition",
            "authorise_vector_query",
            # `authorise_vector_embedding` is deliberately absent: retired in
            # P2-1 with its policy row (AR17-5b / ADV17-4). Re-adding it here
            # without a call site would re-create the finding.
            "authorise_memory_write",
            "authorise_memory_read",
        ):
            assert hasattr(sinks, name), f"sinks.{name} does not exist"

    def test_a_destination_with_no_rows_is_unrouted_on_purpose(self) -> None:
        from mao.trust.egress.policy import Destination, named_flows

        routed = {destination for destination, _, _ in named_flows()}
        assert Destination.MCP_TOOL not in routed
        assert Destination.ANALYTICS not in routed
