r"""P2-1-1 — the build-time NCBI flow is named, and named narrowly.

`mao/corpus/ncbi.py` reached NCBI E-utilities with **no egress declaration**:
the ADV17-6 shape re-created inside P2-0's own code. It was classified
NON_BLOCKING because nothing on the request graph calls it — but that is a fact
about today's callers, not a control, and `00_RULES.md` says the egress layer
must "enforce trust class, destination, and purpose and reject
unnamed/unapproved flows by default". An undeclared flow is an unnamed flow.

So this is a DECLARATION task rather than a remediation, and the three things
worth testing are the three ways a declaration can be worthless:

* **the wrong purpose** — folding it into `EVIDENCE_SEARCH` would say a
  build-time acquisition and a per-patient evidence search are one flow, and the
  (destination, purpose)-granular coverage test would then treat one call site
  as covering both. That is the AR17-5b defect, one level up;
* **a convenient trust class** — the sinks helper declares `SAFE_DERIVED_TEXT`
  on every call, and borrowing it here would assert that a list of PMC ids came
  out of a protected input boundary. It did not. The row admits
  `PUBLIC_EVIDENCE` and nothing else, which is narrower than the `EVIDENCE_SEARCH`
  row on the same destination in the direction that matters: no text derived
  from a patient's request can ride the build-time flow;
* **a declaration nothing consults** — a row is coverage the code has only if a
  call site outside the egress package reaches it, on every batch, on a path a
  refusal can escape from.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mao.corpus.ncbi import fetch_provenance
from mao.trust.classes import InputChannel, TrustClass
from mao.trust.egress.gateway import (
    EgressRefused,
    RequestProtection,
    protected_request,
)
from mao.trust.egress.policy import (
    EGRESS_POLICY_VERSION,
    Destination,
    EgressPurpose,
    allowed_classes,
    is_named,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "corpus"
CCBY_JATS = FIXTURES / "jats_ccby_PMC9102954.xml"

_FLOW = (Destination.SCHOLARLY_API, EgressPurpose.CORPUS_ACQUISITION)


def _jats(_url: str) -> bytes:
    return CCBY_JATS.read_bytes()


class TestTheFlowIsNamed:
    def test_the_build_time_acquisition_flow_has_a_row(self) -> None:
        assert is_named(*_FLOW)

    def test_it_is_not_the_request_path_evidence_search_purpose(self) -> None:
        """Two purposes, deliberately. They differ in what is sent, when, and on
        whose behalf, which is everything the table records."""
        assert EgressPurpose.CORPUS_ACQUISITION is not EgressPurpose.EVIDENCE_SEARCH
        assert EgressPurpose.CORPUS_ACQUISITION.value == "corpus_acquisition"

    def test_the_policy_version_moved(self) -> None:
        """A trace citing a version must be able to reconstruct the decision that
        was made, so the version has to move when a row does."""
        from mao.trust.egress.policy import table_for

        assert EGRESS_POLICY_VERSION not in ("2026.09-1", "2026.09-2", "2026.09-3")
        assert ("scholarly_api", "corpus_acquisition", ("public_evidence",)) in table_for("2026.09-4")


class TestTheAdmittedClassesAreTheNarrowestTrueSet:
    def test_it_admits_public_evidence_and_nothing_else(self) -> None:
        assert allowed_classes(*_FLOW) == frozenset({TrustClass.PUBLIC_EVIDENCE})

    @pytest.mark.parametrize(
        "borrowed",
        [TrustClass.SAFE_DERIVED_TEXT, TrustClass.SAFE_EVIDENCE_QUERY],
    )
    def test_no_request_derived_class_may_ride_the_build_time_flow(
        self, borrowed: TrustClass
    ) -> None:
        """Both of these are minted from a request. The `EVIDENCE_SEARCH` row on
        this same destination admits both; this one must admit neither, or a
        future call site could route a patient's query out through a flow that
        exists to fetch bibliographies."""
        from mao.trust.egress.gateway import authorise

        assert borrowed in allowed_classes(
            Destination.SCHOLARLY_API, EgressPurpose.EVIDENCE_SEARCH
        ), "the comparison row changed; re-derive what 'narrower' means here"
        with pytest.raises(EgressRefused, match="corpus_acquisition"):
            authorise(
                destination=_FLOW[0], purpose=_FLOW[1], trust_class=borrowed
            )

    def test_it_is_not_declared_as_carrying_nothing(self) -> None:
        """`HEALTH_PROBE` spells "no data at all" as an empty row, and a
        `trust_class=None` call is then valid. This call carries twenty PMC ids
        in a URL; declaring that as nothing would be a false declaration, which
        is how the removed vision row came to admit a patient scan."""
        from mao.trust.egress.gateway import authorise

        assert allowed_classes(*_FLOW), "the row is empty — see the docstring"
        with pytest.raises(EgressRefused, match="declare its trust class"):
            authorise(destination=_FLOW[0], purpose=_FLOW[1], trust_class=None)


class TestTheCallSiteConsultsIt:
    def test_a_fetch_records_the_authorisation(self) -> None:
        protection = RequestProtection(trace_id="t")
        with protected_request(protection):
            fetch_provenance(["PMC9102954"], fetcher=_jats, sleep=0.0)

        assert ("scholarly_api", "corpus_acquisition", "public_evidence") in (
            protection.authorised
        ), f"nothing authorised this flow; recorded: {protection.authorised}"

    def test_every_batch_is_authorised_not_just_the_first(self) -> None:
        """One authorisation at the top of the run would account for one URL and
        then send three, and the identifier assertion would never see two of
        them."""
        calls: list[str] = []

        def counting(url: str) -> bytes:
            calls.append(url)
            return CCBY_JATS.read_bytes()

        protection = RequestProtection(trace_id="t")
        with protected_request(protection):
            fetch_provenance(
                [f"PMC{n}" for n in range(50)],
                fetcher=counting,
                batch_size=20,
                sleep=0.0,
            )

        assert len(calls) == 3, "the batching this test is about did not happen"
        authorised = [row for row in protection.authorised if row[1] == "corpus_acquisition"]
        assert len(authorised) == len(calls)

    def test_a_refusal_reaches_the_caller_rather_than_becoming_a_failed_batch(
        self,
    ) -> None:
        """The handler in `fetch_provenance` catches every exception so that one
        bad batch does not lose the other 899 articles. An `authorise()` inside
        it would turn a refusal into a logged warning and carry on — fail-open,
        on the control whose whole job is to fail closed.

        Driven with an identifier this request's boundary removed that is also
        in the outgoing URL, which is the condition the run-scoped assertion
        exists for.
        """
        calls: list[str] = []

        def recording(url: str) -> bytes:
            calls.append(url)
            return CCBY_JATS.read_bytes()

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("MRN", "9102954", InputChannel.REPORT)
        with protected_request(protection), pytest.raises(EgressRefused, match="identifier"):
            fetch_provenance(["PMC9102954"], fetcher=recording, sleep=0.0)

        assert calls == [], "the refused batch was fetched anyway"

    def test_the_clean_path_still_fetches(self) -> None:
        """Non-vacuity for the test above: the refusal is a fact about the
        guard, not about a code path that never fetches."""
        calls: list[str] = []

        def recording(url: str) -> bytes:
            calls.append(url)
            return CCBY_JATS.read_bytes()

        protection = RequestProtection(trace_id="t")
        protection.record_identifier("MRN", "RGT/44219/B", InputChannel.REPORT)
        with protected_request(protection):
            result = fetch_provenance(["PMC9102954"], fetcher=recording, sleep=0.0)

        assert len(calls) == 1
        assert "PMC9102954" in result.documents


class TestOutsideARequestTheFlowCheckStillApplies:
    def test_a_build_run_has_no_protection_and_is_still_authorised(self) -> None:
        """`scripts/fetch_corpus_provenance.py` runs with no request in scope, so
        `current_protection()` is None and only the identifier lookup is skipped.
        The flow and trust-class checks are what stop an unnamed build-time sink,
        and they do not depend on a request existing."""
        result = fetch_provenance(["PMC9102954"], fetcher=_jats, sleep=0.0)
        assert "PMC9102954" in result.documents
