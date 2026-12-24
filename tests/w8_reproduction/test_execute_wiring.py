"""The real execution wiring driven end to end with fakes (P2-G1-L3-2 M-7): ``execute.run_cell`` for a hosted cell
through the capturing client with an httpx MockTransport, ``execute.run_rewrite_unit`` for a package-guard unit
with a fake Qdrant client, and ``verify_anchor_commits``. Nothing leaves the process."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from scripts.w8_repro import capture as C
from scripts.w8_repro import execute as X
from scripts.w8_repro import ledger as L
from scripts.w8_repro import runner as R

#: Request-path modules changed after the campaign closed, under the Phase-2 owner ruling U-3 (pinned to their U-3
#: commits by tests/integration/test_groupd_provenance.py RULING_P2_U3); reported as "<path>: blob ... != ...".
POST_CAMPAIGN_U3 = ("mao/trust/egress/policy.py: blob ", "mao/trust/handoff/effective.py: blob ",
                    "mao/trust/handoff/compiler.py: blob ", "mao/trust/handoff/schema.py: blob ",
                    # Phase-3 entry (RULING_P3_ENTRY in tests/integration/test_groupd_provenance.py)
                    "mao/providers/registry.py: blob ", "mao/rag/vector_store.py: blob ",
                    "mao/rag/retrieval/dense.py: blob ", "mao/trust/inputs/boundary.py: blob ",
                    "mao/trust/egress/gateway.py: blob ",
                    # shared Phase-3/4 research bridge (RULING_P3_BRIDGE in tests/integration/test_groupd_provenance.py)
                    "mao/bridge/__init__.py: blob ", "mao/bridge/research.py: blob ",
                    # EV-0 evaluation harness (MAO-P3-EVAL@0.1.0), loaded by tests/ev0 and never by the runner
                    "scripts/ev0/",
                    # EV-3 gold generator and constructibility check (MAO-P3-EVAL@0.1.1), never loaded by the runner
                    "scripts/ev3/",
                    # ADV20-5 corpus successor gate (RULING_P3_ADV20_5 in tests/integration/test_groupd_provenance.py)
                    "mao/evallab/arenas/regression.py: blob ",
                    # P3-GLUED-F1 R-a (RULING_P3_GLUED_F1 in tests/integration/test_groupd_provenance.py)
                    "mao/api/protected_input.py: blob ",
                    # RE-1 1.1.0 checksum correction deriver, loaded by tests/integration and never by the runner
                    "scripts/re1_checksum_correction.py",
                    # P3-CTX-F1 (RULING_P3_CTX_F1 in tests/integration/test_groupd_provenance.py)
                    "mao/agents/graphrag_agent.py: blob ", "mao/core/context_pool.py",
                    # F4 (RULING_P3_F4 in tests/integration/test_groupd_provenance.py)
                    "mao/api/invocation.py: blob ", "mao/api/sse.py: blob ",
                    "mao/api/finalize.py: blob ",
                    # F4-3 (RULING_P3_F4_3 in tests/integration/test_groupd_provenance.py)
                    "mao/observability/adapters.py: blob ", "mao/observability/sink.py: blob ",
                    # F4-3 Join-owned wiring (JOIN_OWNED in tests/integration/test_groupd_provenance.py): unchanged since
                    # the campaign until F4-3, so reported whenever an earlier test in the session imported them
                    "mao/api/main.py: blob ", "mao/api/tracing.py: blob ",
                    # MAO-P3-APPLICABILITY@0.2.0 engine candidate (RULING_P3_APPLICABILITY_020 in
                    # tests/integration/test_groupd_provenance.py): unwired, loaded only by tests/applicability
                    "mao/applicability/__init__.py: blob ", "mao/applicability/engine.py: blob ",
                    "mao/applicability/model.py: blob ", "mao/applicability/normalise.py: blob ",
                    # SR-04 outbound type validation (RULING_P3_SR04 in tests/integration/test_groupd_provenance.py)
                    "mao/trust/classes.py: blob ",
                    # P04 release preparation (RULING_P3_P04_RELEASE and RULING_P3_DASHBOARD in
                    # tests/integration/test_groupd_provenance.py): the limiter and the address it counts by, the
                    # bounded /feedback write, the self-healing thread pool, and the dashboard package the Evals
                    # tab renders. None of them is loaded by the runner.
                    "mao/core/rate_limiter.py: blob ", "mao/api/client_address.py: blob ",
                    "mao/api/routes/records.py: blob ", "mao/api/executor.py: blob ",
                    "mao/api/routes/evaluation.py: blob ", "app/dashboard/",
                    # P04 round 3: the chat helpers moved out of main.py (RULING_P3_P04_RELEASE)
                    "mao/api/chat_support.py",
                    # The two the dashboard work changed outside `mao/`. Both are reported only when
                    # an earlier test in the same session imported them, which is why they appear in
                    # a full-suite run and not when this file runs alone (L4 at 413d84a found them).
                    # `streamlit_app.py` is Join-owned wiring (JOIN_OWNED in
                    # tests/integration/test_groupd_provenance.py); `scripts/dashboard_bundle.py`
                    # builds the evidence bundle and is loaded by tests/dashboard. Neither is loaded
                    # by the runner.
                    "app/streamlit_app.py: blob ", "scripts/dashboard_bundle.py",
                    # The graph tab that streamlit_app.py renders (RULING_P3_DASHBOARD); not loaded by the runner.
                    "app/graph_explorer.py: blob ",
                    # The Space's entrypoint: tests/app imports it for the starting message, the runner never does.
                    "deploy/huggingface/space_entrypoint.py: blob ",
                    # The operator's Run Explorer page, which tests/observability imports; the runner never does.
                    "app/run_explorer/render.py: blob ",
                    # D-03 HA (RULING_P3_D03_HA in tests/integration/test_groupd_provenance.py): the retrieval seam and
                    # the in-image replica, with the two owner-run scripts its tests import. None is loaded by the runner.
                    "mao/rag/retrieval/serving.py", "mao/rag/retrieval/replica.py",
                    "mao/rag/retrieval/replica_identity.py", "mao/rag/payload_fields.py", "mao/rag/local_qdrant.py",
                    "mao/rag/vector_topology.py: blob ", "mao/core/state.py: blob ",
                    "mao/eval/retrieval_metrics.py: blob ", "mao/memory/interface.py: blob ",
                    "scripts/build_retrieval_replica.py", "scripts/check_replica_equivalence.py",
                    "mao/rag/retrieval/sparse.py: blob ",
                    # SR-01 / D-03 v1 (RULING_P3_D03_V1 in tests/integration/test_groupd_provenance.py): the
                    # retrieval seam and the evidence refusal. hybrid.py is a runner input, changed after the
                    # campaign on purpose: the failure path now raises instead of returning [].
                    "mao/rag/retrieval/hybrid.py: blob ", "mao/rag/retrieval/pipeline.py: blob ",
                    "mao/agents/clinical_agent.py: blob ", "mao/agents/summarizer_agent.py: blob ",
                    "mao/graph.py: blob ", "mao/agents/evidence_refusal.py",
                    # P05 egress residual repair R3 (RULING_P3_EGRESS_R3 in tests/integration/test_groupd_provenance.py):
                    # SR-06 to SR-09 and SR-17. mao/trust/identifier_text.py is new; the other four files are already
                    # listed above under their earlier rulings.
                    "mao/trust/identifier_text.py: blob ", "mao/providers/gateway.py: blob ",
                    # P07 Task 1 serving identity (RULING_P3_MODEL_LAYER in tests/integration/test_groupd_provenance.py);
                    # gateway.py is already listed above under P05.
                    "mao/providers/serving.py: blob ", "mao/providers/serving_sink.py: blob ",
                    "mao/providers/llm/base.py: blob ", "mao/providers/llm/groq_provider.py: blob ",
                    "mao/core/llm.py: blob ",
                    # P07 Task 3 entailment library (RULING_P3_MODEL_LAYER in tests/integration/test_groupd_provenance.py):
                    # new, unwired, loaded only by tests/entailment
                    "mao/entailment/__init__.py: blob ", "mao/entailment/base.py: blob ",
                    "mao/entailment/lexical.py: blob ", "mao/entailment/nli.py: blob ",
                    # P07 Task 2 structured-output validation (RULING_P3_MODEL_LAYER in
                    # tests/integration/test_groupd_provenance.py): the helper is new, and the domain classifier
                    # is the one adoption; gateway.py is already listed above under P05.
                    "mao/providers/structured.py: blob ", "mao/agents/domain_classifier.py: blob ",
                    # P07 Task 4 local provider (RULING_P3_MODEL_LAYER in tests/integration/test_groupd_provenance.py):
                    # the adapter is new; local_hf.py only imports its refusal class from llm/base.py. registry.py,
                    # gateway.py and llm/base.py are already listed above.
                    "mao/providers/llm/local_openai.py: blob ", "mao/providers/llm/local_hf.py: blob ",
                    # NLI-F1 (RULING_P3_NLI_F1 in tests/integration/test_groupd_provenance.py): the output entailment
                    # checker, not loaded by the runner.
                    "mao/eval/nli_checker.py: blob ",
                    # P04C (RULING_P3_P04C in tests/integration/test_groupd_provenance.py): the one evidence bundle.
                    # config.py gains the NLI model's pinned revision, state.py one declared key; neither changes
                    # a value the runner reads.
                    "mao/rag/evidence_bundle.py", "mao/safety/verification.py: blob ",
                    "mao/guardrails/output_guardrails.py: blob ", "mao/core/state.py: blob ",
                    "mao/core/config.py: blob ", "mao/agents/llm_council.py: blob ",
                    "mao/agents/domain_supervisor.py: blob ",
                    # P04D: llm.py stops the Groq SDK's own retries (with_groq_retry stays); policy.py gains
                    # `nli_enforced`; tracing.py reports a judge outage. The runner copies llm's client, so a new run
                    # records max_retries 0 in its capture settings.
                    "mao/core/llm.py: blob ", "mao/safety/policy.py: blob ", "mao/api/tracing.py: blob ",
                    # P04D review: a dropped provider call is repeated in retry.py, not by the SDK.
                    "mao/core/retry.py: blob ",
                    # P04F to P04H (RULING_P3_P04H in tests/integration/test_groupd_provenance.py): the quote-only
                    # writer, its correction, and the question told to every reviewer. None is loaded by the runner.
                    "mao/agents/quoted_answer.py", "mao/agents/answer_correction.py",
                    "mao/agents/graphrag_agent.py: blob ", "mao/agents/tool_agent.py: blob ",
                    "mao/tools/registry.py: blob ", "mao/tools/builtin.py: blob ", "mao/core/web_search.py: blob ",
                    "mao/prompts/evidence_qa.py: blob ", "mao/prompts/verification.py: blob ",
                    # P10 public safety (RULING_P3_P10 in tests/integration/test_groupd_provenance.py): the emergency
                    # check and the notices are new; the rest is wording and logging. verification.py and main.py are
                    # already listed above. router.py and query_decomposer.py change log lines only.
                    "mao/safety/emergency.py", "mao/safety/public_notice.py", "mao/api/emergency.py",
                    "mao/report/report_card.py: blob ", "mao/guardrails/input_guardrails.py: blob ",
                    "mao/agents/router.py: blob ", "mao/agents/query_decomposer.py: blob ",
                    "mao/core/logging_config.py: blob ",
                    "mao/data/ingest_pubmed.py: blob ", "mao/agents/chitchat_agent.py: blob ",
                    "mao/rag/retrieval/graph.py: blob ",
                    # P04H with P10 (RULING_P3_P04H_P10): no raw provider tokens on the public demo.
                    "mao/api/streaming.py: blob ",
                    # The P04G and P04H review check (scripts/review_check): offline scoring that tests import.
                    "scripts/review_check/",
                    # P11 launch readiness (RULING_P3_P11 in tests/integration/test_groupd_provenance.py): the public
                    # demo's capacity check and its release, the withheld list and source labels, the public page
                    # text, and the owner-run scripts their tests import. None is loaded by the runner.
                    "app/public_page.py", "mao/api/capacity_release.py", "mao/core/capacity.py",
                    "mao/rag/source_labels.py", "mao/rag/withheld.py", "scripts/check_withheld_pubmed.py",
                    "scripts/write_source_labels.py", "scripts/rebuild_retrieval_collection.py",
                    "scripts/run_dense_benchmark.py",
                    # P11 M-5: the saved example searches' store and the release run, whose tests import them.
                    "scripts/store_saved_searches.py", "scripts/run_release_test.py", "scripts/score_release_test.py",
                    # P11 sixth-run ruling 4: the term audit, imported by tests/public_search/test_term_audit.py and
                    # never by the runner. Reported only when that test ran earlier in the session, which is why the
                    # hosted-cell test failed in full-suite runs and passed alone.
                    "scripts/p11_term_audit.py",
                    # P04J (RULING_P3_P04J): the public demo's evidence search, new, imported by main.py and never
                    # by the runner. main.py, sse.py and streamlit_app.py are already listed above.
                    "mao/public_search/", "mao/api/public_search_route.py",
                    # P11 dev-benchmark ruling 7 (RULING_P3_P11): the reranker registry records the public reranker's
                    # licence notice. Imported by tests/public_search and tests/rag, never by the runner; reported only
                    # when such a test ran earlier in the session, which is why the hosted-cell test failed in a
                    # batch run and passed alone.
                    "mao/rag/reranker_registry.py: blob ",
                    # P11 privacy-stop rulings (2026-12-19, RULING_P3_P11): the joined-identifier repair. The narrow
                    # glue, the fail-closed residual check, the matcher gaps, the bounded value-first cells and the
                    # upload cap's unit. fields.py was changed in 4c8ffd8 and never declared here.
                    "mao/core/deident/fields.py: blob ", "mao/core/deident/freetext.py: blob ",
                    "mao/core/deident/layout.py: blob ", "mao/core/deident/values.py: blob ", "mao/core/pii_scrubber.py: blob ",
                    "mao/trust/inputs/limits.py: blob ", "mao/core/deident/glue.py", "mao/core/deident/residual.py",
                    "mao/core/deident/labelled_numbers.py", "mao/core/deident/pasted_tables.py",
                    # Uploads-off ruling (2026-12-20, RULING_P3_P11): the fixed refusal of PDF reports, imported by the API.
                    "mao/api/report_uploads.py",
                    # P11 release-L4 container (2026-12-19): the Evaluation Lab page's table width (e948c4ae), which
                    # tests/evallab loads, and the lock check, which tests/deploy imports. The runner loads neither.
                    "app/evallab/lab_app.py: blob ", "scripts/check_lock_exact.py")


class FakeCommitter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, paths: Sequence[Path], message: str) -> str:
        self.n += 1
        return f"{self.n:040x}"


@pytest.fixture()
def wired(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    import mao.core.llm as llm

    state = SimpleNamespace(sent=0, fail_outcome_at=-1)

    def handler(request: httpx.Request) -> httpx.Response:
        state.sent += 1
        body = json.loads(request.content)
        return httpx.Response(200, json={
            "id": f"chatcmpl-{state.sent}", "object": "chat.completion", "created": 0, "model": body["model"],
            "system_fingerprint": "fp_x", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "a rewritten query"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}})

    monkeypatch.setattr(C.httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(handler))
    monkeypatch.setattr(llm, "_groq_client", groq.Groq(api_key="dummy-not-a-key"))
    monkeypatch.setattr(X, "require_execution_authorization", lambda *a, **k: None)
    monkeypatch.setattr(X, "boundary_problems", lambda *a, **k: [])
    monkeypatch.setattr(X, "verify_anchor_commits", lambda supplied: None)
    monkeypatch.setattr(X, "ANCHORS", tmp_path / "tracked" / "anchors.jsonl")
    committer = FakeCommitter()
    paths = R.Paths(tmp_path / "cache" / "w8" / "reproduction")
    anchors = L.Anchors(X.ANCHORS, committer)
    led = L.Ledger(paths.ledger)
    R.end(led, anchors, R.Unit.parse("preflight:LLM"), outcome_label="completed", failures=[], files={},
          totals={"local_cpu_wall_hours": 1.0})                      # earlier local work: 1.0 h
    state.prev_end = anchors.anchor(led)
    state.paths, state.anchors, state.committer = paths, anchors, committer
    return state


def _run_hosted(wired: SimpleNamespace) -> dict[str, Any]:
    unit = R.Unit.parse("cell:REWRITE:LLM:held_out")
    start = R.begin(unit, wired.paths, wired.anchors)
    X.run_cell(unit, L.SuppliedAnchors(start, wired.prev_end), first_attempt_of_run=False, paths=wired.paths,
               committer=wired.committer)
    return L.Ledger(wired.paths.ledger).entries()[-1]


def test_a_hosted_cell_runs_end_to_end_and_always_writes_end(wired: SimpleNamespace) -> None:
    end = _run_hosted(wired)
    assert wired.sent == 26 and end["kind"] == "END"
    # with uncommitted reproduction modules the identity check (correctly) reports them; nothing else may fail
    assert [f["kind"] for f in end["failures"] if f["kind"] != "pin_mismatch"] == []
    assert end["outcome"] in ("completed", "completed_with_failures")
    assert end["totals"]["local_cpu_wall_hours"] == 0.0                     # M-1: own hours only
    assert X.accountant_from_captures(wired.paths).local_cpu_wall_hours == pytest.approx(1.0)
    # M-2: no crash, recorded (modules this test session loaded outside the runner, e.g. the separate
    # reassessment package, are reported too and are not the runner's)
    # (and, after the campaign closed, the request-path modules changed under the Phase-2 U-3 ruling, which the
    # identity check rightly reports against the Join freeze; nothing else)
    assert all(p.startswith(("scripts/w8_repro/", "scripts/w8_reassess/", *POST_CAMPAIGN_U3))
               for p in end["module_problems"])
    cps = [e for e in L.Ledger(wired.paths.ledger).entries() if e["kind"] == "CHECKPOINT"]
    assert len(cps) == 27 and all("files" in c for c in cps)
    assert cps[0]["phase"] == "process_started" and "supplied_anchors" in cps[0]   # L-9: the attempt's first
    assert "supplied_anchors" in cps[1]                                            # and the first item's
    rows = [json.loads(x) for x in wired.paths.capture(R.Unit.parse("cell:REWRITE:LLM:held_out")).read_text(
        encoding="utf-8").splitlines()]
    assert sum(1 for r in rows if r["record"] == "attempt") == 26


def test_an_unflushable_outcome_is_a_run_stopping_ledger_discrepancy(wired: SimpleNamespace, monkeypatch) -> None:
    original = C.DurableLog.append
    count = [0]

    def flaky(self: C.DurableLog, record: dict[str, Any]) -> None:
        if record.get("record") == "outcome":
            count[0] += 1
            if count[0] == 3:
                raise C.CaptureUnflushable("disk")
        original(self, record)

    monkeypatch.setattr(C.DurableLog, "append", flaky)
    end = _run_hosted(wired)
    assert end["capture_closed"] and end["stops_run"]
    assert "ledger_discrepancy" in [f["kind"] for f in end["failures"]]
    assert wired.sent == 3                                                  # nothing sent after the closure
    with pytest.raises(R.Refused, match="run has stopped"):
        R.begin(R.Unit.parse("cell:VERIFY:LLM:held_out"), wired.paths, wired.anchors)


def test_a_refusal_after_start_writes_end_instead_of_looking_like_a_crash(wired: SimpleNamespace) -> None:
    unit = R.Unit.parse("scoring:LLM")                                       # out of order: no preflight yet
    start = R.begin(unit, wired.paths, wired.anchors)
    out = X.run_rewrite_unit(unit, L.SuppliedAnchors(start, wired.prev_end), first_attempt_of_run=False,
                             paths=wired.paths, committer=wired.committer)
    end = L.Ledger(wired.paths.ledger).entries()[-1]
    assert "refused" in out and end["outcome"] == "refused_before_work" and not end["consumes_resumption"]


def test_a_package_guard_unit_runs_under_observation(wired: SimpleNamespace, monkeypatch) -> None:
    import qdrant_client
    from qdrant_client.qdrant_client import QdrantClient

    class FakeClient(QdrantClient):
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

    monkeypatch.setattr(QdrantClient, "get_aliases", lambda self: SimpleNamespace(aliases=[SimpleNamespace(
        alias_name="mao_retrieval", collection_name="mao_knowledge__hx_73380376ef0e")]))
    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeClient)
    unit = R.Unit.parse("guard:open:LLM")
    start = R.begin(unit, wired.paths, wired.anchors)
    X.run_rewrite_unit(unit, L.SuppliedAnchors(start, wired.prev_end), first_attempt_of_run=False,
                       paths=wired.paths, committer=wired.committer)
    end = L.Ledger(wired.paths.ledger).entries()[-1]
    assert end["outcome"] in ("completed", "failed") and "modules" in end
    assert not [f for f in end["failures"] if f["kind"] != "pin_mismatch"]


def test_an_anchor_commit_that_does_not_record_the_head_is_refused() -> None:
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=R.REPO, capture_output=True, text=True).stdout.strip()
    forged = L.Anchor(head, "f" * 64, 1, "START")
    with pytest.raises(L.LedgerBroken):
        X.verify_anchor_commits(L.SuppliedAnchors(forged, None))
