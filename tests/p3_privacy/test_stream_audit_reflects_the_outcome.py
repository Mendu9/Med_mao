"""F4-3 (owner ruling "Phase-3 closeout and applicability re-gate" s.2): the audit of a streamed request records what
actually happened to it - completed, refused, failed or cancelled - and is written when the stream ends, not before.

Before this repair `/chat/stream` wrote its trace, its RE-1 run (`terminal_state: SUCCEEDED`) and its ChatSession row
before the deferred raw-token call ran, so a stream refused at egress after headers still left a success-looking audit
record. Historical records are untouched: the default terminal state stays SUCCEEDED. Synthetic and hermetic."""
# ruff: noqa: F811  (pytest fixtures imported from the shared provider-seam harness)
from __future__ import annotations

import asyncio
import json
import time

import pytest

from mao.trust.egress.gateway import IdentifierAtEgress
from tests.api.test_phi_never_reaches_the_provider import client, recording_provider  # noqa: F401  (fixtures)

NAME = "Harold Nkemdirim"


class _Halt(BaseException):
    """A BaseException that is not an Exception, as a producer thread may meet (F4-4)."""


# --- the generators report exactly one outcome -------------------------------------------------------------------


def _run(stream, *, stop_after: int | None = None) -> list[str]:  # noqa: ANN001
    async def run() -> list[str]:
        frames: list[str] = []
        agen = stream()
        async for frame in agen:
            frames.append(frame)
            if stop_after is not None and len(frames) >= stop_after:
                await agen.aclose()  # the client went away
                break
        return frames

    return asyncio.run(run())


def _raw(produce, outcomes: list[str]):  # noqa: ANN001, ANN202
    from mao.api import sse

    return lambda: sse.raw_token_stream(
        produce_tokens=produce, submit=lambda fn: asyncio.get_running_loop().run_in_executor(None, fn),
        trailer=lambda: "data: __meta__:{}\n\n", request_id="rid-3", on_outcome=outcomes.append)


def test_a_clean_raw_stream_reports_completed_once_after_its_trailer() -> None:
    outcomes: list[str] = []
    frames = _run(_raw(lambda: iter(["fine"]), outcomes))
    assert outcomes == ["completed"]
    assert any("__meta__" in f for f in frames)


def test_an_identifier_refusal_after_headers_reports_refused_never_completed() -> None:
    def refuse():  # noqa: ANN202
        yield "partial"
        raise IdentifierAtEgress(("NAME",), "model_provider", "general_synthesis")

    outcomes: list[str] = []
    frames = _run(_raw(refuse, outcomes))
    assert outcomes == ["refused"]
    assert not any("__meta__" in f for f in frames)


def test_a_provider_failure_after_headers_reports_failed() -> None:
    def fail():  # noqa: ANN202
        raise RuntimeError(f"provider failed for {NAME}")
        yield ""  # pragma: no cover

    outcomes: list[str] = []
    _run(_raw(fail, outcomes))
    assert outcomes == ["failed"]


def test_a_base_exception_in_the_producer_is_a_terminal_error_not_a_success_trailer() -> None:
    """Review F4-4: the producer caught Exception only, so this ended with the success trailer."""
    def halt():  # noqa: ANN202
        yield "partial"
        raise _Halt()

    outcomes: list[str] = []
    frames = _run(_raw(halt, outcomes))
    assert outcomes == ["failed"]
    assert any(f.startswith("event: error") for f in frames)
    assert not any("__meta__" in f for f in frames)


def test_a_client_that_disconnects_mid_stream_is_recorded_as_cancelled() -> None:
    outcomes: list[str] = []
    _run(_raw(lambda: iter(["one ", "two ", "three"]), outcomes), stop_after=1)
    assert outcomes == ["cancelled"]


def test_a_verified_chunked_stream_reports_completed_and_cancelled_like_the_raw_one() -> None:
    from mao.api import sse

    for stop_after, expected in ((None, "completed"), (1, "cancelled")):
        outcomes: list[str] = []
        _run(lambda: sse.chunked_text_stream(text="a verified answer", trailer=lambda: "data: __meta__:{}\n\n",
                                             on_outcome=outcomes.append), stop_after=stop_after)
        assert outcomes == [expected]


def test_a_failing_audit_callback_never_breaks_the_stream(caplog) -> None:  # noqa: ANN001
    from mao.api import sse

    def broken(outcome: str) -> None:
        raise RuntimeError(f"audit store down for {NAME}")

    frames = _run(lambda: sse.chunked_text_stream(text="fine", trailer=lambda: "data: __meta__:{}\n\n",
                                                  on_outcome=broken))
    assert frames[-1].startswith("data: [DONE]")
    assert NAME not in caplog.text


# --- the RE-1 run carries the real terminal state ----------------------------------------------------------------


def _trace():  # noqa: ANN202
    from mao.schemas.trace import TraceSchema

    return TraceSchema(trace_id="0" * 32, workflow="rag", risk_level="", provider="p", model_id="m",
                       model_role="GENERAL_SYNTHESIS", prompt_ref="", policy_version="v", latency_ms=12.0)


def _run_of(trace, **kwargs):  # noqa: ANN001, ANN003, ANN202
    from mao.observability.adapters import trace_to_run
    from mao.observability.validate import validate_run
    from mao.observability.writer import render_lines
    from tests.observability.factories import GIT_SHA, PACKAGE, environment

    run = trace_to_run(trace, started_at="2026-10-28T10:00:00.000000Z", finished_at="2026-10-28T10:00:01.000000Z",
                       code={"git_sha": GIT_SHA, "dirty": False}, environment=environment(torch_num_threads=0),
                       identities={"package": PACKAGE}, **kwargs)
    validate_run([json.loads(line) for line in render_lines(run.header, [e.as_dict() for e in run.events])])  # the persisted form is valid too
    return run


def test_an_existing_run_still_records_succeeded_by_default() -> None:
    from mao.observability.explorer import terminal_state

    assert terminal_state(_run_of(_trace()))["state"] == "SUCCEEDED"


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED"])
def test_a_run_can_record_that_the_request_did_not_succeed(state: str) -> None:
    from mao.observability.adapters import run_to_trace_fields, trace_mapped_fields
    from mao.observability.explorer import terminal_state

    trace = _trace()
    run = _run_of(trace, terminal_state=state)
    assert terminal_state(run)["state"] == state
    assert run_to_trace_fields(run) == trace_mapped_fields(trace)


@pytest.mark.parametrize(("outcome", "state", "flag"), [
    ("completed", "SUCCEEDED", None),
    ("refused", "FAILED", "stream_refused_identifier_at_egress"),
    ("failed", "FAILED", "stream_failed"),
    ("cancelled", "CANCELLED", "stream_cancelled"),
    ("anything else", "FAILED", "stream_failed"),
])
def test_each_stream_outcome_maps_to_a_terminal_state_and_a_content_free_flag(monkeypatch, outcome: str, state: str,
                                                                              flag: str | None) -> None:
    from mao.api import tracing

    emitted: list[tuple[list[str], str]] = []
    monkeypatch.setattr(tracing, "_emit_request_run",
                        lambda trace, terminal_state="SUCCEEDED": emitted.append((list(trace.safety_flags),
                                                                                  terminal_state)))

    class Store:
        def append(self, trace) -> None:  # noqa: ANN001
            pass

    tracing.emit_trace(trace_id="1" * 32, result={"intent": "rag"}, latency_ms=1.0, store=Store(), outcome=outcome)
    assert len(emitted) == 1
    flags, terminal = emitted[0]
    assert terminal == state
    assert (flag in flags) if flag else not any(f.startswith("stream_") for f in flags)


# --- the stream route audits once, at the end, with the real outcome ---------------------------------------------


def _wait_for(predicate, seconds: float = 3.0) -> bool:  # noqa: ANN001
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _stream_route(monkeypatch, produce):  # noqa: ANN001, ANN202
    """`/chat/stream` taking the deferred raw-token path, with `produce` as the provider stream."""
    import mao.api.invocation as invocation
    import mao.api.main as main
    from mao.api import tracing

    record: dict[str, list] = {"persist": [], "runs": []}
    monkeypatch.setattr(main, "_persist_session", lambda *a, **k: record["persist"].append(a[3]))
    monkeypatch.setattr(tracing, "_emit_request_run",
                        lambda trace, terminal_state="SUCCEEDED": record["runs"].append(
                            (terminal_state, list(trace.safety_flags))))
    monkeypatch.setattr(main, "may_stream_raw_tokens", lambda result: True)
    monkeypatch.setattr(main, "_protected_token_stream", lambda protection, **call: produce())
    monkeypatch.setattr(invocation, "invoke_with_usage", lambda graph, state: {
        "response": "", "_stream_messages": [{"role": "user", "content": "q"}], "agent_used": "rag",
        "intent": "rag"})
    return record


def test_a_stream_refused_after_headers_is_audited_as_failed_and_never_persisted_as_an_answer(
        client, recording_provider, monkeypatch) -> None:
    def refuse():  # noqa: ANN202
        yield "partial"
        raise IdentifierAtEgress(("NAME",), "model_provider", "general_synthesis")

    record = _stream_route(monkeypatch, refuse)
    response = client.post("/chat/stream", json={"query": "donepezil dose", "user_id": "f4-3"})
    assert response.status_code == 200 and "IDENTIFIER_AT_EGRESS" in response.text
    assert _wait_for(lambda: record["runs"])
    assert record["runs"] == [("FAILED", ["stream_refused_identifier_at_egress"])]
    time.sleep(0.2)
    assert record["persist"] == []
    assert NAME not in response.text


def test_a_stream_that_fails_after_headers_is_audited_as_failed(client, recording_provider, monkeypatch) -> None:
    def fail():  # noqa: ANN202
        raise RuntimeError("provider down")
        yield ""  # pragma: no cover

    record = _stream_route(monkeypatch, fail)
    assert "STREAM_FAILED" in client.post("/chat/stream", json={"query": "donepezil dose", "user_id": "f4-3"}).text
    assert _wait_for(lambda: record["runs"])
    assert record["runs"] == [("FAILED", ["stream_failed"])]
    time.sleep(0.2)
    assert record["persist"] == []


def test_a_completed_stream_is_audited_once_as_succeeded_and_persisted(client, recording_provider,
                                                                       monkeypatch) -> None:
    record = _stream_route(monkeypatch, lambda: iter(["a ", "streamed ", "answer"]))
    response = client.post("/chat/stream", json={"query": "donepezil dose", "user_id": "f4-3"})
    assert "__meta__" in response.text
    assert _wait_for(lambda: record["runs"] and record["persist"])
    assert record["runs"] == [("SUCCEEDED", [])]
    assert len(record["persist"]) == 1


# --- review F4-3 non-blockers -----------------------------------------------------------------------------------


def _audit_in_a_request(monkeypatch, store_append, outcome: str):  # noqa: ANN001, ANN202
    """Build `stream_audit` inside a bound RE-1 request run, then fire it after the binding is gone (as a stream does)."""
    from mao.api import tracing
    from mao.observability.recorder import current_recorder

    runs: list[tuple] = []
    persisted: list[str] = []

    def capture_run(trace, recorder=None, started_at=None, identities=None, terminal_state="SUCCEEDED"):  # noqa: ANN001, ANN202
        runs.append((terminal_state, recorder is not None, started_at is not None))
        return True

    import mao.observability.sink as sink

    monkeypatch.setattr(sink, "emit_trace_run", capture_run)
    import concurrent.futures

    import mao.api.executor as executor

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)  # the shared one may be shut down by an app test
    monkeypatch.setattr(executor, "get_executor", lambda: pool)
    monkeypatch.setattr(tracing, "get_experience_store", lambda: type("S", (), {"append": staticmethod(store_append)})())

    async def run() -> None:
        with tracing.request_run():
            assert current_recorder() is not None
            audit = tracing.stream_audit(trace_id="2" * 32, result={"intent": "rag"}, latency_ms=1.0,
                                         persist=lambda: persisted.append("persist"))
        assert current_recorder() is None  # the route has returned; only the captured copy holds the run
        audit(outcome)
        audit(outcome)  # a second report is ignored
        await asyncio.sleep(0.2)

    asyncio.run(run())
    return runs, persisted


def test_the_post_route_audit_carries_the_request_run_and_reports_once(monkeypatch) -> None:  # noqa: ANN001
    runs, persisted = _audit_in_a_request(monkeypatch, lambda trace: None, "refused")
    assert runs == [("FAILED", True, True)]
    assert persisted == []


def test_a_failing_trace_store_does_not_lose_a_completed_answer_row(monkeypatch) -> None:  # noqa: ANN001
    def broken(trace) -> None:  # noqa: ANN001
        raise OSError("experience store down")

    _, persisted = _audit_in_a_request(monkeypatch, broken, "completed")
    assert persisted == ["persist"]


# --- OPEN (owner ruling "Applicability 0.1.4 ratification and F4-3 integration" s.2): a stream never started ----------


def test_open_a_stream_closed_before_its_body_starts_leaves_no_audit_row_and_never_a_success() -> None:
    """Pins the OPEN gap F4-3-R1 (reports/p3/f4/F4_3_RECORD.md): if the client disconnects before the first body chunk
    is requested, the generator body never runs, so no outcome is reported and NO audit is written - never a success,
    but also no record. Request audit coverage is therefore NOT complete; this test fails if that silently changes."""
    from mao.api import sse

    for make in (lambda report: sse.chunked_text_stream(text="a verified answer", trailer=lambda: "t",
                                                      on_outcome=report),
                 lambda report: sse.raw_token_stream(produce_tokens=lambda: iter(["x"]), submit=lambda fn: None,
                                                     trailer=lambda: "t", request_id="rid-3", on_outcome=report)):
        outcomes: list[str] = []

        async def close_unstarted() -> None:
            await make(outcomes.append).aclose()  # the server closes a body that was never iterated

        asyncio.run(close_unstarted())
        assert outcomes == []  # no record at all - in particular, no "completed"
