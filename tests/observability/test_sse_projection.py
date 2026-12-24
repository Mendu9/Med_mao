"""O1D: a recorded run renders as an SSE byte stream, offline (Phase-3 consumption, resolution R10)."""
from __future__ import annotations

import json

import pytest

from mao.observability import sse_projection as sse
from mao.observability.importers import import_source
from mao.observability.importers import SOURCES
from mao.observability.run_event import EVENT_TYPES, Run
from mao.observability.validate import validate_run
from mao.observability.writer import RunWriter
from tests.observability.factories import MODEL, PACKAGE, Clock, header_dict
from tests.observability.test_explorer import RUN_ID, _EVENTS, _build
from tests.observability.test_importers import REPO


@pytest.fixture(scope="module")
def run() -> Run:
    return _build()


class TestTheOperatorChannelIsLossless:
    def test_the_stream_parses_back_to_the_same_run(self, run: Run) -> None:
        frames = sse.parse_stream(sse.to_bytes(sse.project_run(run)))
        assert frames[0][:2] == (None, sse.HEADER_EVENT)
        rebuilt = validate_run([frames[0][2], *(data for _, _, data in frames[1:])])
        assert rebuilt == run

    def test_ids_are_seq_and_event_names_are_re1_types_in_order(self, run: Run) -> None:
        frames = sse.parse_stream(sse.to_bytes(sse.project_run(run)))[1:]
        assert [int(i) for i, _, _ in frames] == list(range(1, len(run.events) + 1))
        assert [name for _, name, _ in frames] == [e.type for e in run.events]
        assert {name for _, name, _ in frames} <= set(EVENT_TYPES)

    def test_the_byte_stream_is_the_exact_framing(self, run: Run) -> None:
        stream = sse.to_bytes(sse.project_run(run))
        first_event = stream.split(b"\n\n")[1]
        assert first_event == (b'id: 1\nevent: run.started\ndata: {"run_id":"' + RUN_ID.encode() +
                               b'","seq":1,"ts":"2026-09-27T10:00:00.001000Z","type":"run.started"}')
        assert stream.endswith(b"\n\n") and b"\r" not in stream

    def test_a_historical_run_streams_too(self) -> None:
        imported = import_source(REPO, next(s for s in SOURCES if s.source_id == "w7.incumbent_rerank"))[0].run
        frames = sse.parse_stream(sse.to_bytes(sse.project_run(imported)))
        assert len(frames) == len(imported.events) + 1 and frames[-1][1] == "run.completed"


class TestResumeAndLiveProjection:
    def test_last_event_id_resumes_exactly_after_it(self, run: Run) -> None:
        resumed = sse.parse_stream(sse.to_bytes(sse.project_run(run, last_event_id=5)))
        assert [int(i) for i, _, _ in resumed] == list(range(6, len(run.events) + 1))  # no header on resume

    def test_a_writer_with_an_sse_sink_emits_the_same_frames_live(self, run: Run) -> None:
        live: list[str] = []
        writer = RunWriter(header_dict(RUN_ID), lambda line: live.append(sse.frame_line(line) or ""), clock=Clock())
        for event_type, attrs, stage in _EVENTS:
            writer.emit(event_type, attrs, stage_id=stage)
        assert live == list(sse.project_run(run))

    def test_cancellation_is_the_owners_terminal_event_and_ends_the_stream(self) -> None:
        live: list[str] = []
        writer = RunWriter(header_dict(RUN_ID), lambda line: live.append(sse.frame_line(line, sse.CLIENT) or ""),
                           clock=Clock())
        writer.emit("run.started")
        writer.emit("route.selected", {"route": "graphrag"}, stage_id="route")
        writer.emit("run.cancelled")  # the client disconnected; the run's owner records it
        frames = sse.parse_stream(sse.to_bytes(f for f in live if f))
        assert [name for _, name, _ in frames] == ["run.started", "route.selected", "run.cancelled"]
        with pytest.raises(Exception, match="terminal"):
            writer.emit("route.selected", {"route": "graphrag"})


class TestTheClientChannel:
    def test_only_allow_listed_events_and_attrs(self, run: Run) -> None:
        frames = sse.parse_stream(sse.to_bytes(sse.project_run(run, sse.CLIENT)))
        assert frames[0][1] == "run.started"  # no header frame on the client channel
        for _, name, data in frames:
            assert name in sse.CLIENT_ATTRS
            assert set(data.get("attrs", {})) <= set(sse.CLIENT_ATTRS[name])

    def test_scores_identities_and_costs_stay_on_the_operator_channel(self, run: Run) -> None:
        text = sse.to_bytes(sse.project_run(run, sse.CLIENT)).decode("utf-8")
        for internal in (MODEL, PACKAGE, "raw_score", "fused_rank", "cost_usd", "rerank.completed", "retry",
                         "repair", "fallback", "cache.hit", "model.called"):
            assert internal not in text, internal

    def test_ids_still_resume_on_the_client_channel(self, run: Run) -> None:
        full = sse.parse_stream(sse.to_bytes(sse.project_run(run, sse.CLIENT)))
        cut = int(full[2][0] or 0)
        resumed = sse.parse_stream(sse.to_bytes(sse.project_run(run, sse.CLIENT, last_event_id=cut)))
        assert resumed == full[3:]

    def test_an_unknown_channel_is_refused(self, run: Run) -> None:
        with pytest.raises(ValueError):
            list(sse.project_run(run, "public"))

    def test_client_data_is_json_on_one_line(self, run: Run) -> None:
        for frame in sse.project_run(run, sse.CLIENT):
            data_line = [line for line in frame.split("\n") if line.startswith("data: ")]
            assert len(data_line) == 1 and json.loads(data_line[0][len("data: "):])["run_id"] == RUN_ID
