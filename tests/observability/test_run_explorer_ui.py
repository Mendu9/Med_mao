"""O1X: the Run Explorer pages render the run list and a run's detail headlessly (Streamlit AppTest)."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mao.observability.sink import RUN_DIR_ENV
from mao.observability.writer import write_run
from tests.observability.test_explorer import RUN_ID, _build

PAGES = Path(__file__).resolve().parents[2] / "app" / "run_explorer"


@pytest.fixture()
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(RUN_DIR_ENV, str(tmp_path))
    write_run(tmp_path, _build())
    return tmp_path


def _page(name: str) -> AppTest:
    return AppTest.from_file(str(PAGES / name), default_timeout=120)


class TestRunList:
    def test_renders_the_table_and_percentiles(self, run_dir: Path) -> None:
        app = _page("run_list.py").run()
        assert not app.exception
        assert app.title[0].value == "Run Explorer"
        assert len(app.dataframe) >= 1
        assert {m.label for m in app.metric} >= {"p50 ms", "p95 ms"}

    def test_an_empty_directory_says_so(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(RUN_DIR_ENV, str(tmp_path / "empty"))
        app = _page("run_list.py").run()
        assert not app.exception and app.info

    def test_the_imported_history_renders(self, run_dir: Path) -> None:
        app = _page("run_list.py").run()
        app.checkbox[0].check().run()
        assert not app.exception
        assert any("of" in c.value and int(c.value.split(" of ")[1].split()[0]) > 20 for c in app.caption)


class TestRunDetail:
    def test_renders_every_dimension(self, run_dir: Path) -> None:
        app = _page("run_detail.py")
        app.query_params["run_id"] = RUN_ID
        app.run()
        assert not app.exception
        assert app.header[0].value == RUN_ID
        labels = {m.label for m in app.metric}
        assert {"kind", "workflow", "terminal state", "latency ms", "input tokens", "output tokens", "cost USD",
                "cache hits / misses"} <= labels
        shown = " ".join(md.value for md in app.markdown)
        for title in ("Route decisions", "Model calls", "Tool calls", "Retrieval package", "Query rewrites",
                      "Retriever scores and ranks", "Entity / graph contribution", "Evidence selected",
                      "Per-stage latency", "Retries", "Repairs", "Fallbacks", "Verification"):
            assert title in shown, title

    def test_switching_the_ranked_stage(self, run_dir: Path) -> None:
        app = _page("run_detail.py").run()
        stage_box = next(box for box in app.selectbox if box.label == "Ranked stage")
        stage_box.select_index(len(stage_box.options) - 1).run()
        assert not app.exception
