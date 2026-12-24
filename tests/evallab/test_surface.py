"""L9A: each required view renders from the store in a headless Streamlit AppTest, read-only."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from app.evallab.model import VIEW_ARENAS, LabModel
from mao.evallab.arenas.spec import ARENAS, SURFACE_VIEWS
from mao.evallab.canonical import REPO_ROOT

W9 = REPO_ROOT / "reports" / "w9"
APP = REPO_ROOT / "app" / "evallab" / "lab_app.py"
REQUIRED_VIEWS = ("Overview", "Corpus/KB", "Chunking", "Retrieval", "Embeddings", "Sparse/Hybrid", "Reranking",
                  "Ontology/Graph", "Models/Routing", "Privacy", "Safety", "Performance", "Cost",
                  "Regression History", "Pareto / promotion rationale")


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def rendered() -> dict[str, dict]:
    from streamlit.testing.v1 import AppTest

    before = _tree_digest(W9)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    out = {}
    for view in SURFACE_VIEWS:
        at.sidebar.selectbox(key="view").set_value(view).run()
        out[view] = {"exceptions": [e.value for e in at.exception], "headers": [h.value for h in at.header],
                     "subheaders": [s.value for s in at.subheader], "tables": len(at.dataframe)}
    out["_store_unchanged"] = {"value": _tree_digest(W9) == before}
    return out


def test_the_surface_offers_exactly_the_required_views() -> None:
    assert SURFACE_VIEWS == REQUIRED_VIEWS
    shown = {a.view for a in ARENAS}
    assert shown <= set(SURFACE_VIEWS)  # every arena has a home view


@pytest.mark.parametrize("view", REQUIRED_VIEWS)
def test_each_view_renders_from_the_store(view: str, rendered: dict) -> None:
    page = rendered[view]
    assert page["exceptions"] == []
    assert page["headers"] == [view]
    assert page["subheaders"], f"{view} rendered no section"


def test_arena_views_show_every_arena_they_own(rendered: dict) -> None:
    for view, slugs in VIEW_ARENAS.items():
        names = [a.name for a in ARENAS if a.slug in slugs and a.slug != "history"]
        for name in names:
            assert f"{name} — incumbent" in rendered[view]["subheaders"], (view, name)


def test_rendering_does_not_write_to_the_store(rendered: dict) -> None:
    assert rendered["_store_unchanged"]["value"] is True


def test_overview_counts_are_the_arena_records() -> None:
    model = LabModel()
    arenas = json.loads((W9 / "lab" / "arenas.json").read_text("utf-8"))["arenas"]
    counts = next(s for s in model.overview() if s.title == "Arenas").rows
    assert len(counts) == len(arenas)
    for row, a in zip(counts, arenas.values(), strict=True):
        assert row["decisions"] == str(len(a["decisions"])) and row["experiments"] == str(len(a["experiments"]))


def test_an_invalid_record_is_reported_not_shown(tmp_path: Path) -> None:
    root = tmp_path / "w9"
    shutil.copytree(W9, root)
    bad = {"schema": "mao.evallab.experiment/1.0.0", "experiment_id": "exp:retrieval/broken@1", "arena": "retrieval"}
    (root / "residuals").mkdir(exist_ok=True)
    (root / "residuals" / "experiment_broken.json").write_text(json.dumps(bad), encoding="utf-8")
    model = LabModel(root)
    assert "exp:retrieval/broken@1" not in model.store.experiments
    integrity = next(s for s in model.overview() if s.title == "Store integrity").rows[0]
    assert integrity["invalid EXP-1 records"] == "1"


def test_unknown_view_is_refused() -> None:
    with pytest.raises(KeyError):
        LabModel().view("Secrets")
