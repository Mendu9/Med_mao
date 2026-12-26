"""P08B B1.7: the promotion script is parametrised by target; 2.0.0 can never write the 1.0.0 manifest."""
from __future__ import annotations

import pytest

from mao.rag.retrieval_package import PROMOTED_PACKAGE_PATH
from scripts import promote_retrieval_package as prp


def test_v1_plan_is_the_wave_7_plan_unchanged() -> None:
    assert prp.plan(prp.V1) == {
        "version": "1.0.0", "alias": "mao_retrieval", "out": prp.OUT, "selected": prp.SELECTED,
        "frozen": prp.FROZEN, "manifest": PROMOTED_PACKAGE_PATH,
    }
    assert (prp.ALIAS, prp.PACKAGE_VERSION) == ("mao_retrieval", "1.0.0")


def test_v2_plan_has_its_own_alias_paths_and_manifest() -> None:
    p = prp.plan(prp.V2)
    assert p["version"] == "2.0.0" and p["alias"] == "mao_retrieval_v2"
    assert p["manifest"] != PROMOTED_PACKAGE_PATH
    assert p["manifest"].relative_to(prp._REPO_ROOT).as_posix() == "manifests/packages/retrieval_package.2.0.0.manifest.json"
    assert "w7" not in p["out"].as_posix() and "w7" not in p["selected"].as_posix()


def test_a_non_1_0_0_target_cannot_write_the_promoted_manifest() -> None:
    bad = prp.PromotionTarget(version="2.0.0", alias="mao_retrieval_v2", out=prp.V2.out, selected=prp.V2.selected,
                              frozen=prp.V2.frozen, manifest=PROMOTED_PACKAGE_PATH)
    with pytest.raises(SystemExit, match="1.0.0"):
        prp.manifest_path(bad)


def test_a_v2_target_cannot_use_the_v1_alias() -> None:
    bad = prp.PromotionTarget(version="2.0.0", alias="mao_retrieval", out=prp.V2.out, selected=prp.V2.selected,
                              frozen=prp.V2.frozen, manifest=prp.V2.manifest)
    with pytest.raises(SystemExit, match="alias"):
        prp.manifest_path(bad)


def test_v2_steps_refuse_until_their_inputs_exist() -> None:
    with pytest.raises(SystemExit, match="B4"):
        prp.main(["replay", "--target", "2.0.0"])


def test_v1_manifest_path_is_the_promoted_path() -> None:
    assert prp.manifest_path(prp.V1) == PROMOTED_PACKAGE_PATH
