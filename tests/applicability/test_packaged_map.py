"""SR-05: the related-term map R ships inside the package, so a built, non-editable install imports and loads it.

The engine reads R once at import (contract s.5). A map resolved from the source tree's `reports/` directory exists
only in an editable checkout: a wheel contains `mao/` and nothing else, so its import fails. This test builds a wheel
from the package sources and `setup.py` alone, installs it non-editably into an empty target directory, and imports it
in an isolated interpreter that cannot see the checkout. Offline throughout: `--no-index`, `--no-deps` and
`--no-build-isolation`, so pip never contacts a package index.

The packaged copy is a byte-identical copy of the frozen `reports/p3/ev3_0_2_0/related_terms_rule_0_2.json`, which
stays where it is, unmodified, as the evidence the gold was frozen against.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tests.applicability import harness as H

ROOT = H.ROOT
FROZEN_MAP = H.EV3_020 / "related_terms_rule_0_2.json"
PINNED = H.PINS[FROZEN_MAP]

_PROBE = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import mao.applicability
from mao.applicability import engine
from importlib import resources
data = resources.files("mao.applicability").joinpath("related_terms_rule_0_2.json").read_bytes()
print(json.dumps({"engine_file": engine.__file__, "sha256": hashlib.sha256(data).hexdigest(),
                  "pairs": len(engine.RELATED_TERMS), "pinned": engine.RELATED_TERMS_SHA256}))
"""


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=600)


def test_a_built_non_editable_install_imports_the_engine_and_loads_the_pinned_map(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    shutil.copy2(ROOT / "setup.py", source / "setup.py")
    shutil.copytree(ROOT / "mao", source / "mao", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    dist, site, outside = tmp_path / "dist", tmp_path / "site", tmp_path / "elsewhere"
    outside.mkdir()

    # setup.py declares python_requires >= 3.11; the guarded suite's interpreter may be older, and this test is
    # about the built and installed file set, not the interpreter floor.
    built = _run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-index", "--no-build-isolation",
                  "--ignore-requires-python", "-q", "-w", str(dist), str(source)], cwd=tmp_path)
    assert built.returncode == 0, built.stderr[-2000:]
    wheels = list(dist.glob("mao-*.whl"))
    assert len(wheels) == 1
    installed = _run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--ignore-requires-python",
                      "-q", "--target", str(site), str(wheels[0])], cwd=tmp_path)
    assert installed.returncode == 0, installed.stderr[-2000:]

    probe = _run([sys.executable, "-I", "-c", _PROBE, str(site)], cwd=outside)
    assert probe.returncode == 0, probe.stderr[-2000:]
    result = json.loads(probe.stdout.strip().splitlines()[-1])
    assert Path(result["engine_file"]).resolve().is_relative_to(site.resolve())     # not the checkout
    assert result["sha256"] == result["pinned"] == PINNED
    assert result["pairs"] > 0


def test_the_packaged_map_is_byte_identical_to_the_frozen_reports_copy() -> None:
    from mao.applicability import engine

    packaged = engine.RELATED_TERMS_RESOURCE.read_bytes()
    frozen = FROZEN_MAP.read_bytes()
    assert packaged == frozen
    assert hashlib.sha256(packaged).hexdigest() == PINNED == engine.RELATED_TERMS_SHA256


def test_both_copies_are_byte_identical_as_committed() -> None:
    """The working-copy comparison above could pass on two identically rewritten checkouts; the committed blobs are
    what a wheel built from a clean clone ships."""
    def committed(rel: str) -> bytes:
        out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, check=True)
        return out.stdout

    packaged = committed("mao/applicability/related_terms_rule_0_2.json")
    assert packaged == committed("reports/p3/ev3_0_2_0/related_terms_rule_0_2.json")
    assert hashlib.sha256(packaged).hexdigest() == PINNED


def test_the_engine_reads_the_map_from_the_package_not_the_source_tree() -> None:
    from mao.applicability import engine

    source = Path(engine.__file__).read_text(encoding="utf-8")
    assert "importlib" in source and "resources" in source
    assert "reports" not in source.split('"""', 2)[2]          # no path into reports/ outside the docstring
