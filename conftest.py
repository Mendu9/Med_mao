from __future__ import annotations
import sys
from pathlib import Path
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# --- This public copy only. Some tests read files, or Git commits, that are not published here. Each one is listed in
# tests/unpublished.json with what it needs. While that is missing, an ordinary test is skipped, and a safety or privacy
# test is marked as an expected failure (strict), so it is counted in every run. With everything present, both run.
import functools  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import pytest  # noqa: E402

_UNPUBLISHED = json.loads((_ROOT / "tests" / "unpublished.json").read_text(encoding="utf-8"))
_SKIP, _XFAIL = _UNPUBLISHED["skip"], _UNPUBLISHED["xfail"]


@functools.lru_cache(maxsize=None)
def _missing(need: str) -> bool:
    kind, _, name = need.partition(":")
    if kind == "file":
        return not (_ROOT / name).exists()
    return subprocess.run(["git", "cat-file", "-e", name + "^{commit}"], cwd=_ROOT, capture_output=True).returncode != 0


def _absent(needs) -> str:
    missing = [need for need in needs if _missing(need)]
    more = f" and {len(missing) - 3} more, see tests/unpublished.json" if len(missing) > 3 else ""
    return ", ".join(missing[:3]) + more


def _reason(test: str) -> str:
    absent = _absent(_SKIP.get(test, ()))
    return "not published here: " + absent if absent else ""


def pytest_collection_modifyitems(items):
    for item in items:
        reason = _reason(item.nodeid) or _reason(item.nodeid.split("::")[0])
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
        entry = _XFAIL.get(item.nodeid)
        absent = _absent(entry["needs"]) if entry else ""
        if absent:
            item.add_marker(pytest.mark.xfail(
                strict=True, run=entry["run"],
                reason=f"safety or privacy test; needs {absent}, not published here; "
                       f"it {entry.get('private', 'passes')} in the private repository's L4 run at "
                       f"{_UNPUBLISHED['passes_at']}"))


class _UnpublishedModule(pytest.Module):
    """A test file that cannot even be imported without what is missing."""

    def collect(self):
        raise pytest.skip.Exception(_reason(self.nodeid), allow_module_level=True)


def pytest_pycollect_makemodule(module_path, parent):
    test = module_path.relative_to(_ROOT).as_posix()
    if test in _SKIP and _reason(test):
        return _UnpublishedModule.from_parent(parent, path=module_path)
