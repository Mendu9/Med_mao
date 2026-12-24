"""Every value in the bundle re-derives from its pinned blob, read independently of the builder."""
import json
import subprocess

import pytest

from app.dashboard.spec import PUBLIC_LINEAGE
from scripts.dashboard_bundle import make
from tests.dashboard.conftest import REPO, git


def _pins(node, where=""):
    if isinstance(node, dict):
        if "path" in node and "blob" in node:
            yield where, node
        for k, v in node.items():
            yield from _pins(v, f"{where}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _pins(v, f"{where}/{i}")


def _rfc6901(doc, pointer):
    """A plain RFC 6901 reader (no selector support): the bundle must record concrete pointers only."""
    for token in pointer[1:].split("/") if pointer else []:
        token = token.replace("~1", "/").replace("~0", "~")
        doc = doc[int(token)] if isinstance(doc, list) else doc[token]
    return doc


def _blob_json(blob):
    return json.loads(subprocess.run(["git", "-C", str(REPO), "cat-file", "-p", blob], capture_output=True,
                                     check=True).stdout.decode("utf-8"))


def test_every_pin_names_the_blob_at_the_source_commit(bundle, build_commit):
    pins = list(_pins(bundle))
    assert len(pins) > 100
    for where, pin in pins:
        blob = git("rev-parse", f"{build_commit}:{pin['path']}").stdout.decode().strip()
        assert blob == pin["blob"], where
        public = git("rev-parse", f"{PUBLIC_LINEAGE}:{pin['path']}").stdout.decode().strip()
        assert pin["published"] == (public == pin["blob"]), f"{where}: published flag"


def _record_values(bundle):
    """(record, field, value, pin) for every pointer-extracted field."""
    for section in ("comparisons", "absolutes", "decisions"):
        for r in bundle[section]:
            for name, pointer in r["source"]["pointers"].items():
                yield r, name, r[name], r["source"], pointer
    for c in bundle["composition"]:
        (name, pointer), = c["source"]["pointers"].items()
        yield c, name, c["value"], c["source"], pointer


def test_every_value_re_derives_from_its_blob_by_a_concrete_pointer(bundle, build_commit):
    cache, n = {}, 0
    for record, name, value, pin, pointer in _record_values(bundle):
        assert "[" not in pointer, f"{record.get('id')}: selector left in a recorded pointer"
        doc = cache.setdefault(pin["blob"], _blob_json(pin["blob"]))
        assert _rfc6901(doc, pointer) == value, f"{record.get('id', record.get('label'))}.{name}"
        n += 1
    assert n > 400


def test_statements_are_verbatim_at_their_recorded_line(bundle, build_commit):
    for s in bundle["statements"]:
        lines = git("cat-file", "-p", s["source"]["blob"]).stdout.decode("utf-8").splitlines()
        assert s["literal"] in lines[s["line"] - 1], s["id"]


def test_the_stored_bundle_equals_a_fresh_build_at_its_commit(bundle, build_commit):
    evidence, _screen, findings = make(build_commit)
    assert findings == []
    assert evidence == bundle


def test_published_links_point_into_the_public_lineage_only(bundle):
    for e in bundle["reports"]["entries"]:
        if e["published"]:
            assert e["url"].endswith(f"/blob/{PUBLIC_LINEAGE}/{e['canonical_path']}")
        else:
            assert e["url"] == ""


@pytest.mark.parametrize("section", ["comparisons", "absolutes", "decisions", "composition", "statements"])
def test_every_record_carries_a_source(bundle, section):
    for r in bundle[section]:
        assert r["source"]["path"] and len(r["source"]["blob"]) == 40
