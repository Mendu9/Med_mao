"""What a reader can re-derive from the bundle using only their own checkout (no internal history).

Every pin in the bundle is classified against the reader's working tree:

* ``reproduced``: the file at the pinned path has the pinned blob, and every recorded value re-derives from it
  (JSON by its recorded pointer, a statement or disposition from its recorded line);
* ``equivalent copy``: the file differs from the pinned blob (a sanitized copy), but every recorded value still
  re-derives from it by the same pointer or text;
* ``internal record``: the file is not in the reader's tree (or, for a pin of a whole file by identity only, the
  reader's file is a different blob); the value rests on the bundle's manifest and the recorded blob identity only;
* ``mismatch``: the file is present but a recorded value does not re-derive. This fails the check.
"""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from app.dashboard.pointers import PointerError, resolve
from app.dashboard.release_tests import landmarks

CLASSES = ("reproduced", "equivalent copy", "internal record", "mismatch")


def _blob(root: Path, path: str) -> str:
    """The git blob id of the working-tree file, with the repository's checkout filters (line endings) applied."""
    done = subprocess.run(["git", "-C", str(root), "hash-object", "--", path], capture_output=True, check=False)
    return done.stdout.decode().strip() if done.returncode == 0 else ""


def _checks(bundle: dict[str, Any]):
    """(where, pin, check) for every pinned value; check(text) -> True when the value re-derives from text."""
    def by_pointer(record: dict[str, Any], pin: dict[str, Any]):
        """Fail closed: every pointer must be checked against something the record carries."""
        def check(text: str) -> bool:
            pointers = pin.get("pointers") or {}
            if not pointers:
                return False
            doc = json.loads(text)
            for name, pointer in pointers.items():
                value, _ = resolve(doc, pointer)
                if name == "rows" and name in record:  # the record keeps an allowlisted projection of each row
                    projected = [{k: r.get(k) for k in row} for r, row in zip(value, record["rows"], strict=True)]
                    if projected != record["rows"]:
                        return False
                elif name in record:  # the record copied this value: it must be equal, whatever its type
                    if value != record[name]:
                        return False
                elif isinstance(value, dict):  # a whole-entry pin: the copied fields, and at least one of them
                    shared = [k for k in record if k != "source" and k in value]
                    if not shared or any(value[k] != record[k] for k in shared):
                        return False
                else:  # a value the record does not carry cannot be checked
                    return False
            return True
        return check

    def by_line(line: int, needle: str):
        def check(text: str) -> bool:
            lines = text.splitlines()
            return bool(needle.strip()) and 0 < line <= len(lines) and needle in lines[line - 1].replace("**", "")
        return check

    for section in ("comparisons", "absolutes", "decisions"):
        for i, r in enumerate(bundle[section]):
            yield f"/{section}/{i}", r["source"], by_pointer(r, r["source"])
            if "disposition" in r:
                d = r["disposition"]
                yield f"/{section}/{i}/disposition", d["source"], by_line(d["line"], d["text"])
    for i, c in enumerate(bundle["composition"]):
        yield f"/composition/{i}", c["source"], by_pointer({c["label"]: c["value"]}, c["source"])
    for i, s in enumerate(bundle["statements"]):
        yield f"/statements/{i}", s["source"], by_line(s["line"], s["literal"].replace("**", ""))
    w8 = bundle["w8"]
    for i, q in enumerate(w8["qualifications"]):
        yield f"/w8/qualifications/{i}", q["source"], by_pointer(q, q["source"])
    yield "/w8/fence", w8["fence"]["source"], by_pointer(w8["fence"], w8["fence"]["source"])
    rec = w8["recovery"]
    yield "/w8/recovery", rec["source"], by_pointer({k: v for k, v in rec.items() if k != "statement"}, rec["source"])
    runs = bundle["runs"]
    yield "/runs", runs["source"], by_pointer(runs, runs["source"])
    for i, t in enumerate(bundle["release_tests"]):
        where = f"/release_tests/{i}"
        yield where, t["source"], by_pointer(t, t["source"])
        for j, m in enumerate(t["measures"]):
            yield f"{where}/measures/{j}", m["source"], by_pointer(m, m["source"])
        for j, b in enumerate(t["bars"]):
            yield f"{where}/bars/{j}", b["source"], by_line(b["line"], b["result"])
        for j, s in enumerate(t["statements"]):
            yield f"{where}/statements/{j}", s["source"], by_line(s["line"], s["literal"].replace("**", ""))
        named = {k: t["landmarks"][k] for k in ("shown", "missing")}
        yield f"{where}/landmarks", t["landmarks"]["source"], lambda text, named=named: landmarks(text) == named
    yield "/reports", bundle["reports"]["source"], None  # the index itself: identity only (see classify)


def classify(bundle: dict[str, Any], root: Path) -> dict[str, Any]:
    rows, files = [], {}
    for where, pin, check in _checks(bundle):
        path = pin["path"]
        if path not in files:
            file = root / path
            files[path] = (file.read_text(encoding="utf-8") if file.is_file() else None, _blob(root, path)
                           if file.is_file() else "")
        text, blob = files[path]
        if text is None:
            cls = "internal record"
        elif check is None:  # identity-only: reproduced on the exact blob, otherwise nothing was verified
            cls = "reproduced" if blob == pin["blob"] else "internal record"
        else:
            try:
                ok = check(text)
            except (PointerError, ValueError, KeyError, TypeError):
                ok = False
            cls = ("reproduced" if blob == pin["blob"] else "equivalent copy") if ok else "mismatch"
        rows.append({"where": where, "path": path, "blob": pin["blob"], "class": cls})
    by_path: dict[str, Counter] = {}
    for r in rows:
        by_path.setdefault(r["path"], Counter())[r["class"]] += 1
    return {
        "bundle_commit": bundle["source"]["commit"],
        "counts": dict(Counter(r["class"] for r in rows)),
        "sources": {p: dict(c) for p, c in sorted(by_path.items())},
        "rows": rows,
    }


__all__ = ["CLASSES", "classify"]
