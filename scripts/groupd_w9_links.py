"""Group-D Join / owner ruling GD-R2: append-only provenance-repair records for four W9 runs.

Four W9 run files name an experiment in their header that does not list them back (``gd_evallab_links_runs``). The
W9 runs and EXP-1 records stay byte-for-byte; this script derives, from pinned W9-authored evidence only, Join-created
records that state each run's real role:

* the W9 code that wrote the runs (``scripts/w9_lists.py``, ``run_writer``) assigns arm A -> ``exp:retrieval/
  w9.control-lists@1``, served -> ``exp:sufficiency/w9.r-suff@1``, C -> ``exp:ontology/w9.r-armc@1`` (parsed from
  the committed W9 blob, not typed here);
* the committed list files ``reports/w9/residuals/lists/{w9,w7s1}.json`` map each (set, arm) to its run id;
* the scoring code ``scripts/w9_score.py`` reads ``lists/w7s1.json`` for the r-suff and r-armc W7-S1 replications,
  and those EXP-1 records carry the W7-S1 confirmation (r-armc ``rule_inputs.w7s1``; r-suff rule
  ``replicates_w7s1_fs_le_0.05``).

Each link is ``JOIN_PROVENANCE_REPAIR`` (not W9-authored). ``exp:retrieval/w9.control-lists@1`` is registered as a
CONTROL / DIAGNOSTIC identity only: the frozen control's ranked lists, with no metric, comparison, decision or
promotion. Nothing is measured; a run whose role cannot be established from these sources is left unresolved.

``python -m scripts.groupd_w9_links build``   -> reports/groupd/w9_link_successors.json
``python -m scripts.groupd_w9_links verify``  re-derive and compare (exit 1 on any difference)
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

W9_ACCEPTED = "6fcca8d9ffc55dcc524981a086939967b76f416b"
OUT = _REPO_ROOT / "reports" / "groupd" / "w9_link_successors.json"
LISTS = {"w9": "reports/w9/residuals/lists/w9.json", "w7s1": "reports/w9/residuals/lists/w7s1.json"}
CONTROL = "exp:retrieval/w9.control-lists@1"
#: experiment id -> the evidence that the W7-S1 confirmation of that record was scored from the W7-S1 lists
CONFIRMATION_EVIDENCE = {
    "exp:sufficiency/w9.r-suff@1": ("rule_outcome", "checks", "replicates_w7s1_fs_le_0.05"),
    "exp:ontology/w9.r-armc@1": ("rule_inputs", "w7s1"),
}


def _pin(rel: str) -> dict[str, Any]:
    from mao.evallab.canonical import pin_source

    return pin_source(rel).as_dict()


def _w9_blob(rel: str) -> str:
    return subprocess.run(["git", "show", f"{W9_ACCEPTED}:{rel}"], cwd=_REPO_ROOT, capture_output=True, text=True,
                          check=True).stdout


def arm_assignment() -> dict[str, str]:
    """arm -> experiment id, parsed from the committed W9 ``lists()`` source (the ``writers`` comprehension)."""
    tree = ast.parse(_w9_blob("scripts/w9_lists.py"))
    for node in ast.walk(tree):
        if isinstance(node, ast.DictComp) and isinstance(node.generators[0].iter, ast.Tuple):
            pairs = [ast.literal_eval(elt) for elt in node.generators[0].iter.elts]
            if all(isinstance(p, tuple) and len(p) == 2 for p in pairs):
                return dict(pairs)
    raise SystemExit("the W9 arm -> experiment assignment was not found in scripts/w9_lists.py")


def _get(record: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = record
    for key in path:
        node = node[key]
    return node


def build() -> dict[str, Any]:
    from mao.evallab.store import load_store
    from mao.observability.compat import canonical_run_id, tracked_runs

    assignment = arm_assignment()
    store = load_store().experiments
    runs = {r.run_id: r for r in tracked_runs(_REPO_ROOT)}
    links: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    control_runs: list[dict[str, Any]] = []
    for set_name, rel in LISTS.items():
        refs = json.loads((_REPO_ROOT / rel).read_text(encoding="utf-8"))["run_refs"]
        for arm, ref in sorted(refs.items()):
            original = ref.split(":", 1)[1]
            canonical = canonical_run_id(original)
            run = runs.get(canonical)
            experiment = assignment.get(arm)
            if run is None or experiment is None or run.run.header.experiment_id != experiment:
                unresolved.append({"set": set_name, "arm": arm, "run_ref": ref, "reason": "header/code disagree"})
                continue
            record = store.get(experiment)
            listed = record is not None and any(canonical_run_id(r.split(":", 1)[1]) == canonical
                                                for r in record.get("run_refs") or [])
            if listed:
                continue  # already resolves back through the W9 record itself
            base = {"run": canonical, "original_run_id": original, "run_file": run.source["path"],
                    "run_sha256": run.source["sha256"], "experiment": experiment, "set": set_name, "arm": arm,
                    "provenance": "JOIN_PROVENANCE_REPAIR (owner ruling GD-R2); not W9-authored evidence",
                    "evidence": [{"what": "W9 code assigns this arm's runs to the experiment",
                                  "source": {"path": "scripts/w9_lists.py", "commit": W9_ACCEPTED}},
                                 {"what": f"the W9 list file maps ({set_name}, {arm}) to this run",
                                  "source": _pin(rel)}]}
            if experiment == CONTROL:
                control_runs.append(base)
                continue
            if record is None or experiment not in CONFIRMATION_EVIDENCE or set_name != "w7s1":
                unresolved.append({**base, "reason": "no defensible source for this link"})
                continue
            _get(record, CONFIRMATION_EVIDENCE[experiment])  # the record does carry the W7-S1 confirmation
            links.append({**base, "relation": "W7-S1 confirmation input: the record's W7-S1 replication was scored "
                                              "from these rankings (scripts/w9_score.py reads lists/w7s1.json)",
                          "evidence": [*base["evidence"],
                                       {"what": "the EXP-1 record carries the W7-S1 confirmation at "
                                                + "/".join(CONFIRMATION_EVIDENCE[experiment]),
                                        "source": _pin(f"reports/w9/residuals/{experiment.split('/w9.')[1].split('@')[0]}"
                                                       "/experiment.json")},
                                       {"what": "the scoring code that reads lists/w7s1.json",
                                        "source": {"path": "scripts/w9_score.py", "commit": W9_ACCEPTED}}]})
    control = {"experiment_id": CONTROL, "kind": "CONTROL_DIAGNOSTIC",
               "provenance": "JOIN_PROVENANCE_REPAIR (owner ruling GD-R2); not W9-authored evidence",
               "what": "the frozen control (arm A = mao-retrieval@1.0.0, in-process replica) ranked lists that every "
                       "W9 residual experiment compares against; registered so its runs resolve - it holds NO metric, "
                       "comparison, decision or promotion",
               "evidence": [{"what": "control replica reproduces the W7-S1 cluster lists",
                             "source": _pin("reports/w9/residuals/control/reproduction.json")}],
               "run_refs": [f"run:{r['run']}" for r in control_runs], "runs": control_runs} if control_runs else None
    return {"schema": "mao.groupd.run_link_successors/1.0.0", "ruling": "GD-R2", "w9_code_commit": W9_ACCEPTED,
            "arm_assignment": assignment, "links": links, "control_experiments": [control] if control else [],
            "unresolved": unresolved}


def _text(body: dict[str, Any]) -> str:
    return json.dumps(body, indent=1, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("build", "verify"))
    args = parser.parse_args(argv)
    body = build()
    if args.step == "build":
        OUT.write_text(_text(body), encoding="utf-8", newline="\n")
        print(json.dumps({"links": len(body["links"]), "control_runs": sum(len(c["runs"]) for c in
                                                                          body["control_experiments"]),
                          "unresolved": body["unresolved"]}, indent=1))
        return 0 if not body["unresolved"] else 1
    ok = OUT.exists() and OUT.read_text(encoding="utf-8") == _text(body)
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
