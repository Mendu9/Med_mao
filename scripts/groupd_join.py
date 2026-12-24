"""Group-D Join (MAO-P2-GD J1/J4): merge provenance, frozen-interface drift and the W8 JC-3 delta attestation.

``python -m scripts.groupd_join provenance``  the three-wave merge record: exact wave SHAs, merge commits,
                                              ancestry, per-wave tree equivalence, frozen interfaces vs e653825
                                              (IDM-1 additive diff checked), package pins -> reports/groupd/
``python -m scripts.groupd_join jc3``         W8 JC-3 (E-W8-6 owner ruling, Option B): run the W8 Join-condition
                                              digest check unchanged; every mismatch must be attributable to an
                                              accepted wave commit (old digest == baseline blob, joined blob ==
                                              the accepted wave head's blob, no other wave touched it) and, for
                                              retrieval code, leave the query/fusion/ordering AST unchanged.
                                              Writes reports/groupd/jc3_delta_attestation.json; exits non-zero
                                              on any unattributed drift (the affected role then stays HOLD).

The W8 freeze record (reports/w8/downstream/JOIN_CONDITION.json) is never edited: the attestation is a
separate Join-level record that names each delta.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

OUT = _REPO_ROOT / "reports" / "groupd"
BASELINE = "e653825035e5190fff950d3f82e276ac207753d5"
WAVES = {  # merge order (MAO-P2-GD branches.join): W10, W9, W8
    "W10": {"branch": "p2/w10-runs", "sha": "49972ec175228cefa4dd46e476936d1771a5c83f"},
    "W9": {"branch": "p2/w9-evallab", "sha": "6fcca8d9ffc55dcc524981a086939967b76f416b"},
    "W8": {"branch": "p2/w8-models", "sha": "1fcae8881992da2542077a86323d64fd5ea5f1e3"},
}
#: MAO-P2-GD frozen_interfaces.existing (globs over tracked paths).
FROZEN = {
    "C1-C6": ["mao/rag/contracts.py", "mao/schemas/evidence.py", "mao/eval/benchmark_contract.py",
              "mao/artifacts/index_manifest.py", "manifests/*.manifest.json"],
    "PKG": ["manifests/retrieval_package.manifest.json", "mao/rag/retrieval_package.py",
            "mao/rag/retrieval/fusion_config.py"],
    "TRUST": ["mao/trust/**", "mao/providers/gateway.py", "mao/agents/sufficiency.py"],
    "CONTROL": ["mao/control/task.py", "mao/control/lifecycle.py", "mao/control/trace.py", "mao/control/evidence.py",
                "mao/control/domains.py", "mao/control/improvement.py", "mao/control/worker.py"],
    "RUNREC": ["mao/eval/run_record.py", "mao/schemas/trace.py", "mao/eval/comparison.py",
               "mao/eval/benchmark_metrics.py"],
    "MODELREG": ["mao/providers/registry.py"],
}
IDM1_PATH = "mao/providers/registry.py"
#: Retrieval functions whose query construction, fusion and ordering must be AST-identical after a delta.
#: For a function listed with True, only the bodies of its ``except`` handlers may differ (failure path).
RETRIEVAL_INVARIANT = {"mao/rag/retrieval/hybrid.py": {"native_hybrid_search": True, "served_target": False,
                                                        "_read_client": False, "_package_vocabulary": False}}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _blob(rev: str, rel: str) -> bytes | None:
    done = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=_REPO_ROOT, capture_output=True)
    return done.stdout if done.returncode == 0 else None


def _sha(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


def _write(name: str, body: Any) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")
    print(f"wrote {path.relative_to(_REPO_ROOT).as_posix()}", flush=True)
    return path


def _changed(base: str, head: str) -> list[str]:
    return [p for p in _git("diff", "--name-only", base, head).splitlines() if p]


def _matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-3] + "/")
    return Path(path).match(pattern) if "*" in pattern else path == pattern


# --------------------------------------------------------------------------- IDM-1


def idm1_additive(base_src: str, head_src: str) -> dict[str, Any]:
    """IDM-1: ModelRecord only gains defaulted fields, _DEFAULT_BINDINGS is identical, nothing is removed."""

    def top(src: str) -> dict[str, ast.AST]:
        out: dict[str, ast.AST] = {}
        for node in ast.parse(src).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                out[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        out[t.id] = node
        return out

    def fields(cls: ast.AST) -> dict[str, bool]:
        assert isinstance(cls, ast.ClassDef)
        return {n.target.id: n.value is not None for n in cls.body
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}

    base, head = top(base_src), top(head_src)
    problems: list[str] = []
    removed = sorted(set(base) - set(head))
    if removed:
        problems.append(f"removed top-level names: {removed}")
    changed = sorted(n for n in set(base) & set(head)
                     if n != "ModelRecord" and ast.dump(base[n]) != ast.dump(head[n]))
    if changed:
        problems.append(f"changed top-level definitions: {changed}")
    bf, hf = fields(base["ModelRecord"]), fields(head["ModelRecord"])
    if any(name not in hf for name in bf):
        problems.append("ModelRecord lost a field")
    new_fields = sorted(set(hf) - set(bf))
    undefaulted = [f for f in new_fields if not hf[f]]
    if undefaulted:
        problems.append(f"new ModelRecord fields without defaults: {undefaulted}")
    return {"ok": not problems, "problems": problems, "new_model_record_fields": new_fields,
            "new_top_level_names": sorted(set(head) - set(base)),
            "default_bindings_identical": ast.dump(base["_DEFAULT_BINDINGS"]) == ast.dump(head["_DEFAULT_BINDINGS"])}


# --------------------------------------------------------------------------- provenance


def provenance() -> int:
    head = _git("rev-parse", "HEAD")
    problems: list[str] = []
    waves: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for name, wave in WAVES.items():
        if _git("rev-parse", wave["branch"]) != wave["sha"]:
            problems.append(f"{name}: branch {wave['branch']} moved from {wave['sha']}")
        if _git("merge-base", BASELINE, wave["sha"]) != BASELINE:
            problems.append(f"{name}: not based on the baseline")
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", wave["sha"], head], cwd=_REPO_ROOT).returncode
        files = _changed(BASELINE, wave["sha"])
        for f in files:
            if f in owner:
                problems.append(f"{f} changed by both {owner[f]} and {name}")
            owner[f] = name
        differs = [f for f in files if _blob(wave["sha"], f) != _blob(head, f)]
        if ancestor != 0:
            problems.append(f"{name}: {wave['sha']} is not an ancestor of HEAD")
        if differs:
            problems.append(f"{name}: joined tree differs from the accepted wave on {differs}")
        waves[name] = {**wave, "files_changed_vs_baseline": len(files), "ancestor_of_join_head": ancestor == 0,
                       "joined_blobs_equal_wave_blobs": not differs,
                       "commits": _git("rev-list", "--count", f"{BASELINE}..{wave['sha']}")}
    merges = _git("log", "--first-parent", "--format=%H %P|%s", f"{BASELINE}..{head}").splitlines()
    join_only = sorted(set(_changed(BASELINE, head)) - set(owner))
    frozen: dict[str, Any] = {}
    for group, patterns in FROZEN.items():
        paths = sorted({p for p in _git("ls-files").splitlines() if any(_matches(p, pat) for pat in patterns)})
        drift = [p for p in paths if _blob(BASELINE, p) != _blob(head, p)]
        allowed = [p for p in drift if p == IDM1_PATH]
        frozen[group] = {"files": len(paths), "drift": drift, "drift_allowed_idm1": allowed}
        if set(drift) - set(allowed):
            problems.append(f"frozen interface {group} drifted: {sorted(set(drift) - set(allowed))}")
    idm1 = idm1_additive((_blob(BASELINE, IDM1_PATH) or b"").decode(), (_blob(head, IDM1_PATH) or b"").decode())
    if not idm1["ok"] or not idm1["default_bindings_identical"]:
        problems.append(f"IDM-1 not additive: {idm1['problems']}")
    body = {
        "schema": "mao.groupd.merge_provenance/1.0.0", "contract": "MAO-P2-GD@1.0.0", "baseline": BASELINE,
        "join_branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "join_head_at_record": head,
        "merge_order": list(WAVES), "waves": waves,
        "first_parent_chain": [{"commit": m.split()[0], "parents": m.split("|")[0].split()[1:],
                                "subject": m.split("|", 1)[1]} for m in reversed(merges)],
        "wave_file_sets_disjoint": not any("changed by both" in p for p in problems),
        "join_owned_paths_changed": join_only, "frozen_interfaces": frozen, "idm1": idm1,
        "ok": not problems, "problems": problems,
    }
    _write("merge_provenance.json", body)
    print(json.dumps({"ok": body["ok"], "problems": problems}, indent=1))
    return 0 if body["ok"] else 1


# --------------------------------------------------------------------------- JC-3


def _functions(src: str) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def _strip_handlers(fn: ast.FunctionDef) -> str:
    """AST dump with every except-handler body emptied: the success path only."""
    clone = ast.parse(ast.unparse(fn)).body[0]
    for node in ast.walk(clone):
        if isinstance(node, ast.ExceptHandler):
            node.body = [ast.Pass()]
    return ast.dump(clone)


def retrieval_invariant(rel: str, base_src: str, head_src: str) -> dict[str, Any]:
    spec = RETRIEVAL_INVARIANT.get(rel)
    if spec is None:
        return {"applies": False}
    base, head = _functions(base_src), _functions(head_src)
    result: dict[str, Any] = {"applies": True, "functions": {}}
    for name, failure_path_only in spec.items():
        if name not in base:
            continue
        if name not in head:
            result["functions"][name] = "REMOVED"
            continue
        same = (_strip_handlers(base[name]) == _strip_handlers(head[name]) if failure_path_only
                else ast.dump(base[name]) == ast.dump(head[name]))
        result["functions"][name] = ("UNCHANGED_SUCCESS_PATH" if failure_path_only else "UNCHANGED") if same \
            else "CHANGED"
    result["ok"] = all(v.startswith("UNCHANGED") for v in result["functions"].values())
    return result


def jc3() -> int:
    from scripts.w8_join_condition import MANIFEST, _cache_files, _sha as file_sha
    from scripts.w8_downstream import package_state

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    head = _git("rev-parse", "HEAD")
    deltas: list[dict[str, Any]] = []
    unattributed: list[str] = []
    identical = 0
    for rel, recorded in sorted(manifest["tracked_inputs_sha256_of_committed_blob"].items()):
        joined = _blob(head, rel)
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=_REPO_ROOT).returncode
        if joined is not None and _sha(joined) == recorded and not dirty:
            identical += 1
            continue
        entry: dict[str, Any] = {"path": rel, "w8_recorded_sha256": recorded, "joined_sha256": _sha(joined),
                                 "baseline_sha256": _sha(_blob(BASELINE, rel)), "worktree_dirty": bool(dirty)}
        touching = {name: [c for c in _git("log", "--format=%H %s", f"{BASELINE}..{w['sha']}", "--", rel).splitlines()
                           if c] for name, w in WAVES.items()}
        responsible = [name for name, commits in touching.items() if commits]
        entry["responsible_waves"] = {name: touching[name] for name in responsible}
        reasons = []
        if dirty:
            reasons.append("uncommitted change")
        if recorded != entry["baseline_sha256"]:
            reasons.append("W8 recorded digest is not the baseline blob")
        if len(responsible) != 1:
            reasons.append(f"changed by {len(responsible)} waves")
        else:
            wave = responsible[0]
            entry["accepted_wave_head_sha256"] = _sha(_blob(WAVES[wave]["sha"], rel))
            if entry["accepted_wave_head_sha256"] != entry["joined_sha256"]:
                reasons.append("joined blob differs from the accepted wave head")
            if wave == "W8":
                reasons.append("W8 itself changed a frozen input after recording it")
        invariant = retrieval_invariant(rel, (_blob(BASELINE, rel) or b"").decode(), (joined or b"").decode())
        entry["retrieval_invariant"] = invariant
        if invariant.get("applies") and not invariant.get("ok"):
            reasons.append("query/fusion/ordering code changed")
        entry["attributed"] = not reasons
        entry["reasons"] = reasons
        if reasons:
            unattributed.append(rel)
        deltas.append(entry)
    cache = _cache_files()
    cache_problems = [k for k, sha in manifest["cache_inputs_sha256"].items()
                      if k not in cache or not cache[k].exists() or file_sha(cache[k]) != sha]
    state = package_state()
    pin_problems = [k for k, want in manifest["expected_package_state"].items() if state.get(k) != want]
    ok = not unattributed and not cache_problems and not pin_problems
    body = {
        "schema": "mao.groupd.jc3_attestation/1.0.0", "join_condition": "W8 JC-3 (E-W8-6 owner ruling, Option B)",
        "rule": "do not bless arbitrary drift because package pins match",
        "w8_freeze_record": "reports/w8/downstream/JOIN_CONDITION.json (unchanged; original 6f51b21 + E-W8-4/A1)",
        "join_head": head, "tracked_inputs": len(manifest["tracked_inputs_sha256_of_committed_blob"]),
        "tracked_identical": identical, "deltas": deltas, "unattributed": unattributed,
        "cache_inputs": len(manifest["cache_inputs_sha256"]), "cache_problems": cache_problems,
        "package_state": state, "package_pin_problems": pin_problems,
        "outcome": "ATTESTED" if ok else "UNATTRIBUTED_DRIFT_HOLD_AND_ESCALATE",
    }
    _write("jc3_delta_attestation.json", body)
    print(json.dumps({"outcome": body["outcome"], "unattributed": unattributed, "cache_problems": cache_problems,
                      "package_pin_problems": pin_problems}, indent=1))
    return 0 if ok else 1


# --------------------------------------------------------------------------- JC-1


def _role_outcomes(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {role: {k: body.get(k) for k in ("outcome", "selected", "latency_tie", "rationale")}
            for role, body in baseline["roles"].items()}


def jc1() -> int:
    """W8 JC-1 after ``w8_downstream score`` and ``w8_select`` ran at the Join: what changed and why it is sound.

    Checks, from committed files and the W8 artifact cache only (no retrieval, no model call):
    * the served control reproduces the frozen W7-S1 control A metrics on the same held-out questions;
    * every served control ranking the scorer cached equals W7-S1's frozen A list for that question;
    * every role except REWRITE has a byte-identical decision object to the frozen W8 candidate;
    * REWRITE's outcome is derived by the unchanged declared rule (outcome recorded as found).
    """
    from scripts.w8_downstream import PACKAGE_DIGEST, _cache

    frozen = json.loads(_blob(WAVES["W8"]["sha"], "reports/w8/static_baseline.json") or b"{}")
    joined = json.loads((_REPO_ROOT / "reports/w8/static_baseline.json").read_text(encoding="utf-8"))
    rewrite = json.loads((_REPO_ROOT / "reports/w8/downstream/rewrite.json").read_text(encoding="utf-8"))
    matrix = json.loads((_REPO_ROOT / "reports/w7/promotion/retrieval_decision_matrix.json").read_text(encoding="utf-8"))
    control_a = next(r for r in matrix["rows"] if r["component"].startswith("A "))["metrics_held_out"]
    served = rewrite["control"]["summary"]
    metric_match = {m: {"served": round(served[m], 4), "w7s1_frozen": control_a[m],
                        "equal": round(served[m], 4) == control_a[m]}
                    for m in ("hop_recall_at_10", "hop_recall_at_5", "ndcg_at_10", "multihop_success_at_10")}
    lists = json.loads((_REPO_ROOT / "reports/w7s1/ablation/lists.json").read_text(encoding="utf-8"))
    evalset = {q["question_id"]: q["question"] for q in
               json.loads((_REPO_ROOT / "reports/w7s1/evalset/evalset.json").read_text(encoding="utf-8"))["questions"]}
    cache: dict[str, list[str]] = {}
    path = _cache() / "downstream_rankings.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        cache[row["key"]] = row["docs"]
    same, differ, uncached = 0, [], 0
    for qid, arms in lists["questions"].items():
        key = hashlib.sha256(f"{PACKAGE_DIGEST}|{evalset[qid]}|".encode()).hexdigest()
        if key not in cache:
            uncached += 1
            continue
        want = [d if isinstance(d, str) else d["doc_id"] for d in arms["A"]]
        n = min(len(want), len(cache[key]))
        if cache[key][:n] == want[:n]:
            same += 1
        else:
            differ.append(qid)
    old, new = _role_outcomes(frozen), _role_outcomes(joined)
    unchanged = {role: json.dumps(frozen["roles"][role], sort_keys=True) == json.dumps(joined["roles"][role],
                                                                                         sort_keys=True)
                 for role in joined["roles"] if role != "REWRITE"}
    problems = [f"control metric {m} differs" for m, v in metric_match.items() if not v["equal"]]
    problems += [f"served control list differs for {q}" for q in differ]
    problems += [f"{role} decision changed" for role, ok in unchanged.items() if not ok]
    if rewrite["package_state_before"] != rewrite["package_state_after"]:
        problems.append("package state moved during scoring")
    body = {
        "schema": "mao.groupd.jc1_record/1.0.0", "join_condition": "W8 JC-1 (E-W8-2 owner ruling; E-W8-4/A1)",
        "procedure": ["python -m scripts.groupd_join jc3   (Join-level replacement for the W8 digest verify: "
                      "every mismatch attributed; see jc3_delta_attestation.json)",
                      "python -m scripts.w8_downstream score   (unchanged scorer, primary checkout, served alias, "
                      "read-only)", "python -m scripts.w8_select   (unchanged selector)"],
        "join_head": _git("rev-parse", "HEAD"), "package_state": rewrite["package_state_after"],
        "served_control_reproduces_w7s1_control": metric_match,
        "served_control_lists_equal_w7s1_frozen_A": {"identical": same, "different": differ,
                                                      "not_queried_ooc_or_uncached": uncached},
        "frozen_w8_outcomes": old, "join_outcomes": new, "non_rewrite_decisions_byte_identical": unchanged,
        "rewrite_arms": {a: (v.get("status"), (v.get("summary") or {}).get("hop_recall_at_10"))
                         for a, v in rewrite["arms"].items()},
        "ok": not problems, "problems": problems,
    }
    _write("jc1_record.json", body)
    print(json.dumps({"ok": body["ok"], "problems": problems, "REWRITE": new["REWRITE"]["outcome"]}, indent=1))
    return 0 if body["ok"] else 1


# --------------------------------------------------------------------------- J4: identities, links, trace


def _identity_strings() -> dict[str, set[str]]:
    """Every IDENT-1 string the W8 / W9 / W10 / Join artifacts carry, with where it came from."""
    from mao.evallab.store import load_store
    from mao.observability.compat import tracked_runs

    found: dict[str, set[str]] = {}

    def add(value: Any, where: str) -> None:
        if isinstance(value, str) and value.split(":", 1)[0] in ("model", "component", "dataset", "benchmark", "exp",
                                                                  "run", "decision"):
            found.setdefault(value, set()).add(where)
        elif isinstance(value, (list, tuple)):
            for v in value:
                add(v, where)

    for exp_id, rec in load_store().experiments.items():
        add(exp_id, "lab")
        for key in ("candidates", "dataset", "run_refs"):
            add(rec.get(key), "lab")
        if isinstance(rec.get("manifests"), dict):
            add(list(rec["manifests"].values()), "lab")
    for run in tracked_runs(_REPO_ROOT):
        add(list(run.run.header.identities.values()), f"run:{run.source['path'].split('/')[1]}")
        if run.run.header.experiment_id:
            add(run.run.header.experiment_id, "run")
        for event in run.run.events:
            for key in ("model", "router_id", "package"):
                add(event.attrs.get(key), "run-event")
    for path in (_REPO_ROOT / "reports" / "w8" / "arms").rglob("*.json"):
        body = json.loads(path.read_text(encoding="utf-8"))
        add(body.get("identity"), "w8-arm")
        add(body.get("component_identities"), "w8-arm")
    return found


def identities() -> int:
    from mao.evallab.identity import (
        ComponentIdentity,
        DatasetIdentity,
        IdentityError,
        ModelIdentity,
        RunIdentity,
        parse,
    )
    from mao.observability.compat import canonical_run_id

    found = _identity_strings()
    subjects: dict[str, set[str]] = {}
    floating, run_aliases = [], {}
    versions: dict[str, set[str]] = {}
    for text in sorted(found):
        try:
            ident = parse(text)
        except IdentityError as exc:
            floating.append({"identity": text, "error": str(exc), "where": sorted(found[text])})
            continue
        # The key is the CONTENT an identity names; two strings for one key are two spellings (gd_identities_agree).
        if isinstance(ident, ModelIdentity):
            key = f"model-revision:{ident.revision}|{ident.model_id}"
        elif isinstance(ident, ComponentIdentity):
            key = f"component:{ident.component_kind}|{ident.component_id}|{ident.digest12}"
            versions.setdefault(f"{ident.component_kind}/{ident.component_id}@{ident.version}", set()).add(text)
        elif isinstance(ident, DatasetIdentity):
            key, text = f"dataset-sha:{ident.sha256}", text.rsplit("/", 1)[0] if ident.split else text
        elif isinstance(ident, RunIdentity):
            canonical = canonical_run_id(ident.run_id)
            if canonical != ident.run_id:
                run_aliases[text] = f"run:{canonical}"
            key, text = f"run:{canonical}", f"run:{canonical}"
        else:
            key = text
        subjects.setdefault(key, set()).add(text)
    conflicts = {k: sorted(v) for k, v in subjects.items() if len(v) > 1}
    packages = sorted(t for k, v in subjects.items() if k.startswith("component:package|") for t in v)
    promoted = "component:package/mao-retrieval@1.0.0#b00a8ef71ab0"
    ok = not conflicts and not floating and packages == [promoted]
    body = {"schema": "mao.groupd.identity_table/1.0.0", "criterion": "gd_identities_agree",
            "identities": len(found), "subjects": len(subjects), "conflicts": conflicts, "floating": floating,
            "package_identities": packages, "package_is_promoted_digest": packages == [promoted],
            "legacy_run_spellings_mapped": run_aliases,
            "same_version_label_different_content": {k: sorted(v) for k, v in versions.items() if len(v) > 1},
            "note": "a component identity is content-addressed (#digest): two digests under one id@version are two "
                    "identities (reported above as a versioning finding), not two spellings of one",
            "table": {k: sorted(v) for k, v in sorted(subjects.items())}, "ok": ok}
    _write("identity_table.json", body)
    print(json.dumps({k: body[k] for k in ("identities", "subjects", "conflicts", "floating",
                                           "same_version_label_different_content", "ok")}, indent=1))
    return 0 if ok else 1


def successor_links(root: Path = _REPO_ROOT) -> tuple[dict[str, set[str]], dict[str, list[str]], list[str]]:
    """GD-R2 Join-created link records, re-verified: (run -> experiments it resolves to, control experiment -> runs,
    problems). A record whose pinned evidence no longer matches, an orphan or a duplicate is a problem."""
    from mao.evallab.canonical import SourcePin, read_pinned

    path = root / "reports" / "groupd" / "w9_link_successors.json"
    if not path.exists():
        return {}, {}, []
    body = json.loads(path.read_text(encoding="utf-8"))
    resolved: dict[str, set[str]] = {}
    controls: dict[str, list[str]] = {}
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    entries = [*body.get("links", []), *(r for c in body.get("control_experiments", []) for r in c["runs"])]
    for entry in entries:
        key = (entry["run"], entry["experiment"])
        if key in seen:
            problems.append(f"duplicate link {key}")
        seen.add(key)
        for ev in entry["evidence"]:
            src = ev["source"]
            if "sha256" in src:
                try:
                    read_pinned(SourcePin.from_dict(src), root)
                except Exception as exc:  # noqa: BLE001 - recorded as a problem
                    problems.append(f"{entry['run']}: evidence {src['path']} no longer matches its pin ({exc})")
        resolved.setdefault(entry["run"], set()).add(entry["experiment"])
    for control in body.get("control_experiments", []):
        controls[control["experiment_id"]] = [r.split(":", 1)[1] for r in control["run_refs"]]
    return resolved, controls, problems


def links() -> int:
    from mao.evallab.experiment import NOT_IN_SOURCE
    from mao.evallab.store import load_store
    from mao.observability.compat import canonical_run_id, tracked_runs

    store = load_store()
    runs = {r.run_id: r for r in tracked_runs(_REPO_ROOT)}
    repaired, controls, repair_problems = successor_links()
    forward, unresolved, not_in_source = 0, [], []
    for exp_id, rec in sorted(store.experiments.items()):
        refs = rec.get("run_refs")
        if refs == NOT_IN_SOURCE or not refs:
            not_in_source.append(exp_id)
            continue
        for ref in refs:
            canonical = canonical_run_id(ref.split(":", 1)[1])
            if canonical in runs:
                forward += 1
            else:
                unresolved.append({"experiment": exp_id, "run_ref": ref})
    for exp_id, run_ids in controls.items():  # the Join-registered control record's references must resolve too
        for run_id in run_ids:
            if run_id in runs:
                forward += 1
            else:
                unresolved.append({"experiment": exp_id, "run_ref": f"run:{run_id}"})
    for run_id in repaired:
        if run_id not in runs:
            repair_problems.append(f"orphan link: {run_id} is not a validated run")
    backward, via_repair, dangling = 0, 0, []
    for run_id, run in sorted(runs.items()):
        exp_id = run.run.header.experiment_id
        if not exp_id:
            continue
        rec = store.experiments.get(exp_id)
        refs = {canonical_run_id(r.split(":", 1)[1]) for r in (rec or {}).get("run_refs") or []
                if rec and rec.get("run_refs") != NOT_IN_SOURCE}
        if run_id in refs:
            backward += 1
        elif exp_id in repaired.get(run_id, set()) and (rec is not None or exp_id in controls):
            via_repair += 1
        else:
            dangling.append({"run": run_id, "experiment": exp_id, "file": run.source["path"]})
    ok = not unresolved and not dangling and not repair_problems
    body = {"schema": "mao.groupd.lab_run_links/1.0.0", "criterion": "gd_evallab_links_runs",
            "experiments": len(store.experiments), "control_experiments": sorted(controls),
            "run_refs_resolved": forward, "unresolved": unresolved,
            "imported_history_without_runs": not_in_source, "runs_naming_an_experiment_resolved": backward,
            "runs_resolved_through_gd_r2_records": via_repair, "gd_r2_problems": repair_problems,
            "dangling_runs": dangling, "runs_validated": len(runs), "ok": ok}
    _write("lab_run_links.json", body)
    print(json.dumps({k: body[k] for k in ("run_refs_resolved", "unresolved", "runs_naming_an_experiment_resolved",
                                           "runs_resolved_through_gd_r2_records", "gd_r2_problems",
                                           "dangling_runs", "ok")}, indent=1))
    return 0 if ok else 1


def trace() -> int:
    """gd_end_to_end_trace from a CLEAN checkout: a fresh detached worktree of HEAD, removed afterwards."""
    import tempfile

    head = _git("rev-parse", "HEAD")
    with tempfile.TemporaryDirectory(prefix="groupd_trace_") as tmp:
        tree = Path(tmp) / "checkout"
        subprocess.run(["git", "worktree", "add", "--detach", str(tree), head], cwd=_REPO_ROOT, check=True,
                       capture_output=True)
        try:
            done = subprocess.run([sys.executable, "-m", "scripts.groupd_trace"], cwd=tree, capture_output=True,
                                  text=True)
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=_REPO_ROOT, check=True,
                           capture_output=True)
    if done.returncode not in (0, 1):
        raise SystemExit(done.stderr[-3000:])
    result = json.loads(done.stdout.strip().splitlines()[-1])
    body = {"schema": "mao.groupd.end_to_end_trace/1.0.0", "criterion": "gd_end_to_end_trace",
            "checkout": "fresh detached git worktree of HEAD (clean), removed after the run", **result}
    _write("end_to_end_trace.json", body)
    print(json.dumps({"ok": result["ok"], "clean": result["clean"], "head": result["head"]}, indent=1))
    return 0 if result["ok"] else 1


#: Authority for every production-surface path the Join (not a wave) changed.
JOIN_AUTHORITY = {
    "mao/api/main.py": "MAO-P2-GD ownership.join (router registration, recorder binding)",
    "mao/api/tracing.py": "MAO-P2-GD ownership.join (RE-1 adapter call site)",
    "mao/api/operator_access.py": "Join-created (W10 NR-4: operator-only runs API)",
    "mao/control/context.py": "MAO-P2-GD ownership.join (Group-D profiles)",
    "app/streamlit_app.py": "MAO-P2-GD ownership.join (navigation)",
    "mao/observability/compat.py": "owner ruling E-GD-1",
    "mao/observability/explorer.py": "owner ruling E-GD-1",
    "app/run_explorer/render.py": "owner ruling E-GD-1",
    "mao/evallab/identity.py": "owner ruling E-GD-1",
    "mao/evallab/arenas/spec.py": "owner ruling E-GD-1 (W8 records in the Lab)",
    "mao/evallab/arenas/build.py": "owner ruling E-GD-1 (W8 records in the Lab)",
    "mao/benchmarks/static_router/arms.py": "owner ruling GD-R3",
    "requirements-dev.txt": "Join L4 reconciliation (offline/test dependencies of W8, declared not runtime)",
}
#: Surfaces that must be byte-identical to the baseline (request-path safety, privacy, egress, retrieval package).
MUST_BE_UNCHANGED = ["mao/trust/**", "mao/safety/**", "mao/guardrails/**", "mao/agents/**", "mao/graph.py",
                     "mao/providers/gateway.py", "mao/rag/retrieval_package.py", "mao/rag/retrieval/pipeline.py",
                     "manifests/*.json", "requirements.txt"]


def authorized_changes() -> int:
    """Every production-surface path changed since the baseline, with its authority; none may be unaccounted."""
    head = _git("rev-parse", "HEAD")
    owner: dict[str, str] = {}
    for name, wave in WAVES.items():
        for f in _changed(BASELINE, wave["sha"]):
            owner[f] = name
    surface = [p for p in _changed(BASELINE, head)
               if p.startswith(("mao/", "app/", "manifests/", "requirements"))]
    rows, unaccounted = [], []
    for path in sorted(surface):
        if path in JOIN_AUTHORITY:
            rows.append({"path": path, "authority": JOIN_AUTHORITY[path]})
        elif path in owner and _blob(WAVES[owner[path]]["sha"], path) == _blob(head, path):
            rows.append({"path": path, "authority": f"accepted {owner[path]} candidate (blob identical)"})
        else:
            unaccounted.append(path)
    tracked = _git("ls-files").splitlines()
    must = sorted(p for p in tracked if any(_matches(p, pat) for pat in MUST_BE_UNCHANGED))
    changed_must = [p for p in must if _blob(BASELINE, p) != _blob(head, p)]
    idm1 = idm1_additive((_blob(BASELINE, IDM1_PATH) or b"").decode(), (_blob(head, IDM1_PATH) or b"").decode())
    ok = not unaccounted and not changed_must and idm1["default_bindings_identical"]
    body = {"schema": "mao.groupd.authorized_changes/1.0.0", "head": head, "baseline": BASELINE,
            "surface_paths_changed": len(rows) + len(unaccounted), "rows": rows, "unaccounted": unaccounted,
            "must_be_unchanged_files": len(must), "must_be_unchanged_changed": changed_must,
            "registry_default_bindings_identical": idm1["default_bindings_identical"], "ok": ok}
    _write("authorized_changes.json", body)
    print(json.dumps({k: body[k] for k in ("surface_paths_changed", "unaccounted", "must_be_unchanged_files",
                                           "must_be_unchanged_changed", "registry_default_bindings_identical", "ok")},
                     indent=1))
    return 0 if ok else 1


def mypy_record() -> int:
    """L0 'mypy zero-new vs e653825', recomputed: ``mypy mao`` now vs the recorded baseline error set (normalised)."""
    import re

    baseline_log = _REPO_ROOT / "docs" / "ai-control" / "reports" / "GROUPD" / "logs" / "mypy_baseline_e653825.log"

    def norm(text: str) -> set[str]:
        return {re.sub(r":\d+:(\d+:)? ", ": ", line.lstrip("﻿")) for line in text.splitlines() if "error:" in line}

    done = subprocess.run([sys.executable, "-m", "mypy", "mao"], cwd=_REPO_ROOT, capture_output=True, text=True)
    base, now = norm(baseline_log.read_text(encoding="utf-8-sig")), norm(done.stdout)
    new, gone = sorted(now - base), sorted(base - now)
    count = re.compile(r"Found (\d+) errors?")
    base_total = count.search(baseline_log.read_text(encoding="utf-8-sig"))
    now_total = count.search(done.stdout)
    body = {"schema": "mao.groupd.mypy_record/1.0.0", "criterion": "L0 mypy zero-new vs e653825",
            "head": _git("rev-parse", "HEAD"),
            "baseline_error_count": int(base_total.group(1)) if base_total else None,
            "error_count": int(now_total.group(1)) if now_total else 0,
            "baseline_distinct_messages": len(base), "distinct_messages": len(now),
            "summary_line": done.stdout.strip().splitlines()[-1] if done.stdout.strip() else "",
            "new": new, "gone": gone}
    body["ok"] = not new and body["error_count"] <= (body["baseline_error_count"] or 0)
    _write("mypy_record.json", body)
    print(json.dumps({k: body[k] for k in ("baseline_error_count", "error_count", "new", "gone", "ok")}, indent=1))
    return 0 if body["ok"] else 1


def compat_record() -> int:
    """E-GD-1: every tracked non-request run read through RE-1 compatibility 1.0.0, and the persistent id mapping."""
    from mao.observability.compat import COMPAT_SCHEMA, run_id_map, tracked_runs
    from mao.observability.reader import read_run

    runs = tracked_runs(_REPO_ROOT)
    expected = {"w8": 84, "w9": 18, "groupd": 3}
    counts: dict[str, int] = {}
    rows = []
    for r in runs:
        wave = r.source["path"].split("/")[1]
        counts[wave] = counts.get(wave, 0) + 1
        try:
            read_run(_REPO_ROOT / r.source["path"])
            strict = True
        except Exception:  # noqa: BLE001 - recorded: strict RE-1 or compatibility only
            strict = False
        rows.append({"path": r.source["path"], "sha256": r.source["sha256"], "original_run_id": r.source["original_run_id"],
                     "canonical_run_id": r.run_id, "strict_re1": strict, "latency_status": r.latency_status,
                     "latency_reason": r.latency_reason, "extra_attribute_events": len(r.extras),
                     "omissions": [list(o) for o in r.omissions]})
    mapping = run_id_map(runs)
    ok = counts == expected and len({r.run_id for r in runs}) == len(runs)
    _write("run_id_map.json", {"schema": "mao.groupd.run_id_map/1.0.0", "profile": COMPAT_SCHEMA,
                               "rule": "canonical RE-1 ids kept; a legacy bare 32-hex id -> 'run_' + hex; one-to-one",
                               "mapping": mapping})
    _write("re1_compat_validation.json", {"schema": "mao.groupd.re1_compat_validation/1.0.0", "profile": COMPAT_SCHEMA,
                                          "expected_counts": expected, "counts": counts, "runs": rows, "ok": ok})
    print(json.dumps({"counts": counts, "remapped": sum(1 for k, v in mapping.items() if k != v["canonical"]),
                      "strict": sum(r["strict_re1"] for r in rows), "ok": ok}, indent=1))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("provenance", "jc3", "jc1", "identities", "links", "trace", "compat",
                                         "mypy", "authorized"))
    args = parser.parse_args(argv)
    return {"provenance": provenance, "jc3": jc3, "jc1": jc1, "identities": identities, "links": links,
            "trace": trace, "compat": compat_record, "mypy": mypy_record,
            "authorized": authorized_changes}[args.step]()


if __name__ == "__main__":
    raise SystemExit(main())
