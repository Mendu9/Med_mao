"""W8 / M8D: downstream evidence quality of REWRITE and EXTRACT arms through the FROZEN promoted package.

``python -m scripts.w8_downstream extract-queries --arm X``  run an EXTRACT arm on the evaluation QUESTIONS
                                                            (held-out answerable) for query entity augmentation
``python -m scripts.w8_downstream score``                   retrieve + score every REWRITE / EXTRACT arm

Declared rules (fixed before any model rewrite or question-level extraction is read):
* Retrieval is the served path exactly as W7-S1's frozen control (``scripts.w7s1_common.control_retriever``):
  the package's ontology query expansion (``_expand_query``) then ``native_hybrid_search`` on the promoted
  package mao-retrieval@1.0.0, read-only through the alias. Metrics are W7-S1's document-level
  ``scripts.w7s1_common.metrics`` (gold + judged-supporting documents per hop).
* REWRITE: the arm's rewrite REPLACES the question as the retrieval query (expansion still applies). An invalid
  rewrite (strict parse failure) falls back to the original question and counts as a fallback. RULE (identity)
  is the incumbent = production (no rewrite). ESCALATE_*: the SLM rewrite, or the LLM's when the SLM output is
  invalid (declared trigger); ESCALATE_LOCAL's SLM = the local SLM with the higher TUNING hop-recall@10
  (tie -> the smaller model).
* EXTRACT (off the request path): the arm extracts entities from the QUESTION; each extracted surface is linked
  with the graph_w7s1 lexicon and the linked ids' normalisation terms (canonical label + up to 5 surfaces not
  already in the question; W7-S1's QuestionLinker rule) are appended to the query. CONST (no entities) equals
  the control. Unlinked surfaces add nothing.
Outputs are content-free: question ids, document ids, metrics, counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

OUT = _REPO_ROOT / "reports" / "w8" / "downstream"
ARMS = _REPO_ROOT / "reports" / "w8" / "arms"
RUNS = _REPO_ROOT / "reports" / "w8" / "runs" / "downstream"
METRICS = ("hop_recall_at_10", "ndcg_at_10", "hop_recall_at_5", "multihop_success_at_10")
PACKAGE_DIGEST = "b00a8ef71ab0de664b2aab0c49f6d9e6d0ee3e8fdb7986207d55429f62f5af25"
COMBINED_CHECKSUM = "bc697902016a55e1f4183f973b8d5db12d10d33a468c31de1b755afaa574eb52"


def _cache() -> Path:
    from mao.artifacts.resolve import artifact_cache_root

    return artifact_cache_root() / "w8"


def _write(path: Path, body: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")
    print(f"wrote {path.relative_to(_REPO_ROOT).as_posix()}", flush=True)


def _raw(role: str, arm_id: str, split: str, root: Path | None = None) -> dict[str, dict[str, Any]]:
    path = (root or _cache() / "raw") / role.lower() / arm_id.lower() / f"{split}.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["item_id"]] = row
    return rows


def _arm_result(role: str, arm_id: str) -> dict[str, Any]:
    path = ARMS / role.lower() / f"{arm_id.lower()}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "MISSING"}


# --------------------------------------------------------------------------- package guard (m8d_package_unchanged)


def package_state() -> dict[str, Any]:
    from mao.agents.sufficiency import PROMOTED_POLICY
    from mao.artifacts.index_manifest import combined_manifest_checksum
    from mao.rag.retrieval import pipeline

    package = pipeline.promoted_package()
    alias_target = None
    try:
        from qdrant_client import QdrantClient

        from mao.core.config import cfg

        # read-only: one get_aliases call; no collection, alias or payload is created or changed
        client = QdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, prefer_grpc=False)
        aliases = client.get_aliases().aliases
        alias_target = next((a.collection_name for a in aliases if a.alias_name == package.alias), None)
    except Exception as exc:  # recorded; scoring below would fail anyway without Qdrant
        alias_target = f"unreadable:{type(exc).__name__}"
    return {"package": f"component:package/mao-retrieval@1.0.0#{package.digest[:12]}", "package_digest": package.digest,
            "collection": package.collection, "alias": package.alias, "alias_target": alias_target,
            "combined_manifest_checksum": combined_manifest_checksum(), "promoted_policy_is_none": PROMOTED_POLICY is None}


def _assert_unchanged(state: Mapping[str, Any]) -> None:
    problems = []
    if state["package_digest"] != PACKAGE_DIGEST:
        problems.append("package digest")
    if state["combined_manifest_checksum"] != COMBINED_CHECKSUM:
        problems.append("combined manifest checksum")
    if state["alias_target"] != state["collection"]:
        problems.append(f"alias target {state['alias_target']}")
    if not state["promoted_policy_is_none"]:
        problems.append("PROMOTED_POLICY")
    if problems:
        raise SystemExit(f"frozen package drifted: {problems}")


# --------------------------------------------------------------------------- EXTRACT on questions


def extract_queries(arm_id: str) -> None:
    """Run one EXTRACT arm over the held-out answerable QUESTIONS (and tuning, for local SLMs)."""
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.spec import LOCAL_ARMS, SPLIT_HELD_OUT

    if arm_id in LOCAL_ARMS:
        os.environ["HF_HUB_OFFLINE"] = "1"
    questions, dataset = G.load("REWRITE")
    items = [{"item_id": q["item_id"], "split": q["split"], "text": q["question"], "gold": []} for q in questions]
    arm = _extract_arm(arm_id, items)
    out: dict[str, Any] = {"schema": "mao.w8.downstream_extract_queries/1.0.0", "arm": arm_id,
                           "identity": arm.identity(), "dataset": dataset, "splits": {}}
    # Held-out only: ESCALATE_LOCAL's SLM for EXTRACT was already chosen on M8A's tuning split.
    res = harness.run_arm("EXTRACT", arm, items, SPLIT_HELD_OUT, dataset_identity=dataset[SPLIT_HELD_OUT],
                          runs_dir=RUNS, raw_dir=_cache() / "raw_downstream")
    out["splits"][SPLIT_HELD_OUT] = {"run_ref": f"run:{res['run_id']}",
                                     "run_file": Path(res["run_file"]).relative_to(_REPO_ROOT).as_posix(),
                                     "items": res["items"], "totals": res["totals"]}
    _write(OUT / "extract_queries" / f"{arm_id.lower()}.json", out)


def _extract_arm(arm_id: str, items: list[dict[str, Any]]) -> Any:
    from mao.benchmarks.static_router.arms import ClfArm, ConstArm, ModelArm, RandomArm, RuleArm, hosted_caller, local_caller
    from mao.benchmarks.static_router.candidates import all_records, identity, local_model_dir
    from mao.benchmarks.static_router.spec import (
        ARM_MODEL,
        CLF,
        CONST,
        HOSTED_ARMS,
        LOCAL_ARMS,
        LOCAL_DTYPE,
        LOCAL_TORCH_THREADS,
        RANDOM,
        RULE,
    )

    if arm_id in (CONST, RANDOM):
        # the passage-fitted control parameters (M8A) are reused: p_token from the EXTRACT tuning split
        arm = {CONST: ConstArm, RANDOM: RandomArm}[arm_id]("EXTRACT", arm_id)
        arm.params.update(_arm_result("EXTRACT", arm_id).get("params", {}))
        return arm
    if arm_id == RULE:
        from scripts.w7s1_graph import load_lexicon

        return RuleArm("EXTRACT", lexicon=load_lexicon()[0])
    if arm_id == CLF:
        from mao.rag.graph_w7s1.extract import ner_model

        return ClfArm("EXTRACT", nlp=ner_model())
    if arm_id in LOCAL_ARMS:
        from mao.providers.llm.local_hf import LocalHFChatProvider

        record = all_records()[ARM_MODEL[arm_id]]
        provider = LocalHFChatProvider(model_id=record.model_id, revision=record.weights_revision,
                                       model_dir=local_model_dir(record), torch_threads=LOCAL_TORCH_THREADS,
                                       dtype=LOCAL_DTYPE)
        return ModelArm("EXTRACT", arm_id, identity(record.model_id), local_caller(provider))
    if arm_id in HOSTED_ARMS:
        return ModelArm("EXTRACT", arm_id, identity(ARM_MODEL[arm_id]), hosted_caller(ARM_MODEL[arm_id], "EXTRACT"))
    raise SystemExit(f"{arm_id} is not an EXTRACT arm with its own outputs")


class _Normaliser:
    """W7-S1 QuestionLinker.normalisation_terms over the graph_w7s1 lexicon (no NER model)."""

    def __init__(self) -> None:
        from scripts.w7s1_graph import load_lexicon

        self.lexicon, _ = load_lexicon()
        surfaces: dict[str, set[str]] = defaultdict(set)
        for table in (self.lexicon.folded, self.lexicon.exact):
            for surface, entries in table.items():
                for e in entries:
                    surfaces[e.canonical_id].add(surface)
        self.surfaces = surfaces

    def terms(self, question: str, mention_surfaces: Sequence[str], limit: int = 5) -> str:
        ids = sorted({e.canonical_id for s in mention_surfaces for e in self.lexicon.lookup(s)})
        present = set(question.lower().split())
        out: list[str] = []
        for cid in ids:
            label = self.lexicon.labels[cid].label if cid in self.lexicon.labels else ""
            options = [label, *sorted(self.surfaces.get(cid, set()), key=lambda s: (len(s), s))]
            for option in [o for o in dict.fromkeys(options) if o][: limit + 1]:
                if not set(option.lower().split()) <= present:
                    out.append(option)
        return " ".join(dict.fromkeys(out))


# --------------------------------------------------------------------------- scoring


class _Retriever:
    """Rankings per (query, extra terms), cached by digest in the artifact cache (no text in Git)."""

    def __init__(self) -> None:
        from scripts.w7s1_common import control_retriever

        self.package, self.run = control_retriever()
        self.path = _cache() / "downstream_rankings.jsonl"
        self.cache: dict[str, list[str]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["docs"]

    def docs(self, query: str, extra: str = "") -> list[str]:
        key = hashlib.sha256(f"{self.package.digest}|{query}|{extra}".encode()).hexdigest()
        if key not in self.cache:
            docs, _, _, _ = self.run(query, extra)  # elapsed time discarded: latency is Join-owned (S1)
            self.cache[key] = docs[:50]
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps({"key": key, "docs": docs[:50]}) + "\n")
        return self.cache[key]


def _score(per_q: Mapping[str, Mapping[str, float]], base: Mapping[str, Mapping[str, float]],
           qids: Sequence[str], key: str) -> dict[str, Any]:
    from mao.benchmarks.static_router import metrics as M

    out: dict[str, Any] = {"n": len(qids)}
    for metric in METRICS:
        values = [per_q[q][metric] for q in qids]

        def stat(rows: Sequence[float]) -> float:
            return sum(rows) / len(rows) if rows else 0.0

        out[metric] = stat(values)
        out[f"{metric}_ci95"] = list(M.bootstrap_ci(values, stat, key=f"{key}:{metric}"))
        out[f"{metric}_vs_control"] = M.paired_bootstrap([base[q][metric] for q in qids], values, stat,
                                                          key=f"{key}:{metric}:paired")
    return out


def score() -> None:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.parsing import parse_rewrite
    from mao.benchmarks.static_router.spec import (
        ESCALATE_HOSTED,
        ESCALATE_LOCAL,
        HOSTED_ARMS,
        LLM,
        LOCAL_ARMS,
        ROLES,
        RULE,
        SLM_HOSTED_QWEN,
        SLM_LOCAL_MINICPM,
        SLM_LOCAL_QWEN06,
        SPLIT_HELD_OUT,
        SPLIT_TUNING,
    )
    from scripts.w7s1_common import load_judgments, metrics

    MODEL_ARMS = (*LOCAL_ARMS, *HOSTED_ARMS)  # noqa: N806 - local constant
    before = package_state()
    _assert_unchanged(before)
    evalset = {q["question_id"]: q for q in json.loads(G.W7S1_EVALSET.read_text(encoding="utf-8"))["questions"]}
    questions, dataset = G.load("REWRITE")
    judgments = load_judgments()
    retriever = _Retriever()
    split_ids = {s: [q["item_id"] for q in questions if q["split"] == s] for s in (SPLIT_TUNING, SPLIT_HELD_OUT)}
    question_text = {q["item_id"]: q["question"] for q in questions}

    def evaluate(queries: Mapping[str, str], extras: Mapping[str, str] | None = None) -> dict[str, dict[str, float]]:
        return {qid: metrics(retriever.docs(queries[qid], (extras or {}).get(qid, "")), evalset[qid], judgments)
                for qid in queries}

    control = evaluate(question_text)
    common = {"schema": "mao.w8.downstream/1.0.0", "package_state_before": before, "dataset": dataset,
              "gold_freeze_commit": G.frozen_commit("REWRITE"), "metrics_rule": "scripts.w7s1_common.metrics "
              "(document-level; gold + judged-supporting documents per hop)"}

    # ---- REWRITE
    rewrite: dict[str, Any] = {}

    def rewrites(arm_id: str, split: str) -> tuple[dict[str, str], dict[str, bool]] | None:
        result = _arm_result("REWRITE", arm_id)
        if result.get("status") != "MEASURED" or split not in result["splits"]:
            return None
        raw = _raw("REWRITE", arm_id, split)
        queries, fell_back = {}, {}
        for rec in result["splits"][split]["items"]:
            qid = rec["item_id"]
            ok = bool(rec.get("valid", True)) and bool(rec.get("provider_ok", True))
            text = raw.get(qid, {}).get("raw", "")
            if not ok or arm_id == RULE:
                queries[qid] = question_text[qid]
            elif arm_id in MODEL_ARMS:  # the same strict parser that judged validity in M8A
                parsed = parse_rewrite(text)
                ok = parsed.ok
                queries[qid] = parsed.value if parsed.ok else question_text[qid]
            else:  # CONST / RANDOM write their plain query text
                queries[qid] = text
            fell_back[qid] = not ok
        return queries, fell_back

    for arm_id in ROLES["REWRITE"].arms:
        if arm_id in (ESCALATE_LOCAL, ESCALATE_HOSTED):
            continue
        got = rewrites(arm_id, SPLIT_HELD_OUT)
        if got is None:
            rewrite[arm_id] = {"status": _arm_result("REWRITE", arm_id).get("status", "MISSING")}
            continue
        queries, fell_back = got
        per_q = evaluate(queries)
        rewrite[arm_id] = {"status": "MEASURED", "per_question": per_q,
                           "fallback_rate": sum(fell_back.values()) / len(fell_back),
                           "summary": _score(per_q, control, sorted(queries), f"REWRITE:{arm_id}")}
    # escalation (declared trigger: invalid SLM rewrite -> the LLM's rewrite)
    tuning_hr = {}
    for local in (SLM_LOCAL_QWEN06, SLM_LOCAL_MINICPM):
        got = rewrites(local, SPLIT_TUNING)
        if got is not None:
            per_t = evaluate(got[0])
            tuning_hr[local] = sum(v["hop_recall_at_10"] for v in per_t.values()) / len(per_t)
    chosen = (max((SLM_LOCAL_QWEN06, SLM_LOCAL_MINICPM), key=lambda a: tuning_hr[a])
              if len(tuning_hr) == 2 else None)
    for esc_id, slm_id in ((ESCALATE_LOCAL, chosen), (ESCALATE_HOSTED, SLM_HOSTED_QWEN)):
        slm = rewrites(slm_id, SPLIT_HELD_OUT) if slm_id else None
        big = rewrites(LLM, SPLIT_HELD_OUT)
        if slm is None or big is None:
            rewrite[esc_id] = {"status": "NOT_MEASURABLE", "failure_class": "F12",
                               "reason_token": "component_arm_not_measured"}
            continue
        queries = {q: (big[0][q] if slm[1][q] else slm[0][q]) for q in slm[0]}
        per_q = evaluate(queries)
        escalated = [q for q in slm[0] if slm[1][q]]
        rewrite[esc_id] = {
            "status": "MEASURED", "components": {"slm": slm_id, "llm": LLM}, "per_question": per_q,
            "escalation_rate": len(escalated) / len(queries),
            # Only an invalid SLM rewrite escalates, and an invalid rewrite is never "right": 0 by definition.
            "unnecessary_escalation_rate": 0.0,
            "summary": _score(per_q, control, sorted(queries), f"REWRITE:{esc_id}"),
            "slm_tuning_hop_recall_at_10": tuning_hr if esc_id == ESCALATE_LOCAL else None,
        }
    _write(OUT / "rewrite.json", {**common, "role": "REWRITE", "incumbent": RULE,
                                  "control": {"per_question": control,
                                              "summary": _score(control, control, split_ids[SPLIT_HELD_OUT],
                                                                "REWRITE:control")},
                                  "arms": rewrite, "package_state_after": package_state()})

    # ---- EXTRACT (query entity augmentation)
    normaliser = _Normaliser()
    extract: dict[str, Any] = {}
    for arm_id in ROLES["EXTRACT"].arms:
        path = OUT / "extract_queries" / f"{arm_id.lower()}.json"
        if arm_id in (ESCALATE_LOCAL, ESCALATE_HOSTED):
            continue
        if not path.exists():
            extract[arm_id] = {"status": _arm_result("EXTRACT", arm_id).get("status", "MISSING")}
            continue
        recs = json.loads(path.read_text(encoding="utf-8"))["splits"][SPLIT_HELD_OUT]["items"]
        extra = {r["item_id"]: normaliser.terms(question_text[r["item_id"]], _surfaces(question_text[r["item_id"]], r))
                 for r in recs}
        per_q = evaluate({r["item_id"]: question_text[r["item_id"]] for r in recs}, extra)
        extract[arm_id] = {"status": "MEASURED", "per_question": per_q,
                           "augmented_questions": sum(1 for v in extra.values() if v),
                           "summary": _score(per_q, control, sorted(per_q), f"EXTRACT:{arm_id}")}
    for esc_id, slm_id in ((ESCALATE_LOCAL, _arm_result("EXTRACT", ESCALATE_LOCAL).get("components", {}).get("slm")),
                           (ESCALATE_HOSTED, SLM_HOSTED_QWEN)):
        paths = [OUT / "extract_queries" / f"{a.lower()}.json" for a in (slm_id, LLM) if a]
        if not slm_id or not all(p.exists() for p in paths):
            extract[esc_id] = {"status": "NOT_MEASURABLE", "failure_class": "F12",
                               "reason_token": "component_arm_not_measured"}
            continue
        slm = {r["item_id"]: r for r in json.loads(paths[0].read_text(encoding="utf-8"))["splits"][SPLIT_HELD_OUT]["items"]}
        big = {r["item_id"]: r for r in json.loads(paths[1].read_text(encoding="utf-8"))["splits"][SPLIT_HELD_OUT]["items"]}
        chosen_recs = {q: (big[q] if not (slm[q].get("valid", True) and slm[q].get("provider_ok", True)) else slm[q])
                       for q in slm}
        extra = {q: normaliser.terms(question_text[q], _surfaces(question_text[q], r)) for q, r in chosen_recs.items()}
        per_q = evaluate({q: question_text[q] for q in chosen_recs}, extra)
        extract[esc_id] = {"status": "MEASURED", "components": {"slm": slm_id, "llm": LLM}, "per_question": per_q,
                           "escalation_rate": sum(1 for q in slm if chosen_recs[q] is big[q]) / len(slm),
                           "summary": _score(per_q, control, sorted(per_q), f"EXTRACT:{esc_id}")}
    after = package_state()
    _assert_unchanged(after)
    _write(OUT / "extract.json", {**common, "role": "EXTRACT", "incumbent": None,
                                  "use": "query entity augmentation (off the request path)", "arms": extract,
                                  "package_state_after": after})


def _surfaces(question: str, rec: Mapping[str, Any]) -> list[str]:
    if not (rec.get("valid", True) and rec.get("provider_ok", True)):
        return []
    return [question[int(s):int(e)] for s, e, _ in (rec.get("value") or [])]


DEFER_REASON = ("served_alias_unreachable_from_linked_worktree: the request path qualifies the alias per workspace "
                "(mao.core.workspace, R-52) so a linked worktree cannot read mao_retrieval through it; served-store "
                "scoring runs serially from the primary checkout at the Group-D Join (W4/W5 precedent)")


def defer() -> None:
    """Record M8D as NOT_MEASURABLE in this workspace (Join-owned), with a read-only package check."""
    from mao.benchmarks.static_router.spec import ROLES

    state = package_state()
    _assert_unchanged(state)
    for role in ("REWRITE", "EXTRACT"):
        spec = ROLES[role]
        arms = {a: {"status": "NOT_MEASURABLE", "failure_class": "F12", "reason_token": "served_store_join_owned"}
                for a in spec.arms}
        _write(OUT / f"{role.lower()}.json", {
            "schema": "mao.w8.downstream/1.0.0", "role": role, "status": "DEFERRED_TO_JOIN", "reason": DEFER_REASON,
            "join_command": "python -m scripts.w8_downstream score  (primary checkout, serial window)",
            "package_state_before": state, "package_state_after": package_state(), "arms": arms})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("extract-queries", "score", "state", "defer"))
    parser.add_argument("--arm")
    args = parser.parse_args(argv)
    if args.step == "extract-queries":
        extract_queries(args.arm)
    elif args.step == "defer":
        defer()
    elif args.step == "score":
        score()
    else:
        print(json.dumps(package_state(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
