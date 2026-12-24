"""W8 / M8A: run the declared static arms per role over the FROZEN gold sets.

``python -m scripts.w8_arms deterministic``           CONST, RANDOM, RULE, CLF for every role that declares them
``python -m scripts.w8_arms local --arm SLM_LOCAL_QWEN06 [--roles ...]``   one local model, one process
``python -m scripts.w8_arms hosted --arm LLM [--roles ...]``               via mao.providers.gateway only
``python -m scripts.w8_arms escalate``                compose ESCALATE_LOCAL / ESCALATE_HOSTED from recorded arms
``python -m scripts.w8_arms not-measurable --arm X --roles R --failure-class F4 --reason-token t``

Each (role, arm) result is written to ``reports/w8/arms/<role>/<arm>.json``: content-free per-item
records, a summary per split, the RE-1 run file reference, fitted parameters and identities.
Model answer text stays in ``<artifact cache>/w8/raw`` (resumable, never in Git). The gold loader
refuses any gold set that is not committed and unchanged (freeze-before-score). No latency is
recorded (Join measurement window).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

ARMS_DIR = _REPO_ROOT / "reports" / "w8" / "arms"
RUNS_DIR = _REPO_ROOT / "reports" / "w8" / "runs"
SCHEMA = "mao.w8.arm_result/1.0.0"


def _raw_dir() -> Path:
    from mao.artifacts.resolve import artifact_cache_root

    return artifact_cache_root() / "w8" / "raw"


def _gold_by_id(role: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    return {i["item_id"]: i.get("gold") for i in items}


def _subsample(role: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """LOCAL_TUNING_SUBSAMPLE: the first N tuning items in sha256(item_id) order (declared in spec)."""
    from mao.benchmarks.static_router.spec import LOCAL_TUNING_SUBSAMPLE, SPLIT_TUNING

    tuning = sorted((i for i in items if i["split"] == SPLIT_TUNING),
                    key=lambda i: hashlib.sha256(i["item_id"].encode("utf-8")).hexdigest())
    return tuning[: LOCAL_TUNING_SUBSAMPLE[role]]


def _result_path(role: str, arm_id: str) -> Path:
    return ARMS_DIR / role.lower() / f"{arm_id.lower()}.json"


def _write(role: str, arm_id: str, body: dict[str, Any]) -> None:
    from mao.benchmarks.static_router.records import git_code

    path = _result_path(role, arm_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {"schema": SCHEMA, "role": role, "arm": arm_id, "code": git_code(), **body}
    path.write_text(json.dumps(full, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")
    print(f"wrote {path.relative_to(_REPO_ROOT).as_posix()}", flush=True)


def _run(role: str, arm: Any, items: list[dict[str, Any]], dataset: dict[str, str], splits: dict[str, list],
         torch_threads: int | None = None) -> dict[str, Any]:
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.gold import frozen_commit

    gold = _gold_by_id(role, items)
    out: dict[str, Any] = {}
    for split, subset in splits.items():
        def progress(n: int, total: int, _split: str = split) -> None:
            if n % 10 == 0 or n == total:
                print(f"  {role}/{arm.arm_id}/{_split}: {n}/{total}", flush=True)

        res = harness.run_arm(role, arm, subset, split, dataset_identity=dataset[split], runs_dir=RUNS_DIR,
                              raw_dir=_raw_dir(), torch_threads=torch_threads, on_item=progress)
        out[split] = {"run_ref": f"run:{res['run_id']}", "run_file": Path(res["run_file"]).relative_to(_REPO_ROOT)
                      .as_posix(), "n_items": len(subset), "subsample": len(subset) < sum(
                          1 for i in items if i["split"] == split),
                      "items": res["items"], "summary": harness.summarise(role, gold, res["items"],
                                                                          key=f"{role}:{arm.arm_id}:{split}")}
    return {"status": "MEASURED", "identity": arm.identity(), "dataset": dataset,
            "gold_freeze_commit": frozen_commit(role), "params": getattr(arm, "params", {}), "splits": out}


# --------------------------------------------------------------------------- deterministic + learned


def deterministic(roles: list[str]) -> None:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import ClfArm, ConstArm, RandomArm, RuleArm
    from mao.benchmarks.static_router.spec import CLF, CONST, RANDOM, ROLES, RULE, SPLIT_HELD_OUT, SPLIT_TUNING

    lexicon = nlp = None
    for role in roles:
        spec = ROLES[role]
        items, dataset = G.load(role)
        tuning = [i for i in items if i["split"] == SPLIT_TUNING]
        held = [i for i in items if i["split"] == SPLIT_HELD_OUT]
        for arm_id in (CONST, RANDOM, RULE, CLF):
            if arm_id not in spec.arms:
                continue
            if arm_id == RULE and role == "EXTRACT" and lexicon is None:
                from scripts.w7s1_graph import load_lexicon

                lexicon, _ = load_lexicon()
            if arm_id == CLF and role == "EXTRACT" and nlp is None:
                from mao.rag.graph_w7s1.extract import ner_model

                nlp = ner_model()  # the only model-bearing step of this command (scispaCy NER, CPU)
            arm: Any = {CONST: ConstArm, RANDOM: RandomArm}.get(arm_id)
            if arm is not None:
                arm = arm(role, arm_id)
            elif arm_id == RULE:
                arm = RuleArm(role, lexicon=lexicon if role == "EXTRACT" else None)
            else:
                arm = ClfArm(role, nlp=nlp if role == "EXTRACT" else None)
            arm.fit(tuning)
            _write(role, arm_id, _run(role, arm, items, dataset, {SPLIT_TUNING: tuning, SPLIT_HELD_OUT: held}))
        for arm_id in spec.not_applicable:
            _write(role, arm_id, {"status": "NOT_APPLICABLE", "reason": "declared not applicable to this role "
                                  "(resolution arms)"})


# --------------------------------------------------------------------------- model arms


def local(arm_id: str, roles: list[str]) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"  # before transformers / huggingface_hub are imported
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import ModelArm, local_caller
    from mao.benchmarks.static_router.candidates import all_records, identity, local_model_dir
    from mao.benchmarks.static_router.spec import (
        ARM_MODEL,
        LOCAL_ARMS,
        LOCAL_DTYPE,
        LOCAL_TORCH_THREADS,
        SPLIT_HELD_OUT,
        SPLIT_TUNING,
    )
    from mao.providers.llm.local_hf import LocalHFChatProvider

    if arm_id not in LOCAL_ARMS:
        raise SystemExit(f"{arm_id} is not a local arm")
    record = all_records()[ARM_MODEL[arm_id]]
    provider = LocalHFChatProvider(model_id=record.model_id, revision=record.weights_revision,
                                   model_dir=local_model_dir(record), torch_threads=LOCAL_TORCH_THREADS,
                                   dtype=LOCAL_DTYPE)
    provider.load()
    for role in roles:
        items, dataset = G.load(role)
        arm = ModelArm(role, arm_id, identity(record.model_id), local_caller(provider))
        splits = {SPLIT_TUNING: _subsample(role, items), SPLIT_HELD_OUT: [i for i in items if i["split"] == SPLIT_HELD_OUT]}
        _write(role, arm_id, _run(role, arm, items, dataset, splits, torch_threads=LOCAL_TORCH_THREADS))


def hosted(arm_id: str, roles: list[str]) -> None:
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router.arms import ModelArm, hosted_caller
    from mao.benchmarks.static_router.candidates import identity
    from mao.benchmarks.static_router.harness import ArmAborted
    from mao.benchmarks.static_router.spec import ARM_MODEL, HOSTED_ARMS, SPLIT_HELD_OUT

    if arm_id not in HOSTED_ARMS:
        raise SystemExit(f"{arm_id} is not a hosted arm")
    model_id = ARM_MODEL[arm_id]
    for role in roles:
        items, dataset = G.load(role)
        arm = ModelArm(role, arm_id, identity(model_id), hosted_caller(model_id, role))
        try:
            _write(role, arm_id, _run(role, arm, items, dataset,
                                      {SPLIT_HELD_OUT: [i for i in items if i["split"] == SPLIT_HELD_OUT]}))
        except ArmAborted as exc:  # F4 infrastructure: recorded; a re-run resumes from the raw cache
            print(f"ABORTED {role}/{arm_id}: {exc}", flush=True)


def not_measurable(arm_id: str, roles: list[str], failure_class: str, reason_token: str) -> None:
    for role in roles:
        _write(role, arm_id, {"status": "NOT_MEASURABLE", "failure_class": failure_class,
                              "reason_token": reason_token, "evidence": "reports/w8/reachability.json"})


# --------------------------------------------------------------------------- static escalation


def _load_result(role: str, arm_id: str) -> dict[str, Any]:
    path = _result_path(role, arm_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "MISSING"}


def escalate(roles: list[str]) -> None:
    """ESCALATE_LOCAL: the better local SLM on the TUNING subsample (primary metric; tie -> smaller model),
    then LLM. ESCALATE_HOSTED: SLM_HOSTED_QWEN -> LLM. Composed from the recorded held-out outputs."""
    from mao.benchmarks.static_router import gold as G
    from mao.benchmarks.static_router import harness
    from mao.benchmarks.static_router.identity import format_component
    from mao.benchmarks.static_router.spec import (
        ESCALATE_HOSTED,
        ESCALATE_LOCAL,
        LLM,
        ROLES,
        SLM_HOSTED_QWEN,
        SLM_LOCAL_MINICPM,
        SLM_LOCAL_QWEN06,
        SPLIT_HELD_OUT,
        SPLIT_TUNING,
    )

    for role in roles:
        if role == "REWRITE":
            continue  # REWRITE's SLM choice and escalation are downstream-scored in M8D
        spec = ROLES[role]
        items, dataset = G.load(role)
        gold = _gold_by_id(role, items)
        queries = {i["item_id"]: i.get("query", "") for i in items}
        llm = _load_result(role, LLM)
        locals_ = {a: _load_result(role, a) for a in (SLM_LOCAL_QWEN06, SLM_LOCAL_MINICPM)}
        chosen = None
        if all(r.get("status") == "MEASURED" for r in locals_.values()):
            # smaller model first so that max() keeps it on a tie
            chosen = max((SLM_LOCAL_QWEN06, SLM_LOCAL_MINICPM),
                         key=lambda a: locals_[a]["splits"][SPLIT_TUNING]["summary"][spec.primary_metric])
        for arm_id, slm_id in ((ESCALATE_LOCAL, chosen), (ESCALATE_HOSTED, SLM_HOSTED_QWEN)):
            slm = _load_result(role, slm_id) if slm_id else {"status": "MISSING"}
            if slm.get("status") != "MEASURED" or llm.get("status") != "MEASURED":
                missing = [a for a, r in ((slm_id or "SLM_LOCAL", slm), (LLM, llm)) if r.get("status") != "MEASURED"]
                _write(role, arm_id, {"status": "NOT_MEASURABLE", "failure_class": "F12",
                                      "reason_token": "component_arm_not_measured", "requires": missing})
                continue
            slm_rec = slm["splits"][SPLIT_HELD_OUT]["items"]
            llm_rec = llm["splits"][SPLIT_HELD_OUT]["items"]
            composed = harness.compose_escalation(role, slm_rec, llm_rec, queries,
                                                  lambda r, _role=role, _gold=gold: harness.item_score(
                                                      _role, _gold[r["item_id"]], r))
            policy = format_component("policy", f"w8-{arm_id.lower().replace('_', '-')}-{role.lower()}", "1.0.0",
                                      hashlib.sha256(f"{slm['identity']}|{llm['identity']}".encode()).hexdigest())
            _write(role, arm_id, {
                "status": "MEASURED", "identity": policy, "component_identities": [slm["identity"], llm["identity"]],
                "dataset": dataset,
                "components": {"slm": slm_id, "llm": LLM, "slm_chosen_on": "tuning subsample primary metric"
                               if arm_id == ESCALATE_LOCAL else "declared (incumbent fast binding)"},
                "gold_freeze_commit": G.frozen_commit(role),
                "splits": {SPLIT_HELD_OUT: {"run_ref": [slm["splits"][SPLIT_HELD_OUT]["run_ref"],
                                                        llm["splits"][SPLIT_HELD_OUT]["run_ref"]],
                                            "n_items": len(composed), "items": composed,
                                            "summary": harness.summarise(role, gold, composed,
                                                                         key=f"{role}:{arm_id}:{SPLIT_HELD_OUT}")}}})


def main(argv: list[str] | None = None) -> int:
    from mao.benchmarks.static_router.spec import ROLES

    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("deterministic", "local", "hosted", "escalate", "not-measurable"))
    parser.add_argument("--arm")
    parser.add_argument("--roles", default=",".join(ROLES))
    parser.add_argument("--failure-class", default="F4")
    parser.add_argument("--reason-token", default="provider_unreachable")
    args = parser.parse_args(argv)
    roles = [r.strip().upper() for r in args.roles.split(",") if r.strip()]
    if args.step == "deterministic":
        deterministic(roles)
    elif args.step == "local":
        local(args.arm, roles)
    elif args.step == "hosted":
        hosted(args.arm, roles)
    elif args.step == "escalate":
        escalate(roles)
    else:
        not_measurable(args.arm, roles, args.failure_class, args.reason_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
