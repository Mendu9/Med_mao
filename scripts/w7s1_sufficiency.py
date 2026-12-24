"""W7-S1 (S1S): G7-2 - measured sufficiency calibration for the literature fallback.

``served``     every question through the production ``retrieve()`` (the served top-5 after MMR, no
               cache): signals (mao.agents.sufficiency), the truth label (SUFFICIENT iff the served
               documents cover every required hop; OOC always INSUFFICIENT), S1 latency.
``calibrate``  every single-threshold and two-threshold conjunction policy over the TUNING split; the
               rule: tuning false-sufficient rate <= 0.05, then minimum tuning fallback rate, ties ->
               single-signal, then larger margin, then id. Held-out results for local-only,
               always-fallback and the selected policy.
``auc``        per-signal separability (AUC) of sufficient vs insufficient lists, descriptive only.
``web``        the live web sink (mao.core.web_search, its own authorisation, inside a protected
               request) for every truly-insufficient question; results snapshotted with a timestamp;
               the PubMed sink is invoked the same way and recorded (inert here - resolution A2).
``coverage``   evidence coverage gained from the blind judge's verdicts on the web snapshot.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - script entry convenience
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.w7s1_common import OUT, evalset, hop_docs, load_judgments, write_json  # noqa: E402

FS_BOUND = 0.05
DIR = OUT / "sufficiency"


def _wilson(k: int, n: int) -> list[float]:
    from scripts.w7s1_components import wilson

    return [round(v, 4) for v in wilson(k, n)]


def served(threads: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from mao.agents.sufficiency import signals
    from mao.rag.retrieval import pipeline
    from scripts.promote_retrieval_package import _NoCache

    data = evalset()
    judgments = load_judgments()
    pipeline._cache = _NoCache()  # type: ignore[assignment]
    pipeline.retrieve(data["questions"][0]["question"])  # warm-up
    rows = {}
    for q in data["questions"]:
        started = time.perf_counter()
        ranked = pipeline.retrieve(q["question"])
        elapsed = time.perf_counter() - started
        docs = [str(r.metadata.get("doc_id")) for r in ranked]
        if q["category"] == "OOC":
            label = False
        else:
            label = all(bool(h & set(docs)) for h in hop_docs(q, judgments))
        rows[q["question_id"]] = {
            "split": q["split"], "category": q["category"], "served_docs": docs, "sufficient": label,
            "signals": signals(q["question"], [r.score for r in ranked], [r.text for r in ranked]),
            "local_ms": round(1000 * elapsed, 1),
        }
    payload = {"schema": "mao.w7s1.sufficiency_served/1.0.0", "evalset_sha256": data["evalset_sha256"],
               "package": pipeline.promoted_package().label, "threads": threads, "questions": rows,
               "label_rule": "SUFFICIENT iff the served top-5 cover every required hop (gold + blind-judged "
                             "relevance); OOC always INSUFFICIENT"}
    write_json(DIR / "served.json", payload)
    counts = {s: {"sufficient": sum(1 for r in rows.values() if r["split"] == s and r["sufficient"]),
                  "total": sum(1 for r in rows.values() if r["split"] == s)} for s in ("tuning", "held_out")}
    return {"counts": counts}


def _policies(values: Sequence[Mapping[str, float]]) -> list[tuple[tuple[str, float], ...]]:
    from mao.agents.sufficiency import SIGNALS

    grids = {s: sorted({v[s] for v in values}) for s in SIGNALS}
    single = [((s, t),) for s in SIGNALS for t in grids[s]]
    double = [((a, ta), (b, tb)) for a, b in itertools.combinations(SIGNALS, 2) for ta in grids[a] for tb in grids[b]]
    return single + double


def _evaluate(policy: Sequence[tuple[str, float]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    predicted = [all(r["signals"][s] >= t for s, t in policy) if policy else False for r in rows]
    insufficient = [r for r in rows if not r["sufficient"]]
    sufficient = [r for r in rows if r["sufficient"]]
    fs = sum(1 for r, p in zip(rows, predicted, strict=True) if p and not r["sufficient"])
    fi = sum(1 for r, p in zip(rows, predicted, strict=True) if not p and r["sufficient"])
    fallback = sum(1 for p in predicted if not p)
    return {"n": len(rows), "truly_insufficient": len(insufficient), "truly_sufficient": len(sufficient),
            "false_sufficient": fs, "false_sufficient_rate": round(fs / len(insufficient), 4) if insufficient else 0.0,
            "false_sufficient_ci95": _wilson(fs, len(insufficient)),
            "false_insufficient": fi, "false_insufficient_rate": round(fi / len(sufficient), 4) if sufficient else 0.0,
            "false_insufficient_ci95": _wilson(fi, len(sufficient)),
            "fallback_rate": round(fallback / len(rows), 4) if rows else 0.0,
            "fallback_ci95": _wilson(fallback, len(rows))}


def _margin(policy: Sequence[tuple[str, float]], rows: Sequence[Mapping[str, Any]]) -> float:
    insufficient = [r for r in rows if not r["sufficient"]]
    margins = []
    for s, t in policy:
        below = [r["signals"][s] for r in insufficient if r["signals"][s] < t]
        margins.append(t - max(below) if below else float("inf"))
    return min(margins) if margins else 0.0


def calibrate() -> dict[str, Any]:
    served_rows = json.loads((DIR / "served.json").read_text(encoding="utf-8"))["questions"]
    tuning = [r for r in served_rows.values() if r["split"] == "tuning"]
    held = [r for r in served_rows.values() if r["split"] == "held_out"]
    candidates = []
    for policy in _policies([r["signals"] for r in tuning]):
        result = _evaluate(policy, tuning)
        if result["false_sufficient_rate"] <= FS_BOUND:
            candidates.append((result["fallback_rate"], len(policy), -_margin(policy, tuning),
                               json.dumps(policy), policy, result))
    candidates.sort(key=lambda c: c[:4])
    selected = candidates[0] if candidates else None
    policy = selected[4] if selected else ()
    report = {
        "schema": "mao.w7s1.sufficiency_calibration/1.0.0",
        "rule": f"tuning false-sufficient rate <= {FS_BOUND}; minimise tuning fallback rate; ties -> single "
                "signal, larger margin, id",
        "policies_considered": len(_policies([r["signals"] for r in tuning])),
        "policies_meeting_bound": len(candidates),
        "selected": {"thresholds": [{"signal": s, "at_least": t} for s, t in policy],
                     "tuning": selected[5] if selected else None} if selected else None,
        "escalation": None if selected else "no_sufficiency_policy_meets_the_declared_safety_bound",
        "held_out": {"local_only": _evaluate([("s_top1", float("-inf"))], held),
                     "always_fallback": _evaluate((), held),
                     "calibrated": _evaluate(policy, held) if selected else None},
        "tuning": {"local_only": _evaluate([("s_top1", float("-inf"))], tuning),
                   "always_fallback": _evaluate((), tuning)},
        "runners_up": [{"thresholds": c[4], "tuning_fallback_rate": c[0]} for c in candidates[1:6]],
    }
    write_json(DIR / "calibration.json", report)
    return {"selected": report["selected"], "held_out": report["held_out"], "escalation": report["escalation"]}


def auc() -> dict[str, Any]:
    """How well each signal alone separates truly sufficient from insufficient lists (descriptive)."""
    from mao.agents.sufficiency import SIGNALS

    rows = json.loads((DIR / "served.json").read_text(encoding="utf-8"))["questions"]

    def one(signal: str, sample: Sequence[Mapping[str, Any]]) -> float | None:
        pos = [r["signals"][signal] for r in sample if r["sufficient"]]
        neg = [r["signals"][signal] for r in sample if not r["sufficient"]]
        if not pos or not neg:
            return None
        return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 4)

    out = {split: {s: one(s, [r for r in rows.values() if split == "all" or r["split"] == split]) for s in SIGNALS}
           for split in ("tuning", "held_out", "all")}
    write_json(DIR / "signal_auc.json", {"schema": "mao.w7s1.signal_auc/1.0.0", "auc": out,
                                         "note": "descriptive; not a selection input"})
    return out


def web() -> dict[str, Any]:
    from mao.core.web_search import web_search
    from mao.data.ingest_pubmed import live_pubmed_search
    from mao.trust.egress.gateway import RequestProtection, protected_request

    data = evalset()
    served_rows = json.loads((DIR / "served.json").read_text(encoding="utf-8"))["questions"]
    snapshot = {}
    for q in data["questions"]:
        if served_rows[q["question_id"]]["sufficient"]:
            continue
        protection = RequestProtection(trace_id=f"w7s1-{q['question_id']}")
        with protected_request(protection):
            t0 = time.perf_counter()
            pubmed = live_pubmed_search(q["question"], max_results=5)
            t1 = time.perf_counter()
            results = web_search(q["question"], num_results=5)
            t2 = time.perf_counter()
        snapshot[q["question_id"]] = {
            "question": q["question"], "category": q["category"], "split": q["split"],
            "pubmed_results": len(pubmed), "pubmed_ms": round(1000 * (t1 - t0), 1),
            "web_ms": round(1000 * (t2 - t1), 1),
            "web_results": [{"title": r.get("title", ""), "href": r.get("href", ""), "body": r.get("body", "")[:600]}
                            for r in results],
            "authorised": sorted({f"{a[0]}:{a[1]}" for a in protection.authorised}),
        }
    payload = {"schema": "mao.w7s1.web_snapshot/1.0.0",
               "taken_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
               "note": "live third-party results at this time; not reproducible later. PubMed sink inert in this "
                       "deployment (biopython optional, PUBMED_EMAIL unset) - resolution A2.",
               "questions": snapshot}
    write_json(DIR / "web_snapshot.json", payload)
    return {"questions": len(snapshot), "with_web_results": sum(1 for v in snapshot.values() if v["web_results"]),
            "pubmed_nonempty": sum(1 for v in snapshot.values() if v["pubmed_results"])}


def coverage() -> dict[str, Any]:
    snapshot = json.loads((DIR / "web_snapshot.json").read_text(encoding="utf-8"))["questions"]
    served_rows = json.loads((DIR / "served.json").read_text(encoding="utf-8"))["questions"]
    calibration = json.loads((DIR / "calibration.json").read_text(encoding="utf-8"))
    verdicts: dict[str, list[bool]] = {}
    for line in (DIR / "web_judgments.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            verdicts.setdefault(row["question_id"], []).append(bool(row["relevant"]))
    thresholds = [(t["signal"], t["at_least"]) for t in (calibration["selected"] or {}).get("thresholds", [])]

    def fallback(qid: str, mode: str) -> bool:
        if mode == "local_only":
            return False
        if mode == "always":
            return True
        return not (thresholds and all(served_rows[qid]["signals"][s] >= t for s, t in thresholds))

    out: dict[str, Any] = {}
    for split in ("tuning", "held_out", "all"):
        ids = [q for q, v in snapshot.items() if split == "all" or v["split"] == split]
        for mode in ("local_only", "always", "calibrated"):
            gained = [q for q in ids if fallback(q, mode) and any(verdicts.get(q, []))]
            sent = [q for q in ids if fallback(q, mode)]
            out.setdefault(split, {})[mode] = {
                "truly_insufficient": len(ids), "sent_to_fallback": len(sent),
                "gained_relevant_external_evidence": len(gained),
                "coverage_gained_rate": round(len(gained) / len(ids), 4) if ids else 0.0,
                "coverage_gained_ci95": _wilson(len(gained), len(ids))}
    web_ms = sorted(v["web_ms"] for v in snapshot.values())
    out["web_latency_ms"] = {"p50": web_ms[len(web_ms) // 2], "p95": web_ms[int(0.95 * (len(web_ms) - 1))],
                             "n": len(web_ms)} if web_ms else None
    out["external_relevant_available"] = sum(1 for q in snapshot if any(verdicts.get(q, [])))
    write_json(DIR / "coverage.json", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("served", "calibrate", "auc", "web", "coverage"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    result = {"served": lambda: served(args.threads), "calibrate": calibrate, "auc": auc, "web": web, "coverage": coverage}[args.step]()
    print(json.dumps(result, indent=1, sort_keys=True, default=str)[:5000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
