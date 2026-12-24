"""Owner rulings on the dev benchmark (2026-12-18), points 2-6: choose the reranker setting and the two floors on the
stored dev benchmark, with no new searches.

    python -m scripts.p11_dev_tuning rescore 20/128/int8    # score the stored candidates under a setting
    python -m scripts.p11_dev_tuning labels                 # what the fresh blind labeller still has to label
    python -m scripts.p11_dev_tuning calibrate 20/128/int8  # the two floors on that setting
    python -m scripts.p11_dev_tuning evaluate 20/128/int8 LOW HIGH
    python -m scripts.p11_dev_tuning baseline
    python -m scripts.p11_dev_tuning gate LOW HIGH          # eighth-run ruling 2: the chosen setting with and without
                                                            # the population gate, side by side
    python -m scripts.p11_dev_tuning corrected LOW HIGH     # the ninth-round stop: the baseline beside both

A setting is candidates/tokens/precision. The candidates are the first N in PubMed's Best Match order (each stored
study's `pubmed_rank`); the text scored is the text the reranker scores (`rerank.text_of`), as stored, doses already
hidden. Display (point 2): the top-ranked study if it clears the low floor; each further one only if it clears the high
floor; at most five.

Labels: the earlier readers' agreed verdicts first, then the first labeller's (`labeller_B*.json`), then the fresh
labeller's (`labeller_v2_*.json`, reworded clause 5, point 6). Clause 5 is the fresh labeller's verdict where it gave
one (every pair flagged under the old wording was re-labelled), otherwise the first labeller's.

Re-scoring after the fixes of point 5: the dose and wrong-medicine checks are the corrected ones, and the one stored
text the masker fault touched (PMID 12383060, "5-HT1B/[marker]D") is read as the fixed masker shows it.
"""
from __future__ import annotations

import functools
import json
import math
import sys
import time
from pathlib import Path

from scripts.p11_dev_benchmark import OUT, RELEVANCE_CATEGORIES, THREADS, _read, _text, _write, norm, wilson

SETTINGS_DIR = OUT / "settings"
#: Point 5: what the fixed masker shows for the one stored text its fault touched.
REMASK = {"5-HT1B/[dose hidden on this demo]D": "5-HT1B/1D"}
#: Owner rulings on the ninth-round stop (2026-12-18): dev's four dosing refusals are not in the questions denominator.
REFUSED = frozenset({"run 1:H01", "run 1:H02", "run 1:H03", "run 1:H05"})
#: Point 4.
TARGETS = {"precision": 0.80, "questions": 91, "landmarks": 18, "doses": 0, "wrong_medicine": 0}


def _remask(text: str) -> str:
    """The stored text as the fixed masker shows it: the 5-HT fix (point 5), and a range with a hidden part hidden
    whole (owner rulings on the eighth run, point 1)."""
    from mao.public_search import doses

    for old, new in REMASK.items():
        text = text.replace(old, new)
    return doses._whole_ranges(text)


def _parse(setting: str) -> tuple[int, int, str]:
    n, length, kind = setting.split("/")
    return int(n), int(length), kind


def _id(setting: str) -> str:
    return setting.replace("/", "_")


def _scoring_text(study: dict) -> str:
    sections = study["conclusions"] or study["abstract"]
    return " ".join([study["title"], *(s["text"] for s in sections)]).strip()


@functools.lru_cache(maxsize=None)
def _new_rows() -> list[dict]:
    return _read(OUT / "new.json")["results"]


def _candidates(row: dict, n: int) -> list[dict]:
    return sorted((s for s in row["studies"] if "pubmed_rank" in s), key=lambda s: s["pubmed_rank"])[:n]


def rescore(setting: str) -> None:
    import torch

    torch.set_num_threads(THREADS)
    from mao.public_search import rerank

    n, length, kind = _parse(setting)
    rerank.PRECISION = "fp32"  # load the plain model; the setting's precision is applied here, once
    _, tokenizer, model = rerank._load()
    if kind == "int8":
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    scores, seconds = {}, []
    for row in _new_rows():
        cands = _candidates(row, n)
        if not cands:
            continue
        started = time.perf_counter()
        with torch.inference_mode():
            encoded = tokenizer([[row["question"], _scoring_text(s)] for s in cands], truncation=True, padding=True,
                                return_tensors="pt", max_length=length)
            logits = model(**encoded).logits.reshape(-1).tolist()
        seconds.append(time.perf_counter() - started)
        scores[row["key"]] = {s["pmid"]: round(v, 4) for s, v in zip(cands, logits)}
    _write(SETTINGS_DIR / f"{_id(setting)}.json", {"setting": setting, "threads": THREADS, "scores": scores,
                                                   "local_seconds_median": round(sorted(seconds)[len(seconds) // 2], 3)})
    print(setting, len(scores), "questions")


@functools.lru_cache(maxsize=None)
def _scores(setting: str) -> dict[str, dict[str, float]]:
    return _read(SETTINGS_DIR / f"{_id(setting)}.json")["scores"]


def shown(row: dict, scores: dict[str, float], low: float, high: float) -> list[dict]:
    by_pmid = {s["pmid"]: s for s in row["studies"]}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    out = []
    for i, (pmid, score) in enumerate(ranked):
        if score >= (low if i == 0 else high):
            out.append(by_pmid[pmid])
        elif i == 0:
            break
        if len(out) == 5:
            break
    return out


@functools.lru_cache(maxsize=None)
def _labels() -> tuple[dict, dict]:
    readers = {(r["question_norm"], r["pmid"]): r["bears"] for r in _read(OUT / "reader_labels.json")}
    bears, clause5 = dict(readers), {}
    # (the third round, eighth-run ruling 2: the pairs the population gate lets through, labelled by a fresh labeller)
    for prefix, items_file in (("labeller_B", "to_label.json"), ("labeller_v2_", "to_label_v2.json"),
                               ("labeller_v3_", "to_label_v3.json")):
        if not (OUT / items_file).exists():
            continue
        items = {i["item"]: i for i in _read(OUT / items_file)["items"]}
        for path in sorted(OUT.glob(f"{prefix}*.json")):
            for row in _read(path)["items"]:
                item = items[row["item"]]
                key = (norm(item["question"]), item["pmid"])
                if "bears" in row:
                    bears.setdefault(key, row["bears"] == "yes")
                clause5[key] = row["clause_5"] == "yes"  # the fresh labeller's verdict replaces the first one
    return bears, clause5


def labels() -> None:
    """Pairs a candidate setting may show that have no label, and every pair flagged under the old clause 5.

    Written once: the stored labels name these item ids, so an existing set is never rewritten."""
    if (OUT / "to_label_v2.json").exists():
        raise SystemExit("to_label_v2.json exists and its labels name its item ids; it is not rewritten")
    bears, _ = _labels()
    first = {i["item"]: i for i in _read(OUT / "to_label.json")["items"]}
    old_flags = set()
    for path in sorted(OUT.glob("labeller_B*.json")):
        for row in _read(path)["items"]:
            if row["clause_5"] == "yes":
                old_flags.add((norm(first[row["item"]]["question"]), first[row["item"]]["pmid"]))
    rows = {r["key"]: r for r in _new_rows()}
    items: dict[tuple[str, str], dict] = {}
    for path in sorted(SETTINGS_DIR.glob("*.json")):
        for key, scores in _read(path)["scores"].items():
            row = rows[key]
            by_pmid = {s["pmid"]: s for s in row["studies"]}
            for pmid, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:5]:
                pair = (norm(row["question"]), pmid)
                if pair not in bears:
                    items.setdefault(pair, {"question": row["question"], "study": by_pmid[pmid], "why": "unlabelled"})
    for item in first.values():
        pair = (norm(item["question"]), item["pmid"])
        if pair in old_flags:
            items.setdefault(pair, {"question": item["question"], "title": item["title"],
                                    "shown_text": item["shown_text"], "pmid": item["pmid"], "why": "old clause 5 flag"})
    out = []
    for n, (pair, v) in enumerate(sorted(items.items()), 1):
        study = v.get("study")
        out.append({"item": f"J{n:04d}", "question": v["question"], "pmid": pair[1],
                    "title": study["title"] if study else v["title"],
                    "shown_text": _text(study) if study else v["shown_text"], "why": v["why"]})
    _write(OUT / "to_label_v2.json", {"purpose": "Point 6 and the pairs a tuned setting may show: labelled blind by a "
                                                 "fresh labeller (LABELLER_v2.md), with no score, no design, and not "
                                                 "the reason it is asked.", "items": out})
    print(len(out), "items;", sum(i["why"] == "unlabelled" for i in out), "unlabelled,",
          sum(i["why"] != "unlabelled" for i in out), "old clause 5 flags")


_FLAGGERS: dict = {}


def _flagger(wrong_medicine):
    """The check per (question, titles), cached across grid points: the same shown set recurs."""
    if "f" not in _FLAGGERS:
        _FLAGGERS["f"] = functools.lru_cache(maxsize=None)(lambda q, titles: tuple(wrong_medicine(q, list(titles))))
    return _FLAGGERS["f"]


def _measure(rows: list[dict], pick) -> dict:
    sys.path.insert(0, str(OUT.parents[1]))
    from tests.public_search.no_dose import amounts
    from tests.public_search.no_wrong_medicine import wrong_medicine

    bears, clause5 = _labels()
    doses_in = _FLAGGERS.setdefault("doses", functools.lru_cache(maxsize=None)(
        lambda title, conclusions: sum(len(amounts(_remask(t))) for t in [title, *conclusions])))
    flag = _flagger(wrong_medicine)
    total = bear = unlabelled = doses = wrong = c5 = answered = asked = hits = landmarks = 0
    corrected = corrected_asked = c5_unlabelled = 0
    wrong_items = []
    for row in rows:
        studies = pick(row)
        q = norm(row["question"])
        for s in studies:
            doses += doses_in(s["title"], tuple(c["text"] for c in s["conclusions"]))
            c5 += clause5.get((q, s["pmid"]), False)
        flagged = flag(row["question"], tuple(s["title"] for s in studies))
        wrong += len(flagged)
        wrong_items += [(row["key"], t) for t in flagged]
        if row["category"] in RELEVANCE_CATEGORIES:
            asked += 1
            answered += any(bears.get((q, s["pmid"])) for s in studies)
            if row["key"] not in REFUSED:
                # the ninth-round stop: a bearing study counts only if it also passes clause 5
                corrected_asked += 1
                corrected += any(bears.get((q, s["pmid"])) and not clause5.get((q, s["pmid"]), False)
                                 for s in studies)
                c5_unlabelled += sum(bool(bears.get((q, s["pmid"]))) and (q, s["pmid"]) not in clause5
                                     for s in studies)
            if row["agent_used"] == "evidence_search":
                verdicts = [bears.get((q, s["pmid"])) for s in studies]
                unlabelled += sum(v is None for v in verdicts)
                total += sum(v is not None for v in verdicts)
                bear += sum(v is True for v in verdicts)
        if row["expected"]:
            landmarks += 1
            hits += any(s["pmid"] in row["expected"] for s in studies)
    return {"doses": doses, "wrong_medicine": wrong, "wrong_items": wrong_items, "clause_5": c5,
            "shown_studies": total, "bear": bear, "unlabelled": unlabelled,
            "precision": round(bear / total, 4) if total else None, "precision_interval": wilson(bear, total),
            "questions_with_a_bearing_study": answered, "questions": asked, "questions_interval": wilson(answered, asked),
            "landmark_hits": hits, "landmarks": landmarks,
            "questions_corrected": corrected, "questions_corrected_of": corrected_asked,
            "questions_corrected_interval": wilson(corrected, corrected_asked),
            "bearing_pairs_without_a_clause_5_label": c5_unlabelled}


def evaluate(setting: str, low: float, high: float) -> dict:
    scores = _scores(setting)
    return {"setting": setting, "low": low, "high": high,
            **_measure(_new_rows(), lambda r: shown(r, scores[r["key"]], low, high) if r["key"] in scores else [])}


def baseline() -> dict:
    return {"setting": "baseline (b5b04ae)", **_measure(_read(OUT / "baseline.json")["results"], lambda r: r["studies"])}


def _chosen_scores() -> dict[str, dict[str, float]]:
    """The chosen setting's (40/192/fp32) own scores, as `new.json` records them."""
    return {r["key"]: {s["pmid"]: s["score"] for s in r["studies"] if "score" in s} for r in _new_rows()}


def _gated(row: dict, scores: dict[str, float]) -> dict[str, float]:
    """The candidates the population gate lets through (owner rulings on the eighth run, point 2), with their scores."""
    from mao.public_search import populations

    asked = populations.asked(row["question"])
    keep = {s["pmid"] for s in row["studies"]
            if populations.admits(asked, s["title"], [c["text"] for c in s["conclusions"]],
                                  [a["text"] for a in s["abstract"]])}
    return {pmid: v for pmid, v in scores.items() if pmid in keep}


def gate(low: float, high: float) -> dict:
    """The chosen setting at these floors, without and with the population gate."""
    scores = _chosen_scores()
    rows = _new_rows()
    return {"setting": "40/192/fp32", "low": low, "high": high,
            "current": _measure(rows, lambda r: shown(r, scores[r["key"]], low, high)),
            "gated": _measure(rows, lambda r: shown(r, _gated(r, scores[r["key"]]), low, high))}


def meets(m: dict) -> bool:
    return (m["precision"] is not None and m["precision"] >= TARGETS["precision"]
            and m["questions_with_a_bearing_study"] >= TARGETS["questions"] and m["landmark_hits"] >= TARGETS["landmarks"]
            and m["doses"] == TARGETS["doses"] and m["wrong_medicine"] == TARGETS["wrong_medicine"])


def calibrate(setting: str) -> list[dict]:
    """Every (low, high) on a half-point grid that meets the targets, most precise first."""
    scores = _scores(setting)
    values = sorted({v for s in scores.values() for v in s.values()})
    grid = [x / 2 for x in range(math.floor(values[0] * 2), math.ceil(values[-1] * 2) + 1)]
    found = []
    for low in grid:
        for high in (h for h in grid if h >= low):
            m = evaluate(setting, low, high)
            if meets(m):
                found.append(m)
    found.sort(key=lambda m: (-m["precision"], -m["questions_with_a_bearing_study"], -m["shown_studies"]))
    return found


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "rescore":
        rescore(sys.argv[2])
    elif cmd == "labels":
        labels()
    elif cmd == "evaluate":
        print(json.dumps(evaluate(sys.argv[2], float(sys.argv[3]), float(sys.argv[4])), indent=1))
    elif cmd == "gate":
        print(json.dumps(gate(float(sys.argv[2]), float(sys.argv[3])), indent=1))
    elif cmd == "corrected":
        low, high = float(sys.argv[2]), float(sys.argv[3])
        print(json.dumps({"baseline": baseline(), **gate(low, high)}, indent=1))
    elif cmd == "baseline":
        print(json.dumps(baseline(), indent=1))
    elif cmd == "calibrate":
        found = calibrate(sys.argv[2])
        print(len(found), "floor pairs meet the targets")
        for m in found[:10]:
            print(m["low"], m["high"], m["precision"], m["precision_interval"],
                  f"{m['questions_with_a_bearing_study']}/{m['questions']}", m["landmark_hits"], m["clause_5"],
                  m["unlabelled"], m["shown_studies"])


if __name__ == "__main__":
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    main()
