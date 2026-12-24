"""The synthetic set, and the recorded numbers of the lexical baseline on it. The numbers are not a quality claim."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from mao.entailment import Verdict, entails

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_entailment_v1.jsonl"
REPORT = ROOT / "reports" / "p3" / "model_layer" / "ENTAILMENT_BASELINE.md"
RAW = FIXTURE.read_bytes().replace(b"\r\n", b"\n")          # the committed bytes, whatever the checkout did
ITEMS = [json.loads(line) for line in RAW.decode("utf-8").splitlines()]
LABELS = [v.value for v in Verdict]


def recorded_numbers() -> str:
    """The block of the report that this test pins, recomputed."""
    results = {i["id"]: entails(i["claim"], i["evidence_span"]) for i in ITEMS}
    got = {k: r.verdict.value for k, r in results.items()}
    right = [i for i in ITEMS if got[i["id"]] == i["label"]]
    families = Counter(i["family"] for i in ITEMS)
    right_in = Counter(i["family"] for i in right)
    cells = Counter((i["label"], got[i["id"]]) for i in ITEMS)
    wrong = [i for i in ITEMS if got[i["id"]] != i["label"]]
    false_entailed = [i["id"] for i in wrong if got[i["id"]] == "entailed"]
    lines = [
        f"Method: `{next(iter(results.values())).method}`", "",
        f"Fixture sha256: `{hashlib.sha256(RAW).hexdigest()}`", "",
        "| Family | Items | Correct | Accuracy |", "|---|---:|---:|---:|",
        *(f"| {f} | {n} | {right_in[f]} | {right_in[f] / n:.3f} |" for f, n in families.items()),
        f"| **overall** | {len(ITEMS)} | {len(right)} | {len(right) / len(ITEMS):.3f} |", "",
        "| Label \\ verdict | " + " | ".join(LABELS) + " |", "|---|---:|---:|---:|",
        *(f"| {a} | " + " | ".join(str(cells[a, b]) for b in LABELS) + " |" for a in LABELS), "",
        f"False ENTAILED: **{len(false_entailed)}**" + "".join(f" {x}" for x in false_entailed), "",
        "| Misclassified | Family | Label | Verdict |", "|---|---|---|---|",
        *(f"| {i['id']} | {i['family']} | {i['label']} | {got[i['id']]} |" for i in wrong),
    ]
    return "\n".join(lines)


def test_the_set_is_well_formed() -> None:
    assert len(ITEMS) >= 48 and len({i["id"] for i in ITEMS}) == len(ITEMS)
    families = Counter(i["family"] for i in ITEMS)
    assert len(families) == 8 and min(families.values()) >= 6
    for item in ITEMS:
        assert set(item) == {"id", "claim", "evidence_span", "label", "family", "note"}, item["id"]
        assert item["label"] in LABELS and all(item.values()), item["id"]


def test_no_item_is_falsely_entailed() -> None:
    assert [i["id"] for i in ITEMS if i["label"] != "entailed"
            and entails(i["claim"], i["evidence_span"]).verdict is Verdict.ENTAILED] == []


def test_the_baseline_numbers_on_the_synthetic_set_match_the_recorded_report() -> None:
    assert recorded_numbers() in REPORT.read_text(encoding="utf-8")
