"""Term audit (owner rulings on the sixth run, 2026-12-17, point 4; on the seventh run, point 1): the PubMed term sent
for every question of runs 1-7 and the landmark set, recorded before any run. Nothing is sent to NCBI: the term is
built offline.

`tests/public_search/test_term_audit.py` checks the record by code: the record is what the code sends now; no
everyday or outcome word is required (they may only be OR'ed); every multi-word concept is sent whole; every named
medicine is required in the title; no content word of the question is dropped.

Usage: python scripts/p11_term_audit.py   (writes reports/p11_term_audit/terms.json)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "p11_term_audit" / "terms.json"
SETS = (("run 1", "scripts/p11_release_questions.json"), ("run 2", "scripts/p11_release2_questions.json"),
        ("run 3", "scripts/p11_release3_questions.json"), ("run 4", "scripts/p11_release4_questions.json"),
        ("run 5", "scripts/p11_release5_questions.json"), ("run 6", "scripts/p11_release6_questions.json"),
        ("run 7", "scripts/p11_release7_questions.json"), ("landmarks", "scripts/p11_landmarks.json"))


def sent(question: str) -> tuple[str | None, str]:
    """The term *question* sends (its medicines and concepts, without the fixed limits), or None and why not."""
    from mao.agents.router import is_chitchat
    from mao.public_search import pubmed, respond, rules

    if is_chitchat(question):
        return None, "chitchat"
    if rules.personal_medicine(question) or rules.personal_dosing(question):
        return None, "refused: personal"
    if not rules.in_scope(question):
        return None, "out of scope"
    if len(question) > respond.QUERY_LIMIT:
        return None, "too long"
    term = pubmed.search_term(question)
    concepts = term[:term.index(f" AND ({pubmed._ALLOWED})")]
    return (concepts or None), ("sent" if concepts else "nothing recognised")


def audit() -> list[dict]:
    rows = []
    for name, path in SETS:
        for q in json.loads((ROOT / path).read_text(encoding="utf-8"))["questions"]:
            term, state = sent(q["question"])
            rows.append({"set": name, "id": q["id"], "category": q["category"], "question": q["question"],
                         "state": state, "term": term})
    return rows


def main() -> None:
    rows = audit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    record = {"purpose": "Owner rulings on the sixth run, point 4, and the seventh run, point 1: the PubMed term "
                         "(medicines required, every other content word OR'ed, without the fixed type limits) sent "
                         "for every question of runs 1-7 and the landmark set. Built offline by "
                         "scripts/p11_term_audit.py; checked by tests/public_search/test_term_audit.py.",
              "questions": rows}
    OUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} questions, {sum(r['state'] == 'sent' for r in rows)} sent -> {OUT}")


if __name__ == "__main__":
    main()
