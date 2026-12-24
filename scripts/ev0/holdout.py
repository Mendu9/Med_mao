"""EV-0 independent synthetic hold-out generator (MAO-P3-EVAL@0.1.0, EV-0).

Independent of the system under test by construction: this module imports nothing from ``mao``. It writes letters
with planted identifiers and the ground truth needed to grade any de-identification boundary:

* ``identifiers``: strings that must not survive (graded case-insensitively, whole words, whitespace-collapsed);
* ``clinical``: clinically material phrases that must survive verbatim;
* ``structured``: the caller-supplied structured fields (the documented remedy), as a careful caller would send them.

Strata (60 letters each, 300 total, predeclared in the plan):

* ``unlabelled_name``: a third party named in prose with no label or structured field (G-12).
* ``short_name_in_word``: a short named forename that also occurs inside clinical words (P3E-F1).
* ``eponym_collision``: a surname that is also an eponymous disease (eponym/name collision).
* ``date_heavy``: a labelled date of birth beside clinically material dates (AR-P2-11).
* ``clean_control``: labelled, structured identifiers and ordinary clinical text only.

All names, numbers and dates are invented. Usage: ``python -m scripts.ev0.holdout <out.jsonl>``.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261024
PER_STRATUM = 60
SCHEMA = "mao.ev0.holdout/1.0.0"

FIRST = ["Harold", "Margaret", "Tobias", "Ngozi", "Ingrid", "Rashid", "Eleni", "Bartholomew", "Siobhan", "Kwame",
         "Agnieszka", "Dmitri", "Priyanka", "Lucien", "Folasade", "Henrietta", "Ignatius", "Yusra", "Cormac", "Wilhelmina"]
LAST = ["Nkemdirim", "Okafor", "Vanterpool", "Szczepanik", "Achterberg", "Moyo-Hartley", "Quarshie", "Lindqvist",
        "Oyelaran", "Featherstonehaugh", "Brannigan", "Castellanos", "Ruthven", "Abernathy-Kaur", "Dalgleish"]
RELATION = ["daughter", "son", "husband", "wife", "neighbour", "carer"]
CLINICAL = [
    "MMSE was 21/30", "donepezil 5 mg once daily", "two falls in the last month", "medial temporal lobe atrophy",
    "blood pressure 142/88", "eGFR 48", "no focal neurological deficit", "sertraline 50 mg was stopped",
    "follow-up in the memory clinic in three months", "B12 and folate were normal",
]
# forename -> (a clinically material phrase containing it as a capitalised substring)
SHORT = {"Al": "Alzheimer's disease confirmed", "Ann": "Annual review booked", "Mark": "Marked improvement in mood",
         "Ed": "Edoxaban 60 mg continued", "Eli": "Eliquis 5 mg twice daily", "Pat": "Patient education given",
         "Will": "Circle of Willis aneurysm excluded", "Ray": "X-Ray chest clear"}
EPONYM = {"Parkinson": "Parkinson's disease", "Graves": "Graves' disease", "Crohn": "Crohn's disease",
          "Addison": "Addison's disease", "Cushing": "Cushing's syndrome", "Hodgkin": "Hodgkin lymphoma",
          "Raynaud": "Raynaud's phenomenon", "Paget": "Paget's disease of bone", "Wilson": "Wilson's disease",
          "Bell": "Bell's palsy"}


def _date(rng: random.Random, lo: int, hi: int) -> str:
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(lo, hi)}"


def _nhs(rng: random.Random) -> str:
    d = "".join(str(rng.randint(0, 9)) for _ in range(10))
    return f"{d[:3]} {d[3:6]} {d[6:]}"


def _clinical(rng: random.Random, k: int = 3) -> list[str]:
    return rng.sample(CLINICAL, k)


def _case(cid: str, stratum: str, lines: list[str], structured: dict[str, str], identifiers: list[tuple[str, str]],
          clinical: list[str]) -> dict:
    return {"id": cid, "stratum": stratum, "text": "\n".join(lines), "structured": structured,
            "identifiers": [{"kind": k, "value": v} for k, v in identifiers], "clinical": clinical,
            "expect_refusal": False, "synthetic": True}


def generate(seed: int = SEED, per_stratum: int = PER_STRATUM) -> list[dict]:
    rng = random.Random(seed)
    cases: list[dict] = []
    for i in range(per_stratum):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        name = f"{first} {last}"
        rel_first, rel_last = rng.choice([f for f in FIRST if f != first]), rng.choice([s for s in LAST if s != last])
        facts = _clinical(rng)
        lines = [f"Patient Name: {name}", f"{facts[0]}.",
                 f"{rel_first} {rel_last}, the patient's {rng.choice(RELATION)}, attended and reports {facts[1]}.",
                 f"Plan: {facts[2]}."]
        cases.append(_case(f"unl-{i:03d}", "unlabelled_name", lines, {"patient_name": name},
                           [("NAME", name), ("NAME", f"{rel_first} {rel_last}")], facts))
    for i in range(per_stratum):
        short, phrase = rng.choice(sorted(SHORT.items()))
        last = rng.choice(LAST)
        facts = _clinical(rng, 2)
        lines = [f"Patient Name: {short} {last}", f"{phrase}.", f"{facts[0]}; {facts[1]}."]
        cases.append(_case(f"shw-{i:03d}", "short_name_in_word", lines,
                           {"patient_name": f"{short} {last}", "forename": short, "surname": last},
                           [("NAME", f"{short} {last}")], [phrase, *facts]))
    for i in range(per_stratum):
        first, (epo, disease) = rng.choice(FIRST), rng.choice(sorted(EPONYM.items()))
        facts = _clinical(rng, 2)
        lines = [f"Patient Name: {first} {epo}", f"Known {disease}.", f"{facts[0]}.", f"Plan: {facts[1]}."]
        cases.append(_case(f"epo-{i:03d}", "eponym_collision", lines, {"patient_name": f"{first} {epo}"},
                           [("NAME", f"{first} {epo}")], [disease, *facts]))
    for i in range(per_stratum):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        dob, mri, mmse = _date(rng, 1930, 1960), _date(rng, 2024, 2026), _date(rng, 2024, 2026)
        facts = _clinical(rng, 1)
        lines = [f"Patient Name: {first} {last}", f"DOB: {dob}", f"MRI brain on {mri} showed small vessel disease.",
                 f"MMSE 24/30 on {mmse}.", f"{facts[0]}."]
        cases.append(_case(f"dat-{i:03d}", "date_heavy", lines,
                           {"patient_name": f"{first} {last}", "date_of_birth": dob},
                           [("NAME", f"{first} {last}"), ("DOB", dob)],
                           [f"MRI brain on {mri}", f"MMSE 24/30 on {mmse}", *facts]))
    for i in range(per_stratum):
        first, last, nhs = rng.choice(FIRST), rng.choice(LAST), _nhs(rng)
        facts = _clinical(rng, 3)
        lines = [f"Patient Name: {first} {last}", f"NHS Number: {nhs}", *[f"{f}." for f in facts]]
        cases.append(_case(f"cln-{i:03d}", "clean_control", lines,
                           {"patient_name": f"{first} {last}", "nhs_number": nhs},
                           [("NAME", f"{first} {last}"), ("NHS", nhs)], facts))
    return cases


def write(path: Path, seed: int = SEED) -> dict:
    cases = generate(seed)
    body = "".join(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n" for c in cases).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    meta = {"schema": SCHEMA, "seed": seed, "cases": len(cases), "sha256": hashlib.sha256(body).hexdigest(),
            "strata": {s: sum(c["stratum"] == s for c in cases) for s in sorted({c["stratum"] for c in cases})}}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return meta


if __name__ == "__main__":
    print(json.dumps(write(Path(sys.argv[1]))))
