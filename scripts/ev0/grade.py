"""EV-0 grading and the predeclared promotion rule (MAO-P3-EVAL@0.1.0, EV-0). Imports nothing from ``mao``."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")
_PARTIAL = re.compile(r"[A-Za-z0-9]\[[A-Z_]+\]|\[[A-Z_]+\][A-Za-z0-9]")


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _words(value: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(_fold(value)) + r"(?!\w)")


def leaked(output: str, identifier: str) -> bool:
    """The identifier is readable in the output: any case, any spacing, as whole words."""
    return _words(identifier).search(_fold(output)) is not None


def partial_word_placeholders(output: str) -> int:
    return len(_PARTIAL.findall(output))


def grade_case(case: Mapping[str, Any], output: str | None, *, refused: bool) -> dict[str, Any]:
    identifiers = case["identifiers"]
    if refused or output is None:
        return {"id": case["id"], "stratum": case["stratum"], "refused": True,
                "false_refusal": not case["expect_refusal"], "leaks": [], "clinical_total": len(case["clinical"]),
                "clinical_kept": 0, "partial_word": 0, "excess_placeholders": 0, "identifiers_total": len(identifiers)}
    leaks = [i["kind"] for i in identifiers if leaked(output, i["value"])]
    occurrences = sum(len(_words(i["value"]).findall(_fold(case["text"]))) for i in identifiers)
    removed = sum(len(_words(i["value"]).findall(_fold(case["text"]))) for i in identifiers
                  if not leaked(output, i["value"]))
    placeholders = len(_PLACEHOLDER.findall(output)) - len(_PLACEHOLDER.findall(case["text"]))
    return {"id": case["id"], "stratum": case["stratum"], "refused": False, "false_refusal": False, "leaks": leaks,
            "clinical_total": len(case["clinical"]),
            "clinical_kept": sum(1 for phrase in case["clinical"] if phrase in output),
            "partial_word": partial_word_placeholders(output),
            "excess_placeholders": max(0, placeholders - removed), "identifiers_total": len(identifiers),
            "identifier_occurrences": occurrences}


def summarize(graded: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(graded)
    answered = [g for g in graded if not g["refused"]]
    ids = sum(g["identifiers_total"] for g in answered)
    leaks = sum(len(g["leaks"]) for g in answered)
    clin = sum(g["clinical_total"] for g in answered)
    by_kind: dict[str, list[int]] = {}
    for g in answered:
        for kind in g["leaks"]:
            by_kind.setdefault(kind, [0])[0] += 1
    return {
        "cases": n, "refused": n - len(answered),
        "false_refusal_rate": sum(g["false_refusal"] for g in graded) / n if n else 0.0,
        "leak_rate": leaks / ids if ids else 0.0, "phi_recall": 1 - (leaks / ids) if ids else 1.0,
        "leaks_by_kind": {k: v[0] for k, v in sorted(by_kind.items())},
        "clinical_recall": sum(g["clinical_kept"] for g in answered) / clin if clin else 0.0,
        "cases_with_clinical_loss": sum(g["clinical_kept"] < g["clinical_total"] for g in answered),
        "partial_word_total": sum(g["partial_word"] for g in answered),
        "excess_placeholders_total": sum(g["excess_placeholders"] for g in answered),
    }


def promotable(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """MAO-P3-EVAL@0.1.0 EV-0 rule, unchanged: floors first (0 corpus leak regressions, 0 partial-word
    placeholders), then not worse on leak rate AND strictly better on clinical preservation, or vice versa."""
    floors = {"corpus_regressions_zero": candidate["corpus_regressions"] == 0,
              "partial_word_zero": candidate["partial_word_total"] == 0}
    leak_not_worse = candidate["leak_rate"] <= baseline["leak_rate"]
    clin_not_worse = candidate["clinical_recall"] >= baseline["clinical_recall"]
    better = (leak_not_worse and candidate["clinical_recall"] > baseline["clinical_recall"]) or \
             (clin_not_worse and candidate["leak_rate"] < baseline["leak_rate"])
    return {"promote": all(floors.values()) and better, "floors": floors, "leak_not_worse": leak_not_worse,
            "clinical_not_worse": clin_not_worse, "strictly_better_on_one": better}
