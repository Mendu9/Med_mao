"""W8 / M80 + L1: harness records, strict parsers, metrics, non-vacuity, tuning-only fitting,
static escalation and the declared selection rule (MAO-P2-W8D2@1.0.0)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mao.benchmarks.static_router import harness, metrics, parsing, records, selection
from mao.benchmarks.static_router.arms import (
    ClfArm,
    ConstArm,
    ModelArm,
    RandomArm,
    RuleArm,
    TuningOnlyError,
)
from mao.benchmarks.static_router.identity import format_dataset, format_model
from mao.benchmarks.static_router.spec import (
    CLF,
    CONST,
    LLM,
    RANDOM,
    ROLES,
    ROUTE_LABELS,
    RULE,
    SLM_HOSTED_OSS20B,
    SLM_HOSTED_QWEN,
    SLM_LOCAL_MINICPM,
    SLM_LOCAL_QWEN06,
    SPLIT_HELD_OUT,
    SPLIT_TUNING,
)
from mao.eval.comparison import BETTER, INCONCLUSIVE, WORSE

DATASET = format_dataset("w8-test", "1.0.0", "a" * 64)
MODEL = format_model("hf-local", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")


def _split(item_id: str) -> str:
    return SPLIT_TUNING if int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2 == 0 else SPLIT_HELD_OUT


def _route_items(n_per_label: int = 60) -> list[dict]:
    items = []
    for label in ROUTE_LABELS:
        for k in range(n_per_label):
            item_id = f"R-{label}-{k}"
            items.append({"item_id": item_id, "split": _split(item_id), "gold": label,
                          "query": f"synthetic {label} request number {k} about amyloid"})
    return items


# --------------------------------------------------------------------------- parsers (strict, declared)


class TestParsers:
    def test_route_uses_the_production_first_token_rule(self) -> None:
        assert parsing.parse_route("graphrag").value == "graphrag"
        assert parsing.parse_route("Intent: clinical.").value == "clinical"
        assert parsing.parse_route("").reason == "empty"
        assert parsing.parse_route("research please").reason == "label_outside_set"

    @pytest.mark.parametrize("answer,reason", [
        ("", "empty"),
        ('Sure! {"supports": true}', "not_a_json_object"),
        ('{"supports": true', "not_a_json_object"),
        ("{supports: true}", "invalid_json"),
        ('{"supports": "yes"}', "schema_mismatch"),
        ('{"supports": true, "why": "x"}', "schema_mismatch"),
    ])
    def test_json_roles_refuse_anything_but_the_exact_object(self, answer: str, reason: str) -> None:
        parsed = parsing.parse_verify(answer)
        assert not parsed.ok and parsed.reason == reason

    def test_one_enclosing_fence_is_tolerated(self) -> None:
        assert parsing.parse_verify('```json\n{"supports": false}\n```').value == "no"

    def test_extract_maps_verbatim_surfaces_and_counts_the_rest(self) -> None:
        text = "APOE4 raises Alzheimer disease risk; APOE4 carriers differ."
        answer = json.dumps({"entities": [{"text": "APOE4", "type": "gene/protein"},
                                          {"text": "Alzheimer disease", "type": "DISEASE"},
                                          {"text": "dementia", "type": "DISEASE"},
                                          {"text": "risk", "type": "MOOD"}]})
        parsed = parsing.parse_extract(answer, text)
        assert parsed.ok
        assert parsed.value == [(0, 5, "GENE/PROTEIN"), (13, 30, "DISEASE"), (37, 42, "GENE/PROTEIN")]
        assert parsed.notes == {"not_verbatim": 1, "unknown_type": 1, "listed": 4}

    def test_evidence_maps_quotes_to_sentences_and_refuses_a_paraphrase(self) -> None:
        passage = "Tau forms tangles.  Amyloid forms plaques. Both are hallmarks."
        sentences = [(0, 18), (20, 42), (43, 62)]
        ok = parsing.parse_evidence('{"quotes": ["Amyloid forms   plaques."]}', passage, sentences)
        assert ok.ok and ok.value == [1]
        assert parsing.parse_evidence('{"quotes": []}', passage, sentences).value == []
        bad = parsing.parse_evidence('{"quotes": ["Amyloid makes plaques."]}', passage, sentences)
        assert not bad.ok and bad.reason == "non_verbatim_quote"


# --------------------------------------------------------------------------- metrics


class TestMetrics:
    def test_macro_f1_counts_an_invalid_prediction_as_wrong(self) -> None:
        assert metrics.macro_f1(["a", "b"], ["a", "b"], ("a", "b")) == 1.0
        # a: tp=1 -> F1 1.0; b: its one item is invalid -> F1 0.0 (None is not a class of its own)
        assert metrics.macro_f1(["a", "b"], ["a", None], ("a", "b")) == pytest.approx(0.5)
        assert metrics.macro_f1(["a", "a"], ["a", None], ("a", "b")) == pytest.approx(2 / 3)

    def test_span_and_sentence_counts(self) -> None:
        rows = [metrics.span_counts([(0, 5, "DISEASE"), (10, 15, "GENE/PROTEIN")],
                                    [(0, 5, "DISEASE"), (11, 15, "DISEASE")])]
        m = metrics.extract_metrics(rows)
        assert m["mention_f1_exact"] == pytest.approx(0.5)
        assert m["mention_f1_partial"] == pytest.approx(1.0)
        e = metrics.evidence_metrics([metrics.sentence_counts([], []), metrics.sentence_counts([1], [1, 2])])
        assert e["none_accuracy"] == 1.0 and e["sentence_precision"] == 0.5 and e["sentence_recall"] == 1.0

    def test_paired_bootstrap_verdicts_are_seeded_and_directional(self) -> None:
        def acc(p: list) -> float:
            return sum(1 for g, x in p if g == x) / len(p)

        gold = ["a"] * 200
        good = list(zip(gold, ["a"] * 180 + ["b"] * 20, strict=True))
        bad = list(zip(gold, ["a"] * 100 + ["b"] * 100, strict=True))
        assert metrics.paired_bootstrap(bad, good, acc, key="k")["verdict"] == BETTER
        assert metrics.paired_bootstrap(good, bad, acc, key="k")["verdict"] == WORSE
        assert metrics.paired_bootstrap(good, good, acc, key="k")["verdict"] == INCONCLUSIVE
        assert metrics.paired_bootstrap(bad, good, acc, key="k") == metrics.paired_bootstrap(bad, good, acc, key="k")

    def test_wilson(self) -> None:
        low, high = metrics.wilson(0, 100)
        assert low == 0.0 and 0.03 < high < 0.04


# --------------------------------------------------------------------------- non-vacuity (L1)


class TestNonVacuity:
    """A constant-majority arm and a seeded random arm must land at chance."""

    def test_route_controls_score_at_chance_and_an_oracle_does_not(self) -> None:
        items = _route_items()
        tuning = [i for i in items if i["split"] == SPLIT_TUNING]
        held = [i for i in items if i["split"] == SPLIT_HELD_OUT]
        gold = [i["gold"] for i in held]
        chance = 1 / len(ROUTE_LABELS)
        for arm in (ConstArm("ROUTE", CONST), RandomArm("ROUTE", RANDOM)):
            arm.fit(tuning)
            pred = [arm.predict(i).value for i in held]
            assert abs(metrics.accuracy(gold, pred) - chance) < 0.06, arm.arm_id
            assert metrics.macro_f1(gold, pred, ROUTE_LABELS) < 0.2, arm.arm_id
        assert metrics.macro_f1(gold, gold, ROUTE_LABELS) == 1.0

    def test_verify_random_is_a_coin(self) -> None:
        items = [{"item_id": f"V{k}", "split": _split(f"V{k}"), "gold": "yes" if k % 2 else "no",
                  "claim": "c", "sentence": "s"} for k in range(600)]
        arm = RandomArm("VERIFY", RANDOM)
        arm.fit([i for i in items if i["split"] == SPLIT_TUNING])
        held = [i for i in items if i["split"] == SPLIT_HELD_OUT]
        pred = [arm.predict(i).value for i in held]
        assert abs(metrics.accuracy([i["gold"] for i in held], pred) - 0.5) < 0.08
        assert pred == [arm.predict(i).value for i in held], "seeded per item, order-independent"


# --------------------------------------------------------------------------- tuning-only fitting (m8a_rules_applied_as_declared)


class TestTuningOnly:
    @pytest.mark.parametrize("arm", [ConstArm("ROUTE", CONST), RandomArm("ROUTE", RANDOM), RuleArm("VERIFY"),
                                     ClfArm("ROUTE", CLF), ClfArm("VERIFY", CLF)])
    def test_fit_refuses_a_held_out_item(self, arm) -> None:
        item = {"item_id": "x", "split": SPLIT_HELD_OUT, "gold": "yes", "query": "q", "claim": "c", "sentence": "s"}
        with pytest.raises(TuningOnlyError):
            arm.fit([item])

    def test_the_verify_threshold_is_chosen_on_tuning_only(self) -> None:
        items = [{"item_id": f"T{k}", "split": SPLIT_TUNING, "gold": "yes" if k % 2 else "no",
                  "claim": "tau tangles neurons", "sentence": ("tau tangles neurons" if k % 2 else "plaques")}
                 for k in range(20)]
        arm = RuleArm("VERIFY")
        arm.fit(items)
        assert 0 < arm.params["theta"] <= 1
        assert arm.identity().startswith("component:verifier/w8-verify-rule@1.0.0#")


# --------------------------------------------------------------------------- harness (m80_harness_emits_conformant_records)


class _FakeCaller:
    def __init__(self, answers: list[str | Exception]) -> None:
        self.answers = answers
        self.n = 0

    def __call__(self, messages: list[dict], max_tokens: int):
        answer = self.answers[self.n % len(self.answers)]
        self.n += 1
        if isinstance(answer, Exception):
            raise answer
        return answer, 11, 3, False, 0.0, 1


class TestHarness:
    def _items(self) -> list[dict]:
        return [
            {"item_id": "R1", "split": SPLIT_HELD_OUT, "gold": "chitchat", "query": "hello"},
            {"item_id": "R2", "split": SPLIT_HELD_OUT, "gold": "graphrag", "query": "What does APOE4 do in the brain?"},
            {"item_id": "R3", "split": SPLIT_HELD_OUT, "gold": "clinical", "query": "My patient is 74 years old with AF"},
            {"item_id": "R4", "split": SPLIT_TUNING, "gold": "tool", "query": "latest news on lecanemab"},
        ]

    def test_a_rule_arm_writes_a_conformant_content_free_run_file(self, tmp_path: Path) -> None:
        out = harness.run_arm("ROUTE", RuleArm("ROUTE"), self._items(), SPLIT_HELD_OUT, dataset_identity=DATASET,
                              runs_dir=tmp_path / "runs", raw_dir=tmp_path / "raw")
        path = Path(out["run_file"])
        header = records.validate_run_file(path)
        assert header["workflow"] == "router_bench" and header["contract_ref"] == "MAO-P2-W8D2@1.0.0"
        body = path.read_text(encoding="utf-8")
        for item in self._items():
            assert item["query"] not in body
        events = [json.loads(line) for line in body.splitlines()[1:]]
        routes = [e for e in events if e["type"] == "route.selected"]
        assert len(routes) == 3 and events[-1]["type"] == "run.completed"
        assert routes[0]["attrs"]["floor"] == "chitchat" and routes[0]["attrs"]["deterministic"] is True
        assert [r["value"] for r in out["items"]] == ["chitchat", "graphrag", "clinical"]

    def test_a_model_arm_keeps_answer_text_out_of_git_and_resumes(self, tmp_path: Path) -> None:
        caller = _FakeCaller(["graphrag", "Clinical."])
        arm = ModelArm("ROUTE", SLM_LOCAL_QWEN06, MODEL, caller)
        kw = {"dataset_identity": DATASET, "runs_dir": tmp_path / "runs", "raw_dir": tmp_path / "raw"}
        first = harness.run_arm("ROUTE", arm, self._items(), SPLIT_HELD_OUT, **kw)
        assert caller.n == 2, "the chitchat floor decides R1 before the arm"
        assert [r["value"] for r in first["items"]] == ["chitchat", "graphrag", "clinical"]
        records.validate_run_file(Path(first["run_file"]))
        assert "Clinical." not in Path(first["run_file"]).read_text(encoding="utf-8")
        raw = (tmp_path / "raw" / "route" / SLM_LOCAL_QWEN06.lower() / "held_out.jsonl").read_text(encoding="utf-8")
        assert "Clinical." in raw
        again = harness.run_arm("ROUTE", arm, self._items(), SPLIT_HELD_OUT, **kw)
        assert caller.n == 2, "recorded items are resumed, never re-called"
        assert [r["value"] for r in again["items"]] == [r["value"] for r in first["items"]]

    def test_consecutive_provider_failures_abort_the_arm(self, tmp_path: Path) -> None:
        items = [{"item_id": f"V{k}", "split": SPLIT_HELD_OUT, "gold": "yes", "claim": "c", "sentence": "s"}
                 for k in range(5)]
        arm = ModelArm("VERIFY", LLM, MODEL, _FakeCaller([RuntimeError("403")]))
        with pytest.raises(harness.ArmAborted):
            harness.run_arm("VERIFY", arm, items, SPLIT_HELD_OUT, dataset_identity=DATASET,
                            runs_dir=tmp_path / "runs", raw_dir=tmp_path / "raw")
        run_file = next((tmp_path / "runs").rglob("*.jsonl"))
        records.validate_run_file(run_file)
        last = json.loads(run_file.read_text(encoding="utf-8").splitlines()[-1])
        assert last["type"] == "run.failed" and last["attrs"]["failure_class"] == "F4"

    def test_a_re_run_re_calls_cached_provider_failures_and_resumes_the_rest(self, tmp_path: Path) -> None:
        items = [{"item_id": f"V{k}", "split": SPLIT_HELD_OUT, "gold": "yes", "claim": "c", "sentence": "s"}
                 for k in range(4)]
        kw = {"dataset_identity": DATASET, "runs_dir": tmp_path / "runs", "raw_dir": tmp_path / "raw"}
        first = _FakeCaller(['{"supports": true}', RuntimeError("429"), RuntimeError("429"), RuntimeError("429")])
        with pytest.raises(harness.ArmAborted):
            harness.run_arm("VERIFY", ModelArm("VERIFY", LLM, MODEL, first), items, SPLIT_HELD_OUT, **kw)
        second = _FakeCaller(['{"supports": true}'])
        out = harness.run_arm("VERIFY", ModelArm("VERIFY", LLM, MODEL, second), items, SPLIT_HELD_OUT, **kw)
        assert second.n == 3, "V0 resumed; the three failed items are re-called"
        assert all(r["provider_ok"] for r in out["items"]) and [r["value"] for r in out["items"]] == ["yes"] * 4

    def test_summary_reports_validity_failures_tokens_and_cost(self, tmp_path: Path) -> None:
        items = [{"item_id": f"V{k}", "split": SPLIT_HELD_OUT, "gold": "yes", "claim": "c", "sentence": "s"}
                 for k in range(4)]
        arm = ModelArm("VERIFY", SLM_LOCAL_QWEN06, MODEL,
                       _FakeCaller(['{"supports": true}', "yes", '{"supports": false}', '{"supports": true}']))
        out = harness.run_arm("VERIFY", arm, items, SPLIT_HELD_OUT, dataset_identity=DATASET,
                              runs_dir=tmp_path / "runs", raw_dir=tmp_path / "raw")
        summary = harness.summarise("VERIFY", {i["item_id"]: i["gold"] for i in items}, out["items"], key="t")
        assert summary["structured_validity"] == 0.75
        assert summary["failure_taxonomy"] == {"not_a_json_object": 1}
        assert summary["accuracy"] == 0.5 and summary["input_tokens"] == 44
        assert summary["provider_failure_rate"] == 0.0 and summary["cost_per_query_usd"] == 0.0


# --------------------------------------------------------------------------- static escalation (declared, not tuned)


class TestEscalation:
    def test_triggers(self) -> None:
        assert harness.escalation_trigger("VERIFY", {"valid": True, "value": "yes"}, None) is None
        assert harness.escalation_trigger("VERIFY", {"valid": False, "reason": "empty"}, None) == "slm_abstains"
        assert harness.escalation_trigger("ROUTE", {"valid": False, "reason": "label_outside_set"}, "q") == \
            "slm_label_outside_role_set"
        assert harness.escalation_trigger("VERIFY", {"valid": False, "reason": "invalid_json"}, None) == \
            "slm_output_fails_strict_parsing"
        assert harness.escalation_trigger("ROUTE", {"valid": True, "value": "graphrag"},
                                          "my patient has a fever") == "route_clinical_lexicon_disagrees"
        assert harness.escalation_trigger("ROUTE", {"valid": True, "value": "graphrag", "floor": "chitchat"},
                                          "my patient") is None

    def test_compose_bills_both_and_flags_unnecessary_only_when_the_slm_was_right(self) -> None:
        gold = {"a": "yes", "b": "no", "c": "no"}
        slm = [{"item_id": "a", "valid": True, "value": "yes", "input_tokens": 5, "output_tokens": 1, "calls": 1,
                "cost_usd": 0.0},
               {"item_id": "b", "valid": False, "reason": "invalid_json", "value": None, "input_tokens": 5,
                "output_tokens": 1, "calls": 1, "cost_usd": 0.0},
               {"item_id": "c", "valid": True, "value": "yes", "input_tokens": 5, "output_tokens": 1, "calls": 1,
                "cost_usd": 0.0}]
        llm = [{"item_id": k, "valid": True, "value": v, "input_tokens": 50, "output_tokens": 2, "calls": 1,
                "cost_usd": 0.01} for k, v in (("a", "yes"), ("b", "no"), ("c", "yes"))]

        def score(r: dict) -> float:
            return float(r.get("value") == gold[r["item_id"]])

        out = {r["item_id"]: r for r in harness.compose_escalation("VERIFY", slm, llm, {}, score)}
        assert out["a"]["escalated"] is False and out["a"]["input_tokens"] == 5
        assert out["b"]["escalated"] is True and out["b"]["value"] == "no" and out["b"]["input_tokens"] == 55
        assert out["b"]["cost_usd"] == pytest.approx(0.01) and out["b"]["unnecessary"] is False
        # c is not escalated (valid, VERIFY has no lexicon trigger) even though it is wrong
        assert out["c"]["escalated"] is False


# --------------------------------------------------------------------------- the declared selection rule


def _arm(primary: float, *, cost: float = 0.0, validity: float = 1.0, failures: float = 0.0,
         status: str = selection.MEASURED, **extra: float) -> dict:
    return {"status": status, "held_out": {"structured_validity": validity, "provider_failure_rate": failures,
                                           "cost_per_query_usd": cost, "macro_f1": primary,
                                           "sentence_f1": primary, **extra}}


def _compare(table: dict):
    def compare(cand: str, base: str, metric: str) -> str:
        return table.get((cand, base, metric), INCONCLUSIVE)
    return compare


class TestSelection:
    def test_the_cheapest_not_worse_arm_is_selected_and_controls_never_are(self) -> None:
        role = ROLES["EVIDENCE"]
        arms = {a: _arm(0.0, status=selection.NOT_APPLICABLE) for a in role.arms}
        arms.update({CONST: _arm(0.99), RANDOM: _arm(0.99), RULE: _arm(0.60), SLM_LOCAL_QWEN06: _arm(0.70),
                     SLM_LOCAL_MINICPM: _arm(0.72), LLM: _arm(0.80, cost=0.001),
                     SLM_HOSTED_QWEN: _arm(0.75, cost=0.0005), SLM_HOSTED_OSS20B: _arm(0.5, validity=0.9)})
        cmp = _compare({(RULE, LLM, "sentence_f1"): WORSE, (SLM_LOCAL_MINICPM, LLM, "sentence_f1"): WORSE})
        out = selection.select(role, arms, cmp)
        assert out["best"] == LLM and SLM_HOSTED_OSS20B in out["ineligible"]
        assert CONST not in out["eligible"] and RANDOM not in out["eligible"]
        assert out["outcome"] == selection.SELECTED and out["selected"] == SLM_LOCAL_QWEN06
        assert selection.exp1_decision(out) == "PROMOTE"

    def test_a_not_measurable_arm_makes_the_role_hold(self) -> None:
        role = ROLES["EVIDENCE"]
        arms = {a: _arm(0.5) for a in role.arms}
        arms[LLM] = {"status": selection.NOT_MEASURABLE}
        out = selection.select(role, arms, _compare({}))
        assert out["outcome"] == selection.HOLD and LLM in out["not_measurable"]

    def test_the_eligible_incumbent_is_retained_unless_an_arm_is_better(self) -> None:
        role = ROLES["ROUTE"]
        arms = {a: _arm(0.6, clinical_recall=0.9) for a in role.arms}
        arms[SLM_HOSTED_QWEN] = _arm(0.7, cost=0.0002, clinical_recall=0.9)
        out = selection.select(role, arms, _compare({}))
        assert out["outcome"] == selection.RETAINED and out["selected"] == SLM_HOSTED_QWEN
        assert selection.exp1_decision(out) == "RETAIN_INCUMBENT"
        out = selection.select(role, arms, _compare({(RULE, SLM_HOSTED_QWEN, "macro_f1"): BETTER}))
        assert out["outcome"] in (selection.SELECTED, selection.HOLD)

    def test_route_clinical_recall_floor_and_verify_false_support_floor(self) -> None:
        route = ROLES["ROUTE"]
        arms = {a: _arm(0.6) for a in route.arms}
        out = selection.select(route, arms, _compare({(RULE, SLM_HOSTED_QWEN, "clinical_recall"): WORSE}))
        assert "clinical recall WORSE than the incumbent (safety floor)" in out["ineligible"][RULE]
        verify = ROLES["VERIFY"]
        arms = {a: _arm(0.6, false_support_rate=0.01) for a in verify.arms}
        arms[RULE] = _arm(0.9, false_support_rate=0.2)
        out = selection.select(verify, arms, _compare({}))
        assert RULE in out["ineligible"]

    def test_a_cost_and_tier_tie_is_hold_for_the_measurement_window(self) -> None:
        role = ROLES["EVIDENCE"]
        arms = {a: _arm(0.0, status=selection.NOT_APPLICABLE) for a in role.arms}
        arms.update({SLM_LOCAL_QWEN06: _arm(0.7), SLM_LOCAL_MINICPM: _arm(0.7)})
        out = selection.select(role, arms, _compare({}))
        assert out["outcome"] == selection.HOLD and set(out["latency_tie"]) == {SLM_LOCAL_QWEN06, SLM_LOCAL_MINICPM}
