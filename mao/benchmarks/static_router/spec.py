"""The W8 benchmark, DECLARED before measurement (MAO-P2-W8D2@1.0.0, resolution roles/arms/selection).

Everything a result could be tuned against is fixed here and committed at M80,
before any gold set is frozen or any arm is scored: the roles and their label
sets, which arms run on which role and split, the parsers' strictness, token
budgets, call ceilings, the metrics, the incumbent per role and the selection
rule. ``selection_rule_declared_at`` in every EXP-1 record is the git commit
that introduced this file.
"""
from __future__ import annotations

from dataclasses import dataclass

from mao.core.state import ALL_INTENTS
from mao.providers.registry import ModelRole
from mao.trust.egress.policy import EgressPurpose

SPEC_VERSION = "mao.w8.spec/1.0.0"
CONTRACT_REF = "MAO-P2-W8D2@1.0.0"
SEED = 20260927
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE = 0.95

SPLIT_TUNING = "tuning"
SPLIT_HELD_OUT = "held_out"
SPLIT_RULE = "sha256(item_id) parity: even -> tuning, odd -> held_out"

# --------------------------------------------------------------------------- arms

CONST = "CONST"            # non-vacuity: constant-majority (majority taken on tuning)
RANDOM = "RANDOM"          # non-vacuity: seeded random
RULE = "RULE"
CLF = "CLF"
SLM_LOCAL_MINICPM = "SLM_LOCAL_MINICPM"
SLM_LOCAL_QWEN06 = "SLM_LOCAL_QWEN06"
SLM_HOSTED_QWEN = "SLM_HOSTED_QWEN"      # the incumbent fast binding (ROUTER_FAST / EXTRACTION_FAST)
SLM_HOSTED_OSS20B = "SLM_HOSTED_OSS20B"  # added at M80 (control-plane permission), non-bound
LLM = "LLM"
ESCALATE_LOCAL = "ESCALATE_LOCAL"        # best SLM_LOCAL (chosen on tuning) -> LLM
ESCALATE_HOSTED = "ESCALATE_HOSTED"      # SLM_HOSTED_QWEN -> LLM

CONTROL_ARMS = (CONST, RANDOM)
LOCAL_ARMS = (SLM_LOCAL_MINICPM, SLM_LOCAL_QWEN06)
HOSTED_ARMS = (SLM_HOSTED_QWEN, SLM_HOSTED_OSS20B, LLM)
ESCALATE_ARMS = (ESCALATE_LOCAL, ESCALATE_HOSTED)
SLM_ARMS = (*LOCAL_ARMS, SLM_HOSTED_QWEN, SLM_HOSTED_OSS20B)

#: Tie-break tier (selection rule): deterministic < learned < local < hosted.
TIER = {
    RULE: 0, CONST: 0, RANDOM: 0,
    CLF: 1,
    SLM_LOCAL_MINICPM: 2, SLM_LOCAL_QWEN06: 2,
    ESCALATE_LOCAL: 3, SLM_HOSTED_QWEN: 3, SLM_HOSTED_OSS20B: 3, ESCALATE_HOSTED: 3, LLM: 3,
}

ARM_MODEL = {
    SLM_LOCAL_MINICPM: "openbmb/MiniCPM5-1B",
    SLM_LOCAL_QWEN06: "Qwen/Qwen3-0.6B",
    SLM_HOSTED_QWEN: "qwen/qwen3.8-27b",
    SLM_HOSTED_OSS20B: "openai/gpt-oss-20b",
    LLM: "openai/gpt-oss-120b",
}

#: Splits each arm class is scored on. Hosted arms (and escalation, which
#: composes a hosted arm) run on held_out only: selection is decided on
#: held_out, and the hosted token quota is shared and finite. Local SLMs also
#: run on tuning, where ESCALATE_LOCAL's SLM is chosen. Deterministic and
#: learned arms run on both (they are fitted on tuning).
ARM_SPLITS = {
    CONST: (SPLIT_TUNING, SPLIT_HELD_OUT), RANDOM: (SPLIT_TUNING, SPLIT_HELD_OUT),
    RULE: (SPLIT_TUNING, SPLIT_HELD_OUT), CLF: (SPLIT_TUNING, SPLIT_HELD_OUT),
    SLM_LOCAL_MINICPM: (SPLIT_TUNING, SPLIT_HELD_OUT), SLM_LOCAL_QWEN06: (SPLIT_TUNING, SPLIT_HELD_OUT),
    SLM_HOSTED_QWEN: (SPLIT_HELD_OUT,), SLM_HOSTED_OSS20B: (SPLIT_HELD_OUT,), LLM: (SPLIT_HELD_OUT,),
    ESCALATE_LOCAL: (SPLIT_HELD_OUT,), ESCALATE_HOSTED: (SPLIT_HELD_OUT,),
}

#: Local SLMs are slow on this host (6-core CPU, fp32; an M80 feasibility smoke
#: test on a CPU contended by other waves - a planning note, NOT a latency
#: measurement; latency is owned by the Join measurement window, S1). On
#: TUNING they therefore run on a fixed
#: subsample - the first N tuning items in sha256(item_id) order - which is
#: used ONLY to choose ESCALATE_LOCAL's SLM per role (higher primary metric;
#: tie -> the smaller model). Held-out is always complete.
LOCAL_TUNING_SUBSAMPLE = {"ROUTE": 40, "REWRITE": 34, "EXTRACT": 15, "EVIDENCE": 40, "VERIFY": 40}
LOCAL_TORCH_THREADS = 6
LOCAL_DTYPE = "float32"

# --------------------------------------------------------------------------- roles


@dataclass(frozen=True)
class RoleSpec:
    name: str
    purpose: EgressPurpose
    model_role: ModelRole           # the role the benchmark registry binds a hosted candidate to
    prompt: str                     # w8.* prompt name
    max_tokens: int                 # ANSWER budget; the gateway adds the record's reasoning overhead
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    arms: tuple[str, ...]
    not_applicable: tuple[str, ...]
    incumbent: str | None           # arm id, or None when production has no incumbent for this role
    gold: str


ROUTE_LABELS: tuple[str, ...] = tuple(ALL_INTENTS)
EXTRACT_TYPES: tuple[str, ...] = ("DISEASE", "CHEMICAL/DRUG", "GENE/PROTEIN", "PHENOTYPE", "PATHWAY/BIOLOGICAL_PROCESS")

_MODEL_ARMS = (*LOCAL_ARMS, *HOSTED_ARMS, *ESCALATE_ARMS)

ROLES: dict[str, RoleSpec] = {
    "ROUTE": RoleSpec(
        name="ROUTE", purpose=EgressPurpose.ROUTING, model_role=ModelRole.ROUTER_FAST,
        prompt="w8.route.classify", max_tokens=64,
        primary_metric="macro_f1", secondary_metrics=("accuracy", "clinical_recall"),
        arms=(*CONTROL_ARMS, RULE, CLF, *_MODEL_ARMS), not_applicable=(),
        incumbent=SLM_HOSTED_QWEN,
        gold="reports/w8/gold/route.json (independent agents; see construction record)",
    ),
    "REWRITE": RoleSpec(
        name="REWRITE", purpose=EgressPurpose.EXTRACTION, model_role=ModelRole.EXTRACTION_FAST,
        prompt="w8.rewrite.query", max_tokens=128,
        primary_metric="hop_recall_at_10", secondary_metrics=("ndcg_at_10", "hop_recall_at_5", "multihop_success_at_10"),
        arms=(*CONTROL_ARMS, RULE, *_MODEL_ARMS), not_applicable=(CLF,),
        incumbent=RULE,  # identity rewrite == production (no rewrite); ontology expansion stays in every arm
        gold="reports/w7s1/evalset/evalset.json (435b668f...), answerable questions; downstream-only",
    ),
    "EXTRACT": RoleSpec(
        name="EXTRACT", purpose=EgressPurpose.EXTRACTION, model_role=ModelRole.EXTRACTION_FAST,
        prompt="w8.extract.entities", max_tokens=1024,
        primary_metric="mention_f1_exact", secondary_metrics=("mention_f1_partial", "mention_f1_typed_exact"),
        arms=(*CONTROL_ARMS, RULE, CLF, *_MODEL_ARMS), not_applicable=(),
        incumbent=None,  # no production entity-extraction call site
        gold="reports/w7s1/evalset/ner_sample.json + drafts/ner_N1.jsonl (60 passages)",
    ),
    "EVIDENCE": RoleSpec(
        name="EVIDENCE", purpose=EgressPurpose.EXTRACTION, model_role=ModelRole.EXTRACTION_FAST,
        prompt="w8.evidence.quotes", max_tokens=512,
        primary_metric="sentence_f1", secondary_metrics=("none_accuracy", "verbatim_validity"),
        arms=(*CONTROL_ARMS, RULE, *_MODEL_ARMS), not_applicable=(CLF,),
        incumbent=None,  # no production evidence-extraction call site
        gold="reports/w8/gold/evidence.json (derived mechanically from W7-S1 gold + judgments)",
    ),
    "VERIFY": RoleSpec(
        name="VERIFY", purpose=EgressPurpose.SAFETY_VERIFICATION, model_role=ModelRole.EXTRACTION_FAST,
        prompt="w8.verify.support", max_tokens=32,
        primary_metric="macro_f1", secondary_metrics=("accuracy", "false_support_rate"),
        arms=(*CONTROL_ARMS, RULE, CLF, *_MODEL_ARMS), not_applicable=(),
        incumbent=None,  # contract: incumbent-free bound
        gold="reports/w8/gold/verify.json (derived mechanically from W7-S1 gold + judgments)",
    ),
}

# --------------------------------------------------------------------------- escalation (declared, not tuned)

ESCALATION_TRIGGERS = (
    "slm_output_fails_strict_parsing",
    "slm_label_outside_role_set",
    "slm_abstains (empty answer)",
    "ROUTE only: slm predicts a non-clinical intent while the RULE arm's clinical lexicon fires",
)

# --------------------------------------------------------------------------- selection (declared before measurement)

ELIGIBILITY = {"structured_validity_min": 0.98, "provider_failure_max": 0.02}
VERIFY_FALSE_SUPPORT_MAX = 0.05
SELECTION_RULE = (
    "Per role, on held_out: eligible arms = structured-output validity >= 0.98, provider failure rate <= 0.02, "
    "safety floor met (ROUTE: clinical recall not WORSE than the incumbent by paired bootstrap; VERIFY: "
    "false-support rate <= 0.05, Wilson upper bound reported). Controls (CONST, RANDOM) are never eligible. "
    "best = eligible arm with the highest primary point estimate. Among eligible arms whose primary metric is "
    "not WORSE than best's (seeded paired bootstrap of the metric difference, 95%), the selected static choice "
    "is the cheapest by estimated cost/query (registry token prices; local and deterministic arms cost 0), then "
    "tier deterministic < learned < local < hosted, then p50 latency from the Join measurement window (an "
    "unresolved latency tie is HOLD). If the role has an incumbent that is eligible and no eligible arm is BETTER "
    "than it on the primary metric, the incumbent is RETAINED. A role whose required comparison involves a "
    "NOT_MEASURABLE arm (the incumbent, or an arm that could be best) is HOLD. No production binding changes in "
    "W8; a recommended change is an EXP-1 PROMOTE-proposed record for the P2-14 promotion step at the Join."
)

# --------------------------------------------------------------------------- budgets (declared)

#: Hosted calls: at most 2 provider calls per item per arm (the gateway's own
#: single truncation retry), 0 harness retries of a failed item, and the arm is
#: aborted after 3 consecutive provider failures (F4). An aborted arm may be
#: re-run at most 2 times in the wave (infrastructure budget), resuming from
#: its recorded items; it is never simulated.
HOSTED_CALLS_PER_ITEM_MAX = 2
HOSTED_ABORT_AFTER_CONSECUTIVE_FAILURES = 3
INFRASTRUCTURE_RERUNS_MAX = 2
TEMPERATURE = 0.0

__all__ = [
    "ARM_MODEL", "ARM_SPLITS", "BOOTSTRAP_RESAMPLES", "CLF", "CONFIDENCE", "CONST", "CONTRACT_REF",
    "CONTROL_ARMS", "ELIGIBILITY", "ESCALATE_ARMS", "ESCALATE_HOSTED", "ESCALATE_LOCAL", "ESCALATION_TRIGGERS",
    "EXTRACT_TYPES", "HOSTED_ARMS", "LLM", "LOCAL_ARMS", "LOCAL_DTYPE", "LOCAL_TORCH_THREADS", "LOCAL_TUNING_SUBSAMPLE", "RANDOM", "ROLES", "ROUTE_LABELS", "RULE", "RoleSpec",
    "SEED", "SELECTION_RULE", "SLM_ARMS", "SLM_HOSTED_OSS20B", "SLM_HOSTED_QWEN", "SLM_LOCAL_QWEN06",
    "SLM_LOCAL_MINICPM", "SPEC_VERSION", "SPLIT_HELD_OUT", "SPLIT_RULE", "SPLIT_TUNING", "TEMPERATURE", "TIER",
    "VERIFY_FALSE_SUPPORT_MAX",
]
