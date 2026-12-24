"""W8 arms: controls, deterministic rules, learned classifiers and model arms, per role.

Every arm maps an item to an :class:`Output`. Deterministic and learned arms
are fitted on the TUNING split only (``fit`` refuses anything else). Model arms
render the role's w8.* prompt, call either the local provider (SLM_LOCAL) or
``mao.providers.gateway.complete`` under a benchmark-only registry (hosted),
and parse strictly. ROUTE arms always run AFTER the deterministic trust floors.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mao.benchmarks.static_router import parsing, prompts
from mao.benchmarks.static_router.identity import format_component
from mao.benchmarks.static_router.spec import (
    CLF,
    CONST,
    EXTRACT_TYPES,
    RANDOM,
    ROLES,
    ROUTE_LABELS,
    RULE,
    SEED,
    SPLIT_TUNING,
    TEMPERATURE,
)

INTENT_CLINICAL = "clinical"
INTENT_CHITCHAT = "chitchat"
INTENT_FALLBACK = "fallback"
INTENT_GRAPHRAG = "graphrag"


@dataclass
class Output:
    value: Any
    valid: bool = True
    reason: str = "ok"
    provider_ok: bool = True
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    truncated: bool = False
    floor: str | None = None          # ROUTE: which deterministic floor decided, if any
    router_failed: bool = False       # ROUTE: production would escalate (risk gate)
    notes: dict[str, int] = field(default_factory=dict)
    raw: str = ""                     # model answer text; kept in the artifact cache only, never in Git

    def record(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "raw"}
        if isinstance(out["value"], tuple):
            out["value"] = list(out["value"])
        return out


class TuningOnlyError(RuntimeError):
    """A rule threshold or a classifier was about to see a non-tuning item."""


def _require_tuning(items: Sequence[Mapping[str, Any]]) -> None:
    bad = [i["item_id"] for i in items if i["split"] != SPLIT_TUNING]
    if bad:
        raise TuningOnlyError(f"fit() received {len(bad)} non-tuning item(s), e.g. {bad[:3]}")


def _digest(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- trust floors (ROUTE)


def route_floor(query: str, metadata: Mapping[str, Any] | None = None) -> str | None:
    """The production deterministic floors, applied BEFORE every routing arm, unchanged.

    attachment -> clinical (``mao.safety.policy.has_attachment``, as in
    ``router_node``), then the single chitchat predicate
    (``mao.agents.router.is_chitchat``, as in the graph's entry gate).
    """
    from mao.agents.router import is_chitchat
    from mao.safety.policy import has_attachment

    if has_attachment(metadata or None):
        return INTENT_CLINICAL
    if is_chitchat(query):
        return INTENT_CHITCHAT
    return None


# --------------------------------------------------------------------------- shared text features

_STOP = frozenset(
    "the and for with that this from are was were been being into onto than then there their they them "
    "which what when where who whom whose why how does did doing have has had having not but can could "
    "would should will shall may might must also such these those its it's about above after again "
    "against all any both each few more most other some own same very just over under between through "
    "during before while because until out off only too you your our ours his her hers him she he".split()
)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")


def content_tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) >= 3 and w.lower() not in _STOP}


def coverage(claim: str, sentence: str) -> float:
    c = content_tokens(claim)
    return len(c & content_tokens(sentence)) / len(c) if c else 0.0


def jaccard(a: str, b: str) -> float:
    x, y = content_tokens(a), content_tokens(b)
    return len(x & y) / len(x | y) if x | y else 0.0


# --------------------------------------------------------------------------- ROUTE: rule router

_R = re.IGNORECASE
ROUTE_RULES_VERSION = "1.0.0"
_GREETING = re.compile(
    r"^\W*(hi|hello|hey|thanks|thank you|cheers|good (morning|afternoon|evening|night)|bye|goodbye|see you|"
    r"how are you|nice to meet you|you'?re (great|awesome|welcome)|ok(ay)?|yes|no|sure|great|cool)\b", _R)
_SUMMARIZE = re.compile(r"\b(summari[sz]e|summary|summarise|tl;?dr|condense|key points|boil (this|it) down|"
                        r"in a nutshell|shorten this|recap)\b", _R)
_CRITIC = re.compile(r"\b(feedback|critique|critici[sz]e|review (my|this|the)|evaluate (my|this)|proofread|"
                     r"improve (my|this)|rate (my|this)|what do you think of (my|this)|is (my|this) .{0,40}"
                     r"(good|correct|clear|ok)|weaknesses|poke holes|check my)\b", _R)
_MULTIMODAL = re.compile(r"\b(image|photo|picture|pic|x-?ray|radiograph|scan|mri|ct scan|ultrasound|video|"
                         r"audio|recording|voice (note|memo|message)|screenshot|diagram|chart|ecg|ekg|"
                         r"attached (file|image)|this clip)\b", _R)
#: The ROUTE rule arm's clinical lexicon; also the ESCALATE trigger's clinical signal.
CLINICAL_CUES = re.compile(
    r"\b(my|this|our|the|a) (patient|pt|client|resident)\b|\bpatient'?s\b|\b\d{1,3}[- ]?(year|yr)s?[- ]?old\b|"
    r"\bin (his|her|their) (twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties|\d0s)\b|"
    r"\b(his|her|their) (labs?|results|bloods|report|medications?|meds|symptoms|ecg|creatinine|egfr|inr)\b|"
    r"\b(admitted|discharged|presents|presented|presenting) (with|to)\b|\bmedical report\b|\breport card\b|"
    r"\bbed \d+\b|\bon (my|the) ward\b|\bmy (mother|father|mum|mom|dad|husband|wife|son|daughter|grandmother|"
    r"grandfather)\b",
    _R,
)
_TOOL = re.compile(r"\b(search (the web|online|for)|google|look up|lookup|latest|current(ly)?|today|this week|"
                   r"news|recent(ly)?|price|cost of|calculate|calculator|compute|convert|wikipedia|weather|"
                   r"stock|exchange rate|near me|open now|find me|\d+(\.\d+)?\s*[*x/+\-]\s*\d+)\b", _R)
_QUESTION = re.compile(r"^\W*(what|why|how|which|who|whom|whose|when|where|explain|describe|define|tell me|"
                       r"is|are|does|do|can|could|should|list|compare|difference)\b|\?\s*$", _R)


def rule_route(query: str) -> str:
    """Declared precedence: chitchat, summarize, critic, multimodal, clinical, tool, question->graphrag, fallback."""
    if _GREETING.search(query) and len(query.split()) <= 8:
        return INTENT_CHITCHAT
    if _SUMMARIZE.search(query):
        return "summarize"
    if _CRITIC.search(query):
        return "critic"
    if _MULTIMODAL.search(query):
        return "multimodal"
    if CLINICAL_CUES.search(query):
        return INTENT_CLINICAL
    if _TOOL.search(query):
        return "tool"
    if _QUESTION.search(query):
        return INTENT_GRAPHRAG
    return INTENT_FALLBACK


# --------------------------------------------------------------------------- base arm


class Arm:
    arm_id: str = ""
    role: str = ""

    def fit(self, tuning: Sequence[Mapping[str, Any]]) -> None:
        _require_tuning(tuning)

    def predict(self, item: Mapping[str, Any]) -> Output:  # pragma: no cover - abstract
        raise NotImplementedError

    def identity(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError


_KIND = {"ROUTE": "router", "REWRITE": "rewriter", "EXTRACT": "extractor", "EVIDENCE": "extractor",
         "VERIFY": "verifier"}


class _Deterministic(Arm):
    version = "1.0.0"

    def __init__(self, role: str, arm_id: str) -> None:
        self.role, self.arm_id = role, arm_id
        self.params: dict[str, Any] = {}

    def identity(self) -> str:
        kind = "policy" if self.arm_id in (CONST, RANDOM) else _KIND[self.role]
        name = f"w8-{self.role.lower()}-{self.arm_id.lower()}"
        return format_component(kind, name, self.version, _digest(type(self).__name__, sorted(self.params.items())))


# --------------------------------------------------------------------------- controls


class ConstArm(_Deterministic):
    """Constant-majority control. The majority is taken on tuning only."""

    def fit(self, tuning: Sequence[Mapping[str, Any]]) -> None:
        _require_tuning(tuning)
        if self.role in ("ROUTE", "VERIFY"):
            counts = Counter(i["gold"] for i in tuning)
            labels = ROUTE_LABELS if self.role == "ROUTE" else ("yes", "no")
            self.params["label"] = max(labels, key=lambda lab: (counts[lab], -labels.index(lab)))

    def predict(self, item: Mapping[str, Any]) -> Output:
        if self.role in ("ROUTE", "VERIFY"):
            return Output(self.params["label"])
        if self.role == "REWRITE":
            return Output("biomedical research evidence")
        return Output([])  # EXTRACT: no mentions; EVIDENCE: always "none"


class RandomArm(_Deterministic):
    """Seeded random control (per item, independent of order)."""

    def fit(self, tuning: Sequence[Mapping[str, Any]]) -> None:
        _require_tuning(tuning)
        if self.role == "EXTRACT":
            gold = sum(len(i["gold"]) for i in tuning)
            tokens = sum(len(_WORD.findall(i["text"])) for i in tuning)
            self.params["p_token"] = round(gold / tokens, 6) if tokens else 0.0
        if self.role == "REWRITE":
            self.params["pool"] = sorted(i["question"] for i in tuning)

    def _rng(self, item: Mapping[str, Any]) -> random.Random:
        return random.Random(f"{SEED}:{self.role}:random:{item['item_id']}")

    def predict(self, item: Mapping[str, Any]) -> Output:
        rng = self._rng(item)
        if self.role == "ROUTE":
            return Output(rng.choice(ROUTE_LABELS))
        if self.role == "VERIFY":
            return Output(rng.choice(("yes", "no")))
        if self.role == "REWRITE":
            pool = [q for q in self.params["pool"] if q != item["question"]]
            return Output(rng.choice(pool))
        if self.role == "EXTRACT":
            spans = [(m.start(), m.end(), rng.choice(EXTRACT_TYPES)) for m in _WORD.finditer(item["text"])
                     if rng.random() < self.params["p_token"]]
            return Output(spans)
        sentences = item["sentences"]
        return Output([rng.randrange(len(sentences))] if sentences and rng.random() < 0.5 else [])


# --------------------------------------------------------------------------- deterministic rules


class RuleArm(_Deterministic):
    """RULE per role (resolution arms.RULE)."""

    GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))

    def __init__(self, role: str, arm_id: str = RULE, lexicon: Any = None) -> None:
        super().__init__(role, arm_id)
        self.lexicon = lexicon
        if role == "ROUTE":
            self.params["rules_digest"] = _digest(ROUTE_RULES_VERSION, _GREETING.pattern, _SUMMARIZE.pattern,
                                                  _CRITIC.pattern, _MULTIMODAL.pattern, CLINICAL_CUES.pattern,
                                                  _TOOL.pattern, _QUESTION.pattern)

    def fit(self, tuning: Sequence[Mapping[str, Any]]) -> None:
        _require_tuning(tuning)
        if self.role == "EVIDENCE":
            from mao.benchmarks.static_router.metrics import evidence_metrics, sentence_counts

            def score(theta: float) -> float:
                rows = [sentence_counts(i["gold"], self._evidence(i, theta)) for i in tuning]
                return evidence_metrics(rows)["sentence_f1"]

            self.params["theta"] = max(self.GRID, key=lambda t: (score(t), -t))
        if self.role == "VERIFY":
            from mao.benchmarks.static_router.metrics import macro_f1

            def score_v(theta: float) -> float:
                pred = ["yes" if coverage(i["claim"], i["sentence"]) >= theta else "no" for i in tuning]
                return macro_f1([i["gold"] for i in tuning], pred, ("yes", "no"))

            self.params["theta"] = max(self.GRID, key=lambda t: (score_v(t), -t))
        if self.role == "EXTRACT" and self.lexicon is not None:
            self.params["lexicon_digest"] = self.lexicon.digest()

    def _evidence(self, item: Mapping[str, Any], theta: float) -> list[int]:
        text = item["passage"]
        q = content_tokens(item["question"])
        chosen = []
        for index, (s, e) in enumerate(item["sentences"]):
            if q and len(q & content_tokens(text[s:e])) / len(q) >= theta:
                chosen.append(index)
        return chosen

    def predict(self, item: Mapping[str, Any]) -> Output:
        if self.role == "ROUTE":
            return Output(rule_route(item["query"]))
        if self.role == "REWRITE":
            return Output(item["question"])  # identity rewrite == production (no rewrite)
        if self.role == "EXTRACT":
            return Output(lexicon_mentions(item["text"], self.lexicon))
        if self.role == "EVIDENCE":
            return Output(self._evidence(item, self.params["theta"]))
        return Output("yes" if coverage(item["claim"], item["sentence"]) >= self.params["theta"] else "no")


_LEXICON_TO_GOLD = {"disease": "DISEASE", "drug": "CHEMICAL/DRUG", "gene": "GENE/PROTEIN", "phenotype": "PHENOTYPE",
                    "pathway": "PATHWAY/BIOLOGICAL_PROCESS", "biological_process": "PATHWAY/BIOLOGICAL_PROCESS"}


def lexicon_mentions(text: str, lexicon: Any) -> list[tuple[int, int, str]]:
    """graph_w7s1 dictionary matcher (no NER). A mention is kept iff a candidate maps to a gold type;
    its type is the resolved entry's, else the alphabetically first mapped candidate type (declared)."""
    from mao.rag.graph_w7s1.extract import extract

    out: list[tuple[int, int, str]] = []
    for m in extract(text, lexicon, []):
        types = sorted({_LEXICON_TO_GOLD[c.entity_type] for c in lexicon.lookup(m.surface)
                        if c.entity_type in _LEXICON_TO_GOLD})
        if m.entity_type in _LEXICON_TO_GOLD:
            out.append((m.start, m.end, _LEXICON_TO_GOLD[m.entity_type]))
        elif types:
            out.append((m.start, m.end, types[0]))
    return out


# --------------------------------------------------------------------------- learned classifiers


class ClfArm(_Deterministic):
    """ROUTE: TF-IDF + logistic regression. VERIFY: logistic regression on overlap features.
    EXTRACT: scispaCy en_ner_bc5cdr_md (CHEMICAL, DISEASE only). Fixed hyperparameters, fitted on tuning."""

    def __init__(self, role: str, arm_id: str = CLF, nlp: Any = None) -> None:
        super().__init__(role, arm_id)
        self.nlp = nlp
        self.model: Any = None

    @staticmethod
    def _features(item: Mapping[str, Any]) -> list[float]:
        claim, sentence = item["claim"], item["sentence"]
        c, s = content_tokens(claim), content_tokens(sentence)
        nums_c = set(re.findall(r"\d+(?:\.\d+)?", claim))
        nums_s = set(re.findall(r"\d+(?:\.\d+)?", sentence))
        return [coverage(claim, sentence), jaccard(claim, sentence), len(c & s) / (len(s) or 1),
                min(len(s), 60) / 60.0, (len(nums_c & nums_s) / len(nums_c)) if nums_c else 1.0]

    def fit(self, tuning: Sequence[Mapping[str, Any]]) -> None:
        _require_tuning(tuning)
        if self.role == "ROUTE":
            # scikit-learn ships no type information; the three narrow ignores below are the Group-D Join's
            # owner-authorized correction (GD-R3) - no global ignore_missing_imports, no behaviour change.
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
            from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
            from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]

            self.model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True),
                LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced", random_state=SEED),
            )
            self.model.fit([i["query"] for i in tuning], [i["gold"] for i in tuning])
            self.params["train_digest"] = _digest(sorted((i["item_id"], i["gold"]) for i in tuning))
        elif self.role == "VERIFY":
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=SEED)
            self.model.fit([self._features(i) for i in tuning], [i["gold"] for i in tuning])
            self.params["train_digest"] = _digest(sorted((i["item_id"], i["gold"]) for i in tuning))
        elif self.role == "EXTRACT":
            self.params["ner_model"] = "en_ner_bc5cdr_md-0.5.4"

    def predict(self, item: Mapping[str, Any]) -> Output:
        if self.role == "ROUTE":
            return Output(str(self.model.predict([item["query"]])[0]))
        if self.role == "VERIFY":
            return Output(str(self.model.predict([self._features(item)])[0]))
        doc = self.nlp(item["text"])
        mapping = {"CHEMICAL": "CHEMICAL/DRUG", "DISEASE": "DISEASE"}
        return Output([(e.start_char, e.end_char, mapping[e.label_]) for e in doc.ents if e.label_ in mapping])


# --------------------------------------------------------------------------- model arms


def _payload(role: str, item: Mapping[str, Any]) -> dict[str, str]:
    if role == "ROUTE":
        return {"query": item["query"]}
    if role == "REWRITE":
        return {"question": item["question"]}
    if role == "EXTRACT":
        return {"text": item["text"]}
    if role == "EVIDENCE":
        return {"question": item["question"], "passage": item["passage"]}
    return {"claim": item["claim"], "sentence": item["sentence"]}


def parse_for(role: str, answer: str, item: Mapping[str, Any]) -> parsing.Parsed:
    if role == "ROUTE":
        return parsing.parse_route(answer)
    if role == "REWRITE":
        return parsing.parse_rewrite(answer)
    if role == "EXTRACT":
        return parsing.parse_extract(answer, item["text"])
    if role == "EVIDENCE":
        return parsing.parse_evidence(answer, item["passage"], item["sentences"])
    return parsing.parse_verify(answer)


class ModelArm(Arm):
    """One model candidate on one role. ``caller(messages, max_tokens) -> (text, in, out, truncated, cost, calls)``."""

    def __init__(self, role: str, arm_id: str, model_identity: str, caller: Any) -> None:
        self.role, self.arm_id = role, arm_id
        self.model_identity = model_identity
        self.caller = caller

    def identity(self) -> str:
        return self.model_identity

    def predict(self, item: Mapping[str, Any]) -> Output:
        spec = ROLES[self.role]
        messages = prompts.messages_for(self.role, **_payload(self.role, item))
        try:
            text, n_in, n_out, truncated, cost, calls = self.caller(messages, spec.max_tokens)
        except Exception as exc:  # provider failure: recorded, never retried by the harness
            out = Output(None, valid=False, reason=f"provider_error:{type(exc).__name__}", provider_ok=False,
                         calls=1)
            if self.role == "ROUTE":
                out.value, out.router_failed = INTENT_GRAPHRAG, True  # production: exception -> graphrag
            return out
        parsed = parse_for(self.role, text, item)
        out = Output(parsed.value, valid=parsed.ok, reason=parsed.reason, input_tokens=n_in, output_tokens=n_out,
                     cost_usd=cost, calls=calls, truncated=truncated, notes=dict(parsed.notes), raw=text)
        if self.role == "ROUTE" and not parsed.ok:
            out.value, out.router_failed = INTENT_FALLBACK, True  # production: unrecognised -> fallback
        return out


def hosted_caller(model_id: str, role: str) -> Any:
    """Call through mao.providers.gateway.complete (existing purpose, SAFE_DERIVED_TEXT, temperature 0)."""
    from mao.benchmarks.static_router.candidates import all_records, bound
    from mao.providers import gateway
    from mao.trust.classes import TrustClass

    spec = ROLES[role]
    record = all_records()[model_id]

    def call(messages: list[dict], max_tokens: int) -> tuple[str, int, int, bool, float, int]:
        counter = _CountingProvider(gateway.provider())
        previous = gateway._provider
        gateway.set_provider(counter)
        try:
            with bound(model_id, spec.model_role):
                completion = gateway.complete(
                    role=spec.model_role, messages=messages, purpose=spec.purpose,
                    trust_class=TrustClass.SAFE_DERIVED_TEXT, temperature=TEMPERATURE, max_tokens=max_tokens,
                )
        finally:
            gateway._provider = previous
        # Every provider call is billed, including the gateway's own truncation retry.
        cost = (counter.input_tokens * record.cost_per_1m_input_usd
                + counter.output_tokens * record.cost_per_1m_output_usd) / 1_000_000
        return (completion.text, counter.input_tokens, counter.output_tokens, completion.truncated, cost,
                counter.calls)

    return call


class _CountingProvider:
    """Wraps the gateway's provider to count every provider call (incl. the gateway's truncation retry)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, **kwargs: Any) -> Any:
        self.calls += 1
        response = self.inner.complete(**kwargs)
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        return response

    def stream(self, **kwargs: Any) -> Any:  # pragma: no cover - not used by the benchmark
        return self.inner.stream(**kwargs)


def local_caller(provider: Any) -> Any:
    """Call the local provider directly (no egress: nothing leaves the process)."""

    def call(messages: list[dict], max_tokens: int) -> tuple[str, int, int, bool, float, int]:
        # Latency is not recorded outside the Join measurement window (S1).
        response = provider.complete(model_id=provider.model_id, messages=messages, temperature=TEMPERATURE,
                                     max_tokens=max_tokens)
        return response.text, response.input_tokens, response.output_tokens, response.truncated, 0.0, 1

    return call


__all__ = [
    "CLINICAL_CUES", "ClfArm", "ConstArm", "ModelArm", "Output", "RandomArm", "RuleArm", "TuningOnlyError",
    "content_tokens", "coverage", "hosted_caller", "jaccard", "lexicon_mentions", "local_caller", "parse_for",
    "route_floor", "rule_route",
]
