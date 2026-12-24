"""ModelRegistry — provider-neutral model records addressed by role.

Business logic asks for a *role* (CLINICAL_SYNTHESIS, SAFETY_JUDGE, ...), never
for a literal model id. Two audited defects are structurally prevented here:

P1-17  Each role reads exactly one env var (`MAO_MODEL_<ROLE>`) with a single
       literal default. There is no nested `getenv(getenv(...))` chain, so a
       generic `GROQ_MODEL` override can no longer silently downgrade the
       safety council to an 8B model.

P1-18  Retired model ids are recorded with `ModelStatus.RETIRED` and can never
       be resolved; `resolve()` walks the fallback chain and raises if no
       active model exists. A retired id cannot reach a provider.

`reasoning_overhead_tokens` closes a third, harder one. Every model this
provider serves is a reasoning model: it emits an analysis channel before its
answer, and both share the one `max_tokens` ceiling. A call site that asks for
200 tokens of verdict therefore gets 200 tokens of *thinking* and an empty
`message.content`. Recording the overhead per model — and letting the gateway
add it — means a call site budgets for the answer it needs, and rebinding a role
re-sizes all of that role's call sites at once.

That composition is what Wave 6 blocker 3 actually was: fail-closed parsing and
rebinding onto a live model were each correct, and together they refused 5 of 5
ordinary clinical questions, because the budgets still described the model that
had been replaced.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import Enum


class ModelStatus(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class Modality(str, Enum):
    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"


class ModelRole(str, Enum):
    """Capability roles business logic may request."""

    ROUTER_FAST = "router_fast"
    EXTRACTION_FAST = "extraction_fast"
    GENERAL_SYNTHESIS = "general_synthesis"
    CLINICAL_SYNTHESIS = "clinical_synthesis"
    RESEARCH_SYNTHESIS = "research_synthesis"
    VISION = "vision"
    SAFETY_JUDGE = "safety_judge"

    @property
    def env_var(self) -> str:
        """Per-role override, e.g. ROUTER_FAST -> MAO_MODEL_ROUTER_FAST."""
        return f"MAO_MODEL_{self.name}"


@dataclass(frozen=True)
class ModelRecord:
    """One concrete model, with the metadata the architecture mandates."""

    provider: str
    model_id: str
    modality: Modality
    context_limit: int
    status: ModelStatus = ModelStatus.ACTIVE
    revision: str = ""
    supports_structured_output: bool = False
    supports_tools: bool = False
    fallbacks: tuple[str, ...] = ()
    cost_per_1m_input_usd: float = 0.0
    cost_per_1m_output_usd: float = 0.0
    typical_latency_ms: float = 0.0
    last_verified_at: str = ""

    # Tokens this model spends on its analysis channel before emitting an
    # answer. The provider counts both against one `max_tokens` ceiling, so this
    # is the headroom the gateway must add on top of whatever budget a call site
    # asks for. Measured live against the real registered prompts — see
    # `tests/providers/test_reasoning_budget.py` for the method and the numbers.
    #
    # Over-declaring costs nothing: `max_tokens` is a ceiling, not a spend.
    # Under-declaring fails silently, with an empty completion that reads as
    # "the model had nothing to say".
    reasoning_overhead_tokens: int = 0

    # IDM-1 (MAO-P2-GD@1.0.0): model identity metadata. Additive, defaulted,
    # and read by the static model/router benchmark only; nothing on the
    # request path consults them. `license_verified` is True only when the
    # licence was read from the model card at `weights_revision`.
    license: str = ""
    license_verified: bool = False
    weights_revision: str = ""
    capabilities: tuple[str, ...] = ()
    source_url: str = ""


# What to assume for a model we have never measured. Deliberately the largest
# overhead in the catalogue rather than zero: an unmeasured model that turns out
# to reason silently truncates every safety verdict, while an unmeasured model
# that turns out not to reason merely leaves a ceiling unused.
UNMEASURED_REASONING_OVERHEAD_TOKENS = 1536


# ---------------------------------------------------------------------------
# Catalogue
#
# `last_verified_at` records when a human last checked the id against the
# provider's live model list. Anything older than the provider's deprecation
# cadence should be re-verified before being trusted.
# ---------------------------------------------------------------------------

# Verified against the provider's live model list on 2026-08-28 by calling it.
# The previous catalogue bound three ids the provider had already withdrawn, so
# every request 404'd; a catalogue that is only checked by reading it is not
# checked at all.
#
# `reasoning_overhead_tokens` re-measured 2026-08-29 by running each role's real
# registered prompts at an 8192 ceiling and reading `completion_tokens_details.
# reasoning_tokens`. Declared values carry ~1.7x headroom over the worst sample,
# because the analysis channel grows with input length and the failure mode of
# under-declaring is silent.

_GROQ_FAST = ModelRecord(
    provider="groq",
    model_id="qwen/qwen3.8-27b",
    modality=Modality.VISION,  # accepts image content blocks as well as text
    context_limit=131072,
    supports_structured_output=True,
    supports_tools=True,
    fallbacks=("openai/gpt-oss-120b",),
    cost_per_1m_input_usd=0.15,
    cost_per_1m_output_usd=0.60,
    last_verified_at="2026-08-28",
    # Worst observed 35. This is why ROUTER_FAST answered fine at max_tokens=64
    # while the judge returned nothing at 300 — and why "only the judge is
    # mis-budgeted" was the wrong conclusion to draw from it.
    reasoning_overhead_tokens=128,
)

_GROQ_LARGE = ModelRecord(
    provider="groq",
    model_id="openai/gpt-oss-120b",
    modality=Modality.TEXT,
    context_limit=131072,
    supports_structured_output=True,
    supports_tools=True,
    fallbacks=("qwen/qwen3.8-27b",),
    cost_per_1m_input_usd=0.15,
    cost_per_1m_output_usd=0.75,
    last_verified_at="2026-08-28",
    # Worst observed 437 (graphrag.synthesis). At the old accounting, the
    # clinical report summariser's 300-token budget could not have returned a
    # summary at all.
    reasoning_overhead_tokens=768,
)

_GROQ_SAFEGUARD = ModelRecord(
    provider="groq",
    model_id="openai/gpt-oss-safeguard-20b",
    modality=Modality.TEXT,
    context_limit=131072,
    supports_structured_output=True,
    supports_tools=False,
    fallbacks=("openai/gpt-oss-120b", "qwen/qwen3.8-27b"),
    cost_per_1m_input_usd=0.075,
    cost_per_1m_output_usd=0.30,
    last_verified_at="2026-08-28",
    # Worst observed 883 (judge.safety on a long premise). Every Wave 6
    # blocker-3 symptom is this number exceeding the call site's whole budget.
    #
    # 1024 rather than a larger cushion: the provider's rate limiter charges the
    # requested ceiling, not the tokens produced, so headroom nobody uses is
    # still spent. `gateway.complete` retries once with three times this
    # allowance if a reply is ever cut off before it says anything, which covers
    # the tail without every call paying for it.
    reasoning_overhead_tokens=1024,
)

# --- Retired: recorded so they can be *refused*, never resolved (P1-18) ---
#
# The first three were ACTIVE bindings until 2026-08-28, when a live probe found
# all three returning 404. They are kept here so an operator env override naming
# one is refused and walked to a live fallback rather than 404-ing at runtime.

_RETIRED = (
    ModelRecord(
        provider="groq",
        model_id="llama-3.1-8b-instant",
        modality=Modality.TEXT,
        context_limit=131072,
        status=ModelStatus.RETIRED,
        cost_per_1m_input_usd=0.05,
        cost_per_1m_output_usd=0.08,
        fallbacks=("qwen/qwen3.8-27b",),
        last_verified_at="2026-08-28",
    ),
    ModelRecord(
        provider="groq",
        model_id="llama-3.3-70b-versatile",
        modality=Modality.TEXT,
        context_limit=131072,
        status=ModelStatus.RETIRED,
        cost_per_1m_input_usd=0.59,
        cost_per_1m_output_usd=0.79,
        fallbacks=("openai/gpt-oss-120b",),
        last_verified_at="2026-08-28",
    ),
    ModelRecord(
        provider="groq",
        model_id="meta-llama/llama-4-scout-17b-16e-instruct",
        modality=Modality.VISION,
        context_limit=131072,
        status=ModelStatus.RETIRED,
        cost_per_1m_input_usd=0.11,
        cost_per_1m_output_usd=0.34,
        fallbacks=("qwen/qwen3.8-27b",),
        last_verified_at="2026-08-28",
    ),
    ModelRecord(
        provider="groq",
        model_id="llama-3.2-11b-vision-preview",
        modality=Modality.VISION,
        context_limit=131072,
        status=ModelStatus.RETIRED,
        fallbacks=("qwen/qwen3.8-27b",),
        last_verified_at="2026-08-28",
    ),
    ModelRecord(
        provider="groq",
        model_id="llama-3.1-70b-versatile",
        modality=Modality.TEXT,
        context_limit=131072,
        status=ModelStatus.RETIRED,
        fallbacks=("openai/gpt-oss-120b",),
        last_verified_at="2026-08-28",
    ),
    ModelRecord(
        provider="groq",
        model_id="mixtral-8x7b-32768",
        modality=Modality.TEXT,
        context_limit=32768,
        status=ModelStatus.RETIRED,
        fallbacks=("openai/gpt-oss-120b",),
        last_verified_at="2026-08-28",
    ),
)

# Role -> default model id. Safety-critical roles default to the 70B model and
# are never derived from a generic env var (P1-17).
_DEFAULT_BINDINGS: dict[ModelRole, str] = {
    # The fast roles run on short token budgets (a one-word intent label). A
    # model that emits a reasoning preamble spends the whole budget on it and
    # returns an empty string, so these must be bound to a model that answers
    # directly — verified by probing each role's real prompt at its real budget.
    ModelRole.ROUTER_FAST: _GROQ_FAST.model_id,
    ModelRole.EXTRACTION_FAST: _GROQ_FAST.model_id,
    ModelRole.GENERAL_SYNTHESIS: _GROQ_LARGE.model_id,
    ModelRole.CLINICAL_SYNTHESIS: _GROQ_LARGE.model_id,
    ModelRole.RESEARCH_SYNTHESIS: _GROQ_LARGE.model_id,
    ModelRole.VISION: _GROQ_FAST.model_id,
    ModelRole.SAFETY_JUDGE: _GROQ_SAFEGUARD.model_id,
}


# ---------------------------------------------------------------------------
# Benchmark candidates (IDM-1, Wave 8 / P2-13) — NON-BOUND.
#
# These records are deliberately absent from `ModelRegistry.default()` and from
# `_DEFAULT_BINDINGS`: no role resolves to them by default, and the FA-4 fence
# below refuses an env override that names a fenced one. The static benchmark reaches them only through a benchmark-only
# `ModelRegistry(records=..., role_bindings=...)`. A binding change needs a
# P2-14 promotion record at the Group-D Join.
#
# Local ("hf-local") records name an exact 40-hex Hugging Face commit; their
# weights live in the artifact cache and are loaded with HF_HUB_OFFLINE=1, so
# inference performs no network egress. Licences were read from the model card
# at that commit on 2026-09-27.
# ---------------------------------------------------------------------------

_W8_GPT_OSS_20B = ModelRecord(
    provider="groq",
    model_id="openai/gpt-oss-20b",
    modality=Modality.TEXT,
    context_limit=131072,
    supports_structured_output=True,
    supports_tools=True,
    fallbacks=("openai/gpt-oss-120b",),
    # Recorded from the same-size gpt-oss-safeguard-20b record above; not
    # re-verified against the provider's price list.
    cost_per_1m_input_usd=0.075,
    cost_per_1m_output_usd=0.30,
    last_verified_at="2026-09-27",
    # Unmeasured for this model; the family's larger sibling is declared at
    # 768 and the gateway retries once at 3x on an empty truncated reply.
    reasoning_overhead_tokens=768,
    revision="groq-live:verified=2026-09-27",
    license="provider-terms:groq (open weights apache-2.0 upstream)",
    license_verified=False,
    capabilities=("text", "json_output", "tools", "reasoning"),
    source_url="https://console.groq.com/docs/models",
)

_W8_MINICPM5_1B = ModelRecord(
    provider="hf-local",
    model_id="openbmb/MiniCPM5-1B",
    modality=Modality.TEXT,
    context_limit=32768,
    revision="87179e5c1f455ef22e6223592d2d61351b525bfc",
    supports_structured_output=False,
    last_verified_at="2026-09-27",
    license="apache-2.0",
    license_verified=True,
    weights_revision="87179e5c1f455ef22e6223592d2d61351b525bfc",
    capabilities=("text", "instruct", "hybrid_thinking_disabled", "cpu_local"),
    source_url="https://huggingface.co/openbmb/MiniCPM5-1B",
)

_W8_QWEN3_0_6B = ModelRecord(
    provider="hf-local",
    model_id="Qwen/Qwen3-0.6B",
    modality=Modality.TEXT,
    context_limit=32768,
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    supports_structured_output=False,
    supports_tools=True,
    last_verified_at="2026-09-27",
    license="apache-2.0",
    license_verified=True,
    weights_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    capabilities=("text", "instruct", "hybrid_thinking_disabled", "tools", "cpu_local"),
    source_url="https://huggingface.co/Qwen/Qwen3-0.6B",
)

#: Non-bound candidate records for the static model/router benchmark (IDM-1).
BENCHMARK_CANDIDATES: tuple[ModelRecord, ...] = (
    _W8_GPT_OSS_20B,
    _W8_MINICPM5_1B,
    _W8_QWEN3_0_6B,
)


def production_records() -> tuple[ModelRecord, ...]:
    """The catalogue records `ModelRegistry.default()` is built from (read-only view)."""
    return (_GROQ_FAST, _GROQ_LARGE, _GROQ_SAFEGUARD, *_RETIRED)


# ---------------------------------------------------------------------------
# FA-4 promotion fence (MAO-P2-FA@1.0.0), enforced at runtime (Phase-3 entry E3,
# FA-4-V10). Mirrors reports/groupd/phase2/FA4_PROMOTION_FENCE.json: a fenced
# model may be bound only to the roles it already held as a legacy incumbent.
# Any other binding — by default or by MAO_MODEL_<ROLE> override, including
# SAFETY_JUDGE — fails closed at construction. Lifting the fence needs a
# prospective validation contract and owner authorization, not an env var.
# ---------------------------------------------------------------------------

FENCED_MODELS: dict[str, frozenset[ModelRole]] = {
    "openai/gpt-oss-120b": frozenset({
        ModelRole.GENERAL_SYNTHESIS, ModelRole.CLINICAL_SYNTHESIS, ModelRole.RESEARCH_SYNTHESIS,
    }),
    "openai/gpt-oss-20b": frozenset(),
    "qwen/qwen3.8-27b": frozenset({ModelRole.ROUTER_FAST, ModelRole.EXTRACTION_FAST, ModelRole.VISION}),
}


class FencedBindingError(ValueError):
    """A fenced model would be bound to a role outside its legacy bindings (FA-4)."""


def _check_fence(role: ModelRole, model_id: str) -> None:
    allowed = FENCED_MODELS.get(model_id.strip().lower())
    if allowed is not None and role not in allowed:
        raise FencedBindingError(
            f"refusing to bind fenced model {model_id.strip()!r} to role {role.name} "
            f"(FA-4 promotion fence; allowed only for {sorted(r.name for r in allowed) or 'no role'})"
        )


# ---------------------------------------------------------------------------
# Local open-weight models (P07 Task 4). `MAO_LOCAL_MODEL_<ROLE>="<model_id>@sha256:<64 hex>"` binds a role to a
# digest-pinned model on a loopback server, and is the only way to get one. Anything unclear about such a binding
# raises: ignoring it would send the role's prompts to the hosted provider the operator meant to avoid.
# ---------------------------------------------------------------------------

LOCAL_PROVIDER_NAME = "local"
LOCAL_BASE_URL_ENV = "MAO_LOCAL_BASE_URL"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"

#: Any of these being set, to anything, means this process runs on a hosted Space.
HOSTED_SPACE_ENV_VARS: tuple[str, ...] = ("SPACE_ID", "SPACE_HOST", "SPACE_REPO_NAME", "MAO_HOSTED_SPACE")

#: The id segments are IDENT-1's, plus the tag colon its serving identity spells `-`.
_LOCAL_REFERENCE = re.compile(
    r"([A-Za-z0-9_.+:-]{1,120}(?:/[A-Za-z0-9_.+:-]{1,120})*)@(sha256:[0-9a-f]{64})"
)


def local_role_env(role: ModelRole) -> str:
    """Per-role local binding, e.g. ROUTER_FAST -> MAO_LOCAL_MODEL_ROUTER_FAST."""
    return f"MAO_LOCAL_MODEL_{role.name}"


def names_fenced_model(model_id: str) -> bool:
    """Whether *model_id* is any local spelling of an FA-4 fenced model (`gpt-oss:20b`, `hf.co/x/GPT-OSS-20B-GGUF`).

    An id that names a fenced family and states no size counts: its default tag may be the fenced one.
    """
    lowered = model_id.lower()
    squashed = re.sub(r"[^a-z0-9]", "", lowered)
    for fenced in FENCED_MODELS:
        name = fenced.rpartition("/")[2]
        if re.sub(r"[^a-z0-9]", "", name) in squashed:
            return True
        family, _, size = name.rpartition("-")
        pattern = r"[^a-z0-9]*".join(re.split(r"[^a-z0-9]", family)) + r"(?![a-z0-9])"
        for found in re.finditer(pattern, lowered):
            rest = lowered[found.end():]
            if re.match(r"[-_.]*safeguard", rest):
                continue  # `gpt-oss-safeguard` is another model; the word anywhere else changes nothing
            if size in rest or not re.search(r"\d+b", rest):
                return True
    return False


def names_cloud_model(model_id: str) -> bool:
    """Whether *model_id* has an Ollama cloud tag: a loopback server forwards its prompts to ollama.com."""
    return re.search(r":([^/]*[:-])?cloud\Z", model_id.lower()) is not None


def local_role_overrides() -> dict[ModelRole, tuple[str, str]]:
    """Each locally bound role's `(model_id, digest)`, from the environment."""
    overrides: dict[ModelRole, tuple[str, str]] = {}
    for role in ModelRole:
        name = local_role_env(role)
        reference = os.getenv(name, "").strip()
        if not reference:
            continue
        if any(marker in os.environ for marker in HOSTED_SPACE_ENV_VARS):
            from mao.providers.llm.base import LocalEgressRefused

            raise LocalEgressRefused(f"{name} is set on a hosted Space, where no local model may be bound")
        match = _LOCAL_REFERENCE.fullmatch(reference)
        if match is None:
            raise ValueError(f"{name} must be <model_id>@sha256:<64 lower-case hex>")
        if os.getenv(role.env_var, "").strip():
            raise ValueError(f"{name} and {role.env_var} are both set: the binding is ambiguous")
        model_id, digest = match.groups()
        _check_fence(role, model_id)
        if names_fenced_model(model_id):
            raise FencedBindingError(
                f"refusing to bind a local copy of a fenced model to role {role.name} (FA-4 promotion fence)"
            )
        if names_cloud_model(model_id):
            from mao.providers.llm.base import LocalEgressRefused

            raise LocalEgressRefused(f"{name} names an Ollama cloud model, which does not run on this machine")
        overrides[role] = (model_id, digest)
    return overrides


def local_records(overrides: dict[ModelRole, tuple[str, str]]) -> dict[str, ModelRecord]:
    """The record of each locally bound model. Records are keyed by id, so an id must mean one model."""
    catalogue = {record.model_id for record in (*production_records(), *BENCHMARK_CANDIDATES)}
    records: dict[str, ModelRecord] = {}
    for role, (model_id, digest) in overrides.items():
        if model_id in catalogue:
            raise ValueError(f"{local_role_env(role)} names a catalogue model id, which would turn hosted roles local")
        known = records.get(model_id)
        if known is not None and known.revision != digest:
            raise ValueError(f"{local_role_env(role)} pins a model another role pins to a different digest")
        if known is None or role is ModelRole.VISION:
            records[model_id] = ModelRecord(
                provider=LOCAL_PROVIDER_NAME,
                model_id=model_id,
                modality=Modality.VISION if role is ModelRole.VISION else Modality.TEXT,
                context_limit=0,
                revision=digest,
                # No fallbacks: a local failure must never reach a hosted provider.
                reasoning_overhead_tokens=UNMEASURED_REASONING_OVERHEAD_TOKENS,
            )
    return records


# ---------------------------------------------------------------------------
# The public demo's review models (P04E): a dated owner exception to the FA-4 fence, 2026-12-10. It is NOT a
# validation: nothing here or elsewhere may call these reviewers validated or reliable. It covers the four output
# reviews of the public demo and nothing else; no role is bound to either model by it, and the fence, its record and
# its floors are unchanged. Why: the safeguard model's free allowance is about one review a minute.
# `MAO_REVIEW_MODELS=safeguard` (or unset) puts every review back on the SAFETY_JUDGE binding.
# ---------------------------------------------------------------------------

REVIEW_MODELS_ENV = "MAO_REVIEW_MODELS"
PUBLIC_DEMO_REVIEWS = "public-demo"
SAFEGUARD_REVIEWS = "safeguard"

PUBLIC_DEMO_REVIEW_MODELS: dict[str, str] = {
    "judge": _W8_GPT_OSS_20B.model_id,
    "safety": _W8_GPT_OSS_20B.model_id,
    "accuracy": _GROQ_FAST.model_id,
    "hallucination": _GROQ_FAST.model_id,
}


def public_demo_reviews() -> dict[str, str]:
    """Review -> model id under the owner's exception, or {} when it is off. Anything unclear raises."""
    choice = os.getenv(REVIEW_MODELS_ENV, "").strip()
    if choice in ("", SAFEGUARD_REVIEWS):
        return {}
    if choice != PUBLIC_DEMO_REVIEWS:
        raise ValueError(f"{REVIEW_MODELS_ENV} must be {PUBLIC_DEMO_REVIEWS!r} or {SAFEGUARD_REVIEWS!r}")
    if not any(marker in os.environ for marker in HOSTED_SPACE_ENV_VARS):
        raise FencedBindingError(
            f"{REVIEW_MODELS_ENV}={PUBLIC_DEMO_REVIEWS} is the owner's FA-4 exception for the public demo only, "
            "and this process is not on a hosted Space"
        )
    judge = ModelRole.SAFETY_JUDGE
    if any(os.getenv(name, "").strip() for name in (judge.env_var, local_role_env(judge))):
        raise ValueError(f"{REVIEW_MODELS_ENV} and a {judge.name} binding are both set: the reviewer is ambiguous")
    return dict(PUBLIC_DEMO_REVIEW_MODELS)


@dataclass
class ModelRegistry:
    """Resolves roles to concrete, active model records."""

    records: dict[str, ModelRecord] = field(default_factory=dict)
    role_bindings: dict[ModelRole, str] = field(default_factory=dict)
    review_bindings: dict[str, str] = field(default_factory=dict)

    # -- construction -------------------------------------------------------

    @classmethod
    def default(cls) -> ModelRegistry:
        """Build the catalogue, applying per-role env overrides."""
        records: dict[str, ModelRecord] = {
            r.model_id: r for r in (_GROQ_FAST, _GROQ_LARGE, _GROQ_SAFEGUARD, *_RETIRED)
        }
        overrides = local_role_overrides()
        local = local_records(overrides)
        records.update(local)
        reviews = public_demo_reviews()
        if reviews:
            records[_W8_GPT_OSS_20B.model_id] = _W8_GPT_OSS_20B
        bindings: dict[ModelRole, str] = {}
        for role, default_id in _DEFAULT_BINDINGS.items():
            if role in overrides:
                bindings[role] = overrides[role][0]
                continue
            chosen = os.getenv(role.env_var, "").strip() or default_id
            _check_fence(role, chosen)
            if chosen in local:
                raise ValueError(f"{role.env_var} is a hosted override naming a locally bound model id")
            if chosen not in records:
                # An operator-supplied id we have no metadata for. Trust it, but
                # record it so traces and cost accounting still resolve — and
                # assume it reasons, because that assumption is the cheap one.
                records[chosen] = ModelRecord(
                    provider=os.getenv("MAO_MODEL_PROVIDER", "groq"),
                    model_id=chosen,
                    modality=Modality.VISION if role is ModelRole.VISION else Modality.TEXT,
                    context_limit=0,
                    fallbacks=(default_id,),
                    reasoning_overhead_tokens=UNMEASURED_REASONING_OVERHEAD_TOKENS,
                )
            bindings[role] = chosen
        registry = cls(records=records, role_bindings=bindings, review_bindings=reviews)
        # The fence holds on the RESOLVED binding too: an override naming a retired
        # model follows its fallbacks, and those may lead to a fenced model in a role
        # it never held (P3E-R-4).
        for role in bindings:
            _check_fence(role, registry._first_active(role).model_id)
        return registry

    # -- lookup -------------------------------------------------------------

    def get(self, model_id: str) -> ModelRecord | None:
        return self.records.get(model_id)

    def binding_for(self, role: ModelRole) -> str:
        """The id bound to a role *after* retired-model substitution."""
        return self._first_active(role).model_id

    def resolve(self, role: ModelRole) -> ModelRecord:
        """Return the active record for a role, following fallbacks if needed."""
        return self._first_active(role)

    def model_id_for(self, role: ModelRole) -> str:
        return self.resolve(role).model_id

    def resolve_review(self, review: str) -> ModelRecord:
        """The model for one output review. Never a substitute: a model that cannot review withholds the answer."""
        if not self.review_bindings:
            return self.resolve(ModelRole.SAFETY_JUDGE)
        record = self.records.get(self.review_bindings.get(review, ""))
        if record is None or record.status is ModelStatus.RETIRED:
            raise LookupError(f"no active model for review {review!r}")
        return record

    # -- internals ----------------------------------------------------------

    def _first_active(self, role: ModelRole) -> ModelRecord:
        try:
            start = self.role_bindings[role]
        except KeyError:
            raise LookupError(f"no model bound to role {role.value}") from None

        seen: set[str] = set()
        queue = [start]
        while queue:
            model_id = queue.pop(0)
            if model_id in seen:
                continue
            seen.add(model_id)
            record = self.records.get(model_id)
            if record is None:
                continue
            if record.status is ModelStatus.RETIRED:
                queue.extend(record.fallbacks)
                continue
            return record

        raise LookupError(
            f"no active model for role {role.value}: "
            f"'{start}' is retired and no fallback is active"
        )
