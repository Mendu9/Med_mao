r"""Model gateway — the single entry point for role-addressed LLM calls.

Agents call `complete(role=..., messages=..., purpose=...)`. They never name a
model id and never import a provider SDK. Provider-specific code stays behind
`mao.providers.llm`.

## Why `purpose` is required and has no default

This function is the seam every byte of model traffic crosses, so it is where
the egress policy can actually be enforced rather than described. A default
purpose would defeat that immediately: whichever value was chosen would become
the one every new call site silently inherits, and "no trust class reaches an
unnamed destination by default" would be false the first time somebody added an
agent. A call that cannot say why it is talking to a third party does not talk
to a third party.

## Why clinical synthesis is a different function

`complete()` takes free-text messages. The approved M-1 decision says external
clinical synthesis receives `SafeSynthesisContext` plus `PublicEvidence` and
nothing else — so for that purpose there must be no parameter through which
free text can arrive at all. `synthesise_clinical()` takes the typed projection
and renders the user turn itself; `complete()` refuses the purpose outright.

That is the difference between a rule and a type. The previous six waves each
enforced a rule of this shape by remembering to call a scrubber, and each was
defeated by a call site that did not.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from uuid import uuid4

from mao.observability.recorder import record_event
from mao.observability.writer import utc_now
from mao.providers import serving_sink, usage
from mao.providers.llm.base import ChatProvider, ProviderResponse
from mao.providers.registry import (
    DEFAULT_LOCAL_BASE_URL,
    LOCAL_BASE_URL_ENV,
    LOCAL_PROVIDER_NAME,
    ModelRecord,
    ModelRegistry,
    ModelRole,
)
from mao.providers.serving import ServingIdentity, ServingMetadata
from mao.trust.classes import PublicEvidence, SafeSynthesisContext, TrustClass
from mao.trust.egress.gateway import EgressRefused, authorise
from mao.trust.egress.policy import Destination, EgressPurpose

logger = logging.getLogger(__name__)

_registry: ModelRegistry | None = None
_provider: ChatProvider | None = None
_local_providers: dict[tuple[str, str, str], ChatProvider] = {}

# How much extra reasoning room a retry gets after a truncated, empty reply.
# Multiplies the declared overhead rather than the answer budget: it is the
# analysis channel that overran, not the answer.
_TRUNCATION_RETRY_FACTOR = 3


def registry() -> ModelRegistry:
    """Process-wide ModelRegistry singleton."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry.default()
        logger.warning("output review models: %s", _registry.review_bindings or
                       f"the SAFETY_JUDGE binding, {_registry.model_id_for(ModelRole.SAFETY_JUDGE)}")
    return _registry


def reset_registry() -> None:
    """Drop the cached registry so env changes take effect. Test/CLI use only."""
    global _registry
    _registry = None


def resolve(role: ModelRole) -> ModelRecord:
    return registry().resolve(role)


def model_id_for(role: ModelRole) -> str:
    """The concrete, active model id bound to `role`."""
    return registry().model_id_for(role)


@dataclass(frozen=True)
class Completion:
    """A gateway response plus the provenance a trace needs."""

    text: str
    model_id: str
    provider: str
    role: ModelRole
    input_tokens: int = 0
    output_tokens: int = 0
    # The model hit its ceiling before finishing. An empty `text` then means
    # "cut off mid-thought", which is an infrastructure failure — not "the model
    # declined to answer", which is a verdict. Wave 6 blocker 3 was invisible
    # precisely because those two were the same empty string.
    truncated: bool = False

    @property
    def estimated_cost_usd(self) -> float:
        record = registry().get(self.model_id)
        if record is None:
            return 0.0
        return (
            self.input_tokens * record.cost_per_1m_input_usd
            + self.output_tokens * record.cost_per_1m_output_usd
        ) / 1_000_000


# ---------------------------------------------------------------------------
# Provider binding
# ---------------------------------------------------------------------------


def provider() -> ChatProvider:
    """The active chat provider, defaulting to Groq."""
    global _provider
    if _provider is None:
        from mao.providers.llm.groq_provider import GroqChatProvider

        _provider = GroqChatProvider()
    return _provider


def set_provider(new_provider: ChatProvider) -> None:
    """Bind a provider. Used by tests and by deployment wiring."""
    global _provider
    _provider = new_provider


def reset_provider() -> None:
    """Restore the default provider and drop the cached local ones."""
    global _provider
    _provider = None
    _local_providers.clear()


def provider_for(record: ModelRecord) -> ChatProvider:
    """The provider that serves *record*: its own pinned local one, or the global `provider()`."""
    if record.provider != LOCAL_PROVIDER_NAME:
        return provider()
    from mao.providers.llm.local_openai import DIGEST_PATTERN, LocalEgressRefused, LocalOpenAICompatProvider

    if not DIGEST_PATTERN.fullmatch(record.revision):
        raise LocalEgressRefused("a local model record without a pinned digest is never called")
    base_url = os.getenv(LOCAL_BASE_URL_ENV, "").strip() or DEFAULT_LOCAL_BASE_URL
    key = (base_url, record.model_id, record.revision)
    if key not in _local_providers:
        _local_providers[key] = LocalOpenAICompatProvider(
            base_url=base_url, model_id=record.model_id, digest=record.revision)
    return _local_providers[key]


# ---------------------------------------------------------------------------
# Serving identity
# ---------------------------------------------------------------------------


def _count(value: object) -> int | None:
    """A token count the provider reported, or None when it reported something that is not one."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


@dataclass(frozen=True)
class _ProviderAttempt:
    """One call to a provider, from just before it starts. Recorded once, after it has ended.

    A transport retry inside the provider is part of the attempt, so `latency_ms` includes any rate-limit wait.
    """

    active: ChatProvider
    role: ModelRole
    model: ModelRecord
    attempt: int = 1
    started_at: str = field(default_factory=utc_now)
    start: float = field(default_factory=time.perf_counter)

    def record(self, *, serving: object = None, outcome: str = "ok", error_type: str = "",
               response: ProviderResponse | None = None, structured_ok: bool | None = None,
               ended: float | None = None) -> None:
        """Write the sidecar record and, unless the call failed, RE-1's `model.called`. Never raises."""
        try:
            call_id = uuid4().hex
            reported = serving if isinstance(serving, ServingMetadata) else None
            usage_known = reported is None or reported.usage_reported
            input_tokens = _count(response.input_tokens) if response is not None and usage_known else None
            output_tokens = _count(response.output_tokens) if response is not None and usage_known else None
            truncated = bool(response.truncated) if response is not None else None
            latency_ms = ((time.perf_counter() if ended is None else ended) - self.start) * 1000.0
            observed_date = utc_now()[:10]

            # The gateway knows which model it asked for; it does not take the provider's word for it.
            trusted = ServingMetadata(requested_model=self.model.model_id)
            unnamed = ServingMetadata(requested_model="")
            provider_name = getattr(self.active, "name", "")
            # Each attempt gives up what may have refused the one before; the last holds only what this module
            # made itself, so a value that cannot be written never loses the call it belongs to.
            attempts: list[tuple[ServingMetadata, str, str, bool]] = [
                (replace(reported, requested_model=self.model.model_id) if reported else trusted,
                 provider_name, error_type, False),
                (trusted, provider_name, error_type, False),
                (trusted, provider_name, error_type, True),
                (unnamed, provider_name, error_type, True),
                (unnamed, "unknown", "", True),
            ]
            for index, (metadata, name, error, model_refused) in enumerate(attempts):
                try:
                    identity = ServingIdentity.build(
                        role=self.role.name, provider=name, metadata=metadata, latency_ms=latency_ms,
                        input_tokens=input_tokens, output_tokens=output_tokens, attempt=self.attempt,
                        truncated=truncated, observed_date=observed_date, outcome=outcome, error_type=error,
                        call_id=call_id, started_at=self.started_at, metadata_refused=index > 0,
                        model_refused=model_refused,
                    )
                    written = identity.as_record()
                    break
                except Exception as exc:  # noqa: BLE001 - a bad value loses its own field, never the call
                    logger.warning("serving identity field refused: %s", type(exc).__name__)
            else:
                return

            serving_sink.record(identity)
            if outcome == "error":
                return  # RE-1's model.called has no slot for a failure
            # `latency_ms` is unrounded: with role, model and attempt it joins this event to its sidecar record.
            attrs: dict[str, object] = {"role": self.role.name, "latency_ms": latency_ms, "attempt": self.attempt}
            if "model" in written:
                attrs["model"] = written["model"]
            if input_tokens is not None:
                attrs["input_tokens"] = input_tokens
            if output_tokens is not None:
                attrs["output_tokens"] = output_tokens
            # A local model has no price: a recorded 0 would read as a measured one.
            if (input_tokens is not None and output_tokens is not None
                    and self.model.provider != LOCAL_PROVIDER_NAME):
                attrs["cost_usd"] = Completion(
                    text="", model_id=self.model.model_id, provider=self.active.name, role=self.role,
                    input_tokens=input_tokens, output_tokens=output_tokens).estimated_cost_usd
            if truncated is not None:
                attrs["truncated"] = truncated
            if structured_ok is not None:
                attrs["structured_ok"] = structured_ok
            record_event("model.called", attrs, stage_id=f"model.{self.role.name.lower()}")
        except Exception as exc:  # noqa: BLE001 - recording must never fail the recorded call
            logger.warning("serving identity not recorded (non-fatal): %s", type(exc).__name__)


def _recorded_complete(active: ChatProvider, *, role: ModelRole, model: ModelRecord, messages: list[dict],
                       temperature: float, max_tokens: int, attempt: int = 1,
                       validate: Callable[[str], bool] | None = None) -> ProviderResponse:
    """One provider completion, recorded whether it answers or raises. Call only after `authorise`.

    *validate* sees the reply text and nothing else; its verdict becomes `structured_ok`. A validator that raises
    counts as False, and its exception is dropped unlogged because it may quote the reply.
    """
    call = _ProviderAttempt(active, role, model, attempt)
    try:
        raw = active.complete(
            model_id=model.model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except BaseException as exc:
        call.record(outcome="error", error_type=type(exc).__name__)
        raise
    ended = time.perf_counter()  # before the validator runs: its time is not the provider's
    structured_ok: bool | None = None
    if validate is not None:
        try:
            structured_ok = validate(raw.text) is True
        except Exception:  # noqa: BLE001 - never logged: it may quote the reply
            structured_ok = False
    call.record(serving=getattr(raw, "serving", None), response=raw, structured_ok=structured_ok, ended=ended)
    return raw


def _recorded_stream(deltas: Iterator[str], call: _ProviderAttempt) -> Iterator[str]:
    """Pass *deltas* through and record the call once, when they end, fail or are abandoned.

    The record carries no token counts: a streamed call's usage is not available here, and 0 would read as
    measured. A stream nobody starts to read is not recorded.
    """
    outcome, error_type = "ok", ""
    try:
        yield from deltas
    except GeneratorExit:
        outcome = "closed"
        raise
    except BaseException as exc:
        outcome, error_type = "error", type(exc).__name__
        raise
    finally:
        call.record(serving=getattr(deltas, "serving", None), outcome=outcome, error_type=error_type)


def _outgoing_text(messages: list[dict]) -> list[str]:
    """EVERY string an outgoing message carries, at any depth (SR-17).

    This used to read `content` when it was a `str`, plus the `text` of each multipart part, and nothing else. The
    egress policy's own comment on the removed vision row already said what that costs - *"`_outgoing_text` reads
    only the text parts of a multipart turn, so the run-scoped identifier assertion, the second wall, is a
    structural no-op for the image half"* - and the same hole covered `image_url.url`, the OpenAI-style `name`
    field, `tool_calls[].function.arguments`, `tool_call_id` and anything a future provider field adds.

    So the walk is now structural rather than a list of known fields: a field added later is asserted by default,
    which is the only version of this function that cannot go stale. Dictionary KEYS are not walked - they are
    field names chosen by the call site, not request content. Non-text leaves are a declared CHOICE, not a fact:
    numbers and booleans carry nothing a substring assertion could read, and `bytes` is exempt because no call
    site sends one - if a provider field ever carries text as bytes, this walk must decode and assert it (review
    R-11). `authorise` refuses a non-`str` in `texts`, so the walk yields strings only.

    There is NO exemption inside a string. A `data:` URI is asserted whole, like every other string. The owner
    ruled this on EGR3-R12 after the exemption that used to live here (EGR3-X2, the base64 payload of a `data:`
    URI) had to be corrected twice: keyed on the content of a string it was a caller-controlled bypass of this
    whole wall, because `domain_classifier` sends the query as the entire `content` of a user message and a query
    beginning `data:text/plain,` was then asserted only as far as its first comma (review R2-1); keyed on a field
    name and a `;base64,` marker it was still reachable through any field named `url`, through a marker placed
    after the comma, and with a payload never validated as base64 (reviews R3-3, R3-6). Nothing used it - the
    vision row is absent from `policy._ALLOWED`, so a vision call is refused as an unnamed flow before any text
    is asserted - so the exemption only ever carried risk.

    **If vision returns**, the cost it existed to avoid (asserting ~5 Mchar of base64, measured at 10 coincidental
    refusals in 20 random 2 MB images against one registered four-character record-like value, and seconds of
    latency per call) comes back, and the answer is NOT to reinstate a string exemption: the image bytes must
    reach `authorise` as a typed non-`str` payload that this walk never sees. That is a new Tier A design and a
    precondition of re-enabling vision, recorded with the re-enablement conditions.
    """
    texts: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, str):
            texts.append(node)
        elif isinstance(node, Mapping):
            for value in node.values():
                walk(value)
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            for item in node:
                walk(item)

    for message in messages:
        walk(message)
    return texts


def complete(
    *,
    role: ModelRole,
    messages: list[dict],
    purpose: EgressPurpose,
    # No default. A trust class a call site did not state is a trust class
    # this signature asserted on its behalf, and `multimodal_agent` sending a
    # base64 patient scan as SAFE_DERIVED_TEXT is exactly what that produced
    # (A-5, ADV16-7). `EgressPurpose` already refuses to carry a default for
    # this reason - "whichever purpose was chosen as the default would silently
    # become the one every new call site inherits" - and the same argument
    # applies with more force to the class, because the class is what
    # `policy._validate` checks and therefore what makes the table fail closed.
    trust_class: TrustClass | None,
    evidence: Sequence[PublicEvidence] = (),
    temperature: float = 0.2,
    max_tokens: int = 1024,
    validate: Callable[[str], bool] | None = None,
    attempt: int = 1,
    review: str | None = None,
) -> Completion:
    """Run a completion for a capability role.

    `review` names one output review (judge, safety, accuracy, hallucination), for the SAFETY_JUDGE role only: the
    public demo reviews with two models (`registry.public_demo_reviews`). It names a review, never a model.

    `validate` and `attempt` serve `mao.providers.structured`: *validate* judges the reply text and the verdict is
    recorded as `structured_ok` on `model.called`; *attempt* numbers the call, and the truncation retry follows it.

    `purpose` is required and is checked against the egress policy before the
    provider is touched. `trust_class` is required and has no default: it
    declares what the messages carry, and the policy table decides whether that
    is admissible for this purpose. `SAFE_DERIVED_TEXT` is the honest name for
    text that has been through the protected input boundary; it is not
    admissible for clinical synthesis - see `synthesise_clinical` - and it was
    never an honest name for a base64 patient scan.

    `max_tokens` is the budget for the **answer**. The bound model's analysis
    channel is paid for on top of it, from the record's declared
    `reasoning_overhead_tokens`, because the provider counts both against one
    ceiling. A call site therefore states what it needs to read back, and
    rebinding a role to a model that thinks harder re-sizes every one of that
    role's call sites at once.

    Getting this wrong is silent: the model spends the ceiling reasoning and
    returns an empty `content`, which every parser downstream reads as "said
    nothing". That is Wave 6 blocker 3, and it refused 5 of 5 ordinary clinical
    questions while the test suite stayed green.

    The declared overhead is sized from measurement, not from worst-case
    paranoia, because the provider's rate limiter charges the *requested*
    ceiling and not the tokens actually produced — a 429 observed during
    remediation reported "Limit 200000, Used 199385, Requested 2333". An
    over-generous ceiling therefore costs real quota on every call, including
    the overwhelming majority that never approach it.

    So the tail is handled by retrying rather than by pre-paying for it: if the
    model is cut off mid-thought and returns nothing readable, the call is made
    once more with a materially larger allowance. The common case stays cheap,
    the rare case self-heals, and neither one returns the silent empty string
    that was Wave 6 blocker 3.

    There is deliberately no `model_id` parameter: business logic must not be
    able to bypass role resolution and hand a raw (possibly retired) id to a
    provider.
    """
    if review is not None and role is not ModelRole.SAFETY_JUDGE:
        raise ValueError("only the SAFETY_JUDGE role may name a review")
    if purpose is EgressPurpose.CLINICAL_SYNTHESIS:
        raise EgressRefused(
            "clinical synthesis does not accept free-text messages. Build a "
            "SafeSynthesisContext through the Safe Handoff Compiler and call "
            "gateway.synthesise_clinical(). Under the approved M-1 policy an "
            "external synthesis model receives SafeSynthesisContext plus "
            "PublicEvidence and nothing else — a scrubbed report is not a "
            "synthesis payload."
        )
    authorise(
        destination=Destination.MODEL_PROVIDER,
        purpose=purpose,
        trust_class=trust_class,
        texts=_outgoing_text(messages),
        evidence=evidence,
    )
    record = resolve(role) if review is None else registry().resolve_review(review)
    active = provider_for(record)
    raw = _recorded_complete(
        active,
        role=role,
        model=record,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens + record.reasoning_overhead_tokens,
        attempt=attempt,
        validate=validate,
    )

    # Cut off before it said anything. Not a verdict — a budget failure.
    if raw.truncated and not raw.text.strip():
        retry_ceiling = max_tokens + record.reasoning_overhead_tokens * _TRUNCATION_RETRY_FACTOR
        logger.warning(
            "role=%s model=%s produced no content before its ceiling (answer %d "
            "+ overhead %d); retrying once at %d",
            role.name, record.model_id, max_tokens,
            record.reasoning_overhead_tokens, retry_ceiling,
        )
        raw = _recorded_complete(
            active,
            role=role,
            model=record,
            messages=messages,
            temperature=temperature,
            max_tokens=retry_ceiling,
            attempt=attempt + 1,
            validate=validate,
        )
        if raw.truncated and not raw.text.strip():
            # Report it loudly. Every parser downstream fails closed on an empty
            # reply, so this becomes a refused clinical answer, and the declared
            # overhead for this model is the thing to fix.
            logger.error(
                "role=%s model=%s returned no content even at %d tokens — raise "
                "reasoning_overhead_tokens for this model",
                role.name, record.model_id, retry_ceiling,
            )
    elif raw.truncated:
        logger.warning(
            "role=%s model=%s hit its ceiling (answer budget %d + reasoning "
            "overhead %d) — the answer may be cut short",
            role.name, record.model_id, max_tokens, record.reasoning_overhead_tokens,
        )

    completion = Completion(
        text=raw.text,
        model_id=record.model_id,
        provider=active.name,
        role=role,
        input_tokens=raw.input_tokens,
        output_tokens=raw.output_tokens,
        truncated=raw.truncated,
    )
    # Accounting happens here so no agent has to carry it. A no-op unless the
    # request bound a collector.
    usage.record(
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.estimated_cost_usd,
    )
    return completion


#: The system instruction for a typed clinical synthesis.
#:
#: The model is told what it is receiving, because it is receiving something
#: different from what it used to: a minimum-necessary projection rather than a
#: de-identified document. Telling it the case description is deliberately
#: partial is what stops it filling the gaps — the previous prompt said the
#: report "has already been de-identified", which invited exactly that.
_CLINICAL_SYNTHESIS_FRAMING = (
    "The case below is a minimum-necessary projection of a patient record. It "
    "contains no identifiers and it is not the full record: facts that could "
    "not be carried safely are absent rather than summarised. Reason only from "
    "what is stated and from the evidence supplied. Where a fact you would need "
    "is missing, say which fact and do not assume it. "
    # The projection now STATES whether it is complete, on its second line, and
    # this instruction is what makes that statement actionable. Previously the
    # model was told to look for missing facts with nothing telling it whether
    # any were missing - and then, briefly, with the missing lines themselves
    # pasted in, which put unparsed note prose into this prompt (AR17-2).
    "Read the 'Case completeness' line first. If it says the projection is "
    "INCOMPLETE, the omitted content may be clinically decisive: say so in your "
    "answer, name what you would need, and do not present your conclusion as if "
    "the whole case were before you."
)


def synthesise_clinical(
    *,
    system_prompt: str,
    context: SafeSynthesisContext,
    evidence: Sequence[PublicEvidence] = (),
    role: ModelRole = ModelRole.CLINICAL_SYNTHESIS,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> Completion:
    """External clinical synthesis, from typed facts only.

    The user turn is rendered HERE, from `context.render()` and the evidence.
    There is no parameter through which a caller can add free text, so the
    approved M-1 policy is a property of the signature rather than a rule a call
    site has to remember — which is the difference between this and every
    previous attempt at the same guarantee.
    """
    if not isinstance(context, SafeSynthesisContext):
        raise EgressRefused(
            "clinical synthesis requires a SafeSynthesisContext built by the "
            f"Safe Handoff Compiler, not {type(context).__name__}."
        )

    rendered_evidence = "\n\n".join(
        f"[{index}] {item.title or item.source_id or item.evidence_id}\n{item.text}"
        for index, item in enumerate(evidence, 1)
    )
    user_turn = (
        f"{_CLINICAL_SYNTHESIS_FRAMING}\n\n"
        f"## Case\n{context.render()}\n\n"
        f"## Evidence\n{rendered_evidence or 'No evidence was retrieved.'}"
    )

    authorise(
        destination=Destination.MODEL_PROVIDER,
        purpose=EgressPurpose.CLINICAL_SYNTHESIS,
        trust_class=TrustClass.SAFE_SYNTHESIS_CONTEXT,
        # The case half AND the system prompt (SR-17). The system prompt is a parameter, so a call site that
        # builds it from request data would have put that data on the wire unasserted; asserting it costs nothing
        # when it is the fixed clinical prompt it should be.
        #
        # The EVIDENCE is the one declared exemption, and it is the exemption this module's docstring and
        # `RequestProtection.leaked_in` already justify: retrieved text came from outside the trust boundary
        # before this request began, so it cannot be a disclosure of this patient, and a corpus that says
        # `Parkinson` on almost every page would otherwise refuse the answer for a patient of that name - a
        # patient-safety cost paid for no privacy gain. The evidence TEXT is masked out of the asserted texts by
        # registered span under EM-1 (`maskable_evidence`); the evidence TITLE and source id are public corpus
        # metadata of a document this run cited, and the Phase-3 slice checks them under EM-1 in the brief
        # (slice architecture s.1.3c, s.2). Recorded as exemption EGR3-X1.
        texts=[context.render(), system_prompt],
        payload=context,
        evidence=tuple(evidence),
    )

    record = resolve(role)
    active = provider_for(record)
    raw = _recorded_complete(
        active,
        role=role,
        model=record,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_turn},
        ],
        temperature=temperature,
        max_tokens=max_tokens + record.reasoning_overhead_tokens,
    )
    completion = Completion(
        text=raw.text,
        model_id=record.model_id,
        provider=active.name,
        role=role,
        input_tokens=raw.input_tokens,
        output_tokens=raw.output_tokens,
        truncated=raw.truncated,
    )
    usage.record(
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.estimated_cost_usd,
    )
    return completion


def stream(
    *,
    role: ModelRole,
    messages: list[dict],
    purpose: EgressPurpose,
    # No default. A trust class a call site did not state is a trust class
    # this signature asserted on its behalf, and `multimodal_agent` sending a
    # base64 patient scan as SAFE_DERIVED_TEXT is exactly what that produced
    # (A-5, ADV16-7). `EgressPurpose` already refuses to carry a default for
    # this reason - "whichever purpose was chosen as the default would silently
    # become the one every new call site inherits" - and the same argument
    # applies with more force to the class, because the class is what
    # `policy._validate` checks and therefore what makes the table fail closed.
    trust_class: TrustClass | None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> Iterator[str]:
    """Stream a completion for a capability role.

    Same contract as `complete`, including the egress authorisation and the
    reasoning-overhead budgeting. Streaming exists on the gateway so the API
    layer never has to reach past it into `mao.core.llm` to get incremental
    delivery — which it did, and which also meant that path resolved its model
    from a config alias rather than from the registry.

    A streamed response is subject to the SAME egress policy as a buffered one.
    Transport is not a safety input, and a purpose that may not send free text
    when the answer is buffered may not send it when the answer is streamed.
    """
    if purpose is EgressPurpose.CLINICAL_SYNTHESIS:
        raise EgressRefused(
            "clinical synthesis does not accept free-text messages on the "
            "streaming path either. Transport is not a safety input."
        )
    authorise(
        destination=Destination.MODEL_PROVIDER,
        purpose=purpose,
        trust_class=trust_class,
        texts=_outgoing_text(messages),
    )
    record = resolve(role)
    active = provider_for(record)
    call = _ProviderAttempt(active, role, record)
    try:
        deltas = active.stream(
            model_id=record.model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens + record.reasoning_overhead_tokens,
        )
    except BaseException as exc:
        call.record(outcome="error", error_type=type(exc).__name__)
        raise
    return _recorded_stream(deltas, call)
