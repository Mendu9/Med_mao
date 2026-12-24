r"""The chat routes' single entry into the protected input boundary.

## ADV15-8 — the channel that was never a call site

`apply_input_guardrails` was applied to `request.query` and to nothing else.
`request.chat_history` went into `make_initial_state` verbatim at all three call
sites, and from `state["chat_history"]` it reached the provider in three places
with no scrub anywhere between:

    mao/agents/router.py          _format_history(state["chat_history"][-3:])
    mao/agents/graphrag_agent.py  messages.extend(state["chat_history"][-4:])
    mao/agents/critic_agent.py    messages.extend(chat_history[-4:])

Measured over the real HTTP surface, a history turn containing
`Patient Name: Harold Nkemdirim, MRN: RGT/44219/B, NHS Number: 943 476 5919,
DOB: 12/03/1948` delivered all four identifiers to the provider.

That is not a de-identification defect — the de-identifier was never called. It
is ordinary traffic, too: a chat UI resends the turns it displayed, and what it
displayed is what the clinician typed, because the server never returns the
de-identified query to the client for it to send back instead.

So this module exists to make "which channels the route protects" a property of
ONE function rather than of what each route handler remembered. The route hands
over everything the caller sent; `protect()` decides what happens to each
channel; and a channel added later is a field on `RawSensitiveInput` or it does
not reach a model.

## ADV15-7 — bounding what the route accepts

`ChatRequest.query` was capped at 8,000 characters while `metadata` was an
unvalidated `dict[str, Any]`, so the cap sat on the one channel that did not
need it. The metadata dict is not free: `CacheKeyInputs.metadata_digest()`
serialises *all* of it with `json.dumps` before the graph is ever entered, so an
unbounded dict is CPU spent on the request thread by an unauthenticated caller —
and there is no authentication anywhere in `mao/api/`.

The extracted-text and attachment-byte caps are enforced where the bytes are
read, in `clinical_agent._extract_pdf_text`. This module bounds what the ROUTE
accepts before any of that, and `payload_too_large` is what turns every one of
those refusals into the same 413 on both `/chat` and `/chat/stream`.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from fastapi import HTTPException

from mao.agents.evidence_refusal import REFUSAL_MESSAGE
from mao.guardrails.db_helper import log_guardrail_event
from mao.guardrails.input_guardrails import GuardrailSeverity
from mao.trust.classes import InputChannel, RawSensitiveInput
from mao.trust.egress.gateway import OBFUSCATED_ONLY, RequestProtection
from mao.trust.handoff.compiler import HandoffRefused
from mao.trust.handoff.effective import UNITS
from mao.trust.handoff.schema import HONOURED_KEYS
from mao.trust.inputs import limits
from mao.trust.inputs.boundary import _STRUCTURED_PLACEHOLDER, ProtectedInput, _is_identifying, protect

#: The metadata key carrying the caller's structured patient fields - the same
#: key `mao.agents.clinical_agent._STRUCTURED_KEY` reads (pinned equal by
#: tests/p3_privacy/test_patient_fields_are_registered.py).
PATIENT_FIELDS_KEY = "patient_fields"

logger = logging.getLogger(__name__)

#: Top-level metadata keys one request may carry.
#:
#: The real payloads are `image_b64`, `report_b64`, `audio_b64`, a handful of
#: scoping ids and `patient_fields`. Sixty-four leaves generous room for a
#: client that sends more than anyone anticipated, while refusing the dictionary
#: whose only purpose is to be large.
MAX_METADATA_KEYS = 64

#: Characters across the whole metadata structure, nested values included.
#:
#: Sized so one attachment at the shared decoded-byte cap still fits: base64 of
#: `MAX_DECODED_ATTACHMENT_BYTES` is about 5.34 million characters, and the
#: remainder is slack for a data-URI prefix and the scalar fields beside it.
#: Deliberately expressed FROM that constant rather than as an independent
#: number, so raising the attachment cap cannot leave this one silently below it.
MAX_METADATA_CHARS = limits.MAX_DECODED_ATTACHMENT_BYTES // 3 * 4 + 200_000

#: Containers and scalars visited while measuring. Bounds the walk itself, so a
#: deeply nested or very wide structure costs a fixed amount to refuse rather
#: than being measured in full first.
MAX_METADATA_NODES = 10_000

#: What a non-string scalar counts as. Charged at a flat rate rather than
#: measured with `str()`, because `str()` on a caller-supplied integer of a
#: million digits is itself the denial of service being refused.
_SCALAR_COST = 8


def bound_metadata(metadata: Mapping[str, Any]) -> None:
    """Refuse a metadata structure this endpoint will not process.

    Raises `limits.InputTooLarge`, which both routes translate into a 413.
    Never truncates: a request answered from a silently trimmed attachment is
    the same class of failure as a silently trimmed report.
    """
    if len(metadata) > MAX_METADATA_KEYS:
        raise limits.InputTooLarge(
            "request metadata", len(metadata), MAX_METADATA_KEYS
        )

    total = 0
    visited = 0
    stack: list[Any] = [metadata]
    while stack:
        item = stack.pop()
        visited += 1
        if visited > MAX_METADATA_NODES:
            raise limits.InputTooLarge(
                "request metadata", visited, MAX_METADATA_NODES
            )
        if isinstance(item, str):
            total += len(item)
        elif isinstance(item, Mapping):
            for key, value in item.items():
                total += len(str(key))
                stack.append(value)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            stack.extend(item)
        elif isinstance(item, (bytes, bytearray)):
            total += len(item)
        else:
            total += _SCALAR_COST
        if total > MAX_METADATA_CHARS:
            raise limits.InputTooLarge(
                "request metadata", total, MAX_METADATA_CHARS
            )


#: D-03 HA: what a user is told when the evidence came from the in-image copy. Shown from
#: ``metadata["evidence_tier_notice"]`` (`mao.api.finalize`); it is never part of a response's text.
EVIDENCE_TIER_NOTICE = (
    "The evidence service was unavailable, so the curated evidence for this answer was retrieved from "
    "a built-in copy of the same evidence package; ranking may differ slightly."
)
_NOTICE_RE = re.compile(r"\s+".join(re.escape(word) for word in EVIDENCE_TIER_NOTICE.split()))


def _without_our_notices(chat_history: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """The history without our own system notices: a client resends what it displayed.

    An assistant turn containing the evidence refusal is dropped (it answered nothing), and the
    evidence-tier notice is cut from a turn that has it, so neither is replayed into a prompt as if
    the assistant had said it. Both are code constants, matched up to whitespace.
    """
    kept: list[Mapping[str, str]] = []
    refusal = " ".join(REFUSAL_MESSAGE.split())
    for turn in chat_history:
        if turn.get("role") != "assistant":
            kept.append(turn)
            continue
        content = str(turn.get("content", ""))
        if refusal in " ".join(content.split()):
            continue
        without = _NOTICE_RE.sub("", content)
        if without == content:
            kept.append(turn)
        elif without.strip():
            kept.append({**turn, "content": without.strip()})
    return kept


def protect_chat_request(
    *,
    query: str,
    chat_history: Sequence[Mapping[str, str]],
    metadata: Mapping[str, Any],
    trace_id: str,
) -> ProtectedInput:
    """Take every channel this request carries through the boundary, once.

    `refuse_ambiguity=False` is the chat posture the boundary documents: the
    clinician wrote this text and reads the answer, so an over-redaction is
    visible and recoverable while a leak is not. It is not a decision about
    documents — a report or a transcript is extracted deep in the graph, by the
    agent that received the attachment, and enters through `protect_channel`
    with the refusal on, against THIS request's protection record.
    """
    bound_metadata(metadata)

    protected = protect(
        RawSensitiveInput(
            query=query,
            chat_history=tuple(
                (str(turn.get("role", "user")), str(turn.get("content", "")))
                for turn in _without_our_notices(chat_history)
            ),
        ),
        trace_id=trace_id,
        refuse_ambiguity=False,
    )

    # The `pii_detected` guardrail event moved here with the scrub itself.
    # `apply_input_guardrails` used to emit it as a side effect of scrubbing;
    # now that it no longer scrubs, the boundary is the only place that knows,
    # and dropping the event would have deleted an audit signal silently rather
    # than moving it.
    identifiers = protected.protection.identifiers
    if identifiers:
        log_guardrail_event(
            trace_id,
            "pii_detected",
            triggered=True,
            detail=f"{len(identifiers)} removed at the protected input boundary",
            severity=GuardrailSeverity.INFO,
        )
    # After the event, which counts what was REMOVED; registration removes nothing.
    register_patient_identifiers(protected.protection, metadata)
    return protected


#: Scalar leaves one `patient_fields` structure may contribute. The metadata walk in `bound_metadata` already
#: bounds the whole structure, so this is the bound for a direct caller of `register_patient_identifiers` and a
#: ceiling on the work one request can ask of the registration pass.
MAX_FIELD_LEAVES = 256


#: How deep a `patient_fields` value may nest. `bound_metadata` admits up to `MAX_METADATA_NODES` nodes and is
#: iterative, so a 1 500-deep list reached this walk and raised `RecursionError` - an unhandled 500 where the
#: boundary promises a 413 (review R-9). No real structure is deeper than a handful.
MAX_FIELD_DEPTH = 32


def _leaves(value: Any, budget: list[int], depth: int = 0) -> Iterator[str]:
    """Every scalar a `patient_fields` value carries, nested dicts and lists included (SR-08).

    `{"patient_name": {"forename": "Harold", "surname": "Nkemdirim"}}` registered NOTHING before this: the value was
    not a scalar, so the loop skipped it, and `clinical_agent._structured_fields` then stringified the whole dict
    (`"{'forename': 'Harold', ...}"`) as the value the removal pass looks for - a string no document contains. The
    document's own `Harold Nkemdirim` was therefore neither removed nor registered, which is P3-GLUED-F1 again
    through a shape rather than through a character. Every leaf is registered under the key that carried it; nothing
    is rewritten, and the removal side is unchanged (R-b).
    """
    if depth > MAX_FIELD_DEPTH:
        raise limits.InputTooLarge("patient_fields", depth, MAX_FIELD_DEPTH)
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (str, int, float)):
        # Exhausting the budget REFUSES the request rather than stopping quietly. The keys of `patient_fields` are
        # in the caller's order, so a budget that merely stops is itself an attack: `{"notes": [257 junk leaves],
        # "patient_name": "Harold Nkemdirim"}` would register nothing for the name and send it to a provider
        # unasserted. Fail-closed, the way `bound_metadata` already refuses an oversized structure.
        if budget[0] <= 0:
            raise limits.InputTooLarge("patient_fields", MAX_FIELD_LEAVES + 1, MAX_FIELD_LEAVES)
        budget[0] -= 1
        text = str(value).strip()
        if text:
            yield text
        return
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _leaves(item, budget, depth + 1)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            yield from _leaves(item, budget, depth + 1)


#: An unknown key's value must look like a RECORD or a CONTACT, not like an observation. Six characters of
#: substance, one token, and not a quantity: `10 mg`, `128/76`, `15/15`, `48 mL/min`, `Ward 12B` and `10.5mg/kg`
#: all satisfied the first form of this test ("four characters and a digit"), and such a value is then asserted
#: whole by containment against every outgoing text - so the document's own repetition of the dose refused the
#: request. That is independent review F1's false-refusal class reached through a digit instead of a word
#: (review R-2).
MIN_IDENTIFIER_SHAPED_CHARS = 6
#: ...and ONE digit is not enough either: a clinical term can be a single hyphenated token carrying a digit, so
#: `COVID-19`, `SARS-CoV-2`, `CHA2DS2-VASc`, `Type-2-diabetes`, `FEV1/FVC` and `25-OH-vitamin-D` armed the
#: document against itself - review F1's class again, reached through a hyphen instead of a unit (review R2-2). A
#: record, postcode, NHS, telephone or date value carries three digits or more; an `@` stands on its own.
MIN_IDENTIFIER_SHAPED_DIGITS = 3
_UNIT = "(?:" + "|".join(re.escape(unit) for unit in sorted(UNITS, key=len, reverse=True)) + ")"
#: A number, optionally a ratio, optionally a unit from the closed list - and a unit may itself be a quotient of
#: two of them (`mg/kg`), which `UNITS` lists only for the quotients the handoff grammar carries.
#: At most FOUR digits a side, which is the same bound `effective._READING` puts on a stated reading: a longer
#: digit run is a record, an NHS or insurance number or a telephone number, never an observation.
_QUANTITY = re.compile(r"^[0-9]{1,4}(?:[.,][0-9]{1,3})?(?:/[0-9]{1,4}(?:[.,][0-9]{1,3})?)?\s*"
                       r"(?:" + _UNIT + r"(?:/" + _UNIT + r")?)?$", re.IGNORECASE)


def _identifier_shaped(text: str) -> bool:
    """Whether a value is of a shape ordinary clinical prose never has: a single record- or contact-like token.

    The test for an UNKNOWN key. A record, contact, postcode or date value is not a word, so registering it has no
    measured false-refusal cost; a free-text value under an unknown key is indistinguishable from clinical prose,
    and registering that is exactly the false-refusal surface independent review F1 found (`March`, `1950`,
    `1000`). A quantity is prose too: it is what the letter says about the patient, not what identifies them, and
    the units are the SAME closed list the handoff grammar admits (`effective.UNITS`), so the two walls cannot
    disagree about what a measurement is.
    """
    if len(text.split()) != 1:
        return False
    if _QUANTITY.match(text.strip()):
        return False
    stripped = "".join(character for character in text if character not in " -_./()")
    if len(stripped) < MIN_IDENTIFIER_SHAPED_CHARS:
        return False
    return ("@" in text
            or sum(character.isdigit() for character in text) >= MIN_IDENTIFIER_SHAPED_DIGITS)


def register_patient_identifiers(protection: RequestProtection, metadata: Mapping[str, Any]) -> None:
    """Register every identifying value the caller named, whether or not any removal later matches it.

    P3-GLUED-F1 (repair R-a, reports/p3/glued/OWNER_RULING_P3_GLUED_F1.md). The
    removal pass records a caller-named value only when it finds it, so a value
    it misses - `Nkem­dirim`, split by a soft hyphen - was also unknown to
    the egress assertion, and reached the provider. Registered here, at the one
    boundary both `/chat` routes cross before any egress, the assertion (whose
    `_visible` sees through such characters) refuses the call instead.

    Registration only: no text is rewritten, and only identifying keys count.
    Every value is asserted WHOLE: the kind is prefixed so that no key spelling
    (`dob`, `phone`, `mrn`) lands in the gateway's token-wise kinds, where every
    token of a value never seen in the request - `March`, `1950`, `1000` - would
    refuse ordinary clinical text (independent review F1).

    SR-08 adds two shapes the first rule could not see:

    * **a nested dict or list value** under any key, walked to its scalar leaves (`_leaves`);
    * **an unknown key** - one that is neither an identifying key nor a clinical key the handoff schema honours -
      whose value is identifier-shaped (`_identifier_shaped`). A caller who sends the patient's passport or
      insurance number under a key this boundary has never heard of gets it registered; a free-text value under
      such a key does not, which is the residual EGR3-R2 records.

    Not registered, each measured as a false-refusal source
    (reports/p3/glued/P3_GLUED_RECORD.md):

    * a ONE-WORD name: `surname: Parkinson` refused every query about Parkinson
      disease (8 of 10 common-word surnames). The E1 rule (P3E-R-1); such a
      value keeps record-on-match - the removal records it when it finds it;
    * any other one-token value with no digit and no `@` - a word (`unknown`,
      `None`, `n/a`), not an identifier;
    * a clinical key the handoff schema honours, at any depth.
    """
    fields = metadata.get(PATIENT_FIELDS_KEY)
    if not isinstance(fields, Mapping):
        return
    budget = [MAX_FIELD_LEAVES]
    for key, value in fields.items():
        normal = str(key).strip().lower().replace(" ", "_").replace("-", "_")
        if normal in HONOURED_KEYS:
            continue
        identifying = _is_identifying(str(key))
        texts = list(_leaves(value, budget))
        if identifying and len(texts) > 1 and not isinstance(value, (str, int, float)):
            # The leaves of a nested name are each ONE WORD, and a one-word name is asserted only where it appears
            # obfuscated (P3-GLUED-F1-R2). `{"forename": "Harold", "surname": "Nkemdirim"}` therefore left the
            # plainly-spelled `Harold Nkemdirim` admissible while the flat spelling of the same name refused it
            # (the 92-case measurement, case N-nested-name). The whole name the structure spells is registered too,
            # so a nested shape protects exactly as much as a flat one; nothing is rewritten (R-b unchanged).
            texts.append(" ".join(texts))
        for text in texts:
            if not identifying:
                if _identifier_shaped(text):
                    protection.record_identifier(f"FIELD_{str(key).upper()}", text,
                                                 InputChannel.STRUCTURED_FIELDS)
                continue
            if len(text.split()) < 2 and (_STRUCTURED_PLACEHOLDER[normal] == "[NAME]"
                                          or not any(c.isdigit() or c == "@" for c in text)):
                if _STRUCTURED_PLACEHOLDER[normal] == "[NAME]":
                    # P3-GLUED-F1-R2: a one-word name is matched only where it appears obfuscated.
                    protection.record_identifier(f"{OBFUSCATED_ONLY}{str(key).upper()}", text,
                                                 InputChannel.STRUCTURED_FIELDS)
                continue
            protection.record_identifier(f"FIELD_{str(key).upper()}", text, InputChannel.STRUCTURED_FIELDS)


def redaction_notice(protected: ProtectedInput) -> list[str]:
    """What the chat boundary removed, in words safe to return to the caller.

    A-2. The chat posture does not refuse - it redacts and answers - and at
    b63311d it also said nothing, so a clinician who typed
    `Patient Name: Sarah Parkinson    Katz Independence Ladder` got an answer
    from a model that had never been told about the instrument, and no
    indication that anything had been removed. `00_RULES.md` forbids exactly
    that: "a transformation may not silently delete clinically material content
    and then present the result as equivalent to the original."

    Built from `AmbiguityReport.describe()`, which is the SAME formatter the
    422 refusal uses. An over-redaction notice and a refusal are the same
    information delivered with a different posture, and `/chat` and
    `/chat/stream` formatting their own text independently is how they drifted
    apart over `AmbiguousDocument` once already (ADV15-2 / G-3).

    The report is now built from the TRANSFORMATION's own event record
    (`ambiguities_from`), not from a second pass over the text. At `ff34722` it
    was a second pass, and the two disagreed on 256 of 1600 measured chat
    queries — identical shape, identical name, different clinical phrase, one
    announced and one deleted in silence.

    It also names the REMEDY, because the alternative to swallowing the trailing
    words is not a cleverer boundary — `00_RULES.md` forbids emitting a name as
    a partial prefix beside a placeholder, and nothing distinguishes a six-token
    name from a name followed by a clinical phrase. What DOES resolve it is the
    caller stating the identifier, which `remove_known_identifiers` then takes
    by exact match and leaves the clinical content untouched. The 422 has said
    so since Wave 12; saying it here makes the chat posture the same request
    rather than a quieter version of the same wall.

    Names the line and the field, NEVER the value. This is returned over HTTP
    and written to a log, so a notice that quoted the identifier it removed
    would be the disclosure the redaction just prevented.
    """
    if not protected.chat_ambiguities:
        return []
    fields = sorted(
        {item.label for item in protected.chat_ambiguities.items if item.label}
    )
    remedy = (
        "Send the identifier as a structured patient field ("
        + ", ".join(fields)
        + ") and the same message will be processed with the clinical text "
        "left intact."
        if fields
        else "Send the identifier as a structured patient field and the same "
        "message will be processed with the clinical text left intact."
    )
    return [
        "Some text was removed from your message before it was processed, and "
        "the removal may have taken more than the identifier with it.",
        protected.chat_ambiguities.describe(),
        remedy,
    ]


def payload_too_large(exc: limits.InputTooLarge, request_id: str) -> HTTPException:
    """The 413 both chat routes answer with. One construction, so they cannot
    drift the way `/chat` and `/chat/stream` drifted over `AmbiguousDocument` —
    one answered 422 and the other a bare 500.

    The exception's own message names the channel, the size and the limit, and
    tells the caller to send a smaller document or split it. It never carries
    the content: this is raised on the path that handles patient data, and it
    reaches both the application log and an HTTP body.
    """
    logger.warning(
        "request_id=%s refusing oversized input: %s (channel=%s size=%d limit=%d)",
        request_id, exc, exc.channel, exc.size, exc.limit,
    )
    return HTTPException(
        status_code=413,
        detail=f"{exc} Quote this reference if you need help: {request_id}",
    )


def handoff_refused(exc: HandoffRefused, request_id: str) -> HTTPException:
    """The 422 both chat routes answer with when no safe projection exists.

    ADV20-1: this exception had no handler anywhere in `mao/`. It is raised
    inside `compile_handoff`, several frames below the route, so it fell to
    `run_graph`'s generic `except Exception` and reached the caller as an opaque
    500 carrying none of the seven fields it names. The refusal was correct —
    M-1 requires "clarify/request structured input or refuse" and the handoff IS
    refused — but the caller was never told it had happened or what to send, so
    the documented refusal -> structured-resupply loop was unreachable at the
    transport.

    Built here, once, for the same reason `payload_too_large` is: `/chat` and
    `/chat/stream` drifted over `AmbiguousDocument` when each formatted its own
    answer, one replying 422 and the other a bare 500.

    422 rather than 500 because nothing failed. The request was understood and
    declined, and the response says what would make it answerable — which is the
    same posture, and the same status, as the `AmbiguousDocument` refusal
    alongside it.

    THE DETAIL CARRIES NO DOCUMENT CONTENT, by construction rather than by
    filtering: `HandoffRefused.__init__` composes its message from a fixed
    reason string, a coverage percentage and `_WANTED`, and holds no span, no
    line and no source text. That is why this finding was HIGH and not CRITICAL,
    and it is asserted in tests/api/test_a_refused_handoff_reaches_the_caller.py
    rather than left as a claim.
    """
    logger.warning(
        "request_id=%s refusing an unsafe clinical handoff: %s",
        request_id, exc.reason,
    )
    return HTTPException(
        status_code=422,
        detail=f"{exc} Quote this reference if you need help: {request_id}",
    )


#: F4: the remedy a caller can act on. Fixed text: it never names the identifier, its position or the destination.
IDENTIFIER_AT_EGRESS_REMEDY = (
    "A supplied identifier appears in the request in a form the protected boundary could not remove, so the "
    "request was refused before anything was sent. Resend without it, or supply it as plain text in the "
    "structured patient fields."
)


def identifier_at_egress(protection: RequestProtection, request_id: str) -> HTTPException:
    """The 422 both chat routes answer with when an identifier was refused at ANY egress sink (F4).

    Built once, like `handoff_refused`, so `/chat` and `/chat/stream` cannot drift. Owner decision: a genuine
    identifier refusal at any optional sink fails the whole request, even where an agent swallowed the exception and
    recovered - which is why it is read from the request's `refusals` record, not from an exception.

    Non-disclosing by construction: the closed categories (`gateway.CATEGORIES`), a fixed remedy and the request
    id. No value, offset, key text or destination.
    """
    return HTTPException(
        status_code=422,
        detail={
            "code": "IDENTIFIER_AT_EGRESS",
            "categories": sorted(set(protection.refusals)),
            "request_id": request_id,
            "remedy": IDENTIFIER_AT_EGRESS_REMEDY,
        },
    )
