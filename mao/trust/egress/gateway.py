r"""The one place an external, data-bearing call is authorised.

## Three controls, and why each is needed

**1. The flow must be named.** `authorise` refuses any (destination, purpose)
pair that is not a row in `policy._ALLOWED`, and `purpose` has no default. A
call site that does not say why it is calling out cannot call out. This is what
`00_RULES.md` means by "reject unnamed/unapproved flows by default".

**2. The payload's trust class must be admitted by that row.** This is where the
approved M-1 decision becomes executable: the `CLINICAL_SYNTHESIS` row admits
`SAFE_SYNTHESIS_CONTEXT` and nothing else, so a scrubbed free-text report is
refused by type rather than by inspection.

**3. No identifier from THIS request may be in the outgoing text.**

The third control is the one that closes the class of defect the previous six
waves kept reopening, and it is worth being precise about why it works where a
re-scrub does not.

Every earlier control asked a question ABOUT THE TEXT: does this string look
like it contains an identifier? That question is answered by a grammar, a
grammar is a list, and every list in this project has been defeated by an input
the list's author had not seen — a Hangul filler, a markdown asterisk, an eponym
surname, a middle name that is also an English word.

This control asks a different question: is any of the text the protected
boundary REMOVED FROM THIS REQUEST present in what is about to be sent? That is
not a judgement about the characters, it is a lookup in a run-scoped record. It
cannot be widened by a caller, because the caller does not populate it — the
boundary does, from what it actually found. It cannot be forged by a marker in
the input, which is the failure mode of every idempotence mechanism tried so
far. And it catches a channel nobody remembered to scrub, because it does not
care which channel the text came from.

It is a SECOND wall and not the first one. If it fires, something upstream is
broken and the request is refused rather than repaired: a de-identification
defect that reaches the sink is not something to paper over at the sink.

## What is exempt, and why

Retrieved evidence is exempt. It came from outside the trust boundary before
this request began, so it cannot be a disclosure of this patient — and a memory
clinic's evidence corpus contains the word `Parkinson` on almost every page. A
guard that refused every answer whose evidence mentions Parkinson's disease
because the patient is also called Parkinson would be a false refusal on the
clinical path, which is a patient-safety cost paid for no privacy gain.

Evidence is subtracted by REGISTERED SPAN, not by vocabulary: the retrieval
layer registers the text it retrieved, and the assertion masks exactly that text
out of the outgoing payload before looking. So the exemption covers what
retrieval actually returned and nothing else, and a caller cannot claim it.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from mao.core.deident.lexicon import NOT_A_NAME
from mao.trust.classes import (
    ExternalSafePayload,
    InputChannel,
    PrivateIdentifier,
    PublicEvidence,
    TrustClass,
    check_outbound_evidence,
    check_outbound_payload,
)
from mao.trust.egress.policy import (
    EGRESS_POLICY_VERSION,
    Destination,
    EgressPurpose,
    allowed_classes,
    is_named,
)
from mao.trust.identifier_text import (
    FILLERS as _FILLERS,  # noqa: F401  (re-exported under its established name)
)
from mao.trust.identifier_text import (
    SOFT_HYPHEN,
    FoldedText,
    contains_ignorable,
    fold_identifier_text,
    fold_with_source_index,
)
from mao.trust.identifier_text import (
    SUBSTITUTION_GLYPHS as _SUBSTITUTION_GLYPHS,  # noqa: F401  (re-exported)
)
from mao.trust.identifier_text import (
    is_ignorable as _ignorable,
)
from mao.trust.identifier_text import (
    maskable_evidence,
)

logger = logging.getLogger(__name__)


class EgressRefused(Exception):
    """An external call was not authorised. Never carries the payload.

    The message names the flow and the reason. It deliberately does not quote
    the offending text: this exception is raised on the de-identification
    failure path, it is logged, and it reaches an HTTP handler — which is
    exactly the route by which a patient's name previously reached the
    application log.
    """


#: The closed, non-identifying vocabulary an identifier refusal may report (F4). Never a value, never the caller's key.
CATEGORIES: tuple[str, ...] = ("NAME", "DATE_OF_BIRTH", "RECORD_ID", "CONTACT", "ADDRESS", "OTHER_IDENTIFIER")

#: Placeholder class -> category.
_CATEGORY_OF_CLASS = {
    "NAME": "NAME", "DOB": "DATE_OF_BIRTH", "MRN": "RECORD_ID", "NHS": "RECORD_ID", "NI_NUMBER": "RECORD_ID",
    "ACCOUNT": "RECORD_ID", "PHONE": "CONTACT", "EMAIL": "CONTACT", "ADDRESS": "ADDRESS", "POSTCODE": "ADDRESS",
}


def identifier_category(kind: str) -> str:
    """The closed category of an identifier kind label (``KIND:channel``).

    Kinds come from the detector (`NAME`, `DOB`, ...), from registered structured fields (`FIELD_<KEY>`,
    `OBFUSCATED_ONLY_<KEY>`, or `<KEY>` from `protect()`), so a label can carry a caller's key text. The category is
    derived from the key's placeholder CLASS and the key text itself is never returned.
    """
    base = kind.split(":", 1)[0]
    for prefix in ("FIELD_", "OBFUSCATED_ONLY_"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    if base in _CATEGORY_OF_CLASS:
        return _CATEGORY_OF_CLASS[base]
    from mao.trust.inputs.boundary import _STRUCTURED_PLACEHOLDER  # here, not at import: boundary imports this module

    placeholder = _STRUCTURED_PLACEHOLDER.get(base.strip().lower().replace(" ", "_").replace("-", "_"), "")
    return _CATEGORY_OF_CLASS.get(placeholder.strip("[]"), "OTHER_IDENTIFIER")


class IdentifierAtEgress(EgressRefused):
    """An identifier this request registered or removed is present in an outgoing payload (F4).

    The only refusal a caller can act on, so the only one answered as a structured 422 (or, after streaming
    headers, a terminal error event). Every other `EgressRefused` is a policy or programmer fault. Carries the
    closed `categories` only: no value, no offset, no key text, no payload.
    """

    def __init__(self, categories: tuple[str, ...], destination: str, purpose: str) -> None:
        super().__init__(
            f"an identifier this request's protected boundary removed (category {', '.join(categories)}) is present "
            f"in a payload bound for {destination} / {purpose}. The call is refused rather than repaired: a "
            "de-identification defect that reaches the sink is a defect upstream."
        )
        self.categories = categories


#: Identifier values shorter than this are not searched for in outgoing text.
#:
#: A three-character span matches inside ordinary words often enough that the
#: guard would refuse legitimate traffic, and a three-character identifier is
#: not one an attacker learns anything from. Real record numbers, names,
#: postcodes, dates and telephone numbers are all longer.
_MIN_ASSERTABLE = 4

#: Identifier kinds whose values are never ordinary English, so a single token
#: of one is safe to search for on its own.
#:
#: NAME is absent on purpose. A surname is a word — `Parkinson`, `Pick`, `Day`,
#: `Down`, `Rankin` are all neurology vocabulary as well as names — so a NAME is
#: asserted whole, and in contiguous multi-token pieces, but never one token at
#: a time. Emitting a fragment of a name is a de-identification defect and is
#: caught by `tests/trust/test_holdout_deidentification.py`, which is the layer
#: that owns it.
_TOKENWISE_KINDS: frozenset[str] = frozenset(
    {"MRN", "NHS", "DOB", "PHONE", "EMAIL", "POSTCODE", "NI_NUMBER", "ACCOUNT"}
)


#: The character classes and the ignorable predicate now live with the shared fold (`mao.trust.identifier_text`),
#: imported above under their established names. ONE definition for every wall: `_visible`, the obfuscation scan,
#: `fold_identifier_text` and the slice's strict outbound check drop exactly the same characters. That is what kept
#: R1 and R2 from drifting apart (review R2b-2), and SR-06 is what a second, case-sensitive copy of the comparison
#: costs: a registered `Nkemdirim` was readable as `NKEM<U+200B>DIRIM` in an outgoing payload and no wall fired.


#: Kind prefix of a caller-named ONE-WORD name registered for obfuscation-only matching (P3-GLUED-F1-R2). Such a
#: value is flagged only for an occurrence whose own characters include an ignorable character that its registered
#: spelling does not (`_ObfuscationScan`). A plain one-word name is often a clinical word (`Parkinson`, `Down`;
#: P3E-R-1), so a plain occurrence - in any spelling, accented or not - never triggers it.
OBFUSCATED_ONLY = "OBFUSCATED_ONLY_"


class _ObfuscationScan:
    """One outgoing text, FOLDED once (`fold_identifier_text`, s.1.3b), maskable evidence subtracted - built at most
    once per `leaked_in` call and shared by every obfuscation-only identifier (review R2b-1: linear, not quadratic).

    SR-06: the fold replaces the previous "NFKD, then strip ignorables" step, which was case-SENSITIVE on both
    sides, so `NKEM<U+200B>DIRIM` and `nkem<U+25A0>dirim` both evaded a registered `Nkemdirim`. The index mapping
    the scan needs is preserved: `FoldedText.span` returns the decomposed text that produced a folded span,
    including whatever the fold dropped inside it, which is what decides whether an occurrence needed an invisible
    character to be read.

    Evidence is located in the same folded domain as the value, non-overlapping (masking less is the fail-safe
    direction), and marked with a difference array; whether an occurrence touches masked text is a prefix-sum
    lookup. The caller passes `maskable_evidence_texts`, so only evidence that satisfies EM-1 masks anything at
    all: SR-07.
    """

    def __init__(self, text: str, evidence_texts: Sequence[str]) -> None:
        # The fast `str.translate` fold for the haystack; the per-character index map is built only if a registered
        # value is actually found in it, which is the rare branch (review R-7, and R2b-1 is the standing finding
        # about this cost on the request path).
        self._source = text
        self._mapped: FoldedText | None = None
        self.stripped = fold_identifier_text(text)
        # If the text hides nothing, no occurrence in it can carry a hidden character the registered spelling
        # lacks, so no occurrence can be flagged and the index map is never built (review R2-6).
        self.hides_something = contains_ignorable(text)
        delta = [0] * (len(self.stripped) + 1)
        for evidence in evidence_texts:
            needle = fold_identifier_text(evidence)
            if not needle:
                continue
            start = self.stripped.find(needle)
            while start != -1:
                delta[start] += 1
                delta[start + len(needle)] -= 1
                start = self.stripped.find(needle, start + len(needle))
        self.masked_before = [0] * (len(self.stripped) + 1)
        depth = 0
        for k in range(len(self.stripped)):
            depth += delta[k]
            self.masked_before[k + 1] = self.masked_before[k] + (1 if depth > 0 else 0)

    @property
    def mapped(self) -> FoldedText:
        """The haystack's fold with its source index, built at most once and only when something matched."""
        if self._mapped is None:
            self._mapped = fold_with_source_index(self._source)
        return self._mapped

    def occurrences(self, value: str) -> int:
        """Unmasked occurrences of ``value`` readable only through an ignorable its registered spelling lacks."""
        registered = fold_with_source_index(value.strip())
        needle = registered.folded
        if len(needle) < _MIN_ASSERTABLE or not self.hides_something:
            return 0
        # `needle` is already folded, so this is the fold's own case comparison and not a second one (SR-06).
        hyphenation = needle in NOT_A_NAME
        hidden_in_registered = registered.hidden_by_position(0, len(needle))
        count, start = 0, self.stripped.find(needle)
        while start != -1:
            end = start + len(needle)
            # Only an occurrence lying ENTIRELY inside masked text is exempt. "No masked character within" let a
            # crafted evidence span blank half of an occurrence and so exempt the whole of it (review R2-3).
            if self.masked_before[end] - self.masked_before[start] < end - start:
                extra: Counter[str] = Counter()
                for here, there in zip(self.mapped.hidden_by_position(start, end), hidden_in_registered):
                    extra += here - there
                if hyphenation:
                    extra.pop(SOFT_HYPHEN, None)
                if extra:
                    count += 1
            start = self.stripped.find(needle, start + 1)
        return count


def _masked_union(text: str, needles: Sequence[str]) -> list[tuple[int, int]]:
    """The merged intervals of `text` that registered evidence covers.

    ONE union, not a sequence of blankings. Blanking each span in turn and then looking for the identifier made
    the answer depend on how the retrieval layer happened to chunk its text: a quotation split MID-WORD by a
    character window blanked half of a name and so hid the other half (review R2-3), and refusing to blank a span
    that a value straddles turned the ordinary two-chunk case into a false refusal (review R3-2). With a union
    the question is the one the obfuscation wall already asks - is this occurrence ENTIRELY inside masked text -
    and adjacent chunks merge into the span they came from.
    """
    spans: list[tuple[int, int]] = []
    for needle in needles:
        if not needle:
            continue
        at = text.find(needle)
        while at != -1:
            spans.append((at, at + len(needle)))
            # NON-OVERLAPPING, like the scan's own delta array: advancing by one character is quadratic when the
            # evidence is self-overlapping, which the bounded-input contract (200k text, 50k evidence) catches. A
            # self-overlapping needle therefore masks slightly less than its full coverage, which is the
            # fail-safe direction.
            at = text.find(needle, at + len(needle))
    if not spans:
        return []
    merged: list[tuple[int, int]] = []
    for first, last in sorted(spans):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def _readable_outside(text: str, needle: str, union: Sequence[tuple[int, int]], words: bool = False) -> bool:
    """Whether `needle` occurs in `text` anywhere other than wholly inside masked text."""
    if not needle:
        return False
    # A LOOKAHEAD, because `re.finditer` yields only non-overlapping matches: `202456782` occurs twice in
    # `20245678202456782`, and testing only the first meant a second occurrence that is merely PARTLY inside a
    # quotation was never examined - the weaker rule this wall's own docstring forbids, while the obfuscation
    # wall, which advances one character at a time, refused it (review R4-1). Matching every start position is
    # still linear: the bounded-input contract (200k text, 50k evidence) measures 0.43 s against its 1 s bound.
    body = re.escape(needle)
    pattern = re.compile(r"(?=(?<!\w)" + body + r"(?!\w))" if words else r"(?=" + body + r")")
    length = len(needle)
    starts = [first for first, _ in union]
    for match in pattern.finditer(text):
        start, end = match.start(), match.start() + length
        index = bisect_right(starts, start) - 1
        if index < 0 or end > union[index][1]:
            return True
    return False


def _visible(text: str) -> str:
    """The text as a reader recovers it, normalised as hard as possible.

    DECOMPOSES FIRST, and then removes every mark. The previous form applied
    NFKC without NFD, so a combining acute on the `A` of a record number was
    composed into `A-acute` before the strip could see it and this wall
    reported no leak on a payload carrying the record number in full - the
    same mechanism, in the same direction, as the scrubber defect it exists to
    back stop (ADV16-1). Both walls shared one detection step, so neither could
    catch what the other missed.

    This function is therefore deliberately STRICTER than
    `mao.core.deident.text.normalise`, and the difference must be kept. That
    function is a transformation whose output a clinician reads, so it
    preserves marks that carry meaning. This one never ships anything - it only
    answers "is an identifier this request removed readable in what we are
    about to send" - so over-normalising has no cost and only widens what the
    wall catches. A control and its backstop must not share a detection step.

    Defined against the Unicode property "occupies no advance width" rather than
    against a category denylist. `Cf` was the previous definition and it is a
    proper subset: `U+034F` is `Mn`, the Hangul fillers are `Lo`, the Braille
    blank is `So`, and every one of them split an identifier grammar.

    Comparing visible forms on both sides is what stops
    `[NAME]<U+034F>dirim Okonkwo` counting as a redaction on the ground that
    `Nkemdirim` is not a literal substring of it.
    """
    out: list[str] = []
    for character in unicodedata.normalize("NFD", text):
        if not _ignorable(character):
            out.append(character)
    return unicodedata.normalize("NFKC", "".join(out))


def _assertable_spans(identifier: PrivateIdentifier) -> list[str]:
    """Every form of this identifier worth searching for in outgoing text."""
    whole = _visible(identifier.value).strip()
    if len(whole) < _MIN_ASSERTABLE:
        return []
    spans = [whole]
    tokens = whole.split()
    if identifier.kind in _TOKENWISE_KINDS:
        spans += [t for t in tokens if len(t) >= _MIN_ASSERTABLE]
    elif len(tokens) > 2:
        # Contiguous pairs and longer: `Mary Parkinson` from
        # `Mary Jane Parkinson`. Never `Parkinson` alone — see _TOKENWISE_KINDS.
        spans += [
            " ".join(tokens[start : start + length])
            for length in range(2, len(tokens))
            for start in range(len(tokens) - length + 1)
        ]
    return sorted(set(spans), key=len, reverse=True)


@dataclass
class RequestProtection:
    """What the protected input boundary removed from THIS request.

    Run-scoped and populated only by the boundary. A caller can neither read it
    nor add to it, which is what makes the outgoing assertion unforgeable in the
    way a marker in the document is not.
    """

    trace_id: str = ""
    identifiers: list[PrivateIdentifier] = field(default_factory=list)
    #: Text retrieved from approved public sources during this request. Masked
    #: out of an outgoing payload before the identifier assertion runs.
    evidence_texts: list[str] = field(default_factory=list)
    #: The subset of `evidence_texts` that EM-1 lets mask the payload (SR-07). Populated by `register_evidence`;
    #: a caller that appends to `evidence_texts` directly therefore masks nothing, which is the fail-safe
    #: direction and the reason the two lists are separate.
    maskable_evidence_texts: list[str] = field(default_factory=list)
    #: Every authorised flow, for the trace and the phase report.
    authorised: list[tuple[str, str, str]] = field(default_factory=list)
    #: The closed categories of every identifier refusal this request hit (F4). Appended BEFORE the refusal is
    #: raised, so an agent that swallows the exception cannot hide it: both chat routes check this after the graph
    #: and fail the whole request. Only `IdentifierAtEgress` appends; a policy fault never does.
    refusals: list[str] = field(default_factory=list)

    def record_identifier(self, kind: str, value: str, channel: InputChannel) -> None:
        if value and value.strip():
            self.identifiers.append(PrivateIdentifier(kind, value.strip(), channel))

    def register_evidence(self, text: str) -> None:
        """Declare text that came from outside the boundary before this request.

        EM-1 is decided HERE, once per registered text, rather than on every `leaked_in` call: the evidence of one
        request is tens of kilobytes and the assertion runs per call per text, so re-folding it per call is the
        cost R2b-1 already warned about. A text that may not mask (shorter than `MIN_MASKED_EVIDENCE_CHARS` or
        fewer than `MIN_MASKED_EVIDENCE_WORDS` words, folded) is still RECORDED - it is evidence, and the record is
        what the trace reports - but it masks nothing.
        """
        if text and text.strip():
            visible = _visible(text)
            self.evidence_texts.append(visible)
            if maskable_evidence(visible):
                self.maskable_evidence_texts.append(visible)

    def leaked_in(self, text: str) -> list[str]:
        """Which of this request's identifiers are readable in `text`.

        Evidence is masked first, so an identifier that appears ONLY inside
        retrieved public text is not reported — it is not a disclosure of this
        patient and refusing it would be a false refusal on the clinical path.
        """
        haystack = _visible(text)
        # EM-1 (SR-07): a span too short to be a quotation may not mask anything. `register_evidence` takes
        # whatever the retrieval layer retrieved, and `web_results` is attacker-influenced, so a crafted
        # four-character "evidence" text used to blank the surname it contains out of the payload before this wall
        # looked at it. The minimum is measured in the folded domain and lives with the fold (r3.1, R3-4).
        folded = fold_identifier_text(haystack)
        masked = _masked_union(haystack, self.maskable_evidence_texts)
        masked_folded = _masked_union(folded, [fold_identifier_text(evidence)
                                               for evidence in self.maskable_evidence_texts])
        found: list[str] = []
        scan: _ObfuscationScan | None = None
        for identifier in self.identifiers:
            whole = _visible(identifier.value).strip()
            if identifier.kind.startswith(OBFUSCATED_ONLY):
                # P3-GLUED-F1-R2: only an occurrence that needed an ignorable character to be read counts.
                if scan is None:
                    scan = _ObfuscationScan(text, self.maskable_evidence_texts)
                if scan.occurrences(identifier.value):
                    found.append(f"{identifier.kind}:{identifier.channel.value}")
                continue
            for span in _assertable_spans(identifier):
                # Phase-3 entry E1 (ADV-P2-11): also in another case or spacing, as whole
                # words - for MULTI-TOKEN spans only. A single token keeps exact matching:
                # a one-word name is often an ordinary word (`Care` vs "care plan",
                # P3E-R-1), and a date part like `March` must not refuse the verb `march`
                # (AR-P2-11).
                variant = len(span.split()) > 1 and (identifier.kind not in _TOKENWISE_KINDS or span == whole)
                # SR-06, the s.1.3a deferral: a value carrying a digit or `@` is never ordinary English, so it is
                # matched through the fold in any case. `RGT44219B` was asserted case-sensitively and `rgt44219b`
                # in an outgoing payload did not fire. A NAME keeps exact single-token matching: a one-word name is
                # often an ordinary word (P3E-R-1), and a date part must not refuse the verb `march` (AR-P2-11).
                # Separators are NOT normalised here: that is the open owner question ADV20-5-R1.
                record_like = any(character.isdigit() or character == "@" for character in span)
                folded_span = fold_identifier_text(span)
                # A span masked everywhere it is readable in the FOLDED domain is masked for the exact comparison
                # too: folding never removes an occurrence, so a raw occurrence has a folded one. That is how a
                # quotation echoed in another case still masks (review R-4) without a second masking mechanism.
                if folded_span and folded_span in folded and not _readable_outside(folded, folded_span,
                                                                                  masked_folded):
                    continue
                if (_readable_outside(haystack, span, masked)
                        or (variant and _readable_outside(folded, folded_span, masked_folded, words=True))
                        or (record_like and _readable_outside(folded, folded_span, masked_folded))):
                    found.append(f"{identifier.kind}:{identifier.channel.value}")
                    break
        return sorted(set(found))


_protection: ContextVar[RequestProtection | None] = ContextVar(
    "mao_request_protection", default=None
)


@contextmanager
def protected_request(protection: RequestProtection) -> Iterator[RequestProtection]:
    """Bind this request's protection record for the duration of the block.

    A `ContextVar` for the same reason `mao.core.deadline` uses one: the sink is
    four or five frames below the route, through the gateway and the provider,
    and threading an argument through every signature means any call site that
    forgot it is unguarded again. `run_graph` copies the context into the
    executor worker explicitly, so this reaches the threads that make the calls.
    """
    token = _protection.set(protection)
    try:
        yield protection
    finally:
        _protection.reset(token)


def current_protection() -> RequestProtection | None:
    """This request's protection record, or None outside a request.

    None for a CLI run, an ingestion job or a unit test — none of which has a
    patient to protect. The flow and trust-class checks still apply; only the
    identifier assertion is skipped, and `authorise` says so in the trace.
    """
    return _protection.get()


def authorise(
    *,
    destination: Destination,
    purpose: EgressPurpose,
    trust_class: TrustClass | None,
    texts: Sequence[str] = (),
    payload: object = None,
    evidence: Sequence[PublicEvidence] = (),
) -> ExternalSafePayload:
    """Authorise one external call, or raise `EgressRefused`.

    Returns the envelope that was approved, so the caller has the policy
    decision in hand rather than having made it implicitly.

    `trust_class=None` means "this call carries no data from the request" and is
    valid only for a flow whose policy row is empty — a liveness probe sending a
    fixed string. Spelling it as `None` rather than inventing a trust class
    keeps "carries nothing" and "carries something harmless" distinguishable.
    """
    if not is_named(destination, purpose):
        raise EgressRefused(
            f"no approved flow for {destination.value} / {purpose.value}. "
            "An external call must name a destination and a purpose that the "
            "egress policy records; unnamed flows are refused by default."
        )

    permitted = allowed_classes(destination, purpose)
    if trust_class is None:
        if permitted:
            raise EgressRefused(
                f"{destination.value} / {purpose.value} carries request data "
                f"({sorted(c.value for c in permitted)}), so the caller must "
                "declare its trust class."
            )
    elif trust_class not in permitted:
        raise EgressRefused(
            f"{destination.value} / {purpose.value} may carry "
            f"{sorted(c.value for c in permitted) or 'nothing'}, "
            f"not {trust_class.value}."
        )

    # SR-04: the payload, the evidence and the asserted texts are of declared
    # types, or nothing is authorised. An allowlist (classes.OUTBOUND_PAYLOAD_TYPES):
    # trust refuses what it does not recognise, so it needs no knowledge of any
    # local-only type. The message names the flow and never a value.
    evidence = tuple(evidence)
    try:
        check_outbound_payload(trust_class, payload)
        check_outbound_evidence(evidence)
    except TypeError as exc:
        raise EgressRefused(f"{destination.value} / {purpose.value}: {exc}") from None
    if not all(isinstance(text, str) for text in texts):
        raise EgressRefused(
            f"{destination.value} / {purpose.value}: every asserted text must be a str"
        )

    protection = current_protection()
    if protection is not None:
        for text in texts:
            leaked = protection.leaked_in(text)
            if leaked:
                categories = tuple(sorted({identifier_category(kind) for kind in leaked}))
                # Categories only: a kind label can carry the caller's own key text (F4-3).
                logger.error(
                    "egress refused: identifier category %s from this request would "
                    "have reached %s for %s",
                    ",".join(categories), destination.value, purpose.value,
                )
                protection.refusals.extend(categories)
                raise IdentifierAtEgress(categories, destination.value, purpose.value)
        protection.authorised.append(
            (destination.value, purpose.value,
             trust_class.value if trust_class else "none")
        )

    return ExternalSafePayload(
        destination=destination.value,
        purpose=purpose.value,
        payload_trust_class=trust_class,
        safe_payload=payload,
        policy_version=EGRESS_POLICY_VERSION,
        trace_id=protection.trace_id if protection else "",
        evidence=evidence,
    )
