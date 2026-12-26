r"""Purpose-specific safe projections from protected clinical facts.

    ProtectedCaseContext
      -> SafeEvidenceQuery       # minimum facts needed to FIND evidence
      -> SafeSynthesisContext    # minimum facts needed to APPLY evidence

Neither is a redacted copy of the note, and that is the whole point of having
two of them. Six waves tried to make one rewritten document safe for every
destination; the projections differ because the destinations need different
things, and a rewritten note is the wrong shape for both.

## Refusal is a first-class outcome

`05_CASE_TO_EVIDENCE_SPEC.md`:

    If a safe evidence or synthesis projection cannot be established without
    either identifier leakage or clinically material information loss,
    clarify/request structured input or refuse that external handoff.

So `HandoffRefused` carries the structured fields that would resolve it. A
refusal a caller cannot act on is an outage with a polite message; one that
names the three fields it needs is a request.

Two conditions refuse:

  *empty* — the projection carries no clinical fact at all. Sending it would ask
  a model to reason about a case it has been told nothing about, and the answer
  would be generic advice wearing the appearance of case-specific advice.

  *thin* — the projection carries some facts but leaves most of the document's
  clinical lines behind. This is the condition `00_RULES.md` names: "a
  transformation may not silently delete clinically material content and then
  present the result as equivalent to the original". The compiler cannot know
  whether the missing lines mattered, and confidently answering anyway is
  exactly the failure it must not have.
"""
from __future__ import annotations

import logging
import re
import unicodedata
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mao.trust.classes import (
    ProtectedCaseContext,
    SafeEvidenceQuery,
    SafeSynthesisContext,
)
from mao.core.deident.report import RedactionEvent
from mao.trust.handoff.accounting import CompletenessReport
from mao.trust.handoff.effective import EffectiveProjection
from mao.trust.handoff.extract import ExtractedFacts, extract
from mao.trust.handoff.schema import ADVICE, AdmittedFields, admit

logger = logging.getLogger(__name__)

#: Below this share of ACCOUNTABLE segments carried into the projection, the
#: projection is a summary of a document it mostly did not read.
#:
#: A JUDGEMENT, and recorded as one. It is deliberately NOT re-tuned: tuning it
#: to make one example refuse would make the threshold a function of whichever
#: examples someone happened to try, which is the failure mode this phase exists
#: to end. Phase 2's Evaluation Lab owes this number a measurement.
#:
#: It is NOT what closes the false-completeness class, and the distinction
#: matters because the threshold argument has now been defeated twice. Both
#: `ff34722` reviews observed that where the loss was invisible, coverage was
#: 1.00 — so no threshold at any value would have refused. What closes the class
#: is `_require_complete_projection` below, which does not consult a number at
#: all: a projection with any unresolved segment is never REPRESENTED as
#: complete, on any path, to any reader.
MINIMUM_COVERAGE = 0.5


class HandoffRefused(Exception):
    """No safe projection could be established. Names what would fix it."""

    def __init__(self, reason: str, wanted: tuple[str, ...]) -> None:
        hints = dict(ADVICE)
        how = "; ".join(f"{name}: {hints[name]}" for name in wanted if name in hints)
        super().__init__(
            f"{reason} Send these as structured patient fields and the request "
            f"can be answered: {', '.join(wanted)}."
            + (f" How to write them: {how}." if how else "")
        )
        self.reason = reason
        self.wanted = wanted


#: The structured fields that resolve a refusal. Named, not "provide more
#: detail": a caller can act on a list of field names. Derived from the schema
#: (ADV20-5), so every advertised name is a key the schema accepts, verbatim.
_WANTED = tuple(name for name, _ in ADVICE)


def case_from_facts(
    facts: ExtractedFacts,
    *,
    structured: dict[str, str] | None = None,
    question: str = "",
    jurisdiction: str = "",
    provenance: tuple[str, ...] = (),
) -> ProtectedCaseContext:
    """Assemble the protected case from typed facts and structured fields.

    Structured fields WIN over extracted ones. The caller stating a patient's
    age is better evidence than a regex finding a two-digit number near the word
    "aged", and the structured pathway is what the ambiguity policy points a
    refused caller at — so it has to be worth using.

    What CHANGED at ADV19-1 is not that they win. It is that winning is no
    longer invisible. The resolution happens once, in
    `EffectiveProjection.resolve`, which records for every field what it carries
    and which extracted values it therefore does not — and the account is
    re-stated against that same model before any completeness claim is made. A
    displaced finding becomes `UNRESOLVED` and is named, instead of remaining
    `TYPED_FACT` in a payload that calls itself complete.
    """
    structured = structured or {}
    projection = EffectiveProjection.resolve(facts, structured)
    age_group = projection.values_for("age_group")

    return ProtectedCaseContext(
        case_id_internal=uuid.uuid4().hex,
        # `clinical_question` and `jurisdiction` are resolved here rather than
        # through the effective model, and the reason is the model's scope
        # rather than an oversight: the model exists to make DISPLACEMENT
        # accountable, and neither of these can displace anything. The extractor
        # records no carried span against either — `_QUESTION` sets
        # `clinical_question` without claiming a segment — so no source segment
        # is counted carried on the strength of them, and there is nothing for
        # the account to be wrong about. A field that ever acquires a carried
        # span must move into the model, and `represents` fails closed for any
        # field the model does not name, so that move is forced rather than
        # remembered.
        clinical_question=(
            question.strip()
            or structured.get("clinical_question", "").strip()
            or facts.clinical_question
        ),
        demographics={"age_group": age_group[0]} if age_group else {},
        conditions=projection.values_for("conditions"),
        medications=projection.values_for("medications"),
        allergies=projection.values_for("allergies"),
        findings=projection.values_for("findings"),
        vitals=_readings(projection.values_for("vitals")),
        labs=_readings(projection.values_for("labs")),
        jurisdiction=jurisdiction or structured.get("jurisdiction", ""),
        # Caller-STATED uncertainties only. This used to be `facts.uncovered` —
        # the residue, selected precisely for being unparseable, which is the
        # population with the highest residual-identifier density — and
        # `compile_synthesis_context` forwarded it into the external payload
        # verbatim. Measured at `ff34722`: a full personal name and a contact
        # extension rendered to the model inside the class whose own docstring
        # prohibits raw or scrubbed report text.
        #
        # Measuring the loss and transmitting the residue are different
        # requirements. The measurement lives on `facts.accounting`, which never
        # leaves the process; what crosses the boundary is
        # `CompletenessReport`, which is counts and line numbers.
        uncertainties=projection.values_for("uncertainties"),
        source_provenance=provenance,
    )


def _readings(values: tuple[str, ...]) -> dict[str, str]:
    """`name=value` readings, as the effective model carries them, back into a mapping."""
    return dict(value.split("=", 1) for value in values if "=" in value)


def accounted_projection(
    context: ProtectedCaseContext, facts: ExtractedFacts
) -> ExtractedFacts:
    """These facts with the account re-stated against the projection that ships.

    THE seam ADV19-1 turns on, and the reason it is a named function called on
    every path rather than a line inside `compile_handoff`.

    The extractor's account is a claim about an intermediate object: it says
    which source spans IT turned into facts. The payload is built from `context`
    — in which a caller-supplied structured field may have displaced an
    extracted one — so the claim has to be put to `context` before any
    completeness statement derives from it. `EffectiveProjection.of_case` reads
    the compiled context, `accounting.against` re-states each `TYPED_FACT`
    segment the projection cannot be asked to show, and completeness, coverage
    and the named source lines then all describe the object the external model
    actually receives.

    Idempotent, so calling it on the refusal path and again on the compile path
    cannot compound: a segment already `UNRESOLVED` stays `UNRESOLVED`, and one
    the projection still carries is unaffected by being asked twice. That is
    what lets every entry point apply it without any of them having to know
    whether another already did.
    """
    return facts.accounted_against(EffectiveProjection.of_case(context, facts).represents)


def _require_substance(context: ProtectedCaseContext, facts: ExtractedFacts) -> None:
    """Refuse rather than answer from a projection that carries too little.

    Two conditions, and a third obligation that is not a condition at all.

      empty     nothing was established. Answering would be generic advice
                wearing the appearance of case-specific advice.

      thin      a minority of the accountable segments were carried. A
                JUDGEMENT, with `MINIMUM_COVERAGE` behind it.

    The obligation is `_require_complete_projection`, and it is separate on
    purpose. A threshold can only refuse what it can see, and both `ff34722`
    reviews defeated the threshold argument the same way: in every case where
    clinical content vanished, coverage was 1.0000, so no value of the threshold
    would have refused. Truthful completeness is therefore enforced
    unconditionally and everywhere, and the threshold is left to do the smaller
    job it can actually do.
    """
    if not context.has_clinical_facts():
        raise HandoffRefused(
            "No clinical fact could be established from this request without "
            "sending the document itself, which the egress policy does not "
            "permit.",
            _WANTED,
        )
    completeness = facts.completeness()
    coverage = completeness.coverage()
    if coverage < MINIMUM_COVERAGE:
        logger.warning(
            "safe projection carries %d of %d accountable source segment(s) "
            "(%.0f%%) — refusing",
            completeness.carried,
            completeness.accountable,
            coverage * 100,
        )
        raise HandoffRefused(
            f"Only {coverage:.0%} of this document's clinically accountable "
            "content could be carried into a payload that excludes direct "
            "identifiers, so an answer would be based on a minority of the "
            "case.",
            _WANTED,
        )


def _require_complete_projection(
    context: ProtectedCaseContext, facts: ExtractedFacts
) -> CompletenessReport:
    """Establish the completeness statement that MUST travel with the payload.

    `00_RULES.md` and M-1 require that a projection which cannot represent the
    case is clarified or refused — and, above that, that an incomplete
    projection is never presented as equivalent to the original. Phase 1 cannot
    decide whether an unresolved segment MATTERED; that needs the clinical
    understanding Phase 3 allocates. What it can do, and what this guarantees,
    is never to claim otherwise.

    So the report is built here, once, from the account, and
    `SafeSynthesisContext` has no constructor that omits it. A caller cannot
    forget to state it and there is no branch in which a projection is emitted
    without one.
    """
    report = facts.completeness()
    if not report.complete:
        logger.info(
            "safe projection is INCOMPLETE: %d of %d accountable segment(s) "
            "unresolved on source line(s) %s",
            report.unresolved,
            report.accountable,
            report.unresolved_lines,
        )
    return report


def compile_evidence_query(
    context: ProtectedCaseContext,
    facts: ExtractedFacts,
    *,
    freshness: str = "",
) -> SafeEvidenceQuery:
    """The minimum needed to FIND evidence.

    Concepts, not sentences. A finding is carried as the line the clinician
    wrote because normalising to an ontology is Phase 3 work and a wrong
    normalisation is worse than a verbatim clinical phrase — but the phrase is
    only here because it survived the protected boundary, and the boundary
    removed the identifiers from it.
    """
    _require_substance(context, accounted_projection(context, facts))
    return SafeEvidenceQuery(
        query_id=uuid.uuid4().hex,
        search_intent=context.clinical_question or "clinical evidence",
        population={k: v for k, v in context.demographics.items() if v},
        condition=context.conditions,
        intervention=context.medications,
        outcomes=(),
        findings=context.findings,
        jurisdiction=context.jurisdiction,
        freshness=freshness,
        provenance=tuple(
            name
            for name, present in (
                ("demographics", bool(context.demographics)),
                ("conditions", bool(context.conditions)),
                ("medications", bool(context.medications)),
                ("findings", bool(context.findings)),
            )
            if present
        ),
    )


def compile_synthesis_context(
    context: ProtectedCaseContext, facts: ExtractedFacts, *, sex: str = ""
) -> SafeSynthesisContext:
    """The minimum needed to APPLY evidence to this case.

    Built field by field from `context`. There is deliberately no parameter
    through which a caller could pass free text, and no branch in which the note
    is substituted for the projection — which is what makes "external clinical
    synthesis receives only SafeSynthesisContext" a property of the type rather
    than a rule somebody has to remember.

    The account is re-stated against `context` HERE, and not left to the caller,
    for the same reason: a projection whose completeness was measured against
    something other than itself is the ADV19-1 defect, and the only way to
    guarantee it cannot be built is for the re-statement to have no branch that
    omits it.
    """
    facts = accounted_projection(context, facts)
    _require_substance(context, facts)
    return SafeSynthesisContext(
        context_id=uuid.uuid4().hex,
        clinical_question=context.clinical_question or "clinical decision support",
        age_group=context.demographics.get("age_group", ""),
        sex_if_relevant=sex,
        conditions=context.conditions,
        medications_and_doses=context.medications,
        allergies=context.allergies,
        vitals=dict(context.vitals),
        labs=dict(context.labs),
        clinically_relevant_findings=context.findings,
        imaging_findings=context.imaging_findings,
        risk_factors=context.risk_factors,
        jurisdiction=context.jurisdiction,
        uncertainties=context.uncertainties,
        completeness=_require_complete_projection(context, facts),
        provenance=context.source_provenance,
    )


@dataclass(frozen=True)
class SafeHandoff:
    """Both projections plus the facts they were built from."""

    facts: ExtractedFacts
    case: ProtectedCaseContext
    evidence_query: SafeEvidenceQuery
    synthesis_context: SafeSynthesisContext


def compile_handoff(
    protected_text: str,
    *,
    question: str = "",
    structured: dict[str, str] | None = None,
    jurisdiction: str = "",
    provenance: tuple[str, ...] = (),
    events: tuple[RedactionEvent, ...] = (),
) -> SafeHandoff:
    """Protected text and structured fields in, two safe projections out.

    Raises `HandoffRefused` rather than producing a projection that would be
    empty or would leave most of the document behind.

    `events` are the redactions the boundary performed on `protected_text`. See
    `extract` for why they are optional and why omitting them can only make the
    account more pessimistic, never less.
    """
    facts, case, _ = _accounted_case(
        protected_text, question=question, structured=structured, jurisdiction=jurisdiction, provenance=provenance, events=events)
    return SafeHandoff(
        facts=facts,
        case=case,
        evidence_query=compile_evidence_query(case, facts),
        synthesis_context=compile_synthesis_context(case, facts),
    )


def _accounted_case(
    protected_text: str,
    *,
    question: str,
    structured: Mapping[str, str] | None,
    jurisdiction: str,
    provenance: tuple[str, ...],
    events: tuple[RedactionEvent, ...],
) -> tuple[ExtractedFacts, ProtectedCaseContext, AdmittedFields]:
    """The steps that `compile_handoff` and `compile_slice_handoff` share."""
    facts = extract(protected_text, question=question, events=events)
    # AR18-2: the caller's structured fields pass the schema before the case is
    # built — identifier keys are used for removal and dropped, honoured values
    # are de-identified by the boundary, other keys are not forwarded.
    admitted = admit(structured)
    case = case_from_facts(
        facts,
        structured=admitted.honoured,
        question=question,
        jurisdiction=jurisdiction,
        provenance=provenance,
    )
    # The account the handoff CARRIES is the one re-stated against the compiled
    # case, so `handoff.facts.completeness()` describes the payload rather than
    # the extractor's intermediate view. Without this the response metadata, the
    # Redis cache and the trace would keep reporting the pre-override account
    # even though the projection itself no longer does.
    return accounted_projection(case, facts), case, admitted


# --- the slice (architecture s.1.3) ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchGrammar:
    """What an item must be to leave in a search. The slice hands it in, because this package does not import the slice or the engine."""

    #: The form in which an item is searched and compared: lower case, single spaces.
    form: Callable[[str], str]
    #: Conditions of the slice vocabulary; each is sent as it stands.
    terms: frozenset[str]
    #: Drug terms that hold a digit, such as `glp-1`; no other digit leaves with a medicine.
    digit_bearing: tuple[str, ...]
    #: Whether a normalised value is one name, by the engine's own rule.
    is_name: Callable[[str], bool]
    max_interventions: int


#: An item that is no vocabulary term: 1 to 6 words of letters, hyphens and apostrophes.
_PHRASE = re.compile(r"[^\W\d_][^\W\d_'\u2019-]*(?:['\u2019-][^\W\d_]*)*(?: [^\W\d_][^\W\d_'\u2019-]*(?:['\u2019-][^\W\d_]*)*){0,5}")
_MAX_PHRASE, _MAX_NAME_WORDS = 60, 4
_LOOKALIKE = frozenset({"LATIN", "GREEK", "CYRILLIC"})
_PHONETIC = re.compile("[\u0250-\u02af\u1d00-\u1dbf]")


def one_alphabet(item: str) -> bool:
    """Whether no word mixes Latin, Greek or Cyrillic letters with those of another alphabet, or holds a phonetic letter. Such a word reads as a
    name and matches none: `z\u043ervanek` with a Cyrillic letter."""
    for word in re.findall(r"[^\W\d_]+", item):
        alphabets = {unicodedata.name(letter, "").partition(" ")[0] for letter in word}
        if len(alphabets) > 1 and alphabets & _LOOKALIKE or _PHONETIC.search(word):
            return False
    return True


def digits_outside(item: str, digit_bearing: tuple[str, ...]) -> int | None:
    """Where the first digit stands that is not part of a listed term, in an item in its search form."""
    kept = [found.span() for term in digit_bearing for found in re.finditer(rf"(?<!\S){re.escape(term)}(?!\S)", item)]
    return next((at for at, character in enumerate(item)
                 if unicodedata.category(character).startswith("N") and not any(a <= at < b for a, b in kept)), None)


def searchable_phrase(item: str, grammar: SearchGrammar) -> str | None:
    """A condition or finding as it is sent, or None if it stays here. It is never cut or repaired."""
    form = grammar.form(item)
    return form if form in grammar.terms or len(form) <= _MAX_PHRASE and _PHRASE.fullmatch(form) and one_alphabet(form) else None


def searchable_name(item: str, grammar: SearchGrammar) -> str | None:
    """The name of a medicine, without its dose: what stands before the first bracket or loose digit."""
    form = grammar.form(item)
    ends = [at for at in (digits_outside(form, grammar.digit_bearing), form.find("(")) if at is not None and at >= 0]
    head = form[:min(ends, default=len(form))].rstrip(" -")
    return head if grammar.is_name(head) and len(head.split()) <= _MAX_NAME_WORDS and one_alphabet(head) else None


def plan_evidence_query(
    context: ProtectedCaseContext,
    *,
    admitted: AdmittedFields,
    grammar: SearchGrammar,
    question_type: str,
    intent_names: tuple[str, ...] = (),
    jurisdiction: str = "",
    freshness: str = "",
) -> tuple[SafeEvidenceQuery, Mapping[str, int]]:
    """The query of the slice, and for each field how many of its items were not sent.

    It holds closed words and items of the caller that pass a grammar. The question, the note, lines taken from the note, doses and
    readings are never in it. Treatments of the intent come first and are never cut.
    """
    listed = {name: tuple(dict.fromkeys(part.strip() for part in admitted.honoured.get(name, "").split(";") if part.strip()))
              for name in ("conditions", "medications", "findings")}
    sent = {name: [searchable_phrase(item, grammar) for item in listed[name]] for name in ("conditions", "findings")}
    names = [searchable_name(item, grammar) for item in listed["medications"]]
    intents = tuple(dict.fromkeys(map(grammar.form, intent_names)))
    medicines = sorted({name for name in names if name} - set(intents))
    treatments = (*intents, *medicines)[:grammar.max_interventions]
    unsent = {name: sum(item is None for item in items) for name, items in sent.items()}
    unsent["medications"] = sum(name not in treatments for name in names)
    band = context.demographics.get("age_group", "")
    conditions, findings = (tuple(sorted({item for item in sent[name] if item})) for name in ("conditions", "findings"))
    present = (("research_intent", intents), ("demographics", band), ("conditions", conditions), ("medications", medicines),
               ("findings", findings))
    query = SafeEvidenceQuery(
        query_id=uuid.uuid4().hex, search_intent=question_type, population={"age_group": band} if band else {},
        condition=conditions, intervention=treatments, findings=findings, jurisdiction=jurisdiction, freshness=freshness,
        provenance=tuple(name for name, value in present if value))
    return query, MappingProxyType({name: count for name, count in sorted(unsent.items()) if count})


@dataclass(frozen=True, repr=False)
class SliceHandoff:
    """Local only. `not_searched` is field name -> number of items of the caller that are not in the query."""

    facts: ExtractedFacts
    case: ProtectedCaseContext
    admitted: AdmittedFields
    evidence_query: SafeEvidenceQuery
    synthesis_context: SafeSynthesisContext
    not_searched: Mapping[str, int]


def compile_slice_handoff(
    protected_text: str,
    *,
    question: str,
    structured: Mapping[str, str],
    grammar: SearchGrammar,
    question_type: str,
    intent_names: tuple[str, ...] = (),
    sex: str = "",
    jurisdiction: str = "",
    freshness: str = "",
    events: tuple[RedactionEvent, ...] = (),
) -> SliceHandoff:
    """The only handoff of the slice. It never calls `compile_evidence_query`, so no query with the question or a line of the note exists."""
    facts, case, admitted = _accounted_case(
        protected_text, question=question, structured=structured, jurisdiction=jurisdiction, provenance=(), events=events)
    synthesis = compile_synthesis_context(case, facts, sex=sex)
    query, not_searched = plan_evidence_query(
        case, admitted=admitted, grammar=grammar, question_type=question_type, intent_names=intent_names, jurisdiction=jurisdiction,
        freshness=freshness)
    return SliceHandoff(facts, case, admitted, query, synthesis, not_searched)
