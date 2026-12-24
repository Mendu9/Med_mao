r"""R5 — the one declared biomedical domain vocabulary, and nothing else.

## The defect this replaces

Four places named the same three concepts and no two of them agreed:

    QUERY side   ``domain_classifier._VALID_DOMAINS``
                 ``{"alzheimer", "stroke", "general"}``
    PROMPT side  the ``domain.classify`` template, which told the model to emit
                 ``alzheimer | stroke | general`` in a hand-written string
    CORPUS side  ``mao/corpus/acquisition_policy.json`` categories,
                 ``mao/data/pmc_manifest.json`` ``category`` and the directory
                 layout: ``{"alzheimers", "stroke", "general_health"}``
    INGEST side  ``ingest_alzheimers.py`` wrote ``"alzheimer"``;
                 ``ingest_pubmed.py`` wrote ``"pubmed"``

The intersection was ``stroke`` and nothing else, so the ×1.2 domain boost in
:func:`mao.rag.retrieval.fusion._apply_domain_boost` — which matches by exact
equality — was a complete no-op on Corpus V1 for every query that was not about
stroke, silently. The audit's escalation clause says to stop patching
enumerations one spelling at a time, so this module is the declaration and every
consumer derives from it.

## Why the canonical spellings are the corpus's

They are the only side that is not free to move. 900 manifest records, 900 files
on disk, the acquisition policy that reproduces the corpus, and the C5 benchmark
generated against it all already say ``alzheimers`` / ``stroke`` /
``general_health``. Renaming those would mean re-tagging the corpus, and the
corpus is the thing the product is being rebuilt around. So the query side moves
instead. This module is not the place those strings are *stored* twice:
``tests/rag/test_domain_vocabularies_agree.py`` asserts that the acquisition
policy and the manifest carry exactly these labels, so the declaration and the
data cannot drift apart without a red build.

## What is declared, beyond the labels

**A domain scopes retrieval.** :func:`scopes_retrieval` is the property
``_apply_domain_boost`` reads. It used to read ``domain == "general"`` — a
hand-written literal that made "general is a no-op" an accident of one
comparison rather than a decision. ``general_health`` is now a declared domain
that *does* boost: it is a real acquisition category with its own 300 documents
about prevention, primary care and chronic disease, and there was never a reason
for a general-health question not to rank those higher.

**"Could not tell" is not a domain.** :data:`UNSCOPED` is what the classifier
returns when the model emits a label this module does not declare, and what
:func:`mao.rag.retriever.retrieve` defaults to when no caller states one. It is
declared to scope nothing, so the boost is a no-op for it *by declaration*.
Keeping it distinct from ``general_health`` is the whole point: the old
vocabulary spelled "this is a general-health question" and "the classifier
failed" with the same token, and the second meaning is why nobody noticed the
first one could never boost.

**Retired tags are named, not aliased.** :data:`RETIRED_TAGS` records every
spelling that used to appear in a ``domain`` or ``category`` position, and why
it is gone. It is deliberately NOT an alias map:
``tests/rag/test_domain_vocabularies_agree.py`` asserts that none of them is
accepted as a domain and that none of them boosts. Unifying the vocabulary by
normalising, stemming or aliasing at the MATCH site would leave the two
vocabularies as different as they were and hide it behind a comparison, which is
exactly what the R5 pin's ``strict=True`` existed to prevent.

``pubmed`` is in that list for a different reason from the other two. It was
never a misspelling of a domain: it is a SOURCE name that was being written into
a topical field, so every PubMed abstract carried a ``domain`` no query label
could ever match. ``ingest_pubmed`` now derives the domain from the query group
that fetched the abstract, and the source is still recorded where it belongs, on
``source`` and ``doc_type``.

## What this vocabulary is NOT

``mao/rag/ontology_loader.py`` takes a ``domains`` argument naming HPO and MONDO
concept roots (``alzheimer``, ``stroke``, ``dementia``, ``cognitive``). Those are
ontology term keys published by OBO, not retrieval domain tags, and they are not
this vocabulary — renaming them would stop the subtree lookup matching. Likewise
``mao/rag/retrieval/graph.py``'s synonym map is keyed by query *words*.

## Versioning

:data:`CONTRACT_VERSION` names the vocabulary and :func:`contract_fingerprint`
digests it; ``tests/rag/test_domain_vocabularies_agree.py`` pins the value. The
per-domain ``meaning`` IS in the fingerprint, which departs from the C5 house
rule that prose is excluded — and deliberately. This prose is not documentation:
it is rendered into the ``domain.classify`` template and shipped to the model as
the definition of each label, so changing it changes what the classifier is
asked for. A change that changes behaviour has to move the fingerprint.

Standard library only, on purpose: this module is imported by the request graph,
by the retrieval pipeline, by the prompt registry, by the corpus query
definitions and by both ingesters. R-18 forbids anything fetch-capable in the
retrieval import closure, and a declaration with dependencies would eventually
put something there.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType

#: Bump together with the pinned fingerprint in
#: ``tests/rag/test_domain_vocabularies_agree.py`` whenever a label, the
#: unscoped sentinel, a retired tag or a declared meaning changes.
CONTRACT_VERSION = "mao.domains/1.0.0"


class DomainError(ValueError):
    """A value is not a declared domain. The vocabulary fails closed."""


# --------------------------------------------------------------------------
# the labels
# --------------------------------------------------------------------------

ALZHEIMERS = "alzheimers"
STROKE = "stroke"
GENERAL_HEALTH = "general_health"

#: The classifier could not place the query in a declared domain, or no caller
#: stated one. NOT a domain: it scopes nothing and boosts nothing, by
#: declaration rather than by an early return somebody wrote once.
UNSCOPED = "unscoped"

#: No domain was stated at all — a chunk ingested before the field existed, or a
#: caller that passed nothing. Distinct from :data:`UNSCOPED`, which is a
#: decision that was made and came out empty.
ABSENT = ""


@dataclass(frozen=True)
class Domain:
    """One declared domain: the label, and what the label is taken to mean."""

    label: str
    #: Rendered into the ``domain.classify`` prompt as the definition of this
    #: label. It is what the model is asked for, so it is fingerprinted.
    meaning: str


DOMAINS: tuple[Domain, ...] = (
    Domain(
        label=ALZHEIMERS,
        meaning=(
            "Alzheimer's disease, dementia, mild cognitive impairment, amyloid "
            "and tau biology, cognitive decline and its treatment"
        ),
    ),
    Domain(
        label=STROKE,
        meaning=(
            "ischaemic or haemorrhagic stroke, TIA, thrombolysis, thrombectomy, "
            "perfusion and vessel imaging, stroke outcome and rehabilitation"
        ),
    ),
    Domain(
        label=GENERAL_HEALTH,
        meaning=(
            "any other health question: prevention, screening, primary care, "
            "lifestyle, nutrition, mental health, cardiovascular and metabolic "
            "risk, healthy ageing"
        ),
    ),
)

#: Declaration order. Stable, and the order the prompt lists the labels in.
ORDERED_LABELS: tuple[str, ...] = tuple(domain.label for domain in DOMAINS)

#: Every declared domain. This is what the validator, the corpus categories and
#: the ingesters all derive from.
DOMAIN_LABELS: frozenset[str] = frozenset(ORDERED_LABELS)

#: Every value that may legitimately appear in a ``domain`` or ``category``
#: position anywhere in ``mao/``. The drift census in
#: ``tests/rag/test_domain_vocabularies_agree.py`` refuses anything else.
STATEABLE: frozenset[str] = DOMAIN_LABELS | {UNSCOPED, ABSENT}

#: Spellings that used to appear in a ``domain`` or ``category`` position, with
#: the reason each is gone. NOT an alias map — nothing resolves through it, and
#: a test asserts that none of these is accepted or boosts.
RETIRED_TAGS: Mapping[str, str] = MappingProxyType(
    {
        "alzheimer": (
            "the singular query-side spelling; the corpus, the acquisition "
            f"policy and the benchmark all say {ALZHEIMERS!r}"
        ),
        "general": (
            "conflated 'this is a general-health question' with 'the classifier "
            f"could not tell'. The first is {GENERAL_HEALTH!r}; the second is "
            f"{UNSCOPED!r}"
        ),
        "pubmed": (
            "a SOURCE name written into a topical field, so no query label could "
            "ever match it. The source is recorded on 'source' and 'doc_type'"
        ),
    }
)


_BY_LABEL: Mapping[str, Domain] = MappingProxyType(
    {domain.label: domain for domain in DOMAINS}
)


# --------------------------------------------------------------------------
# the queries every consumer asks
# --------------------------------------------------------------------------


def is_domain(label: object) -> bool:
    """True only for a declared domain label."""
    return isinstance(label, str) and label in DOMAIN_LABELS


def scopes_retrieval(label: object) -> bool:
    """Whether this label may scope retrieval — the domain boost's own test.

    False for :data:`UNSCOPED`, for :data:`ABSENT`, for every retired tag and
    for anything else. ``_apply_domain_boost`` asks this instead of comparing
    against a literal, so "which labels are inert" is a property of the
    declaration rather than of one ``if`` somebody wrote in 2025.
    """
    return is_domain(label)


def require_domain(label: object) -> str:
    """Return *label* if it is a declared domain, else raise :class:`DomainError`.

    Fails closed, in the house style of C2/C3/C5: a consumer that cannot name
    its domain must not fall back to one.
    """
    if is_domain(label):
        return str(label)
    retired = RETIRED_TAGS.get(label) if isinstance(label, str) else None
    detail = f" {label!r} is a retired tag: {retired}." if retired else ""
    raise DomainError(
        f"{label!r} is not a declared domain; expected one of "
        f"{sorted(DOMAIN_LABELS)}.{detail} Add it to mao/domains.py rather than "
        "spelling it at a call site — that is how four vocabularies happened."
    )


def meaning_of(label: str) -> str:
    """What a declared label is taken to mean. Raises for anything else."""
    return _BY_LABEL[require_domain(label)].meaning


def prompt_label_block() -> str:
    """The label list the ``domain.classify`` template asks the model for.

    Derived here rather than written into the template, because the template is
    the one consumer nothing type-checks: a hand-written label list there drifts
    from the validator silently and the only symptom is a classification that
    quietly becomes the fallback.
    """
    return "\n".join(
        f"  {domain.label} - {domain.meaning}" for domain in DOMAINS
    )


# --------------------------------------------------------------------------
# the freeze
# --------------------------------------------------------------------------


def contract_lines() -> tuple[str, ...]:
    """The canonical description :func:`contract_fingerprint` digests.

    The whole declared surface: the version, every label in declaration order
    with its meaning, the two non-domain sentinels, every retired tag, and the
    frozen field names. Retired *reasons* are excluded — they are the only prose
    here that is never shipped anywhere.
    """
    lines = [
        f"contract_version={CONTRACT_VERSION}",
        f"unscoped={UNSCOPED}",
        f"absent={ABSENT!r}",
        "retired=" + ",".join(sorted(RETIRED_TAGS)),
    ]
    for domain in DOMAINS:
        lines.append(f"domain={domain.label}\t{domain.meaning}")
    lines.extend(f"Domain.{field.name}:{str(field.type).strip()}" for field in fields(Domain))
    return tuple(lines)


def contract_fingerprint() -> str:
    """A deterministic SHA-256 over :func:`contract_lines`.

    Pinned to a literal in ``tests/rag/test_domain_vocabularies_agree.py``, so a
    silent change to what the classifier may emit — or to what the model is told
    each label means — is a red build rather than a re-interpretation of every
    already-ingested ``domain`` tag.
    """
    return hashlib.sha256("\n".join(contract_lines()).encode("utf-8")).hexdigest()
