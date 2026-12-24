r"""R5 — one declared domain vocabulary, and the census that keeps it one.

## What the finding was

`retrieve()` defaulted to `domain="alzheimer"` and `_apply_domain_boost` — now
in `mao/rag/retrieval/fusion.py`, re-exported by the `mao/rag/retriever.py`
facade — matches by EXACT EQUALITY against each chunk's stored `domain`. So the
×1.2 boost landed only where two spellings coincided, and they mostly did not:

    QUERY side   `domain_classifier._VALID_DOMAINS`
                 {"alzheimer", "stroke", "general"}

    PROMPT side  the `domain.classify` template, which told the model to answer
                 "alzheimer, stroke, or general" in a hand-written string

    CORPUS side  `mao/corpus/acquisition_policy.json` categories,
                 `mao/data/pmc_manifest.json` `category`, and the directory
                 layout under `mao/rag/data/pmc/`
                 {"alzheimers", "stroke", "general_health"}   300 documents each

    INGEST side  `ingest_alzheimers.py` hardcoded `"domain": "alzheimer"` on the
                 PDF path; `ingest_pubmed.py` wrote `"pubmed"`.

The intersection was `stroke` and nothing else. `general` never reached the
comparison — `_apply_domain_boost` early-returned on that literal — and
`alzheimer` matched only the 42 legacy PDFs, the one ingestion path that wrote
the singular spelling. Corpus V1 EXCLUDES all 42 (no redistribution rights,
P2-0 / A2), so on the corpus the product is being rebuilt around the DEFAULT
domain boost was a complete no-op, silently.

## What closed it

`mao/domains.py` — one declaration, and every consumer derives from it. The
canonical spellings are the corpus's, because the corpus is the side that cannot
move: 900 manifest records, the acquisition policy that reproduces them, and the
C5 benchmark generated against them all already said `alzheimers` / `stroke` /
`general_health`. Four consumers now read the declaration instead of spelling
it: the validator, the prompt template, the corpus category definitions, and
both ingesters. `general_health` became a real boostable domain, and "the
classifier could not tell" became `UNSCOPED`, which scopes nothing BY
DECLARATION rather than by an `if` somebody wrote once.

## Why the xfail is gone and what replaced it

`test_every_query_domain_label_can_boost_something` was
`@pytest.mark.xfail(strict=True)`. Deleting that marker is this task's
acceptance criterion, and the pin's own docstring said so: strict means the test
XPASSes — reported as a FAILURE — the moment the vocabularies agree, so nobody
could close R5 silently.

A closed finding needs a different guard from an open one. What is left is not
"does it still fail" but "can it come back", which is
`test_a_fifth_consumer_cannot_invent_a_sixth_spelling`: an AST census over all
of `mao/` that refuses any string literal in a `domain` or `category` position
that the declaration does not declare. A fifth consumer inventing a sixth
spelling is a red build, which is the thing that never existed before.

Two notes for whoever edits this file next:

* the corpus-side derivation deliberately no longer reads the directory layout
  under `mao/rag/data/pmc/`. W3.9 moves those `.txt` files out of Git, and a
  derivation keyed on a directory that is about to disappear becomes an empty
  set that agrees with everything. It reads the manifest twice instead — the
  `category` field and the `txt_path` segment are written by different steps and
  are asserted to agree.
* nothing here resolves a retired spelling through an alias. Unifying the
  vocabulary by normalising or aliasing at the MATCH site would leave two
  vocabularies in place and hide the difference inside a comparison;
  `test_a_retired_tag_is_neither_accepted_nor_boosted` is what forbids it.
"""
from __future__ import annotations

import ast
import inspect
import json
import pathlib
from unittest import mock

import pytest

from mao.domains import (
    ABSENT,
    GENERAL_HEALTH,
    STROKE,
    DOMAIN_LABELS,
    ORDERED_LABELS,
    RETIRED_TAGS,
    STATEABLE,
    UNSCOPED,
    DomainError,
    contract_fingerprint,
    is_domain,
    require_domain,
    scopes_retrieval,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
_MANIFEST = REPO / "mao" / "data" / "pmc_manifest.json"
_ACQUISITION_POLICY = REPO / "mao" / "corpus" / "acquisition_policy.json"
_MAO = REPO / "mao"

#: The declared vocabulary, frozen. Bump together with
#: `mao.domains.CONTRACT_VERSION` when a label, a sentinel, a retired tag or a
#: declared MEANING changes — the meanings are in the digest because they are
#: rendered into the `domain.classify` prompt and shipped to the model, so
#: editing one changes what the classifier is asked for.
_CONTRACT_FINGERPRINT = (
    "1b06faf3f467a13d820dd120b281c1466c5b5dab708a41d2f209add66f7fc9a3"
)


# ---------------------------------------------------------------------------
# reading the corpus side
# ---------------------------------------------------------------------------


def _manifest_records() -> list[dict]:
    if not _MANIFEST.exists():
        return []
    records = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = next(
            (value for value in records.values() if isinstance(value, list)), []
        )
    return [record for record in records if isinstance(record, dict)]


def _tags_from_category() -> set[str]:
    return {
        str(record["category"])
        for record in _manifest_records()
        if record.get("category")
    }


def _tags_from_txt_path() -> set[str]:
    """The same tags read off the recorded file path instead of the category.

    The second of two independent reads, so a single stale field cannot make
    this file lie. It replaces the on-disk directory listing the pin used to
    do: W3.9 moves the `.txt` tree out of Git, and a set derived from a
    directory that no longer exists is empty, and an empty set agrees with
    everything.
    """
    tags: set[str] = set()
    for record in _manifest_records():
        parts = [part for part in str(record.get("txt_path", "")).replace("\\", "/").split("/") if part]
        if len(parts) >= 2:
            tags.add(parts[-2])
    return tags


def _corpus_domain_tags() -> set[str]:
    """The domain tags the corpus actually carries, from two independent reads."""
    return _tags_from_category() | _tags_from_txt_path()


def _acquisition_categories() -> set[str]:
    policy = json.loads(_ACQUISITION_POLICY.read_text(encoding="utf-8"))
    return set(policy.get("categories", {}))


# ---------------------------------------------------------------------------
# the declaration and the data agree
# ---------------------------------------------------------------------------


def test_the_corpus_tags_are_the_ones_the_declaration_declares() -> None:
    """The link between the declaration and the 900 documents on the shelf.

    Non-vacuity, and it must pass. If the corpus stops carrying these tags the
    declaration is describing something that is not there, and this fails first,
    loudly, rather than every test below quietly agreeing about nothing.
    """
    tags = _corpus_domain_tags()
    assert tags, f"no domain tags read from {_MANIFEST} — this file is measuring nothing"
    assert tags == set(DOMAIN_LABELS)


def test_the_two_manifest_reads_agree() -> None:
    """`category` and `txt_path` are written by different steps of the build."""
    assert _tags_from_category() == _tags_from_txt_path()


def test_the_acquisition_policy_declares_the_same_categories() -> None:
    """The policy that REPRODUCES the corpus is the third reader of these labels.

    It predates `mao/domains.py` and is pinned, so the declaration was written to
    match it rather than the other way round. Asserted rather than imported, in
    the house style of C5's doc_id pattern: the declaration stays a
    standard-library-only module with no file I/O on the request path, and the
    copy still cannot drift from the original.
    """
    assert _acquisition_categories() == set(DOMAIN_LABELS)


def test_the_declared_vocabulary_is_pinned() -> None:
    """A silent change to what the classifier may emit — or to what the model is
    told each label means — is a red build, not a re-interpretation of every
    `domain` tag already in the store."""
    assert contract_fingerprint() == _CONTRACT_FINGERPRINT


# ---------------------------------------------------------------------------
# the four consumers derive
# ---------------------------------------------------------------------------


def test_the_validator_is_the_declaration_itself() -> None:
    """Consumer 1. Identity, not equality: an equal-but-separate set would be a
    second enumeration that happens to agree today."""
    from mao.agents.domain_classifier import _VALID_DOMAINS

    assert _VALID_DOMAINS is DOMAIN_LABELS


def test_the_prompt_asks_for_the_declared_labels_and_nothing_else() -> None:
    """Consumer 2, and the one nothing type-checks.

    A hand-written label list in the template does not fail; it produces a label
    the validator rejects, and every query then silently becomes the fallback.
    So the template is asserted to CONTAIN the derived block verbatim, not
    merely to mention the right words.
    """
    from mao.domains import prompt_label_block
    from mao.prompts import get_prompt

    template = get_prompt("domain.classify").template
    assert prompt_label_block() in template
    for retired in RETIRED_TAGS:
        assert f" {retired} -" not in template, (
            f"the prompt still offers the model the retired label {retired!r}"
        )


def test_the_corpus_query_definitions_derive() -> None:
    """Consumer 3. `mao/data/queries.py` also refuses to import if it drifts."""
    from mao.data.queries import VALID_CATEGORIES

    assert VALID_CATEGORIES == set(DOMAIN_LABELS)


def test_both_ingesters_write_a_tag_a_query_label_can_match() -> None:
    """Consumer 4 — the half of R5 that made the boost inert on real data.

    The PDF path hardcoded `"alzheimer"`; the PubMed path wrote `"pubmed"`, a
    SOURCE name in a topical field that no query label could ever match.
    """
    from mao.data.ingest_alzheimers import _chunk_text
    from mao.data.ingest_pubmed import _QUERIES

    written = {
        chunk["domain"]
        for chunk in _chunk_text("amyloid plaques accumulate.", source="s", title="t")
    }
    assert written, "the chunker produced nothing — this probe is vacuous"
    assert written <= DOMAIN_LABELS

    assert _QUERIES, "no PubMed query groups at all"
    assert set(_QUERIES) <= DOMAIN_LABELS, (
        f"PubMed ingestion groups {sorted(set(_QUERIES) - DOMAIN_LABELS)} are not "
        "declared domains, so every abstract they fetch is tagged unreachably"
    )


def test_a_declared_domain_with_no_pubmed_group_refuses_rather_than_returning_zero() -> None:
    """F7 — `ingest_pubmed(GENERAL_HEALTH)` used to return 0 and say nothing.

    `general_health` is a declared domain, so `require_domain` passes it, but
    PubMed ingestion has no query group for it — those documents come from the
    PMC corpus build. The old code looked the group up with `.get(label, ())`
    and ingested an empty list, reporting "0 chunks". A zero that means "nothing
    was even attempted" is indistinguishable from one that means "nothing was
    found", which is the silent-zero shape C5 already refuses in the benchmark
    contract.
    """
    from mao.data.ingest_pubmed import _QUERIES, ingest_pubmed

    assert GENERAL_HEALTH not in _QUERIES, (
        "general_health now HAS a PubMed group — this test is about the case "
        "where a declared domain has none, so re-point it or delete it"
    )
    with pytest.raises(ValueError, match="no PubMed acquisition group"):
        ingest_pubmed(GENERAL_HEALTH)


def test_the_repo_wide_stub_reply_is_a_label_the_validator_accepts() -> None:
    """F3 — the drift the census structurally cannot see.

    `tests/conftest.py` answers every `domain.classify` call with one default
    reply, and that reply is a dict VALUE under the key `"domain.classify"`, not
    a value in a `domain` position. No source census keyed on `domain` /
    `category` will ever look at it.

    It said `"alzheimer"`. `classify_domain` rejects that, so from the moment the
    vocabulary was unified every graph-level test in the repository classified as
    `UNSCOPED` and exercised the no-boost path — silently, and green. A stub that
    answers with something the real validator refuses is not a stub, it is a
    second implementation that disagrees with the first.
    """
    from tests.conftest import DEFAULT_REPLIES

    reply = DEFAULT_REPLIES["domain.classify"]
    assert is_domain(reply), (
        f"the repo-wide stub answers {reply!r}, which mao/domains.py does not "
        "declare — every test that reaches the classifier silently becomes a "
        f"test of the {UNSCOPED!r} path"
    )

    with mock.patch("mao.agents.domain_classifier._llm_classify", return_value=reply):
        from mao.agents.domain_classifier import classify_domain

        assert classify_domain("what is amyloid?") == reply


def test_every_registered_tool_declares_declared_domains() -> None:
    """The fifth consumer this task found: `ToolSpec.domains` said
    `("general", "alzheimer", "stroke")`, so `registry().for_domain(...)`
    returned nothing for every domain the classifier can actually emit."""
    import mao.tools.builtin  # noqa: F401 - registration side effect
    from mao.tools.registry import registry

    specs = registry().all()
    assert specs, "no tools registered — this probe is vacuous"
    for spec in specs:
        undeclared = sorted(set(spec.domains) - DOMAIN_LABELS)
        assert not undeclared, f"tool {spec.tool_id} declares {undeclared}"


# ---------------------------------------------------------------------------
# the mechanism the finding depended on
# ---------------------------------------------------------------------------


def test_the_default_domain_scopes_nothing() -> None:
    """`retrieve()` defaulted to `"alzheimer"`, which no Corpus V1 chunk carries.

    The default is now `UNSCOPED` — the same behaviour on the shipped corpus, and
    the honest statement of it: a caller that did not classify the query gets no
    domain boost rather than one arbitrary domain's.
    """
    from mao.rag import retriever

    assert (
        inspect.signature(retriever.retrieve).parameters["domain"].default == UNSCOPED
    )
    assert not scopes_retrieval(UNSCOPED)
    assert not scopes_retrieval(ABSENT)
    assert all(scopes_retrieval(label) for label in ORDERED_LABELS)


@pytest.mark.parametrize(
    "stored,shape",
    [
        ("strokes", "prefix — `startswith` would match"),
        ("ischemic_stroke", "substring — `in` would match"),
        ("STROKE", "case — a `.lower()` normalisation would match"),
        ("stroke ", "whitespace — a `.strip()` normalisation would match"),
    ],
)
def test_the_boost_still_matches_by_exact_equality(stored: str, shape: str) -> None:
    """The property that makes the vocabulary comparison the whole finding.

    R5 compares two VOCABULARIES. That is only the whole finding while matching
    is exact equality. Unifying them by changing the MATCHING instead —
    normalising, aliasing, stemming, prefix-matching — would leave the two
    vocabularies exactly as far apart as they were, with the difference hidden
    inside a comparison where nothing can see it, and nothing above would go red.

    So this asserts the mechanism with a DECLARED query domain, one shape of
    near-match at a time. A retired label would not reach the comparison at all
    — `scopes_retrieval` rejects it first — so testing exactness with one would
    be testing the guard and calling it the match.
    """
    from mao.rag.retriever import _apply_domain_boost

    chunks = [
        {"chunk_id": "near", "domain": stored, "score": 0.50},
        {"chunk_id": "exact", "domain": STROKE, "score": 0.50},
    ]
    boosted = _apply_domain_boost(chunks, domain=STROKE, factor=1.2)
    by_id = {chunk["chunk_id"]: chunk["score"] for chunk in boosted}

    assert by_id["near"] == 0.50, (
        f"{STROKE!r} boosted a chunk tagged {stored!r} ({shape}). Matching is no "
        "longer exact equality, so the vocabulary comparison in this file is no "
        "longer the whole finding. Re-derive R5 before trusting it."
    )
    # The control, in the same call: this test cannot pass by the boost being
    # broken outright.
    assert by_id["exact"] == pytest.approx(0.60)


@pytest.mark.parametrize("retired", sorted(RETIRED_TAGS))
def test_a_retired_tag_is_neither_accepted_nor_boosted(retired: str) -> None:
    """`RETIRED_TAGS` is a record, not an alias map. Nothing resolves through it."""
    from mao.rag.retriever import _apply_domain_boost

    assert not is_domain(retired)
    assert not scopes_retrieval(retired)
    with pytest.raises(DomainError):
        require_domain(retired)

    chunks = [{"chunk_id": "a", "domain": retired, "score": 0.50}]
    assert _apply_domain_boost(chunks, domain=retired, factor=1.2)[0]["score"] == 0.50


def test_every_query_domain_label_can_boost_something() -> None:
    """The invariant R5 violated, now asserted rather than xfailed.

    A domain the classifier can emit must be capable of boosting a chunk the
    corpus actually contains. Otherwise the feature is inert for that domain and
    nothing says so — which is exactly what was true of `alzheimer`, `general`
    and `pubmed`, on the default path, for the whole of Phase 1.

    This test carried `@pytest.mark.xfail(strict=True)`. The marker is deleted,
    which is W3.8's acceptance criterion.
    """
    corpus_tags = _corpus_domain_tags()
    inert = sorted(label for label in DOMAIN_LABELS if label not in corpus_tags)

    assert inert == [], (
        f"domain label(s) {inert} can never boost a chunk: the corpus carries "
        f"{sorted(corpus_tags)}. The ×1.2 boost is inert on the default path."
    )

    # And each one really does boost, so "reachable" is not just set membership.
    from mao.rag.retriever import _apply_domain_boost

    for label in sorted(DOMAIN_LABELS):
        chunk = [{"chunk_id": "x", "domain": label, "score": 0.50}]
        assert _apply_domain_boost(chunk, domain=label, factor=1.2)[0][
            "score"
        ] == pytest.approx(0.60), f"{label} is a corpus tag but does not boost"


# ---------------------------------------------------------------------------
# the census — what stops a sixth spelling appearing
# ---------------------------------------------------------------------------

#: The names that carry this vocabulary. Singular on purpose: a plural `domains`
#: argument elsewhere means something else — `mao/rag/ontology_loader.py` takes
#: one naming HPO/MONDO concept roots published by OBO — and conflating the two
#: would force a rename that breaks an ontology lookup. `ToolSpec.domains` is
#: the one plural that IS this vocabulary, and it is checked above against the
#: registry, which is stronger than a source scan.
_VOCABULARY_NAMES = frozenset({"domain", "category"})

#: The declaration is allowed to spell its own vocabulary.
_DECLARATION = "mao/domains.py"

#: Everything the census reads. `app/` is in scope because
#: `app/graph_explorer.py` reads the same stored `domain` attribute the
#: ingesters write and carried its own spellings of it — a sixth vocabulary the
#: first version of this census could not see, because it only looked at `mao/`.
_CENSUS_ROOTS = ("mao", "tests", "app")

#: Outside `mao/` and `app/` the rule is narrower: a test may legitimately use
#: an OPAQUE stand-in in a domain position (`domain="d"` in the cache-key tests
#: is about hashing, not about the vocabulary), but it may never use a RETIRED
#: spelling. A retired spelling in a fixture is how a test comes to exercise the
#: wrong path and pass anyway — which is exactly what happened to
#: `test_domain_scoping_works`, whose `for_domain("alzheimer")` silently became
#: an assertion over the empty set.
_STRICT_ROOTS = ("mao", "app")


def _direct_strings(node: ast.AST) -> list[tuple[int, str, bool]]:
    """String values a node states DIRECTLY, as `(lineno, text, is_static)`.

    Deliberately does not recurse into calls. `state.get("domain") or
    "alzheimer"` must report `alzheimer` and must NOT report the `"domain"` that
    is the lookup key inside the call — reporting that would make the census
    self-defeating noise rather than a signal.

    An f-string whose parts are all literal is read as the string it builds. An
    f-string with an interpolation is reported with `is_static=False`: its value
    is not knowable here, and a domain tag assembled at runtime is itself the
    drift hazard, so it is named rather than skipped.
    """
    found: list[tuple[int, str, bool]] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        found.append((node.lineno, node.value, True))
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for element in node.elts:
            found.extend(_direct_strings(element))
    elif isinstance(node, ast.BoolOp):
        for value in node.values:
            found.extend(_direct_strings(value))
    elif isinstance(node, ast.IfExp):
        found.extend(_direct_strings(node.body))
        found.extend(_direct_strings(node.orelse))
    elif isinstance(node, ast.JoinedStr):
        if all(isinstance(part, ast.Constant) for part in node.values):
            found.append((node.lineno, "".join(p.value for p in node.values), True))
        else:
            found.append((node.lineno, ast.unparse(node), False))
    return found


def _bound_name(target: ast.AST) -> str | None:
    """The name a target binds, for the three binding forms that matter.

    `Subscript` is here because `meta["domain"] = "x"` is an ordinary idiom —
    the first version of this census missed it, and a shape someone would write
    without malice is exactly what an accident-catcher has to catch.
    """
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
        key = target.slice.value
        return key if isinstance(key, str) else None
    return None


def _stated_vocabulary(source: str) -> list[tuple[int, str, bool]]:
    """Every string this source states in a `domain`/`category` position.

    Six shapes, which between them are every way this codebase has written one:

    1. a `{"domain": ...}` dict entry;
    2. a `domain=` keyword argument;
    3. the default of `.get("domain", ...)` or `.setdefault("domain", ...)`;
    4. the default of a parameter named `domain` / `category`;
    5. an assignment to a NAME or ATTRIBUTE called `domain` / `category`;
    6. a SUBSCRIPT assignment, `meta["domain"] = ...`.

    **What it does NOT detect — do not over-trust it.** This is a static reader
    of literals in named positions, so every one of these walks past it:

    * string concatenation — `"alzheimer" + suffix`, `"_".join(parts)`;
    * module-constant indirection — `_AD = "alzheimer"` then `domain=_AD`,
      because the constant's own assignment is not in a domain position;
    * a value returned by a function, or read from JSON, YAML or a database;
    * `"...".format(...)` and `%`-formatting;
    * dict unpacking and `**kwargs` — `chunk.update(other)`, `{**defaults}`;
    * a label inside a string that is later `exec`'d or run as a subprocess
      snippet (`tests/core/test_query_cache_keys.py` builds its snippet from the
      declaration for exactly this reason);
    * any binding name other than `domain` / `category`;
    * a mapping KEYED by a domain label rather than valued by one —
      `{"alzheimer": "#e07b54"}` states a domain in the key position, which is
      not a `domain`-named position and so is invisible here. This is the exact
      shape `_NODE_TYPE_PALETTE` had. It is covered BY VALUE today by the
      runtime assertions below, and it is named here rather than chased because
      an undisclosed blind spot in a census is worse than a narrow census
      (Task 6 deferred -> Task 8).

    The runtime assertions earlier in this file are what cover that gap: the
    corpus tags, the acquisition policy, the tool registry and both ingesters
    are checked against the declaration BY VALUE, not by reading source.
    """
    stated: list[tuple[int, str, bool]] = []
    for node in ast.walk(ast.parse(source)):
        found: list[tuple[int, str, bool]] = []
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in _VOCABULARY_NAMES:
                    found.extend(_direct_strings(value))
        elif isinstance(node, ast.keyword):
            if node.arg in _VOCABULARY_NAMES:
                found.extend(_direct_strings(node.value))
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in ("get", "setdefault")
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in _VOCABULARY_NAMES
            ):
                found.extend(_direct_strings(node.args[1]))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            positional = args.posonlyargs + args.args
            for argument, default in zip(
                positional[len(positional) - len(args.defaults) :],
                args.defaults,
                strict=True,
            ):
                if argument.arg in _VOCABULARY_NAMES:
                    found.extend(_direct_strings(default))
            for argument, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if default is not None and argument.arg in _VOCABULARY_NAMES:
                    found.extend(_direct_strings(default))
        elif isinstance(node, ast.Assign):
            if any(_bound_name(target) in _VOCABULARY_NAMES for target in node.targets):
                found.extend(_direct_strings(node.value))
        elif isinstance(node, ast.AnnAssign):
            if _bound_name(node.target) in _VOCABULARY_NAMES and node.value is not None:
                found.extend(_direct_strings(node.value))
        stated.extend(found)
    return stated


def _census() -> list[str]:
    """Every domain/category literal in the tree that the declaration refuses."""
    undeclared: list[str] = []
    for root in _CENSUS_ROOTS:
        strict = root in _STRICT_ROOTS
        for path in sorted((REPO / root).rglob("*.py")):
            relative = path.relative_to(REPO).as_posix()
            if relative == _DECLARATION:
                continue
            for lineno, value, is_static in _stated_vocabulary(
                path.read_text(encoding="utf-8")
            ):
                if not is_static:
                    undeclared.append(
                        f"{relative}:{lineno} builds a domain at runtime "
                        f"({value}) — state it as a declared constant"
                    )
                    continue
                retired = RETIRED_TAGS.get(value)
                if retired:
                    undeclared.append(
                        f"{relative}:{lineno} states {value!r} — retired: {retired}"
                    )
                elif strict and value not in STATEABLE:
                    undeclared.append(f"{relative}:{lineno} states {value!r}")
    return undeclared


def test_a_fifth_consumer_cannot_invent_a_sixth_spelling() -> None:
    """The guard that did not exist, and whose absence is the whole finding.

    R5 was not four wrong strings; it was four wrong strings that nothing was
    checking. Every consumer above derives today, and this is what makes a
    consumer added tomorrow derive too.

    Scope is `mao/`, `app/` and `tests/`. `app/` was outside the first version
    of this census, and `app/graph_explorer.py` was the sixth consumer it
    therefore could not see. `tests/` is included because a fixture carrying a
    retired spelling is how a test comes to exercise the wrong path and stay
    green — the failure mode that made `test_domain_scoping_works` assert over
    an empty set.
    """
    undeclared = _census()

    assert undeclared == [], (
        "these name a domain the declaration does not declare, which is R5 "
        "starting again:\n  " + "\n  ".join(undeclared) + "\n"
        "Derive from mao/domains.py, or add the label there if it is genuinely "
        "new — one declaration, not a fifth enumeration."
    )


def test_the_census_would_notice_a_sixth_spelling() -> None:
    """Non-vacuity, in every shape the census claims to cover.

    A census that reports nothing is indistinguishable from a census that cannot
    see anything, and the difference is the whole value of the test above.
    """
    source = (
        'def f(domain: str = "alzheimer"): pass\n'
        'chunk = {"domain": "pubmed"}\n'
        'retrieve(q, domain="general")\n'
        'domain = state.get("domain") or "alzheimer"\n'
        'fallback = state.get("domain", "general")\n'
        'meta["domain"] = "alzheimer"\n'
        'other.setdefault("category", "general")\n'
        'row["category"] = f"alzheimer"\n'
    )
    seen = {value for _lineno, value, _static in _stated_vocabulary(source)}
    assert seen == {"alzheimer", "pubmed", "general"}, seen
    assert not (seen & STATEABLE), "the census's own sample is somehow declared"


def test_the_census_notices_a_subscript_assignment_specifically() -> None:
    """`meta["domain"] = "x"` is an ordinary idiom and the first version of this
    census walked straight past it. Asserted on its own, so that losing the
    `Subscript` branch of `_bound_name` cannot hide behind the other shapes."""
    found = _stated_vocabulary('meta["domain"] = "alzheimer"\n')
    assert [value for _lineno, value, _static in found] == ["alzheimer"]


def test_the_census_reports_a_domain_built_at_runtime() -> None:
    """An interpolated f-string has no static value, so it is NAMED rather than
    skipped — a tag assembled at runtime is itself the drift hazard."""
    found = _stated_vocabulary('chunk = {"domain": f"{prefix}_health"}\n')
    assert found and found[0][2] is False, found


def test_the_census_does_not_flag_the_ontology_vocabulary() -> None:
    """The boundary this census must not cross.

    `mao/rag/ontology_loader.py` takes `domains=["alzheimer", "stroke"]`, and
    those are HPO and MONDO concept keys published by OBO, not retrieval domain
    tags — renaming them stops a subtree lookup matching. A census that flagged
    them would force two genuinely different vocabularies into one, which is a
    worse defect than the one it is preventing.
    """
    source = 'load_hpo_subgraph(G, domains=["alzheimer", "stroke"])\n'
    assert _stated_vocabulary(source) == []


def test_an_opaque_test_stand_in_is_allowed_but_a_retired_spelling_is_not() -> None:
    """The one place the rule differs by tree, stated so it cannot be forgotten.

    `domain="d"` in the cache-key tests is about hashing; forcing it to be a
    declared label would be meaningless churn. `domain="alzheimer"` in a fixture
    is a different thing entirely: it is the shape that makes a test exercise a
    path it does not name.
    """
    assert "d" not in STATEABLE
    assert "alzheimer" in RETIRED_TAGS
    assert _CENSUS_ROOTS == ("mao", "tests", "app"), (
        "narrowing the census's scope is how app/graph_explorer.py stayed a "
        "sixth vocabulary through the whole of R5"
    )
    assert _STRICT_ROOTS == ("mao", "app")
    assert "tests" in _CENSUS_ROOTS and "tests" not in _STRICT_ROOTS
