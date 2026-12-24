"""One evidence bundle per request: the passages the writer reads are the passages the checkers read.

Retrieval returns whole papers (``whole-document@1.0.0``, median 33,000 characters). Each stage used to
cut its own excerpt from them: the writer took the first 600 characters of each paper, the NLI gate and
the judge the first 300 of four papers, and the council the full text of four papers. So an answer was
written from one text, judged against another, and reviewed at about four times the provider's
per-minute token limit.

:func:`build_bundle` picks short passages once, from the papers retrieval already returned, and the
agent publishes the result as ``state["retrieved_docs"]``. :func:`render_bundle` is the only rendering,
so the writer, the judge, the council and the domain supervisor are sent the same characters.

The selection is local, deterministic and lexical: sentence-aligned windows, scored by BM25-style
overlap with the question. It runs after ``mao-retrieval@1.0.0`` and changes nothing in it: not the
ranking, the digest, the alias or the event sequence. No model is called.

External snippets (PubMed, web) the writer may use are in the bundle too, labelled external.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mao.rag.chunking import sentence_spans
from mao.schemas.evidence import Evidence, as_text

CORPUS = "corpus"
EXTERNAL = "external"

#: Budgets in characters. Four reviews of every answer are each sent this text, so 100 characters here
#: cost about 100 tokens of the review models' allowance (`mao.core.config.PROVIDER_LIMITS`).
MAX_CORPUS_CHARS = 3_000
MAX_EXTERNAL_CHARS = 700
MAX_EXTERNAL_SNIPPET_CHARS = 350
MAX_PUBMED = 1
MAX_WEB = 1
#: A longer "sentence" is a flattened table or a reference list, not prose.
MAX_SENTENCE_CHARS = 700
#: A paper of which less than this is selected ("AD, Alzheimer's disease.") says nothing; dropped unless it is all there is.
MIN_PASSAGE_CHARS = 40
#: Characters of passage text one paper may contribute, so one long paper cannot fill the bundle.
MAX_CHARS_PER_PAPER = 1_500

_K1 = 1.2
_RANK_DECAY = 0.04
_TERM_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = frozenset(
    "a an and any are as at be been being between both but by can could did do does during each for from had has "
    "have how if in into is it its may might more most no nor not of on or our over should so some such than that "
    "the their them then there these they this those through to under was we were what when where which while who "
    "whom whose why will with would you your my me i about after among before compared patient patients study "
    "studies".split()
)
#: Openings of a sentence that qualifies, reverses or refers back to the one before it.
_LEANS_BACK_RE = re.compile(
    r"(?:however|but|yet|nevertheless|nonetheless|conversely|although|though|despite|in contrast|by contrast|"
    r"on the other hand|unfortunately|notably|this|these|those|it|they|such)\b", re.IGNORECASE)
_SUFFIXES = ("ations", "ation", "ingly", "ities", "ings", "ing", "ies", "ity", "ed", "es", "s")


def _stem(term: str) -> str:
    """A crude suffix strip, so "strokes" meets "stroke". Terms carrying a digit are left whole."""
    if any(ch.isdigit() for ch in term):
        return term
    for suffix in _SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 4:
            return term[: -len(suffix)]
    return term


def content_terms(text: str) -> list[str]:
    out: list[str] = []
    for match in _TERM_RE.finditer(text.lower()):
        token = match.group()
        for part in {token, *token.split("-")}:
            if part and part not in _STOP and len(part) > 1:
                out.append(_stem(part))
    return out


def sentences_of(text: str) -> list[str]:
    """The sentences of *text*, by the repository's declared splitter (decimals and abbreviations safe)."""
    return [text[a:b] for a, b in sentence_spans(text)]


class _Paper:
    __slots__ = ("rank", "text", "spans", "counts")

    def __init__(self, rank: int, text: str) -> None:
        self.rank, self.text = rank, text
        self.spans = [s for s in sentence_spans(text) if s[1] - s[0] <= MAX_SENTENCE_CHARS]
        if not self.spans and text.strip():
            # No prose the splitter can find (a flattened table). Offer its opening rather than nothing:
            # an empty bundle would read as "no evidence" and go unchecked.
            self.spans = [(0, min(len(text), MAX_SENTENCE_CHARS))]
        self.counts = [Counter(content_terms(text[a:b])) for a, b in self.spans]


def _scores(query: Counter[str], papers: Sequence[_Paper]) -> list[tuple[float, int, int]]:
    """``(score, paper, sentence)`` for every sentence that shares a term with the question, best first."""
    total = sum(len(p.counts) for p in papers) or 1
    df: Counter[str] = Counter()
    for paper in papers:
        for counts in paper.counts:
            df.update(t for t in query if t in counts)
    idf = {t: math.log(1 + (total - df[t] + 0.5) / (df[t] + 0.5)) for t in query}

    def one(counts: Mapping[str, int]) -> float:
        return sum(idf[t] * counts[t] * (_K1 + 1) / (counts[t] + _K1) for t in query if t in counts)

    out: list[tuple[float, int, int]] = []
    for index, paper in enumerate(papers):
        own = [one(c) for c in paper.counts]
        for i, score in enumerate(own):
            if score <= 0:
                continue
            around = max(own[i - 1] if i else 0.0, own[i + 1] if i + 1 < len(own) else 0.0)
            out.append(((score + 0.25 * around) / (1 + _RANK_DECAY * paper.rank), index, i))
    out.sort(key=lambda item: (-item[0], item[1], item[2]))
    return out


def leans_back(sentence: str) -> bool:
    """Whether *sentence* qualifies, reverses or refers back to the one before it."""
    return bool(_LEANS_BACK_RE.match(sentence.strip()))


def _with_its_qualifier(paper: _Paper, i: int) -> set[int]:
    """Sentence *i*, every following one that qualifies it, and every earlier one it leans on.

    "X halved mortality." "This was not replicated." must not be shown to every reader as its first half.
    """
    def leans(k: int) -> bool:
        """Whether sentence *k* qualifies the one directly before it."""
        if not 0 < k < len(paper.spans):
            return False
        (_, end), (start, stop) = paper.spans[k - 1], paper.spans[k]
        return not paper.text[end:start].strip() and leans_back(paper.text[start:stop])

    first = last = i
    while leans(last + 1):
        last += 1
    while leans(first):
        first -= 1
    return set(range(first, last + 1))


def _select(question: str, texts: Sequence[str], budget: int, per_paper: int) -> dict[int, list[tuple[int, int]]]:
    """Text index -> the selected character spans, in document order, adjacent sentences merged."""
    papers = [_Paper(rank, text) for rank, text in enumerate(texts)]
    chosen: dict[int, set[int]] = {}
    spent: Counter[int] = Counter()
    left = budget
    ranked = _scores(Counter(sorted(set(content_terms(question)))), papers)
    # No sentence shares a word with the question: the opening of each paper is all there is to offer.
    ranked = ranked or [(0.0, p, i) for p, paper in enumerate(papers) for i in range(min(2, len(paper.spans)))]
    for _, p, i in ranked:
        picked = chosen.get(p, set())
        unit = _with_its_qualifier(papers[p], i) - picked
        size = sum(papers[p].spans[k][1] - papers[p].spans[k][0] for k in unit)
        if not unit or size > left or spent[p] + size > per_paper:
            continue
        chosen[p] = picked | unit
        spent[p] += size
        left -= size
    out: dict[int, list[tuple[int, int]]] = {}
    for p, picked in chosen.items():
        merged: list[tuple[int, int]] = []
        previous = None
        for i in sorted(picked):
            a, b = papers[p].spans[i]
            if previous is not None and i == previous + 1 and not papers[p].text[merged[-1][1]:a].strip():
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
            previous = i
        out[p] = merged
    return out


def _snippet(question: str, text: str) -> list[str]:
    """One external snippet as its runs of consecutive whole sentences.

    Never two runs joined into one text: a quote across the join would read as consecutive sentences, which they
    are not. And never a cut inside a sentence.
    """
    picked = _select(question, [text], MAX_EXTERNAL_SNIPPET_CHARS, MAX_EXTERNAL_SNIPPET_CHARS).get(0)
    if picked:
        return [text[a:b] for a, b in picked]
    spans = [s for s in sentence_spans(text) if s[1] <= MAX_EXTERNAL_SNIPPET_CHARS]
    return [text[spans[0][0]:spans[-1][1]]] if spans and text[:spans[0][0]].strip() == "" else []


def _external(question: str, items: Iterable[Mapping[str, Any]], limit: int, kind: str, body: str) -> list[Evidence]:
    out: list[Evidence] = []
    for item in items:
        if len({e.evidence_id.split("@")[0] for e in out}) >= limit:
            break
        runs = [run for run in _snippet(question, str(item.get(body) or "")) if run.strip()]
        if not runs:
            continue
        url = str(item.get("href") or item.get("url") or item.get("source") or "")
        number = len({e.evidence_id.split("@")[0] for e in out}) + 1
        out.extend(Evidence(
            evidence_id=f"{kind}-{number}@{i}", text=text, source_id=url or f"{kind}-{number}", source_type=kind,
            title=str(item.get("title") or ""), url=url, published_at=str(item.get("year") or ""),
            trust_tier=EXTERNAL, metadata={"journal": str(item.get("journal") or "")},
        ) for i, text in enumerate(runs))
    return out


def build_bundle(
    question: str,
    chunks: Sequence[Any],
    *,
    pubmed: Iterable[Mapping[str, Any]] = (),
    web: Iterable[Mapping[str, Any]] = (),
) -> list[Evidence]:
    """The request's evidence: selected passages of *chunks* (best paper first), then external snippets."""
    chunks = [c for c in (chunks or []) if c is not None]
    texts = [as_text(c) for c in chunks]
    passages: list[Evidence] = []
    selected = _select(question, texts, MAX_CORPUS_CHARS, MAX_CHARS_PER_PAPER)
    for index in sorted(selected):
        metadata = dict(getattr(chunks[index], "metadata", None) or {})
        source = str(metadata.get("source") or "unknown")
        chunk_id = str(metadata.get("chunk_id") or "")
        for a, b in selected[index]:
            passages.append(Evidence(
                evidence_id=f"{source}#{chunk_id}@{a}-{b}", text=texts[index][a:b], source_id=source,
                source_type="corpus", title=str(metadata.get("title") or source),
                score=float(getattr(chunks[index], "score", 0.0) or 0.0), trust_tier=CORPUS, metadata=metadata,
            ))
    read: Counter[str] = Counter()
    for p in passages:
        read[p.source_id] += len(p.text)
    passages = [p for p in passages if read[p.source_id] >= MIN_PASSAGE_CHARS] or passages
    outside = [*_external(question, pubmed, MAX_PUBMED, "pubmed", "abstract"),
               *_external(question, web, MAX_WEB, "web", "body")]
    left = MAX_EXTERNAL_CHARS
    for item in outside:
        if len(item.text) <= left:
            passages.append(item)
            left -= len(item.text)
    return passages


_LABELS = {"pubmed": "PUBMED", "web": "WEB"}


def _source_key(item: Evidence) -> tuple[str, str]:
    return (item.source_type, item.source_id)


def labelled(bundle: Sequence[Any]) -> list[tuple[str, Evidence]]:
    """Each passage with the label :func:`render_bundle` prints over its source."""
    labels: dict[tuple[str, str], str] = {}
    numbers: Counter[str] = Counter()
    out: list[tuple[str, Evidence]] = []
    for item in bundle or []:
        if not isinstance(item, Evidence) or not item.trust_tier or not as_text(item).strip():
            continue
        key = _source_key(item)
        if key not in labels:
            kind = _LABELS.get(item.source_type, "RAG")
            numbers[kind] += 1
            labels[key] = f"[{kind} {numbers[kind]}]"
        out.append((labels[key], item))
    return out


def render_bundle(bundle: Sequence[Any]) -> str:
    """The bundle as every model is sent it: one labelled entry per source, its passages beneath.

    An item that is not :class:`Evidence` (a test double, a legacy dict) is rendered as its text alone.
    """
    entries: list[tuple[str, list[str]]] = []
    position: dict[tuple[str, str], int] = {}
    labels = {_source_key(item): label for label, item in labelled(bundle)}
    for item in bundle or []:
        if item is None:
            continue
        text = as_text(item)
        if not text.strip():
            continue
        if not isinstance(item, Evidence) or not item.trust_tier:
            entries.append(("", [text]))
            continue
        key = _source_key(item)
        if key in position:
            entries[position[key]][1].append(text)
            continue
        parts = [labels[key]]
        if item.trust_tier == EXTERNAL:
            parts.append("external source, not from the curated library")
        parts.append(f"source: {item.source_id}")
        if item.title and item.title != item.source_id:
            parts.append(f"title: {item.title}")
        if item.published_at:
            parts.append(f"year: {item.published_at}")
        position[key] = len(entries)
        entries.append((" | ".join(parts), [text]))
    return "\n\n".join(f"{head}\n{' [...] '.join(body)}" if head else " ".join(body) for head, body in entries)


def passage_texts(bundle: Sequence[Any]) -> list[str]:
    """The passage texts alone, without labels: what a claim is matched against."""
    return [t for t in (as_text(d) for d in bundle or [] if d is not None) if t.strip()]


def papers_read(bundle: Sequence[Any]) -> set[str]:
    """The chunk ids of the papers the bundle holds a passage of: the ones an answer may list as sources."""
    return {str(e.metadata.get("chunk_id") or "") for e in bundle if isinstance(e, Evidence) and e.trust_tier == CORPUS}


__all__ = ["CORPUS", "EXTERNAL", "build_bundle", "content_terms", "labelled", "leans_back", "papers_read", "passage_texts", "render_bundle", "sentences_of"]
