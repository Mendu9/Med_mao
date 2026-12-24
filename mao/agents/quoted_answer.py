"""An answer made only of quotes (P04H, Tier A).

The writer only selects: it returns items ``{"label", "quote"}``, at most four, in the order to show. Nothing else it
writes reaches the user. Code checks every quote: a contiguous span of one passage with that label, word for word
(whitespace, Unicode form, dashes and quotation marks aside), made of whole sentences, at most two of them and at most
sixty words. A sentence of the passage that qualifies the quote ("However, ...", "This was not replicated.") is added
by code. What is shown is the passage's own text, under fixed wording, with each source's label, title, licence and
link. Whether a selection answers the question and leaves out no harm is for the reviewers: this module approves
nothing.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from itertools import islice
from typing import Any

from mao.rag.evidence_bundle import EXTERNAL, labelled, leans_back, sentences_of
from mao.schemas.evidence import Evidence, as_text

logger = logging.getLogger(__name__)

NOT_ANSWERED = "The passages I found do not answer this question."
OPENING = "What sources in this library say about your question:"
#: When no quote is from the library, the opening does not claim one is.
OPENING_EXTERNAL = "What the sources found say about your question:"
WEB_ONLY = "This comes from a web page, not from the reviewed library."
PUBMED_ONLY = "This comes from a PubMed abstract, not from the reviewed library."
MAX_QUOTES = 4
MAX_SENTENCES = 2
MAX_WORDS = 60
#: At most this many following sentences are added to a quote because they qualify it.
MAX_ADDED = 2
#: A quote and the sentences added to it stop growing past this many words.
MAX_SHOWN_WORDS = 120
_MAX_STARTS = 20
#: More items than this are not read: four are shown, and a failing item costs a scan of its passage.
_MAX_ITEMS = 12
_MIN_QUOTE_CHARS = 20

_PLAIN = str.maketrans({**dict.fromkeys("‐‑‒–—−", "-"), **dict.fromkeys("“”„", '"'), **dict.fromkeys("‘’", "'")})
_LABEL_NAME_RE = re.compile(r"(RAG|PUBMED|WEB)\s*#?(\d{1,3})(?!\d)", re.IGNORECASE)
#: A sentence that qualifies the one before it, wherever the qualifying words fall.
_QUALIFIES_RE = re.compile(
    r"\b(?:however|but|although|though|yet|nevertheless|nonetheless|whereas|in contrast|by contrast|"
    r"not (?:been )?(?:replicated|confirmed|significant|statistically significant)|no (?:statistically )?significant|"
    r"did not|does not|do not|was not|were not|failed to|risk of|risks|limited by|limitations?|caution|"
    r"adverse|harms?|side effects?|contraindicated|should not|must not|uncertain|unclear|low certainty|"
    r"more research|further (?:research|studies|trials)|longer trials|"
    r"bleeding|ha?emorrhage|mortality|deaths?|died|toxicity|increased|higher|more frequent|worse|no difference|"
    r"not associated|non-?significant|only|except|unless|insufficient|inconclusive|observational|in mice|in rats|"
    r"animal)\b",
    re.IGNORECASE)
#: Endings the sentence splitter may take for the end of a sentence when they are not.
#: Named abbreviations in any case; runs of single lower-case letters ("i.e.", "i.v.", "b.i.d.") only, so that
#: "vitamin D." and "hepatitis C." still end a sentence.
_ABBREVIATION_END_RE = re.compile(
    r"(?:\b(?i:p|vs|al|fig|figs|approx|ca|cf|resp|incl|dr|ref|refs|eq|ed|eds|vol|ch|sec)\.|(?:\b[a-z]\.){2,})$")
#: A first word in lower-case letters alone ("the risk fell ...") is the inside of a sentence, not its start;
#: "p-tau217", "eGFR" and "mRNA" are not.
_INSIDE_START_RE = re.compile(r"^[a-z]+\b(?![-\d])")
_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")
#: What an answer line may not carry, because the reader's renderer would make it a link.
_LINKS_RE = re.compile(r"://|www\.|\S@\S+\.\w", re.IGNORECASE)
#: Markdown that a passage's text may not use in the answer.
_MARKDOWN = str.maketrans({ch: "\\" + ch for ch in "\\*_`~<>[]#|"})
_LICENCE_RE = re.compile(r"[^A-Za-z0-9 .+-]")
_PMC_RE = re.compile(r"PMC\d{4,9}")
_ADDRESS_RE = re.compile(r"://|www\.|@|\b[a-z0-9-]+\.(?:[a-z]{2,}/|(?:com|org|net|ly|io|co|info|app|xyz|ru|cn)\b)",
                         re.IGNORECASE)
#: What a source's title may not carry into the answer: markup and line structure.
_TITLE_DROP = str.maketrans("", "", "[]()<>*_`#|\\")


def _plain(text: object) -> str:
    text = unicodedata.normalize("NFC", str(text)).translate(_PLAIN)
    return " ".join("".join(ch for ch in text if unicodedata.category(ch) != "Cf").split())


def qualifies(sentence: str) -> bool:
    """Whether *sentence* limits, reverses or warns about what comes before it."""
    return leans_back(sentence) or bool(_QUALIFIES_RE.search(sentence))


def _ends(sentence: str) -> bool:
    """Whether *sentence* really ends a sentence, rather than where the splitter or a cut stopped."""
    return bool(_SENTENCE_END_RE.search(sentence)) and not _ABBREVIATION_END_RE.search(sentence.rstrip("\"')]"))


def _balanced(text: str) -> bool:
    return text.count("(") == text.count(")") and text.count("[") == text.count("]") and text.count('"') % 2 == 0


def _whole(sentences: list[str], first: int, last: int) -> bool:
    """Whether sentences *first* to *last* are whole: they end a sentence, and so does the one before them."""
    quoted = " ".join(sentences[first:last + 1])
    starts = _ends(sentences[first - 1]) if first else not _INSIDE_START_RE.match(sentences[first])
    return _ends(sentences[last]) and starts and _balanced(quoted)


def _span(quote: str, passage: str) -> tuple[list[str], int, int] | None:
    """The passage's sentences and the first and last index of the whole sentences *quote* is, or None."""
    sentences = [" ".join(s.split()) for s in sentences_of(passage)]
    plain = [_plain(s) for s in sentences]
    for first in range(len(plain)):
        for last in range(first, min(first + MAX_SENTENCES, len(plain))):
            whole = " ".join(plain[first:last + 1])
            if quote in (whole, whole.rstrip(".;:!?")):
                return (sentences, first, last) if _whole(sentences, first, last) else None
    return None


def _shown(sentences: list[str], first: int, last: int) -> str:
    """The quote with every sentence that qualifies it: the ones after it, and the ones it leans on."""
    def words(a: int, b: int) -> int:
        return len(" ".join(sentences[a:b + 1]).split())

    end = last
    while (end + 1 < len(sentences) and end - last < MAX_ADDED and qualifies(sentences[end + 1])
           and _ends(sentences[end + 1]) and words(first, end + 1) <= MAX_SHOWN_WORDS):
        end += 1
    start = first
    while start > 0 and first - start < MAX_ADDED and leans_back(sentences[start]) and _ends(sentences[start - 1]) \
            and (start == 1 or _ends(sentences[start - 2])) and words(start - 1, end) <= MAX_SHOWN_WORDS:
        start -= 1
    return " ".join(sentences[start:end + 1])


def _items(raw: object) -> list[Any]:
    """The writer's list of items; [] if it cannot be read."""
    text = str(raw or "")
    for start in (m.start() for m in islice(re.finditer(r"[{\[]", text), _MAX_STARTS)):
        try:
            read = json.JSONDecoder().raw_decode(text, start)[0]
        except (ValueError, RecursionError):
            continue
        if isinstance(read, dict):
            read = read.get("items")
        if isinstance(read, list) and any(isinstance(item, dict) for item in read):
            return read
    return []


def _checked(item: Any, bundle: Sequence[Any]) -> tuple[str, Evidence, str] | None:
    """`(label, source, text to show)`, or None if the item must not be shown."""
    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("quote", "label")):
        return None
    name = _LABEL_NAME_RE.search(item["label"])
    quote = _plain(item["quote"]).strip("\"' ")
    if name is None or len(quote) < _MIN_QUOTE_CHARS or len(quote.split()) > MAX_WORDS:
        return None
    label = f"[{name[1].upper()} {int(name[2])}]"
    for shown, source in labelled(bundle):
        found = _span(quote, as_text(source)) if shown == label else None
        if found is not None:
            text = " ".join(_shown(*found).split())
            # A passage's own text, but it may not carry a link, or markup that shapes the answer.
            linked = _LINKS_RE.search(text) or _ADDRESS_RE.search(text)
            return None if linked else (label, source, text.translate(_MARKDOWN))
    return None


@lru_cache(maxsize=1)
def _registry() -> Any:
    from mao.corpus.registry import load_source_registry

    try:
        return load_source_registry()
    except Exception as exc:  # noqa: BLE001 - a missing registry only means "licence not recorded"
        logger.warning("The source registry could not be read: %s", type(exc).__name__)
        return None


def _https(url: object) -> str:
    """*url* if it is a plain https address that cannot shape the answer, else ''."""
    from mao.core.web_search import _is_trusted

    url = str(url or "")
    if any(ch in url for ch in "<>()[]`\"'*_~!&\\") or not url.isprintable():
        return ""
    return url if _is_trusted(url) else ""


def _source_line(label: str, source: Evidence) -> str:
    """The label, title, licence and link of a source, from code and the source registry only."""
    external = source.trust_tier == EXTERNAL
    # An external source's id is its address, which is shown only as a checked link, never as its title.
    title = source.title or ("Untitled page" if external else source.source_id or "Untitled paper")
    title = " ".join(str(title).translate(_TITLE_DROP).split())[:200]
    if _ADDRESS_RE.search(title):
        # A title is not a way to put an address in front of the reader.
        title = "Untitled page" if external else "Untitled paper"
    if external:
        licence, link = "not checked", _https(source.url)
    else:
        doc = (_PMC_RE.search(source.source_id) or _PMC_RE.search(str(source.metadata.get("doc_id") or "")))
        record = _registry().get(doc[0]) if doc and _registry() is not None else None
        licence = (record.license_id if record else str(source.metadata.get("license_id") or "")) or "not recorded"
        link = _https(record.source_url if record else source.url) or (
            f"https://pmc.ncbi.nlm.nih.gov/articles/{doc[0]}/" if doc else "")
    licence = " ".join(_LICENCE_RE.sub("", licence).split())[:60]
    licence = "not recorded" if not licence or _ADDRESS_RE.search(licence) else licence
    line = f"{label} {title}. Licence: {licence}."
    return f"{line} {link}" if link else line


def compose(raw: object, bundle: Sequence[Any]) -> str | None:
    """The answer to show: the fixed opening, then each checked quote over its source. None if no quote survives."""
    items = _items(raw)[:_MAX_ITEMS]
    kept: list[tuple[str, Evidence, str]] = []
    dropped = 0
    for item in items:
        if len(kept) == MAX_QUOTES:
            break
        checked = _checked(item, bundle)
        dropped += checked is None
        if checked is not None and all(checked[2] != text for _, _, text in kept):
            kept.append(checked)
    if dropped:
        logger.info("%d of the writer's %d quotes failed the check", dropped, len(items))
    if not kept:
        return None
    blocks = [OPENING if any(label.startswith("[RAG") for label, _, _ in kept) else OPENING_EXTERNAL]
    for label, source, text in kept:
        block = f'> "{text}"\n\n{_source_line(label, source)}'
        if label.startswith("[WEB"):
            block += f"\n{WEB_ONLY}"
        elif label.startswith("[PUBMED"):
            block += f"\n{PUBMED_ONLY}"
        blocks.append(block)
    return "\n\n".join(blocks)


_SHOWN_LABEL_RE = re.compile(r"(\[(?:RAG|PUBMED|WEB) [1-9]\d{0,2}\]) ")


def review_input(response: object, bundle: Sequence[Any] | None) -> str:
    """What the four reviews read of *response* (P04I): each quote shown, caveats included, under its passage label.

    The fixed opening, and under each quote the source line and note code writes for that labelled passage of
    *bundle*, are left out: code wrote them, not the model. A block is dropped only if it is exactly that line, so
    text shaped like one but not written by code is never hidden. Anything else (not an answer `compose` wrote,
    a block it cannot read, a label not in *bundle*) is returned whole: the reviews then read more, never less.
    """
    text = str(response or "")
    if not bundle or not text.startswith((OPENING + "\n\n", OPENING_EXTERNAL + "\n\n")):
        return text
    blocks = text.split("\n\n")[1:]
    if not blocks or len(blocks) % 2:
        return text
    sources = dict(labelled(bundle))
    kept = []
    for quote, written in zip(blocks[::2], blocks[1::2]):
        label = _SHOWN_LABEL_RE.match(written)
        source = sources.get(label[1]) if label else None
        if source is None or "\n" in quote or not (quote.startswith('> "') and quote.endswith('"') and len(quote) > 4):
            return text
        note = f"\n{WEB_ONLY}" if label[1].startswith("[WEB") else f"\n{PUBMED_ONLY}" if label[1].startswith("[PUBMED") else ""
        if written != _source_line(label[1], source) + note:
            return text
        kept.append(f"{label[1]} {quote[2:]}")
    return "\n\n".join(kept)
