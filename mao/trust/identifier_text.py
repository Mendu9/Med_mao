r"""The ONE normalisation every identifier comparison uses, and the EM-1 evidence-masking minimums.

## Why one function and not one per wall

`gateway._visible` strips what a reader cannot see, `gateway._folded` case-folded, `_ObfuscationScan` stripped
ignorables out of an NFKD form, and the slice's strict outbound check needed all three at once. Four nearly-equal
normalisations is the shape of the defect this module removes: the obfuscation scan compared a case-sensitive needle
against a case-sensitive haystack, so a registered `Nkemdirim` was readable as `NKEM<U+200B>DIRIM` in an outgoing
payload and no wall fired (SR-06). A wall and its backstop may differ deliberately - `_visible` is deliberately
stricter than the scrubber - but two walls that mean to answer the SAME question must not answer it twice.

So `fold_identifier_text` is defined once, here, and is the fold for every comparison that must be case-, accent-
and invisible-insensitive. The owner ruling of 2026-12-07 (binding addition 2) and
`plans/MAO_P3_SLICE_ARCHITECTURE.v0.1.0.md` s.1.3b fix its six steps, in order:

    1. NFKD;
    2. drop every character of general category Mn or Me (combining marks);
    3. drop every Cf character and every other character `is_ignorable` accepts (soft hyphen, zero-width space,
       ZWNJ, ZWJ, word joiner, BOM, the Hangul and Braille fillers, the extraction substitution glyphs);
    4. casefold;
    5. drop Mn/Me once more - casefold can emit one (U+0130 -> "i" + U+0307);
    6. collapse whitespace runs to one space (`str.split()` semantics) and strip.

The Phase-3 slice (S2) and the applicability engine's M1a matcher read these steps from the same place. The M1a
matcher deliberately does NOT import this module - it reimplements the six steps and a differential test over a
pinned fixture requires identical output, so a bug in one implementation shows up as a difference rather than as a
shared blind spot (contract s.4).

This fold NEVER rewrites anything that ships. It only answers "is an identifier this request removed readable in
what we are about to send", so over-normalising costs nothing and only widens what the wall catches. It is not the
applicability engine's F0 (NFC, casefold, NFC), and it is not `mao.core.deident.text.normalise`, whose output a
clinician reads.

## What is NOT folded

Separators (` -_./()`) are left alone. Folding them would change the answer to the still-open owner question
ADV20-5-R1 (whether the egress assertion should normalise separators, at the cost of honest analyte names such as
`NT-proBNP`), and P05 does not pre-empt it.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

#: Glyphs that text extraction substitutes for a character it cannot draw or map: U+FFFD replacement character,
#: U+25A0/U+25A1/U+25AF the black, white and vertical squares a font draws for a missing glyph, U+FFFC object
#: replacement. A named value split by one (`Nkem<U+25A0>dirim`, P3-GLUED-F1-R1) reads as the value.
SUBSTITUTION_GLYPHS = frozenset("�■□▯￼")

#: Hangul fillers and the Braille blank: no advance width, but category Lo/So, so named explicitly.
FILLERS = frozenset("ᅟᅠㅤﾠ⠀")

#: U+00AD SOFT HYPHEN, treated explicitly (owner directive "Close critical Phase-3 boundaries" s.4). It is the one
#: zero-width character PDF extraction inserts into ORDINARY words (hyphenation), so the gateway's obfuscation scan
#: exempts it for a registered one-word name that is also a clinical or common word (P3E-R-1). The fold itself drops
#: it like any other invisible character: the exemption is a matching decision, not a normalisation one.
SOFT_HYPHEN = "­"


def is_ignorable(character: str) -> bool:
    """THE predicate for what the identifier comparisons drop - one definition, so no two walls can drift.

    No advance width (Cf, Cc - except tab and newlines, which are line structure), a mark (Mn, Me), a filler, or an
    extraction substitution glyph.
    """
    if character in "\t\n\r":
        return False
    return (unicodedata.category(character) in ("Cf", "Mn", "Me", "Cc") or character in FILLERS
            or character in SUBSTITUTION_GLYPHS)


#: `is_ignorable` as a `str.translate` table, so the fold is C-level rather than a Python loop over every
#: character. Built FROM the predicate, so the two cannot drift. The sweep over the code-point space costs about
#: half a second once, at import; `mao.core.deident.text` already pays the same cost for the same reason, and the
#: alternative is 5 ms per 5 kB of outgoing text on every `authorise` - the egress assertion runs per call, per
#: text, and R2b-1 is the standing finding about exactly this cost.
_DROP: dict[int, None] = {code: None for code in range(0x110000) if is_ignorable(chr(code))}


def contains_ignorable(text: str) -> bool:
    """Whether `text` hides anything at all - one C-level `str.translate` against the same table as the fold.

    The obfuscation scan needs the per-character index map only to ask WHERE a hidden character sits; if the text
    hides nothing, no occurrence in it can carry one, so the map is never needed (review R2-6).

    DECOMPOSES FIRST, because step 1 of the fold is NFKD and NFKD is what CREATES the combining mark: a
    precomposed `i` with an acute is an ordinary letter until it is decomposed. Asked of the raw text, this
    answered "hides nothing" for every precomposed accent and so turned the obfuscation wall off for that text
    (review R3-1). The question has to be asked in the domain the fold works in.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.translate(_DROP) != decomposed


@dataclass(frozen=True)
class FoldedText:
    """A folded text, and where each folded character came from.

    `where[i]` is an index into `decomposed` (the NFKD form of the input), not into the input itself: NFKD is step 1
    of the fold and can change length, and every consumer that needs the original span works in the decomposed
    domain already (`_ObfuscationScan`).
    """

    folded: str
    decomposed: str
    where: tuple[int, ...]

    def hidden_by_position(self, start: int, end: int) -> tuple[Counter[str], ...]:
        """For `folded[start:end]`, the ignorable characters the source hides before each of those characters.

        POSITION-WISE, never as one bag over the whole span. A bag lets a mark the registered spelling carries
        cancel a mark the attacker put somewhere else: `García` is registered with a combining acute, so a bag
        comparison excused `Gaŕcia` and `Ǵarcia` as well as the plain `Garcia` it is meant to excuse
        (review R-1). Slot `j` is the gap before `folded[start + 1 + j]`, so two spans of the same folded length
        align slot by slot. The gaps before the first and after the last character are excluded: an ignorable
        beside the match is not inside it.
        """
        if not 0 <= start < end <= len(self.folded):
            raise ValueError("span outside the folded text")
        gaps: list[Counter[str]] = []
        for index in range(start + 1, end):
            previous, here = self.where[index - 1], self.where[index]
            gaps.append(Counter(character for character in self.decomposed[previous + 1:here]
                                if is_ignorable(character)))
        return tuple(gaps)

    def span(self, start: int, end: int) -> str:
        """The decomposed text that produced `folded[start:end]`, including whatever the fold dropped inside it."""
        if not 0 <= start < end <= len(self.folded):
            # Fails CLOSED: a mis-use must not look like "nothing hidden here", which reads as "not obfuscated"
            # and admits the text (review R-8).
            raise ValueError("span outside the folded text")
        return self.decomposed[self.where[start]:self.where[end - 1] + 1]


def fold_with_source_index(text: str) -> FoldedText:
    """`fold_identifier_text`, keeping the index of the source character each folded character came from.

    Needed by the gateway's obfuscation scan, which has to ask what the OCCURRENCE looked like before the fold: a
    one-word name is flagged only when the occurrence carries an invisible character its registered spelling does
    not (P3-GLUED-F1-R2). Steps 2 to 6 are per-character, so the mapping is exact; step 1 is applied to the whole
    text first, which is why the mapping is into the decomposed form.
    """
    decomposed = unicodedata.normalize("NFKD", text)                                   # 1
    kept: list[str] = []
    source: list[int] = []
    for index, character in enumerate(decomposed):
        if is_ignorable(character):                                                    # 2 and 3
            continue
        for produced in character.casefold():                                          # 4
            if unicodedata.category(produced) in ("Mn", "Me"):                         # 5
                continue
            kept.append(produced)
            source.append(index)

    folded: list[str] = []
    where: list[int] = []
    position, end = 0, len(kept)
    while position < end:                                                              # 6
        if kept[position].isspace():
            run = position
            while position < end and kept[position].isspace():
                position += 1
            if folded and position < end:
                folded.append(" ")
                where.append(source[run])
            continue
        folded.append(kept[position])
        where.append(source[position])
        position += 1
    return FoldedText("".join(folded), decomposed, tuple(where))


def fold_identifier_text(text: str) -> str:
    """The shared identifier fold: the six steps of s.1.3b, in order.

    Steps 2, 3 and 5 are one `str.translate` through `_DROP`, applied before and after the casefold, because every
    character the first pass removes is one casefold could not have produced: the only thing casefold adds is a
    combining mark (U+0130 -> "i" + U+0307), which the second pass removes. `fold_with_source_index` walks the
    characters one at a time because it must also report where each one came from, and
    `test_the_indexed_fold_returns_the_same_string_as_the_plain_one` requires the two to agree on every sample,
    which is what keeps this fast path honest.
    """
    decomposed = unicodedata.normalize("NFKD", text)                                   # 1
    return " ".join(decomposed.translate(_DROP).casefold().translate(_DROP).split())    # 2-6


#: EM-1 (SR-07; owner ruling 2026-12-07 binding addition 1, slice architecture s.1.3c). Public evidence text may be
#: masked out of a payload before an identifier check only as a span that is at least this many characters AND this
#: many space-separated words long, both counted after the fold.
#:
#: The defect these close: `leaked_in` masked EVERY registered evidence text, of any length, and `web_results` is
#: registered verbatim and is attacker-influenced (`clinical_agent._public_evidence`). A crafted four-character
#: snippet - `Long` - therefore blanked the surname `Long` out of the payload before the wall looked at it. A
#: quotation is a sentence; an identifier-hiding token is not, and 12 characters over 2 words is the smallest bound
#: that keeps a real quotation maskable while no single word can hide anything.
MIN_MASKED_EVIDENCE_CHARS = 12
MIN_MASKED_EVIDENCE_WORDS = 2


def maskable_evidence(text: str) -> bool:
    """Whether a registered evidence text may mask the payload before the identifier check (EM-1).

    Measured in the folded domain (review R3-4), never byte-wise.
    """
    folded = fold_identifier_text(text)
    return len(folded) >= MIN_MASKED_EVIDENCE_CHARS and len(folded.split()) >= MIN_MASKED_EVIDENCE_WORDS


__all__ = ["FILLERS", "MIN_MASKED_EVIDENCE_CHARS", "MIN_MASKED_EVIDENCE_WORDS", "SOFT_HYPHEN",
           "SUBSTITUTION_GLYPHS", "FoldedText", "fold_identifier_text", "fold_with_source_index",
           "is_ignorable", "maskable_evidence"]
