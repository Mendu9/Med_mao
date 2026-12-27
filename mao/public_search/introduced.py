"""Whether a question introduces a person by name (reviewer's ruling of 2026-12-27).

The input boundary removes labelled names, titles with a capital and "my mother <First Last>". In a typed question it
leaves "my name is ...", "I'm <First Last>", "a patient named ..." and most names in lower case. Where such a name ends
cannot be told, so the question is not searched and the reader is asked to leave the personal details out.

Only a name that is introduced is found. A bare name ("oxygen for headache, asking for <First Last>") is not guessed at.
Nothing here is logged.
"""
from __future__ import annotations

import re

from mao.core.deident.lexicon import GIVEN_NAMES, NOT_A_NAME
from mao.public_search import spelling

#: The page's own words for a question refused for personal details (`app.public_page`, which the search cannot import).
PERSONAL_DETAILS = ("This question seems to contain personal details, so it was not searched. Please ask it again "
                    "without them.")

_WORD = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_RELATIVE = (r"(?:(?:step|ex-)?(?:wife|husband|spouse|partner|son|daughter|mother|father|mum|mom|dad|brother|sister|grand(?:mother|father|ma|pa|son|daughter)|"
             r"gran|granny|nan|nana|grandad|granddad|aunt|auntie|uncle|cousin|niece|nephew|friend|neighbou?r|boyfriend|girlfriend|baby|child|"
             r"colleague|carer)(?:[- ]in[- ]law)?)")
_VERWANDT = r"(?:mutter|vater|mama|papa|oma|opa|großmutter|großvater|frau|mann|sohn|tochter|bruder|schwester|freundin|freund)"
_PATIENT = r"(?:patient|resident|client)"
_PERSON = rf"(?:{_PATIENT}|man|woman|lady|gentleman|boy|girl|person|somebody|someone|{_RELATIVE})"
_I_AM = r"(?:i\s+am|i['’]?m)"
_GAP = r"(?:,\s*|\s+\(?)"

#: The stroke scale "mRS" and the scan "MRS" (release 1.3.1), in their own capitals; "MRS" only before a word no name is.
_NO_MRS = (r"(?-i:mRS\b|MRS\s+(?:could|can|may|might|is|was|were|and|or|in|of|for|to|at|after|on|with|as|help|helps|show|shows|versus|vs"
           r"|scores?|scans?|scanning|imaging|spectroscopy|spectra|findings|studies|measures?|results?|markers?|biomarkers?)\b)")
#: After these, whatever follows is a name ("my name is not ..." aside).
_NAME_IS = re.compile(
    rf"(?:\b(?:my|his|her|their|our|mein|sein|ihr)|\[NAME\]|\b{_PERSON}['’]?s)\s+(?:(?:full|first|last|real)\s+)?name(?:\s+(?:is|was|ist)|['’]?s)\s+(?!not\b)(?!\[NAME\]){_WORD}"
    rf"|\bich\s+hei(?:ß|ss)e\s+{_WORD}|(?:^|[.;\n])\s*name\s*:\s*{_WORD}|\b{_PERSON}\s+by\s+the\s+name\s+of\s+{_WORD}|\b(?!{_NO_MRS})mrs\.?\s+{_WORD}", re.IGNORECASE)
#: After these, the next words must look like a name.
_MAY_NAME = re.compile(
    rf"\b(?:(?P<called>{_I_AM}\s+called|calls?\s+me|s?he(?:\s+is|['’]?s)\s+called|{_PERSON},?\s+(?:is\s+)?(?:named|called))\s+"
    rf"|(?P<self>i\s+am|i['’]m|this\s+is)\s+|(?P<german_self>im|ich\s+bin)\s+|(?P<title>mr|dr|prof|professor)\.?\s+|(?P<unsure>ms|miss)\.?\s+|(?<!eine )(?P<anrede>herr|frau)\s+"
    rf"|(?P<patient>{_PATIENT}){_GAP}|(?:my|our|his|her|meine?|unsere?)\s+(?P<relative>{_RELATIVE}|(?P<german>{_VERWANDT})){_GAP})"
    rf"(?P<first>{_WORD})(?P<end>[,.)]?)(?:\s+(?P<second>{_WORD})(?:(?P<close>[,)])?\s+(?P<third>{_WORD}))?)?", re.IGNORECASE)

#: Given names that are also words ("my dad will", "my son may").
_ALSO_WORDS = frozenset("will may mark grace rose hope faith joy dawn art bill frank pat sue rob jack drew amber ruby iris".split())
#: No name, wherever it stands after an introduction.
_SMALL_WORDS = frozenset(
    "a an the me him her us them it this that these those i my his our your their he she we you they for to in on off out up of from by back about and or but "
    "when who whom whose which what how why where as at with without not no never if because so into over under after before during since until again yesterday today "
    "later now then still also already always often just only even once twice both all recently currently only ever usually sometimes suddenly apparently "
    "probably actually either too very more less than has had have is was are were do does did can could will would may might should must "
    "one two three four five six seven eight nine ten type".split())
#: "my mum <first> has ...", "dr <last> said ...".
_THEN = frozenset("has had is was takes took gets got suffers suffered needs wants said says told recommended recommends gave prescribed suggested thinks lives died "
                  "lost fell went developed became feels felt keeps started stopped uses used wrote".split())
#: "my son Marfan syndrome", "my husband Holter monitor".
_AFTER_AN_EPONYM = frozenset("syndrome disease disorder monitor test sign score palsy tremor".split())
#: "mr" is also magnetic resonance, and "dr" the profession.
_AFTER_MR = frozenset("imaging angiography angiogram venography scan scans scanning spectroscopy perfusion image images severity grade surgery repair doctor google".split())


def _ordinary(word: str) -> bool:
    """A word of the language or of medicine, so no sign of a name by itself."""
    low = word.lower()
    return low in NOT_A_NAME or low in spelling.english_words() or low in spelling.german_words() or low in spelling.medicine_words()


def _strange(word: str) -> bool:
    """In no list, and in lower case not one typing error from an English word either ("diabetc")."""
    return bool(word) and not _ordinary(word) and (_capital(word) or spelling.one_error_from(word.lower()).isdisjoint(spelling.english_words()))


def _capital(word: str) -> bool:
    """Written as a name is: "Anna", "Mary-Ann", "O'Rourke"; not "TIA", "ACE-Hemmer" or "I've"."""
    return bool(word) and all(p[:1].isupper() and (p[1:].islower() or len(p) == 1) for p in re.split(r"[-'’]", word)) and len(word) > 2


def _medical(word: str) -> bool:
    return word.lower() in NOT_A_NAME or word.lower() in spelling.medicine_words()


def _plain(word: str) -> bool:
    """May be a name: neither a small word nor medicine, nor "taking", "slowly", "dad's" or "I've"."""
    return bool(word) and word.lower() not in _SMALL_WORDS and not _medical(word) and not re.search(r"(?:ing|ly|['’](?:s|ve|m|d|ll|t))$", word, re.IGNORECASE)


def _names(match: re.Match[str]) -> bool:
    first, second, third = match["first"], match["second"] or "", (match["third"] or "").lower()
    if not _plain(first) or second.lower() in _AFTER_AN_EPONYM:
        return False
    given = first.lower() in GIVEN_NAMES - _ALSO_WORDS or first.lower() in GIVEN_NAMES and _capital(first)
    then = second.lower() in _THEN
    two = _plain(second) and (_strange(first) or _strange(second))
    capitals = two and _capital(first) and _capital(second)
    if match["close"] and not re.search(r"[,(]\s*$", match.string[match.start():match.start("first")]):
        third = ""  # "my dad, <first last>, had ..." closes what it opened; "my mum forgetts things, is it ..." does not
    if match["called"]:
        return True
    if match["title"]:
        return first.lower() not in _AFTER_MR and (then or _strange(first))
    if match["unsure"]:
        return _strange(first) and then
    if match["anrede"]:
        return _capital(first) and _strange(first)
    if match["german"] or match["german_self"]:  # ("im" is "I'm" and German for "in the"; German nouns have capitals)
        return given or capitals and not match["end"]
    if match["patient"]:
        return given or capitals or two and third in _THEN
    if match["relative"]:
        return given or then or capitals or _capital(first) and _strange(first) or two and third in _THEN
    return given or capitals or two and not match["end"] or _strange(first) and (_capital(first) or bool(match["end"]) or second.lower() == "and")


def introduces_a_person(query: str) -> bool:
    """Whether *query*, after the input boundary, still introduces a person by name."""
    if _NAME_IS.search(query):
        return True
    # Every start is tried: "This is my mother <First>" holds two openings.
    return any((match := _MAY_NAME.match(query, start.start())) and _names(match) for start in re.finditer(r"\b\w", query))
