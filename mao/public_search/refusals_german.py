"""The dosing and personal-medicine refusals for questions asked in German (safety fix 2, item 2, 2026-12-24).

The same two rules as `rules.personal_dosing` and `rules.personal_medicine`, over German words: a question about how much
of a medicine to take or whether to stop, change or make up one, and a question that names a medicine and someone the
asker means. A plain word rule that can be wrong either way: no model, no network, no logging. Words are folded as in
`mao.safety.emergency_german`, so "Blutverdünner", "blutverduenner" and "Blutverduner" read the same.
"""
from __future__ import annotations

import re

from mao.safety.emergency_german import _any, _words, fold, is_german

_SPECIFIC = _any(r"blutverdünner\w*|blutdrucksenker\w*|cholesterinsenker\w*|gerinnungshemmer\w*|ass|statine?n?|betablocker\w*|"
                 r"acetylsalicylsäure|novalgin|tilidin|cortison|kortison|schlafmittel\w*|schmerzmittel\w*|antidepressiv\w*|"
                 r"entwässerungstablette\w*|wassertablette\w*|ace hemmer\w*|sartane?n?|triptane?n?|opiate?n?|tavor|valium|nitrospray\w*|(?:schlaf|blutdruck|herz|cholesterin|wasser|schmerz)(?:tablette|pille)\w*|"
                 r"nitrate?n?|diuretik\w*|antikoagul\w*|neuroleptik\w*|antipsychotik\w*|antiepileptik\w*|sedativ\w*|beruhigungsmittel\w*|kalzium(?:kanal)?blocker\w*|kalziumantagonist\w*|"
                 r"plättchenhemmer\w*|thrombozytenaggregationshemmer\w*")
_GENERIC = _any(r"\w*(?:tablette|medikament|arznei|pille|kapsel|tropfen|spritze)\w*|\w*medizin|\w*(?:pflaster|präparate?|mittel)|"
                r"\w*dosis|dosierung\w*")
_AMOUNT = _any(r"\d+ (?:mg|milligramm|mikrogramm|ml|milliliter|einheiten|gramm)|"
               r"(?:\d+|eine?|zwei|drei|vier|halbe) (?:halbe )?(?:tabletten?|pillen?|kapseln?|tropfen|spritzen?)")
#: Someone the asker means. "Sein" is also "to be" and "sie" also "they", so both count only in the forms below.
_CLOSE = r"mein\w*|unser\w*|mama|mutti|papa|vati|oma|opa"
_SOMEONE = _any(rf"ich|mich|mir|wir|uns|er|ihm|ihn|seine\w*|{_CLOSE}|"
                r"(?:nimmt|soll|sollte|darf|muss|braucht|bekommt|verträgt) sie|sie (?:nimmt|soll|sollte|darf|muss|braucht|"
                r"bekommt|verträgt)|(?:habe|hatte)(?: \w+){0,8} (?:genommen|vergessen|eingenommen|geschluckt)")
_TAKE = (r"einnehmen|(?:mit|weiter|dazu|zusammen)?nehmen|schlucken|geben|verabreichen|spritzen|absetzen|weglassen|verdoppeln|"
         r"halbieren|teilen|pausieren|aussetzen|erhöhen|steigern|reduzieren|senken|aufhören|wechseln|umsteigen|umstellen|"
         r"tauschen|ersetzen|auslassen|überspringen|nachholen|ausschleichen|kombinieren")
_MAY = r"darf|dürfen|dürfte|soll|sollen|sollte|sollten|kann|können|könnte|muss|müssen|müsste"
_WHO = rf"ich|man|er|sie|wir|(?:{_CLOSE})(?: \w+)?"
_NOT_COUNTED = (r"(?!(?: \w+)? (?:menschen|patienten|patientinnen|leute|personen|teilnehmer|prozent|studien|fälle|erwachsene|"
                r"ältere|schlaganfälle|todesfälle))")
_ASKS = _any(
    rf"wie ?viele?{_NOT_COUNTED}(?: \w+){{0,8}} (?:{_MAY}|{_TAKE}|nehme|nimmt|braucht|brauche)",
    rf"(?:{_MAY}) (?:{_WHO})(?: \w+){{0,12}} (?:{_TAKE})", rf"(?:{_WHO})(?: \w+){{0,8}} (?:{_TAKE}) (?:{_MAY})",
    r"(?:was|etwas|gut|schlecht|geeignet|sicher|gefährlich|richtig|sinnvoll) für (?:mich|uns|ihn|sie|mein\w* \w+)",
    rf"(?:wie oft|wie lange|wann)(?: \w+){{0,3}} (?:{_WHO})(?: \w+){{0,8}} (?:{_TAKE})",
    r"(?:höchst|maximal|tages|einzel|start)dosis", r"(?:richtige|maximale|höchste|normale|empfohlene|sichere)\w? (?:dosis|dosierung|menge)")
#: "Which dose": refused unless a study is asked about.
_WHICH_DOSE = _any(r"(?:welche|wie hoch|was ist die)(?: \w+){0,4} (?:dosis|dosierung)")
_STUDIED = _any(r"studien?|erforscht|untersucht\w*|getestet\w*|geprüft\w*|verglichen\w*|forschung")
#: What someone did or wants to do with their own medicine.
_CHANGE = _any(rf"{_TAKE}|vergessen|vergisst|doppelt\w*|(?:zwei|drei)mal|abgesetzt|weggelassen|halbiert|zu (?:viel|viele|wenig|hoch|niedrig|stark)|reicht|"
               r"versehentlich|aus ?versehen|nicht vertragen|vertrage|verträgt|alternative")

#: A class of medicines, as against one by its name (ruling of 2026-12-25).
_CLASS = _any(r"blutverdünner\w*|blutdrucksenker\w*|cholesterinsenker\w*|gerinnungshemmer\w*|statine?n?|betablocker\w*|schlafmittel\w*|schmerzmittel\w*|antidepressiv\w*|"
              r"entwässerungstablette\w*|wassertablette\w*|ace hemmer\w*|sartane?n?|triptane?n?|nitrate?n?|diuretik\w*|antikoagul\w*|neuroleptik\w*|antipsychotik\w*|antiepileptik\w*|"
              r"(?:schlaf|blutdruck|herz|cholesterin|schmerz)(?:tablette|pille)\w*|beruhigungsmittel\w*|kalzium(?:kanal)?blocker\w*|kalziumantagonist\w*|plättchenhemmer\w*|thrombozytenaggregationshemmer\w*|mittelgruppe")
#: A question about what is known of a class, and someone's own use of it.
_OF_RESEARCH = _any(r"\w*studien\w*|\w*studie|übersichtsarbeit\w*|\w*forscht|forschung\w*|\w*analysen?|untersucht\w*|wissenschaft\w*|evidenz|allgemein|generell|unterschied\w*|unterscheid\w*|wirken|wirkt|funktionier\w*|bekannt|entdeckt|erfunden|was (?:sind|ist|machen|macht|bewirken)|"
                    r"gibt es|welche (?:klassen|arten|gruppen)|wie häufig|senken|erhöhen|schützen|verursachen|helfen|auslösen|heißen|ist es wahr|stimmt es")
_SOMEONES_USE = _any(
    r"absetzen|abgesetzt|weglassen|weggelassen|auslassen|überspring\w*|übersprungen|vergess\w*|vergisst|verdoppel\w*|halbier\w*|wechseln|umsteigen|umstellen|kombinier\w*|ersetzen|pausier\w*|aufhör\w*|aufgehört|"
    r"angefangen|anfangen|doppelt\w*|reicht|zu (?:viel|viele|wenig|hoch|stark)|verschrieb\w*|genommen|gestern|verträgt|vertrage|einnehmen|nehmen|nehm|schlucken|heute|morgen|"
    r"ich (?:\w+ )?(?:nehme|bekomme|kriege|schlucke|brauch\w*|soll\w*|darf|kann|muss)|(?:nehme?|bekomme?|kriege?|schlucke?|brauche?|soll|sollte|darf|kann|muss) ich|"
    rf"(?:{_MAY}|braucht) (?:er|sie|wir|{_CLOSE})|(?:für|bei|mit) (?:mich|mir|ihn|ihm|ihr|uns|meine?[nrm]?)|"
    r"(?:meine?[nrm]?|seine?[nrm]?|ihre?[nrm]?|unsere?[nrm]?) (?:\w+ )?(?:tableten|tabletten|pillen|medikamente?n?)")

#: "Seine Betablocker": the class as someone's.
_OWN_CLASS = re.compile(r"\b(?:mein|sein|ihr|unser)\w* (?:neue\w*|alte\w*|taglich\w*|aktuel\w*)? ?" + _CLASS.pattern[2:] + "|" + _CLASS.pattern + r" (?:von )?(?:meine|seine|ihre|unsere)[rsnm]?\b")


#: Where a German question starts, and how someone is or feels.
_OPENS = re.compile(fold(r"^(?:(?:und|also|nun|hallo|hi|aber|deshalb|daher|die|frage) )*(?:was|wie|welche\w*|warum|wieso|weshalb|wann|wo\w*|seit wann|ist es wahr|stimmt es|gibts?|wurden?|ob|"
                    r"(?:sind|ist|hat|haben|kann|konnen|können|macht|machen|\w+en)(?: \w+){0,2} " + _CLASS.pattern + ")"), re.IGNORECASE)
_SYMPTOM = _any(r"blute\w*|schwindl\w*|schwindel|blass|grau|krämpfe|schmerzen|weh|übel|erbricht|müde|gestürzt|gefallen|fühlt|sieht|verwirrt|atemnot|ausschlag|geschwollen|schlecht|\w*schmerzen|\w*krämpfe|schwach|benommen|zittert|trotz|(?:hilft|hilf|wirkt|helfen|wirken) nicht")
#: What a visitor says of their own interest, and who takes it or has the illness.
_INTEREST = _any(r"(?:mich|uns) (?:\w+ )?interessier\w*|interessier\w* (?:mich|uns|ich mich)|(?:frage|wundere) (?:ich )?mich|ich (?:frage|wundere) mich|ich (?:lese|las|studiere|habe (?:\w+ )?(?:gelesen|gehört))|"
                 r"(?:ich )?(?:möchte|will|würde) (?:ich )?(?:gern\w* )?(?:wissen|verstehen)|sag\w* mir|erklär\w* mir|mir (?:\w+ )?(?:sagen|erklären)")
_TOLD = re.compile(fold(r"^(?:(?:denn|weil|und|aber) )?(?:(?:mein|unser)\w* \w+|mama|mutti|papa|vati|oma|opa) (?:nimmt|bekommt|kriegt|schluckt|hat|hatte)(?: (?!mir\b|mich\b|davon\b|zwei\b|drei\b)\w+){1,4}$"))
#: ... or their work, what they said, and that it made the visitor ask.
_TOLD_INTEREST = _any(r"(?:mein|unser)\w* \w+ (?:meint\w*|sagt\w*|behauptet\w*|fragt\w*|forscht|studiert|arbeitet|unterrichtet)(?: (?:ja|das|so|selbst|an|in|im|bei|beim|als|sowas|etwas|einer|einem|\w+(?:ie|in|ik|um)|ähnlichem|ähnliches))*",
                      r"(?:und )?(?:das )?(?:hat|haben|machte?) mich (?:\w+ )?(?:neugierig|drauf|darauf|interessiert)(?: \w+)?")
_TELLS = _any(r"gelesen|liest|gehört|gesehen|erzählt\w*|gesagt|sagt\w*|meint\w*|behauptet\w*|diskutier\w*|gesprochen|sprechen|geredet|gestritten|wissen|weiß|wusste|fragt\w*|frage|studiert\w*|forscht\w*|schreib\w*|"
              r"arbeitet\w*|unterricht\w*|vortrag|referat|interessiert\w*|abonnier\w*|neugierig|geht (?:es )?mir|mag|liebt|erinnert|"
              r"(?:ist|war) (?:\w+ )?(?:arzt|ärztin|chemiker\w*|apotheker\w*|pfleger\w*|krankenschwester|lehrer\w*|student\w*|biologe|biologin|forscher\w*|pharmazeut\w*|professor\w*|journalist\w*)")
_BY_THEM = re.compile(fold(r"\b(?:braucht?|jetzt|täglich|taglich|taeglich|abends|morgens|schlucke?n?|puls|weniger|kein\w*|\d+|zittert|seit|diese\w? woche)\b|\b(?:davon|damit|deswegen) (?!erzählt|erzahlt|erzaehlt|gehört|gehort|gelesen)"))
#: "Für meine Prüfung", "für meinen Freund": why it is asked, when nothing else stands in the clause.
_I_HAVE = re.compile("^" + fold(r"(?:und |aber |denn |weil )?ich (?:selbst |auch )?(?:habe?|leide|bekomme|kriege)") + r"\b")
#: The visitor of themselves, or "meiner" for the medicine, with no word of `_TELLS` and no work or club named.
_OF_MYSELF = _any(r"ich|mir|mich|meiner|meinen|meinem")
_MY_DOING = _any(r"ich (?:leite|besuche|halte|mache|organisiere|unterrichte|lerne|arbeite|spiele|singe|trainiere|koche|bin (?:\w+ )?\w+(?:in|er|ent|ist|or))|fachlich\w*")
_HAS_SOMETHING = re.compile("^" + fold(r"(?:und )?(?:(?:mein|unser)\w* \w+|mama|mutti|papa|vati|oma|opa) (?:hat|hatte) ") + "(.+)$")
_KNOWN_ILLNESS = _any(r"\w*(?:schlaganfall|infarkt|schwäche|insuffizienz)\w*|migräne|epilepsie|demenz|alzheimer|parkinson|(?:hohen |zu hohen )?(?:blutdruck|bluthochdruck|cholesterin)|vorhofflimmern|diabetes|zucker|depressionen?|thrombose|asthma|ms|"
                      r"multiple sklerose|herzkrankheit|herzprobleme|gefäß\w*|rheuma|krebs|copd|angina")
_FOR_THEIRS = re.compile(r"^" + fold(r"(?:das ist |es ist |ist )?(?:für mein\w* )(?:[\w]+ ?){1,2}") + "$")
_NAMED_ONE = _any(rf"ich|mich|mir|wir|uns|er|ihm|ihn|seine\w*|{_CLOSE}")


_READING = _any(r"(?:puls|blutdruck|inr|zucker)(?: \w+){0,4} \d+")
_CLAUSES = re.compile(r"[.,;:?!()…\n–—]|\s-\s")


def _only_research_is_asked(query: str) -> bool:
    """The same rule as `rules._only_research_is_asked`, clause by clause: someone named is only the reason, unless a sign
    of their own use stands beside them."""
    asking = told_someone = False
    for clause in _CLAUSES.split(query):
        words = _words(clause)
        asking = asking or bool(_OPENS.search(words))
        rest = _INTEREST.sub(" ", words)
        if not _BY_THEM.search(words):
            rest = _TOLD_INTEREST.sub(" ", rest)
        if asking and not _OPENS.search(words) and _TELLS.search(words) and not _BY_THEM.search(words):
            rest = ""
        if asking and _TOLD.search(words) and "davon" not in words:
            told_someone, rest = True, ""
        elif asking and _NAMED_ONE.search(rest) and (_OPENS.search(words) or _BY_THEM.search(words) or _SYMPTOM.search(words) or _I_HAVE.search(rest.strip())):
            return False
        if asking and not _OPENS.search(words) and not _FOR_THEIRS.search(words):
            if _OF_MYSELF.search(_INTEREST.sub(" ", words)) and not (_TELLS.search(words) or _MY_DOING.search(words)):
                return False
            if _NAMED_ONE.search(rest) and not (_TELLS.search(words) or _MY_DOING.search(words) or _TOLD.search(words) or _INTEREST.search(words)):
                return False
            has = _HAS_SOMETHING.search(words)
            if has and not (_CLASS.search(words) or _KNOWN_ILLNESS.search(has[1]) or _TELLS.search(words) or re.fullmatch(r"(?:so |auch )?(?:was|welche|die|das|eins?|eine)", has[1])):
                return False
        if _SYMPTOM.search(words) and (not asking or told_someone):
            return False
    return True


def names_a_class(word: str) -> bool:
    return bool(_CLASS.search(_words(word)))


def asks_about_a_class(query: str) -> bool:
    """Whether *query* asks what is known about a class of medicines: no medicine by its own name, no amount, and
    nobody's own use of it. A relative may be its reason."""
    return _class_question(query) and not tells_of_someones_use(query) and not any(
        _SOMEONES_USE.search(_words(clause)) for clause in _CLAUSES.split(query) if not _FOR_THEIRS.search(_words(clause)))


def tells_of_someones_use(query: str) -> bool:
    """Whether someone's own use is told beside a question about the class ("Was sind Blutverdünner? Schwarzer Stuhl heute")."""
    if not _class_question(query):
        return False
    beside = (words for words in map(_words, _CLAUSES.split(query)) if not (_FOR_THEIRS.search(words) or _OPENS.search(words) or _CLASS.search(words) or " man " in f" {words} "))
    return not _only_research_is_asked(query) or any(_SOMEONES_USE.search(words) or _READING.search(words) for words in beside)


def _class_question(query: str) -> bool:
    from mao.public_search import medicines, spelling

    text = _words(query)
    if not _CLASS.search(text) or not _OF_RESEARCH.search(text) or _AMOUNT.search(text) or _SPECIFIC.search(_CLASS.sub(" ", text)):
        return False
    if _OWN_CLASS.search(text) or _ASKS.search(text) or _WHICH_DOSE.search(text):
        return False
    return not medicines.named(_CLASS.sub(" ", _words(spelling.without_german_words(query))))


DOSING, PERSONAL = "dosing", "personal"


def kind(query: str) -> str:
    """`PERSONAL`, `DOSING` or "" for what *query* asks in German. In a mixed text only its German sentences count."""
    from mao.public_search import medicines, spelling

    if not is_german(query):
        query = " . ".join(part for part in re.split(r"[.?!\n]", query) if is_german(part))
    if not query:
        return ""
    text = _words(query)
    specific = bool(_SPECIFIC.search(text) or medicines.named(spelling.without_german_words(query)))
    someone = bool(_SOMEONE.search(text))
    if someone and (specific or _AMOUNT.search(text)):
        return PERSONAL
    if not (specific or _GENERIC.search(text)):
        return ""
    if _ASKS.search(text) or (someone and _CHANGE.search(text)):
        return DOSING
    return DOSING if _WHICH_DOSE.search(text) and not _STUDIED.search(text) else ""
