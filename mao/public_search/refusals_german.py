"""The dosing and personal-medicine refusals for questions asked in German (safety fix 2, item 2, 2026-12-24).

The same two rules as `rules.personal_dosing` and `rules.personal_medicine`, over German words: a question about how much
of a medicine to take or whether to stop, change or make up one, and a question that names a medicine and someone the
asker means. A plain word rule that can be wrong either way: no model, no network, no logging. Words are folded as in
`mao.safety.emergency_german`, so "Blutverdünner", "blutverduenner" and "Blutverduner" read the same.
"""
from __future__ import annotations

import re

from mao.safety.emergency_german import _any, _words, is_german

_SPECIFIC = _any(r"blutverdünner\w*|blutdrucksenker\w*|cholesterinsenker\w*|gerinnungshemmer\w*|ass|statine?n?|betablocker\w*|"
                 r"acetylsalicylsäure|novalgin|tilidin|cortison|kortison|schlafmittel\w*|schmerzmittel\w*|antidepressiv\w*|"
                 r"entwässerungstablette\w*|wassertablette\w*|ace hemmer\w*|sartane?n?|triptane?n?|opiate?n?|tavor|valium|nitrospray\w*")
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
    rf"(?:wie oft|wie lange|wann)(?: \w+){{0,3}} (?:{_WHO})(?: \w+){{0,8}} (?:{_TAKE})",
    r"(?:höchst|maximal|tages|einzel|start)dosis", r"(?:richtige|maximale|höchste|normale|empfohlene|sichere)\w? (?:dosis|dosierung|menge)")
#: "Which dose": refused unless a study is asked about.
_WHICH_DOSE = _any(r"(?:welche|wie hoch|was ist die)(?: \w+){0,4} (?:dosis|dosierung)")
_STUDIED = _any(r"studien?|untersucht\w*|getestet\w*|geprüft\w*|verglichen\w*|forschung")
#: What someone did or wants to do with their own medicine.
_CHANGE = _any(rf"{_TAKE}|vergessen|vergisst|doppelt\w*|(?:zwei|drei)mal|abgesetzt|weggelassen|halbiert|zu (?:viel|viele|wenig|hoch|niedrig|stark)|reicht|"
               r"versehentlich|aus ?versehen|nicht vertragen|vertrage|verträgt|alternative")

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
