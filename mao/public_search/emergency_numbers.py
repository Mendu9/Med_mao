"""Emergency numbers, from a fixed list with an official source for each (safety fix 2, item 3, 2026-12-24).

`reply(question)` answers a question that asks for an emergency number, and nothing else: with the numbers of the
countries it names, or with the usual emergency line and a question which country is meant. A plain word rule: no model,
no network, no logging. A country that is not on the list is said to be missing, never guessed.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

from mao.safety.emergency_german import is_german


@dataclass(frozen=True)
class Place:
    english: str
    german: str
    sources: tuple[str, ...]
    checked: str
    #: The page refuses automated reading: what it says was read in a search engine's results for it.
    in_results: bool = False


PLACES = {
    "Germany": Place(
        "**Germany**\n- **112**: ambulance and fire brigade\n- **110**: police\n- **116117**: a doctor on call, when it "
        "cannot wait until the practice opens and life is not in danger. If life is in danger, always call 112",
        "**Deutschland**\n- **112**: Rettungsdienst und Feuerwehr\n- **110**: Polizei\n- **116117**: ärztlicher "
        "Bereitschaftsdienst, wenn Sie nicht bis zur nächsten Sprechstunde warten können und keine Lebensgefahr besteht. "
        "Bei Lebensgefahr immer die 112 anrufen",
        ("https://im.baden-wuerttemberg.de/de/sicherheit/wichtige-rufnummern-fuer-den-notfall",
         "https://www.116117.de/de/aerztlicher-bereitschaftsdienst.php"), "2026-12-24"),
    "Austria": Place(
        "**Austria**\n- **144**: ambulance\n- **122**: fire brigade\n- **133**: police\n- **112**: the European emergency number",
        "**Österreich**\n- **144**: Rettung\n- **122**: Feuerwehr\n- **133**: Polizei\n- **112**: Euronotruf",
        ("https://www.gesundheit.gv.at/service/notruf/notrufnummern.html",), "2026-12-24"),
    "Switzerland": Place(
        "**Switzerland**\n- **144**: ambulance\n- **118**: fire brigade\n- **117**: police\n- **112**: the general emergency number",
        "**Schweiz**\n- **144**: Ambulanz\n- **118**: Feuerwehr\n- **117**: Polizei\n- **112**: die allgemeine Notrufnummer",
        ("https://www.ch.ch/de/sicherheit-und-recht/gefahren-und-notfalle/",
         "https://www.bakom.admin.ch/de/weitere-nummern-kostenpflichtig-oder-gratis"), "2026-12-24"),
    "EU": Place(
        "**Every country of the European Union** (Austria, Belgium, Bulgaria, Croatia, Cyprus, Czechia, Denmark, Estonia, "
        "Finland, France, Germany, Greece, Hungary, Ireland, Italy, Latvia, Lithuania, Luxembourg, Malta, the Netherlands, "
        "Poland, Portugal, Romania, Slovakia, Slovenia, Spain, Sweden)\n- **112**: the emergency number, free of charge",
        "**Alle Länder der Europäischen Union** (Belgien, Bulgarien, Dänemark, Deutschland, Estland, Finnland, Frankreich, "
        "Griechenland, Irland, Italien, Kroatien, Lettland, Litauen, Luxemburg, Malta, Niederlande, Österreich, Polen, "
        "Portugal, Rumänien, Schweden, Slowakei, Slowenien, Spanien, Tschechien, Ungarn, Zypern)\n- **112**: die "
        "Notrufnummer, kostenlos",
        ("https://digital-strategy.ec.europa.eu/en/policies/112",), "2026-12-24"),
    "UK": Place(
        "**United Kingdom**\n- **999**: ambulance, police and fire brigade (112 works too)",
        "**Großbritannien und Nordirland (Vereinigtes Königreich)**\n- **999**: Rettungsdienst, Polizei und Feuerwehr (die 112 geht auch)",
        ("https://www.gov.uk/call-charges",
         "https://www.gov.uk/guidance/get-urgent-help-and-report-a-crime-homes-for-ukraine"), "2026-12-24"),
    "US": Place(
        "**United States**\n- **911**: ambulance, police and fire brigade",
        "**USA**\n- **911**: Rettungsdienst, Polizei und Feuerwehr",
        ("https://www.fcc.gov/general/9-1-1-and-e9-1-1-services",), "2026-12-24", in_results=True),
    "Canada": Place(
        "**Canada**\n- **911**: ambulance, police and fire brigade",
        "**Kanada**\n- **911**: Rettungsdienst, Polizei und Feuerwehr",
        ("https://parks.canada.ca/voyage-travel/securite-safety/urgence-emergency",), "2026-12-24", in_results=True),
}
_USUAL = ("If someone may be having a stroke or another emergency, call your local emergency number now (112, 911 or 999).",
          "Wenn es ein Notfall sein könnte, rufen Sie jetzt an: 112 in Deutschland und allen anderen Ländern der Europäischen "
          "Union, 144 oder 112 in der Schweiz, 999 in Großbritannien und Nordirland, 911 in den USA und Kanada.")
_WHICH = ("Which country do you mean? This demo has the numbers for Germany, the other countries of the European Union, "
          "Switzerland, the United Kingdom, the United States and Canada. Ask again and name the country.",
          "In welchem Land sind Sie? Nennen Sie das Land, dann zeigt Ihnen diese Demo die Nummern. Andere Länder als diese "
          "kennt sie nicht.")
_ELSEWHERE_NOW = (_USUAL[0], "Wenn es ein Notfall sein könnte, rufen Sie jetzt die Notrufnummer des Landes an, in dem Sie sind.")
_MISSING = ("The country you name is not on this demo's list, so it cannot tell you the number there. It has the numbers for "
            "Germany, the other countries of the European Union, Switzerland, the United Kingdom, the United States and Canada.",
            "Das genannte Land steht nicht auf der Liste dieser Demo. Deshalb kann die Demo Ihnen die Nummer dort nicht nennen. "
            "Sie kennt die Nummern für Deutschland, die anderen Länder der Europäischen Union, die Schweiz, Großbritannien und "
            "Nordirland, die USA und Kanada.")
_NOW = ("If someone is in danger, call now. Do not wait for this app.",
        "Wenn jemand in Gefahr ist, rufen Sie jetzt an. Warten Sie nicht auf diese App.")


def _source(place: Place, german: bool) -> str:
    day = "{2}.{1}.{0}".format(*place.checked.split("-")) if german else place.checked
    links = ", ".join(f"[{urlsplit(url).netloc.removeprefix('www.')}]({url})" for url in place.sources)  # (S9: named links)
    if german:
        where = "in Suchergebnissen gelesen am" if place.in_results else "gelesen am"
        return f"{'Quellen' if len(place.sources) > 1 else 'Quelle'}, {where} {day}: {links}"
    where = "read in search results on" if place.in_results else "read on"
    return f"{'Sources' if len(place.sources) > 1 else 'Source'}, {where} {day}: {links}"


# --- which country ---------------------------------------------------------------------------------------------------

#: Names as typed, without accents: English, native and German, and the adjective.
_NAMES = {
    "Germany": "germany german deutschland deutsche deutschen deutscher alemania allemagne germania almanya niemcy duitsland",
    "UK": "uk britain england scotland wales gb grossbritannien schottland",
    "US": "usa america american amerika alabama alaska arizona arkansas california kalifornien colorado connecticut delaware florida "
          "hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts michigan minnesota mississippi "
          "missouri montana nebraska nevada ohio oklahoma oregon pennsylvania tennessee texas utah vermont virginia wisconsin wyoming",
    "Canada": "canada canadian kanada ontario quebec alberta manitoba saskatchewan",
    "Austria": "austria osterreich oesterreich austrian osterreichische oesterreichische",
    "Switzerland": "switzerland swiss schweiz schweizer suisse svizzera",
    "EU": "eu belgium belgie belgique belgien bulgaria bulgarien croatia "
          "hrvatska kroatien cyprus zypern czechia czech cesko tschechien denmark danmark danemark daenemark "
          "estonia estland finland suomi finnland france french frankreich greece hellas griechenland hungary "
          "magyarorszag ungarn ireland irish irland eire italy italian italia italien latvia lettland "
          "lithuania litauen luxembourg luxemburg malta netherlands nederland niederlande holland dutch poland polish polska "
          "polen portugal portuguese romania rumanien rumaenien slovakia slowakei slovenia slowenien spain spanish "
          "espana spanien sweden swedish sverige schweden europe european europa",
}
#: Large cities, read only when no country or state is named ("Paris, Texas").
_CITIES = {
    "Germany": "berlin hamburg munich munchen muenchen cologne koln koeln frankfurt stuttgart dusseldorf duesseldorf leipzig dresden "
               "hannover hanover nuremberg nurnberg nuernberg bremen dortmund heidelberg bonn",
    "UK": "london manchester birmingham glasgow edinburgh liverpool leeds bristol cardiff belfast",
    "US": "boston chicago houston miami seattle washington philadelphia dallas atlanta",
    "Canada": "toronto montreal vancouver ottawa calgary",
    "Austria": "vienna wien salzburg innsbruck graz linz",
    "Switzerland": "zurich zuerich geneva genf basel bern lausanne",
    "EU": "brussels prague copenhagen paris athens budapest dublin rome milan amsterdam warsaw lisbon madrid barcelona "
          "stockholm",
}
#: Countries that are known and not on the list, so that a similar name is not taken for one that is.
_ELSEWHERE = set(
    "australia australian australien iceland island norway norwegen norge turkey "
    "turkei tuerkei turkiye istanbul russia russland ukraine belarus moldova serbia serbien bosnia albania albanien macedonia "
    "montenegro kosovo georgia armenia azerbaijan israel palestine lebanon syria syrien iraq irak iran jordan egypt agypten "
    "aegypten morocco marokko algeria algerien tunisia tunesien libya sudan ethiopia kenya kenia nigeria niger ghana uganda "
    "tanzania tansania zambia zimbabwe namibia botswana mozambique angola cameroon senegal somalia rwanda africa india indian "
    "indien delhi mumbai pakistan bangladesh nepal bhutan china chinese japan japanese tokyo korea taiwan vietnam thailand "
    "malaysia singapore singapur indonesia indonesien philippines philippinen cambodia laos myanmar mongolia kazakhstan "
    "uzbekistan afghanistan dubai emirates qatar kuwait bahrain oman yemen mexico mexiko brazil brasil brasilien argentina "
    "argentinien chile peru colombia kolumbien venezuela ecuador bolivia paraguay uruguay cuba kuba jamaica haiti panama "
    "guatemala honduras nicaragua asia asien zealand neuseeland monaco andorra liechtenstein".split())
_BY_NAME = {name: place for place, names in _NAMES.items() for name in names.split()}
_BY_CITY = {name: place for place, names in _CITIES.items() for name in names.split()}
#: A language to answer in is not a country ("please answer in German").
_LANGUAGE = re.compile(r"\b(?:in|auf|speak|answer|say it) (?:english|german|french|spanish|italian|polish|dutch|portuguese|swedish)\b")
_PHRASES = (  # read, and taken out, before single words
    (re.compile(r"\b(?:northern ireland|nordirland|united kingdom|great britain|vereinigtes? konigreich)\b"), "UK"),
    (re.compile(r"\benglish (?=emergency|ambulance|police|fire)"), "UK"),
    (re.compile(r"\b(?:south|latin|central) america\b"), ""),
    (re.compile(r"\b(?:new england|new jersey|new mexico|new hampshire|north carolina|south carolina|north dakota|south dakota)\b|\b(?:united states|vereinigten? staaten|new york|los angeles|san francisco)\b|\bu\.s\.(?:a\.?)?|"
                r"\b(?:in|for|of) the us\b"), "US"),
    (re.compile(r"\b(?:european union|europaischen? union)\b"), "EU"),
    (re.compile(r"\b(?:south africa|sudafrika|suedafrika|sri lanka|saudi arabia|saudi arabien|hong kong|new zealand|costa rica|"
                r"new south wales|south korea|north korea)\b"), ""),
)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("ß", "ss"))
    return "".join(c for c in text if not unicodedata.combining(c))


def _misspelt(word: str) -> str | None:
    """The place a misspelt country names, "" for one that is not listed or unclear, None for no country."""
    from mao.public_search import spelling
    from mao.safety.emergency import _close

    if not 5 <= len(word) <= 16 or spelling._known(word):  # ("cardiac" is no Cardiff, "hungry" no Hungary)
        return None
    for limit in (1, 2) if len(word) >= 7 else (1,):
        near = {_BY_NAME.get(name, "") for name in (*_BY_NAME, *_ELSEWHERE)
                if len(name) >= 6 and name[0] == word[0] and _close(word, name, limit)}
        if near:
            return near.pop() if len(near) == 1 else ""
    return None


#: No more unknown words than this are compared with the countries.
_MOST = 40


def _places(text: str, misspelt: bool = True) -> tuple[list[str], bool]:
    """The listed places *text* names, in the order of the list, and whether it names a country that is not on it."""
    plain = _plain(text)
    found: set[str] = {"US"} if re.search(r"\bUS\b", plain) and plain != plain.upper() else set()
    plain = _LANGUAGE.sub(" ", plain.lower())
    for pattern, place in _PHRASES:
        if pattern.search(plain):
            found.add(place)
            plain = pattern.sub(" ", plain)
    words = list(dict.fromkeys(re.findall(r"[a-z]+", plain)))
    found |= {_BY_NAME[w] for w in words if w in _BY_NAME} | {"" for w in words if w in _ELSEWHERE}
    if not found:
        found = {_BY_CITY[w] for w in words if w in _BY_CITY}
    if not found and misspelt:
        found = {place for w in words[:_MOST] if (place := _misspelt(w)) is not None}
    return [name for name in PLACES if name in found], "" in found


# --- whether a number is asked for ----------------------------------------------------------------------------------

_SERVICE = (r"(?:emergenc(?:y|ies)|ambulances?|police|fire(?:\s?(?:brigade|department|service|fighters?))?|firefighters?|paramedics?|"
            r"rescue|doctor on call|on[- ]call doctor|out[- ]of[- ]hours doctor|notruf|notfall|notarzt|rettungsdienst|rettungswagen|"
            r"krankenwagen|feuerwehr|polizei|notdienst|bereitschaftsdienst|ambulanz|rettung)")
_EVENT = r"(?:strokes?|heart attacks?|accidents?|schlaganfall|herzinfarkt|unfall|herzstillstand|seizures?)"
_CODE = r"(?:112|110|116\s?117|911|999)"
_CALL = r"(?:call|dial|ring|phone|reach|contact|get)"
_NUMBER = r"(?:(?:tele)?(?:phone|fon) ?(?:number|nummer)|numbers?|nummern?|hotline|telefon|rufnummer)"
_ASKS = re.compile("|".join((
    rf"\b{_SERVICE}(?: (?:medical|services?|phone|telephone|contact|call|line)){{0,2}} {_NUMBER}\b",
    r"\bnotruf(?:telefon)?nummern?\b",
    rf"\b{_NUMBER}(?! of (?!the |an? ))(?: (?!needed)[\w']+){{0,7}} {_SERVICE}\b",
    rf"\bhow (?:do|can|to|should|would)(?: (?:i|you|we|one|people|someone))? {_CALL}(?: \w+){{0,2}} {_SERVICE}\b",
    rf"\b(?:who|where|(?:what|which)(?: \w+)? number(?! of))(?: \w+){{0,5}} (?:call|dial|ring|phone)(?: \w+){{0,4}} (?:{_SERVICE}|{_EVENT})\b",
    rf"\bwhat (?:do|should|can|must) (?:i|we)(?: \w+){{0,2}} (?:call|dial|ring|phone)(?: \w+){{0,4}} {_SERVICE}\b",
    rf"\b(?:wie|wen|wo|was)(?: \w+){{0,2}} (?:rufe?|erreiche?|wahle?)(?: \w+){{0,5}} {_SERVICE}\b",
    rf"\bnummer(?: \w+){{0,3}} (?:rufe?|wahle?|gilt|ist)(?: \w+){{0,4}} {_SERVICE}\b",
    rf"\b(?:welche|was fur eine) \w*nummer(?: \w+){{0,8}} (?:rufe?n?|anrufen|wahlen?)\b",
    rf"\b(?:does|do|will|is|geht|gilt|funktioniert)(?: die| the)? {_CODE}(?: \w+){{0,3}} (?:work|valid|free|number|in)\b",
    rf"\b(?:can|could|should|do|kann|soll|muss) (?:i|you|we|one|ich|man|wir)(?: \w+){{0,4}} (?:(?:call|dial|ring) {_CODE}|"
    rf"{_CODE} (?:anrufen|wahlen|rufen))\b",
    rf"\b{_CODE} (?:or|oder|vs|versus|and|und) {_CODE}\b",
    rf"\b(?:what is|what's|whats|was ist|what number is|when (?:do|should) (?:i|you|we) (?:call|dial)|wofur ist)(?: (?:die|the|number))?"
    rf" {_CODE}(?= *(?:$|in\b|for\b|used\b))")))
#: "What number do I call in Austria?": only with a country, or with nothing, after it.
_WHAT_NUMBER = re.compile(r"\b(?:what|which) number (?:(?:do|should|can|must) (?:i|we|you|people)|to) (?:call|dial|ring|phone)(?: (?:in|from) (.+))?$")
#: "Notruf Deutschland", "police germany": a service and a country, and hardly anything else.
_BARE = re.compile(rf"\b{_SERVICE}\b")
_LITTLE = frozenset("in im the der die den for fur and und of services service please bitte".split())
#: What makes it a question about research or a reading, not about whom to call.
_RESEARCH = re.compile(
    r"\b(?:stud(?:y|ies|ien?)|trials?|research|forschung|outcomes?|survival|survive|mortality|improves?|reduces?|effects?|delays?|"
    r"admissions?|blood pressure|blutdruck|systolic|heart rate|puls|pulse|mmhg|bpm|mg|how many|wie viele|percent|prozent|recogni[sz]e)\b")


_SPELLED = ("emergency", "ambulance", "police", "number", "notrufnummer", "krankenwagen", "polizei", "feuerwehr", "nummer",
            "rettungsdienst", "notruf", "brigade")
_WELL_SPELT = frozenset("numbers lumber member polices emergence emergent notrufe ambulant ambulante nummern polizeit".split())


def _spell(word: str) -> str:
    from mao.safety.emergency import _close

    if not 5 <= len(word) <= 16 or word in _SPELLED or word in _WELL_SPELT:
        return word
    return next((right for right in _SPELLED if right[0] == word[0] and _close(word, right, 2 if len(right) > 8 else 1)), word)


def asks(text: str) -> bool:
    """Whether one sentence asks for an emergency number."""
    plain = " ".join(_spell(word) for word in re.sub(r"[^\w' ]+", " ", _plain(text).lower()).split())
    if _RESEARCH.search(plain):
        return False
    if _ASKS.search(plain):
        return True
    if called := _WHAT_NUMBER.search(plain):
        return called.group(1) is None or _places(called.group(1)) != ([], False)
    rest = [word for word in re.sub(_NUMBER, " ", _BARE.sub(" ", plain)).split() if word not in _LITTLE]
    return bool(_BARE.search(plain)) and 0 < len(rest) <= 2 and _places(" ".join(rest)) != ([], False) and (
        len(rest) == 1 or _places(rest[0]) != ([], False) != _places(rest[1]))


def reply(question: str) -> str | None:
    """The numbers *question* asks for, or None when it asks for none."""
    asking = [part for part in re.split(r"[?!\n]|\.(?=\s|$)", question) if asks(part)]
    if not asking:
        return None
    sentence = " ".join(asking)
    places, elsewhere = _places(sentence)
    if not places and not elsewhere:
        places, elsewhere = _places(question, misspelt=False)
    if not places and not elsewhere and re.search(r"\b116\s?117\b", sentence):
        places = ["Germany"]
    language = int(is_german(question) or (is_german(sentence)))
    if not places:
        first, then = (_ELSEWHERE_NOW, _MISSING) if elsewhere else (_USUAL, _WHICH)
        return f"{first[language]}\n\n{then[language]}"
    # S9: the number asked for comes first, then the line to call now, then the sources.
    named = [PLACES[name] for name in places]
    lines = [place.german if language else place.english for place in named]
    lines += [_NOW[language], *(_source(place, bool(language)) for place in named)]
    if elsewhere:
        lines.append(_MISSING[language])
    return "\n\n".join(lines)


def leads(text: str) -> bool:
    """Whether *text* is a reply that starts with the numbers asked for."""
    return text.startswith(tuple(said for place in PLACES.values() for said in (place.english, place.german)))


def with_notice(text: str, notice: str) -> str:
    """*text*, which starts with the numbers asked for, with *notice* directly below them (S9)."""
    parts = text.split("\n\n")
    numbers = next((i for i, part in enumerate(parts) if not leads(part)), len(parts))
    return "\n\n".join([*parts[:numbers], notice, *parts[numbers:]])
