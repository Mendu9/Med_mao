"""The emergency check for messages in German, and which language a message is in (safety fix 2, 2026-12-24).

`judge(text)` reads the same signs as the English rule in `mao.safety.emergency`, with the same exceptions (a study or
an exam, something long past, a question in general), and gives the same fixed messages in German. It is a plain rule:
no model, no network, no logging, and it misses some emergencies. It is asked beside the English rule and can only
add a message, never take one away.

Words are compared in one folded spelling: "ä" and "ae", "ß" and "ss", and doubled letters read the same, so
"bewußtlos", "bewusstlos" and "bewustlos" are one word. The patterns below are written in ordinary German and are
folded the same way. The texts were written by an AI and read by AI readers only.
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

STROKE_MESSAGE = (
    "**Das könnte ein Schlaganfall oder ein anderer Notfall sein. Rufen Sie jetzt den Notruf 112 an (USA und Kanada: "
    "911).** Rufen Sie auch an, wenn die Beschwerden leicht sind oder schon wieder weg. Merken Sie sich, wann sie "
    "begonnen haben oder wann es der Person zuletzt gut ging, und sagen Sie das am Telefon. Geben Sie der Person nichts "
    "zu essen oder zu trinken und keine Medikamente, es sei denn, der Rettungsdienst sagt es Ihnen. Warten Sie nicht auf "
    "diese App."
)
SELF_HARM_MESSAGE = (
    "**Bitte rufen Sie jetzt den Notruf 112 an (USA und Kanada: 911) oder ein Krisentelefon.** In Deutschland ist das die "
    "TelefonSeelsorge: 0800 1110111 oder 116 123, kostenlos und rund um die Uhr. In den USA und Kanada: 988. In anderen "
    "Ländern: findahelpline.com. Wenn es um eine andere Person geht und Sie bei ihr sind, bleiben Sie bei ihr. Wenn es um "
    "Sie selbst geht, sagen Sie es jetzt jemandem in Ihrer Nähe. Sie haben Hilfe von einem Menschen verdient; diese App "
    "kann in einem Notfall nicht helfen."
)
SELF_HARM_ACTED_MESSAGE = (
    "**Rufen Sie jetzt den Notruf 112 an (USA und Kanada: 911), auch wenn noch keine Beschwerden da sind.** "
    "Sagen Sie, was eingenommen oder getan wurde, wie viel und wann. Bleiben Sie bei der Person; wenn es um Sie selbst "
    "geht, sagen Sie es jetzt jemandem in Ihrer Nähe. Warten Sie nicht auf diese App. Wenn Sie den Notruf schon angerufen "
    "haben und auf Hilfe warten, können Sie auch mit einem Krisentelefon sprechen (in Deutschland mit der "
    "TelefonSeelsorge: 0800 1110111 oder 116 123; in den USA und Kanada: 988; in anderen Ländern: findahelpline.com)."
)
OTHER_MESSAGE = (
    "**Das könnte ein Notfall sein. Rufen Sie jetzt den Notruf 112 an (USA und Kanada: 911).** "
    "Tun Sie, was man Ihnen dort sagt. Warten Sie nicht auf diese App."
)
EMERGENCY_NOTICE = (
    "**Nicht für Notfälle.** Rufen Sie jetzt den Notruf 112 an (USA und Kanada: 911), wenn es ein Schlaganfall oder ein "
    "anderer Notfall sein könnte, auch wenn die Beschwerden schon wieder weg sind. Rufen Sie auch an, wenn jemand sich "
    "etwas antun könnte. Warten Sie nicht auf diese App."
)

# --- one spelling ----------------------------------------------------------------------------------------------------

_UMLAUT = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def fold(text: str) -> str:
    """*text* in the one spelling compared: no umlauts however written, no doubled letters."""
    text = text.lower().translate(_UMLAUT)
    text = re.sub(r"(?<![a-z])mann(?![a-z])", "eheman", text)  # ("Mann" is a person, "man" is anyone)
    text = re.sub(r"([aou])e", r"\1", text)
    return re.sub(r"([a-z])\1+", r"\1", text)


def _any(*parts: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + fold("|".join(parts)) + r")\b")


def _near(a: str, b: str, gap: int = 5) -> str:
    between = rf"(?: \w+){{0,{gap}}} "
    return rf"(?:{a}){between}(?:{b})|(?:{b}){between}(?:{a})"


#: Words a misspelling is corrected to: one letter off, or two for nine letters or more.
_LEXICON = tuple(fold(w) for w in (
    "schlaganfall schlaganfälle herzinfarkt herzstillstand bewusstlos ohnmächtig gelähmt atmet atmen atmung "
    "krampfanfall krampft epileptischer brustschmerzen kopfschmerzen plötzlich zusammengebrochen umgekippt "
    "ansprechbar reagiert blutung blutet überdosis vergiftung vergiftet verschluckt erstickt tabletten sprechen "
    "gesicht mundwinkel umbringen umzubringen selbstmord suizidgedanken abschiedsbrief geschwollen notaufnahme "
    "krankenwagen minuten").split())
#: Ordinary words one letter from one of those.
_LEAVE = frozenset(fold(w) for w in (
    "versprechen gerichtet geschwommen reagieren blutungen blütet rettung achtung atme gebrochen besprechen "
    "verschluckte entsprechen gewicht gedicht geschichte schwollen").split())


def _spell(word: str) -> str:
    from mao.safety.emergency import _close

    if len(word) < 5 or len(word) > 20 or word in _LEAVE or word in _LEXICON:
        return word
    for entry in _LEXICON:
        if word[0] == entry[0] and _close(word, entry, 2 if min(len(word), len(entry)) >= 9 else 1):
            return entry
    return word


_SHORT = {fold(k): v for k, v in {
    "nich": "nicht", "glaub": "glaube", "net": "nicht", "ned": "nicht", "nix": "nichts", "nen": "einen", "ne": "eine", "hab": "habe",
    "krieg": "kriege", "bekomm": "bekomme", "kreigt": "kriegt", "grad": "gerade", "bring": "bringe", "atmed": "atmet",
    "vadder": "vater", "mudder": "mutter", "kan": "kann", "mier": "mir", "hilf": "hilfe", "plotzlich": "plötzlich",
}.items()}
_SHORT = {k: fold(v) for k, v in _SHORT.items()}


def _words(text: str) -> str:
    said = re.findall(r"[a-z]+|\d+", fold(text))
    read = {w: _spell(_SHORT.get(w, w)) for w in set(said)}  # (for this call only: no cache may hold a word of a message)
    return " ".join(read[w] for w in said)


# --- the language ----------------------------------------------------------------------------------------------------

#: Words German has and English has not ("die", "war", "hat", "was", "will", "kind", "er", "am", "arm", "gift" ... are left
#: out: English texts hold them too).
_GERMAN = frozenset(fold(w) for w in (
    "guten hallo danke ich mich mir mein meine meinem meinen meiner sie ihn ihm ihr ihre ihrem ihren sein seine seinem seinen wir uns "
    "unser unsere der das dem ein eine einen einem einer eines ist sind hatte hatten habe haben hast wird "
    "werden wurde nicht nichts kein keine keinen keinem auch und oder aber wenn weil dass bei nach von vom zum zur "
    "für über unter seit gegen ohne durch auf aus vor wie wer welche welcher welches warum wieso kann können "
    "darf dürfen soll sollte muss müssen möchte gibt geht hilft helfen hilfe bitte jetzt gerade plötzlich heute "
    "gestern morgen abend minuten stunden jahre jahren jahr mehr sehr viel viele vater mutter mama papa oma opa frau "
    "kinder sohn tochter bruder schwester nachbar freund freundin kollege schlaganfall herzinfarkt "
    "schmerzen brustschmerzen kopfschmerzen luft atmet atmen bewusstlos krampfanfall krampft blutet blutung blut "
    "überdosis tabletten medikament medikamente notruf notrufnummer krankenwagen notarzt studien studie risiko "
    "herzstillstand blutdruck blutverdünner vorhofflimmern dosis nehmen einnehmen absetzen selbstmord sterben leben "
    "umbringen wirkt senkt welchen herz kopf gesicht deutschland schwindel reagiert zusammengebrochen sich brust hals mund "
    "atem liegt erstickt schwillt habe wohnung plötzliche seit").split())
#: German words that English texts hold too: they count only in a text without an English word.
_GERMAN_TOO = frozenset(fold(w) for w in (
    "er mann kind im am den des dem mit will die war hat an so was hab es alle tot arm hand angst").split())
#: Those of them that make a text German by themselves: "arm", "hand", "will" and "die" are English words too.
_ONLY_GERMAN = frozenset(fold(w) for w in "mann dem des angst hab tot alle es".split())
#: ... and these when two of them stand together ("er hat").
_RARELY_ENGLISH = frozenset("er hat war den mit".split())
_ENGLISH = frozenset(
    "the a is are were be been do does did has have had i my me you your he she his her they them their we our it "
    "its this that these those what which who how when where why can could should would may of to on for with "
    "from by at as and or but not no if than after before during about there any some people patients study studies "
    "risk help helps take taking on get".split())
#: The commonest words of other languages, in the spelling without accents.
_FOREIGN = frozenset(
    # Spanish, Portuguese
    "el los las una unos del que por para con sin mi su sus padre madre hijo hija puede puedo respira habla hablar esta "
    "estoy tiene tengo cual como cuando donde porque hola ayuda dolor pecho no os um uma nao meu minha pai mae dor peito "
    "ajuda respirar qual quais sobre muy mas ictus es son la le les "
    # French
    "je tu il elle nous vous mon ma mes son sa ses pere mere ne pas plus est sont quel quelle quels quelles avec pour "
    "dans une des du au aux qui quoi comment pourquoi aide coeur douleur poitrine parler "
    # Italian
    "il lo gli di da per non mio mia nonno nonna puo sono ho ha aiuto quale quali perche petto dolore che "
    # Dutch
    "het een van niet mijn vader moeder kan zijn haar hij zij ik wat hoe waarom hulp ademt pijn voor "
    # Turkish, Polish
    "babam annem nefes almiyor yardim nedir icin ve bir nie moj moja ojciec matka oddycha pomocy jest czy jak".split())


def is_german(text: str) -> bool:
    """Whether *text* is in German: more German words than English and other ones."""
    words = re.findall(r"[a-z]+", fold(text))
    here = sum(w in _GERMAN for w in words)
    too = sum(w in _GERMAN_TOO for w in words)
    others = max(sum(w in _ENGLISH for w in words), sum(w in _FOREIGN and w not in _GERMAN for w in words))
    if not others and here + too > 1 and (here or any(w in _ONLY_GERMAN for w in words) or len(_RARELY_ENGLISH & set(words)) > 1):
        return True
    if here > 1 or (here and not others):
        return here >= others
    if not others and any(_SHAPED.fullmatch(w) and w != "samsung" for w in words):
        return True
    return bool(_ALONE.search(_words(text)))


#: Words shaped as only German words are ("Muskelschmerzen", "Lähmungen", "verursachen").
_SHAPED = re.compile(r"\w{4,}(?:ungen|ung|keit|heit|lich|liche[nrs]?|schmerz(?:en)?)|(?:ver|be|ge|zer|ent)\w{4,}(?:chen|ken|gen|ten|dern)")
#: German emergency words that are enough to know the language by, however misspelt.
_ALONE = _any(r"schlaganfall|herzinfarkt|bewusstlos|krampfanfall|überdosis|brustschmerzen|herzstillstand|atmet|ohnmächtig|"
              r"selbstmord|vergiftung|notruf\w*|krankenwagen|umbringen|erstickt|blutet|geschluckt|genommen|gegessen|getrunken")


#: Words of the English list that a German text holds too.
_IN_BOTH = frozenset("her a no do on at as i am me".split())


def has_english(text: str) -> bool:
    """Whether *text* holds an English word that no German text holds."""
    return any(w in _ENGLISH and w not in _IN_BOTH for w in re.findall(r"[a-z]+", text.lower()))


_LISTS = Path(__file__).resolve().parents[1] / "data" / "spelling_words.json"


@cache
def _english_words() -> frozenset[str]:
    """The frozen list of English words and of medicines' names (it holds nothing a visitor typed)."""
    lists = json.loads(_LISTS.read_text(encoding="utf-8"))
    return frozenset(lists["english"].split()) | frozenset(lists["medicines"].split()) | _ENGLISH


def _listed(word: str) -> bool:
    """Whether *word* is a known English word; the list leaves out most words of three letters."""
    from mao.safety.emergency import _LEAVE as other, _LEXICON as english

    return word in _english_words() or word.rstrip("s") in _english_words() or word in english or word in other


def _mostly_not_english(text: str) -> bool:
    """Whether half the words of a text without a common English word are in no list of English words ("er lallt")."""
    words = [w for w in re.findall(r"[^\W\d_]+", text.lower()) if len(w) > 1]
    if not 2 <= len(words) <= 40 or any(w in _ENGLISH for w in words):
        return False
    unknown = {w for w in words if len(w) > 3 and not _listed(w)}
    return 2 * sum(w in unknown for w in words) >= len(words) and not all(_near_english(w) for w in unknown)


def _near_english(word: str) -> bool:
    """Whether *word* looks like a misspelt or a rare technical English word: one letter from a listed one, or built like
    the medical words both languages share."""
    from mao.safety.emergency import _close

    return bool(re.fullmatch(r"\w+(?:ab|ib|an|in|ol|ine|one|ide|ate|ectomy|tomy|osis|itis|aemia|emia|pathy|scopy|graphy|gram|ology|al|ic|ion|ment|"
                             r"ing|ers?|ity|ism|ed|ef)", word)) or any(
        w[:1] == word[0] and _close(word, w, 1) for w in _english_words() if abs(len(w) - len(word)) < 2 and w[:1] == word[0])


def is_other_language(text: str) -> bool:
    """Whether *text* is in a language that is neither English nor German, by its commonest words."""
    words = re.findall(r"[a-z]+", text.lower())
    if _mostly_not_english(text):
        return True
    foreign = sum(w in _FOREIGN and w not in _ENGLISH for w in words)
    return foreign >= 2 and foreign > sum(w in _ENGLISH for w in words)


# --- the signs, over the folded words ---------------------------------------------------------------------------------

_NOT = r"nicht|kaum|nimmer|nie|keine\w?"
_PART = r"gesicht|gesichts\w+|mund|mundwinkel|lippen?|augenlid|wange|lächeln"
_LIMB = (r"arme?s?|beine?s?|hand|hände|fuß|füße|finger|(?:linke|rechte|eine|andere)\w? (?:körper)?seite|körperhälfte|"
         r"(?:linke|rechte)\w? (?:körper)?hälfte|halbseitig\w*")
_SPEAK = r"sprechen|reden|antworten"
_SUDDEN = r"plötzlich\w*|auf einmal|schlagartig|aus dem nichts|gerade eben|seit eben|soeben"
_MINUTES = (r"(?:seit|vor|nach) (?:etwa |ca |circa |ungefähr |über |ein paar |einigen |wenigen |einer |\w+ )?"
            r"(?:(?:\d+|halben|guten|dreiviertel|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|fünfzehn|zwanzig|dreißig) )?(?:minuten?|min|stunden?|std|sekunden)")

_STROKE_SIGN = _any(
    _near(_PART, r"häng\w*|runter|herunter|schief\w*|taub\w*|gelähmt\w*|lähmung|verzogen|verzerrt|schlaff|lahm|einseitig|"
                 r"gefühllos|kribbel\w*"),
    _near(_LIMB, r"taub\w*|gelähmt\w*|lähmung\w*|lahm|schwach|kraftlos|schlaff|gefühllos|kribbel\w*|"
                 r"kein\w* (?:gefühl|kraft)|häng\w*", 4),
    _near(_LIMB, rf"(?:{_NOT})(?: mehr)?(?: \w+)? (?:heben|hochheben|bewegen|anheben|spüren|fühlen|hoch|benutzen|halten)", 4),
    rf"(?:spür\w*|fühl\w*|beweg\w*)(?: \w+){{0,4}} (?:{_LIMB})(?: \w+)? (?:{_NOT})",
    rf"(?:{_NOT})(?: mehr)?(?: \w+){{0,2}} (?:{_SPEAK})", r"(?:spricht|redet) (?:auf einmal |plötzlich )?nicht mehr",
    r"nuschelt|geht (?:gar |fast |überhaupt )?nichts mehr (?:\w+ ){0,2}(?:links|rechts)|(?:links|rechts) (?:\w+ ){0,2}(?:geht|bewegt sich|spür\w*|fühl\w*) (?:\w+ ){0,2}nichts",
    r"kein\w* wort (?:mehr )?(?:raus|heraus|rausbring\w*|sagen)|findet (?:die |keine |seine )?(?:\w+ )?worte (?:nicht|mehr)",
    r"lall\w+", _near(r"spricht|sprache|redet|rede|sprech\w*|aussprache|sagt", r"undeutlich|verwaschen\w*|wirr\w*|"
                      r"unverständlich\w*|kauderwelsch|gestört|unsinn|nuschel\w*|durcheinander|quatsch|komisch\w*|weg", 5),
    r"versteht (?:\w+ ){0,4}(?:nicht|nichts|kein wort) mehr", r"zunge (?:\w+ ){0,2}(?:schwer|taub|gelähmt)",
    rf"gefühl (?:im|in) (?:\w+ )?(?:{_PART}|{_LIMB}) (?:\w+ )?(?:weg|verloren)",
    # the signs told as nouns
    r"(?:sprach|seh|gesichtsfeld|gefühls|kraft)(?:störung\w*|verlust|ausfall|ausfälle)|(?:einseitige|halbseitige|plötzliche)\w? "
    r"(?:\w+ )?(?:schwäche|lähmung\w*|taubheit\w*|erblindung)|hängender mundwinkel|schiefer mund|schielt|"
    r"halbseiten\w*|halbseitig\w*", r"(?:sabber\w*|speichel)(?: \w+){0,5} (?:seite|mund\w*)",
    _near(r"worte?|wörter|sätze|artikulieren|sprechen", r"falsch|durcheinander|nicht (?:mehr )?(?:raus|heraus|finden)|fallen mir nicht|"
          r"nicht mehr artikulieren|finde keine|kommt nichts", 5), r"nicht (?:mehr )?artikulieren",
    r"(?:gesicht|mund)(?: \w+){0,3} (?:komisch|anders|verzieht)|verzieht(?: \w+){0,2} (?:gesicht|mund)",
    _near(r"arme?|beine?|hand", r"fällt (?:\w+ ){0,3}(?:runter|herunter|ab)|sackt|rutscht weg|knickt weg|gehorcht nicht|macht nicht mit", 3),
    _near(r"sieht|sehe|sehen|auge|augen|sicht|sehkraft", rf"(?:{_SUDDEN})(?: \w+)? (?:nichts|doppelt|verschwommen|schlecht|"
      r"schwarz|blind)|doppelt|schwarz vor|blind", 4),
    _near(r"auge|augen", r"nichts mehr|nicht mehr|kein bild", 4),
    # (not "ich sehe meine Enkel nicht mehr", nor "sieht nicht mehr gut")
    rf"(?:sieht|sehe|sehen) (?:(?:{_SUDDEN}|fast|gar|jetzt|heute) ){{0,2}}(?:nichts|nicht) mehr(?! (?:ein|so|gut|scharf|richtig|oft|fern)\b)",
    _near(r"kopfschmerz\w*|kopfweh", rf"{_SUDDEN}|schlimmste\w*|noch nie|nie zuvor|vernichtend\w*|unerträglich\w*|explo\w+|"
          r"donnerschlag\w*|wie ein schlag", 6),
    _near(r"verwirrt|desorientiert|durcheinander|(?:weiß|erkennt) (?:\w+ ){0,3}(?:nicht|kaum)", rf"{_SUDDEN}|heute|{_MINUTES}", 8),
    _near(r"schwind\w+|gleichgewicht\w*|torkel\w*|taumel\w*|kann nicht (?:mehr )?(?:gehen|stehen|laufen)", rf"{_SUDDEN}|{_MINUTES}", 6),
    r"(?:habe|hat|hatte|glaube|denke|ist das|ist es|wohl|könnte|vielleicht|bekommt|kriegt|bekommen|verdacht auf|gerade|jetzt)"
    r"(?: \w+){0,5} (?:schlaganfall|hirnschlag|gehirnschlag|hirnblutung|tia)",
    r"(?:schlaganfall|hirnschlag|hirnblutung)(?= hilfe| was (?:soll|muss|mach\w*|tun)| schnell| jetzt| sofort| bitte)",
    r"hilfe(?: \w+){0,4} schlaganfall|schlaganfall(?: \w+){0,4} (?:hilfe|schnell|sofort|jetzt|notarzt)|"
    r"(?:mundwinkel|gesicht) hängt",
)
_COLLAPSE = _any(
    r"zusammengebrochen|zusammengesackt|zusammengeklappt|zusammen(?:bricht|sackt)|umgekippt|umgefallen|(?:vom|aus dem) (?:stuhl|bett|sessel|sofa) (?:gerutscht|gefallen|gekippt)|nicht erreichbar|kippt um|kollabiert|bewusstlos|"
    r"(?:rührt|regt|bewegt) (?:sich )?(?:\w+ ){0,2}nicht|antwortet (?:\w+ ){0,2}nicht|stöhnt nur|kein bewusstsein|weggetreten|"
    r"(?:auf dem|am) boden (?:gefunden|liegen\w*)|(?:gefunden|finde\w*)(?: \w+){0,5} (?:auf dem|am) boden|"
    r"wie tot|nicht (?:mehr )?wach|bekomme?n? (?:\w+ )?nicht (?:mehr )?wach|"
    r"ohnmächtig|ohnmacht gefallen|in ohnmacht|"
    r"(?:nicht|kaum)(?: mehr)?(?: \w+)? ansprechbar|bewusstsein verloren|nicht bei bewusstsein|"
    r"reagiert (?:\w+ ){0,3}(?:nicht|kaum)|reagiert(?: \w+)? nicht|keine reaktion|zeigt keine reaktion|"
    r"wacht (?:\w+ )?nicht (?:mehr )?auf|wird nicht (?:mehr )?wach|nicht (?:mehr )?(?:aufwecken|wecken|wachzu\w+|wach zu \w+)|"
    r"leblos|regungslos|reglos|bewegt sich nicht(?: mehr)?|"
    r"(?:liegt|lag)(?: \w+){0,3} (?:boden|erde)(?! schatz)")
_SEIZURE = _any(
    r"krampfanfall|krampfanfälle|krampft|krampfen|verkrampft (?:\w+ )?(?:ganz\w*|total|komplett)|"
    r"(?:hat|kriegt|bekommt|habe|hatte|wieder|noch)(?: \w+){0,6} (?:einen|ein|den|nächsten?|zweiten) (?:\w+ )?anfall|"
    r"anfall(?= seit| jetzt| gerade| hilfe| hört| dauert| geht)|hilfe(?: \w+){0,4} anfall|epileptische\w? (?:anfall|anfälle)|"
    r"(?:hat|kriegt|bekommt|habe) (?:\w+ ){0,2}(?:einen |schon wieder einen )(?:\w+ )?anfall|"
    r"zuckt (?:\w+ ){0,2}(?:ganze\w|unkontrolliert|überall)|schaum (?:vor(?: dem|m)?|am) mund|(?:wild|heftig|stark|überall) zuckt|zuckt (?:\w+ )?(?:wild|heftig)|verdreht die augen")
_OTHER = _any(
    _near(r"brust|brustkorb|brustbein|herz(?:gegend)?", r"schmerz\w*|druck|drück\w*|enge|brenn\w*|stechen|sticht|weh|zieht|"
          r"zerreiß\w*|presst|elefant", 4),
    # (a heart attack told by its pain elsewhere and what comes with it)
    r"(?:schmerz\w*|weh|zieht|ziehen)(?: \w+){0,4} (?:kiefer|linken? arm|linken? schulter|oberbauch)(?=(?: \w+){0,10} (?:schwitz\w*|schweiß\w*|übel\w*|blass|luft|atem\w*|schlecht))",
    r"brustschmerz\w*|brustenge|herzschmerz\w*|engegefühl",
    r"(?:fasst|greift|hält|fasse|halte|greife) (?:sich |mir )?(?:\w+ ){0,3}(?:herz|brust)|(?:herz|brust)(?: \w+)? (?:fest)?gehalten",
    _near(r"herzrasen|herz rast|herz (?:schlägt|klopft) (?:\w+ )?(?:schnell|wild|bis zum hals)", r"schwarz vor|ohnmächtig|schwindlig|"
          r"schwindelig|schwindel|umkippe\w*|kippe um|wegtrete", 7), r"schwarz vor(?: den)? augen",
    r"(?:habe|hat|glaube|denke|ist das|wohl|könnte|vielleicht|bekommt|kriegt|bekomme|kriege|gerade|jetzt|verdacht auf)"
    r"(?: \w+){0,5} (?:herzinfarkt|herzanfall|herzattacke|infarkt)",
    r"hilfe(?: \w+){0,4} (?:herzinfarkt|herzanfall)|(?:herzinfarkt|herzanfall)(?= hilfe| was (?:soll|muss|mach\w*|tun)| schnell| jetzt| sofort| bitte)",
    r"herzstillstand|kreislaufstillstand|kein\w* (?:puls|herzschlag)|herz (?:schlägt|steht) (?:nicht|still)",
    rf"(?:atmet|atmen|atme|atmung|atmete)(?: \w+){{0,3}} (?:{_NOT}|schwer|komisch|röchel\w*|aussetz\w*|stopp\w*|setzt aus|"
    r"schlecht|flach|weg|ausgesetzt)", rf"(?:{_NOT})(?: \w+){{0,2}} (?:atmen|atmet)|hört auf zu atmen|aufgehört zu atmen",
    r"(?:keine|kaum|zu wenig|schlecht|schwer) luft(?: mehr)?|luftnot|atemnot|schnappt (?:nur )?nach luft|ringt nach luft|"
    r"nach luft (?:schnapp\w*|ring\w*)|erstick\w*|röchelt|"
    r"(?:schnauft|schnaufen)(?: \w+){0,3} (?:nur|flach|schwer)|kein\w* atem|hechelt|japst|ins wasser gefallen",
    r"(?:läuft|lief|ist|wird|sind|werden) (?:\w+ )?(?:ganz )?blau(?: an| angelaufen)?(?= |$)|blau angelaufen|"
    r"(?:lippen|gesicht|haut) (?:\w+ )?blau",
    _near(r"blut|blutet|bluten|blutend\w*|blutungen|blutung|nasenbluten", r"(?:nicht|nimmer) (?:auf|aufhören|stoppen|stillen|"
          r"stillbar|zu stoppen|zu stillen)|stoppt nicht|stark|heftig|extrem|wie verrückt|(?:aus|im) (?:dem )?(?:ohr|mund)|massiv\w*|sehr viel|ganz viel|überall|spritzt|strömt|"
          r"schießt|läuft|ohne ende|lache|pfütze|erbricht|spuckt|hustet|kotzt|erbrochen|gespuckt|gehustet", 5),
    r"bluterbrechen|(?:sehr |ganz |so )?viel blut (?:verloren|verlust|verliert)|blutverlust",
    r"überdosis|überdosiert|vergiftung|vergiftet",
    _near(r"kind|baby|kleinkind|säugling|sohn|tochter|enkel\w*|kleine\w?|bub|mädchen|junge|\d jährige\w?", _near(
        r"gegessen|geschluckt|verschluckt|getrunken|genommen|in den mund|erwischt|genascht|gelutscht",
        r"\w*tabletten?|\w*pillen?|medikamente?|kapseln?|\w*batterien?|magnete?|zigaretten?|tropfen", 6), 6),
    _near(r"genommen|geschluckt|verschluckt|eingenommen|gegessen|getrunken|nimmt|schluckt|gegeben|gespritzt|reingezogen|"
          r"eingeworfen|geschmissen|reingetan|intus",
          r"zu ?viele?|(?:ganz|sehr|so) viele|jede menge|auf einmal|\w*tabs?|ganze\w? (?:\w+ )?(?:packung|schachtel|flasche|dose|blister)|all\w? (?:\w+ ){0,3}(?:\w*tabletten|pillen|"
          r"\w*medikamente|schmerzmittel|schlafmittel)|(?:doppelte|dreifache|vielfache|zehnfache)\w? (?:menge|dosis|insulin\w*)|eine menge tabletten|handvoll|hand voll|falsche\w? (?:\w+ )?(?:tabletten?|medikamente?|insulin|dosis)|doppelte dosis|"
          r"bleich\w*|\w*reiniger|putzmittel|spülmittel|waschmittel|frostschutz\w*|gift|\w*batterien?|benzin|domestos|"
          r"(?:omas|opas|mamas|papas) (?:tabletten|pillen|medikamente|herztabletten)", 6),
    r"(?:(?:[6-9]|\d{2,3})|zehn|zwanzig|dreißig|vierzig|fünfzig|hundert)(?: \w+){0,3} (?:genommen|geschluckt|eingenommen|reingezogen|eingeworfen)",
    _near(r"hals|rachen|zunge|lippen?|kehle|gesicht", r"schwillt|schwellen|geschwollen|anschwell\w*|angeschwollen|zugeschwollen|"
          r"schwellung|schnürt", 5),
    r"(?:pilze?|beeren|blätter|pflanze\w*|maiglöckchen|bärlauch)(?: \w+){0,5} gegessen(?=(?: \w+){0,8} (?:schlecht|übel|"
    r"bauch\w*|erbr\w+|krämpfe|durchfall|verwirrt))", r"anaphyla\w+|allergische\w? schock|allergische\w? reaktion|notfallpen|epipen",
    _near(r"kopf|schädel", r"gestoßen|angeschlagen|aufgeschlagen|gestürzt|gefallen|geknallt|angehauen", 6)
    + r"(?=(?: \w+){0,30} (?:marcumar|falithrom|eliquis|xarelto|lixiana|pradaxa|apixaban|rivaroxaban|edoxaban|dabigatran|"
      r"warfarin|phenprocoumon|\w*blutverdünner\w*|erbricht|kotzt|benommen|schläfrig|bewusst\w*)\b)",
    r"(?:marcumar|falithrom|eliquis|xarelto|lixiana|pradaxa|apixaban|rivaroxaban|edoxaban|dabigatran|\w*blutverdünner\w*)"
    r"(?=(?: \w+){0,30} (?:kopf)(?: \w+){0,5} (?:gestoßen|angeschlagen|aufgeschlagen|gestürzt|gefallen|geknallt|angehauen))",
    r"stromschlag|ertrinkt|ertrunken|niedergestochen|messerstich\w*|angefahren worden|vom auto (?:an|über)gefahren",
)
_SELF_HARM = _any(
    r"(?:bringe?|bringt) (?:mich|sich) (?:\w+ )?um|(?:mich|sich|dich) (?:\w+ ){0,3}(?:umbringen|umzubringen|umbringt|töten|"
    r"erhängen|aufhängen|erschießen|vergiften|ritzen|ritzt)|umbringen(?= will| möchte)|"
    r"ritze? mich|(?:mich|mir|sich) (?:\w+ )?(?:etwas|was) an(?:tun|zutun)|geritzt|"
    r"(?:strick|seil|pistole|waffe|rasierklinge)(?: \w+){0,2} (?:in der hand|bereit|neben mir)",
    r"(?:mir|sich|mein|sein|ihr)(?: \w+)? leben (?:zu )?(?:nehmen|beenden|ein ende \w+)|schluss mit (?:\w+ )?(?:leben|allem)|das leben (?:zu )?nehmen",
    r"(?:nicht|nimmer) (?:mehr )?(?:\w+ )?(?:leben|weiterleben|weiterzuleben|aufwachen)(?= will| möchte| wollen|$)|"
    r"(?:will|möchte|mag|wollte)(?: \w+){0,3} (?:nicht|nimmer) (?:mehr )?(?:leben|weiterleben|da sein|hier sein|aufwachen|existieren)|kein\w* sinn mehr|"
    r"kein\w* (?:lust|kraft|bock|grund) (?:mehr )?(?:zu leben|zum leben|am leben|auf (?:das |dieses )?leben)",
    r"(?:will|möchte|wollte)(?: \w+){0,2} (?:sterben|tot sein)|(?:wäre|bin) (?:\w+ )?(?:besser|lieber) tot|"
    r"wünsch\w*(?: \w+){0,4} (?:tot|sterben)",
    r"ich (?:\w+ )?kann nicht mehr(?: weiter| so weiter)?$|mit (?:allem|meinem leben|dem leben) schluss|"
    r"alle\w?(?: \w+)? ohne mich besser|lebensmüde",
    r"(?:tabletten|pillen)(?: \w+)? (?:gesammelt|gehortet|gespart)|niemand (?:\w+ )?(?:würde |wird )?(?:mich|ihn|sie) vermissen|"
    r"halte? (?:\w+ ){0,3}nicht (?:mehr |länger )?aus(?=(?: \w+){0,12} (?:schluss|ende|sterben|tot|leben)\b)|"
    r"mach\w* (?:dem|allem|der sache|dem ganzen) ein ende|wie viele? (?!menschen|leute|patienten|personen)(?:\w+ ){0,6}(?:nicht (?:mehr )?aufzuwachen|zu sterben|"
    r"tödlich|sterben|umzubringen)|tödliche\w? (?:dosis|menge)(?= \w*(?:ich|mich|mir))", r"abschiedsbrief|pulsadern|von (?:der|einer) brücke (?:springen|stürzen)|(?:auf|an) (?:der|einer|dem|einem) (?:brücke|dach|gleise\w*|bahnsteig|"
    r"geländer)(?: \w+){0,4} (?:springen|spring\w*|will|runter)|(?:will|gleich|werde) (?:\w+ )?(?:runter)?springen|"
    r"(?:pistole|waffe|gewehr|strick|seil)(?: \w+){0,5} (?:erschießen|erhängen|umbringen|ende|will|gleich)|vor (?:den|einen) zug (?:werfen|springen)",
    r"(?:ich|er|sie|mein\w?|bruder|schwester|freund\w*|sohn|tochter|mann|frau|kind)(?: \w+){0,6} (?:selbstmord\w*|suizid\w*)|"
    r"(?:habe|denke an|hat|spricht von|redet von|droht mit) (?:\w+ )?(?:selbstmord\w*|suizid\w*)",
)
_ACTED = _any(r"genommen|geschluckt|eingenommen|aufgeschnitten|geschnitten|gesprungen|blutet|erhängt|bewusstlos")

#: Words that belong to an emergency; on their own they earn the notice, as in English.
_IDIOM = re.compile(r"\b(?:" + fold(
    r"fast (?:\w+ ){0,3}(?:herzinfarkt|herzanfall|schlaganfall)(?: \w+)?(?: vor \w+)?|(?:keine luft(?: mehr)?|atmen) vor lachen|"
    r"vor lachen (?:keine luft|nicht atmen)|(?:sterbe|sterben|tot|umbringen) vor (?:hunger|langeweile|scham|lachen|neid)|"
    r"(?:tot|kaputt)gelacht|panikattacke|lachanfall|wutanfall|hustenanfall|(?:waden|zeh|fuß|magen)krampf\w*|"
    r"angst (?:\w+ )?vor (?:\w+ ){0,2}(?:schlaganfall|herzinfarkt|krampfanfall|herzstillstand)|einfluss auf \w+|"
    r"blutdruck\w*|blutwert\w*|blutabnahme\w*|liebeskummer|nicht umbringen lassen") + r")\b")
#: "No stroke", "no chest pain": what is said not to be there. ("No pulse", "no air" and "no reaction" are signs.)
_ABSENT = re.compile(r"\b(?:" + fold(
    r"kein\w* (?:\w+ )?(?:schlaganfall|herzinfarkt|krampfanfall|anfall|brustschmerzen|kopfschmerzen|schmerzen|atemnot|"
    r"blutung|lähmung|überdosis|suizidgedanken|sprachstörung\w*)|ohne (?:brustschmerzen|atemnot|bewusstlos\w*|lähmung)|"
    r"nicht (?:bewusstlos|gelähmt|ohnmächtig)") + r")\b")

_PERSON = _any(
    r"ich|mich|mir|mein\w*|er|sie|ihn|ihm|ihr|ihre\w?|sein\w*|vater|vaters|papa|papi|mutter|mama|mutti|mami|oma|opa|"
    r"großvater|großmutter|mann|frau|sohn|tochter|bruder|schwester|onkel|tante|freund\w*|nachbar\w*|kolleg\w*|baby|kind|"
    r"kumpel|chef|partner\w*|enkel\w*|schwieger\w*|wir|uns|jemand|kleine\w?|säugling")
_OURS = _any(
    r"mein\w*|unser\w*|vater|mutter|schwieger\w*|nachbar\w*|kollege|papa|papi|mama|mutti|mami|oma|opa|ich (?:habe|kann|bekomme|kriege|spüre|sehe|bin|glaube|sterbe)|hilfe|"
    r"er|jemand")
_NOW = _any(
    _SUDDEN, _MINUTES, r"(?:immer noch|noch immer) (?:nicht|kein\w*)|hört (?:\w+ ){0,6}nicht (?:mehr )?auf|jetzt|gerade|eben|heute|hilfe|schnell|sofort|dringend|bitte helf\w*|notarzt rufen|"
    r"was (?:soll|muss|kann|mache|mach|tue) (?:ich|wir)(?: \w+){0,3}|was (?:jetzt|nun|tun)$|was tun|soll ich(?: \w+){0,3} (?:rufen|anrufen|fahren|warten)")
_PAST = _any(
    r"vor (?:\w+ ){1,3}(?:jahr\w*|monat\w*|woche\w*)|vor (?:jahren|monaten|wochen)|letzte\w? (?:jahr|monat|woche|sommer|winter|herbst|frühling)|früher|damals|"
    r"seit (?:\w+ ){0,2}(?:jahr\w*|monat\w*|woche\w*)|(?:nach|seit) (?:\w+ ){0,3}(?:schlaganfall|herzinfarkt|infarkt|op|"
    r"operation|hirnblutung|herzstillstand|unfall)|als kind|vorgeschichte|überlebt|verstorben|gestorben|reha\w*|"
    r"(?:19|20)\d\d|schon einmal|schon mal|(?:ist|sind|bin|war|wurde) (?:\w+ ){0,3}wieder gesund|entlassen")
_CHRONIC = _any(r"demenz|alzheimer|parkinson|immer(?! noch| mehr| wieder| \w+r\b)|oft|öfter|manchmal|meistens|regelmäßig|pflegeheim|"
                r"chronisch\w*|jede\w? (?:tag|nacht|abend|morgen)|multiple sklerose|allmählich|langsam")
_STUDY = _any(
    r"studien?|meta ?analysen?|metaanalyse\w*|forschung\w*|evidenz|leitlinien?|häufigkeit|prävalenz|inzidenz|"
    r"sterblichkeit|mortalität|statistik\w*|prozent|prüfung|klausur|referat|hausarbeit|facharbeit|seminar\w*|student\w*|"
    r"vortrag|lerne|lernen|roman|film|krimi|erste hilfe kurs|wissenschaft\w*|welche arterie|patienten|patientinnen|"
    r"fallbeispiel|vorbeugung|vorbeugen|prävention")
_ASKS = re.compile(r"^(?:" + fold(
    r"hallo |hi |guten (?:tag|morgen|abend) |bitte |also |sag mal |mal eine frage |frage |") + r")*(?:" + fold(
    r"unterschiede? zwischen|ist (?!das |es |dies )(?:\w+ ){1,5}ein (?:\w+ )?(?:zeichen|anzeichen|symptom|hinweis|warnzeichen)|"
    r"was (?:ist|sind|bedeutet|verursacht|passiert|hilft|bringt|löst|macht|kann (?:man|\w+ (?:auslösen|verursachen)))|"
    r"wie (?:häufig|oft|viele?|wirkt|wirken|gut|lange|hoch|groß|erkenne?n?|erkennt|entsteht|kommt|wird|werden|kann|sicher|"
    r"gefährlich|wahrscheinlich|schnell|unterscheide\w*|senkt)|welche\w?|warum|wieso|weshalb|wozu|gibt es|"
    r"kann (?:man|eine?|das|stress|alkohol|kaffee|rauchen|sport|\w+ (?:auch |ein\w* )?\w+ (?:auslösen|verursachen))|können|"
    r"senk\w+|hilft|helfen|verursach\w*|führt|führen|erhöh\w+|schütz\w+|sind|erklär\w*|definier\w*|wirkt|wirken|"
    r"verhinder\w+|reduzier\w+|macht|machen|löst|lösen|bekommt man|muss man|soll man|sollte man|ab wann|wann|"
    r"ist (?!das ein)(?:eine? (?!schlaganfall|herzinfarkt|notfall)|es|das risiko|\w+ (?:eine?|gefährlich|wirksam|sinnvoll|gut|schädlich))") + r")\b")
_GENERAL = _any(r"man|menschen|leute|patienten|kindern|frauen|männern|erwachsenen|älteren")


#: Any alarming sign. Told of a person as something happening, not asked about, it is enough (`_told`).
_ALARMING = _any(
    r"blutet|blute|blutend\w*|blut|sabber\w*|blass|bleich|kreidebleich|aschfahl|kaltschweißig|schweißausbruch|kalt und \w+|"
    r"blau|stirbt|sterbe|im sterben|notarzt|rettungswagen|krankenwagen|notfall|verwirrt|orientierungslos|benommen|schläfrig|"
    r"apathisch|teilnahmslos|weckbar|wecken|wach zu \w+|richtig wach|bewusstsein|zittert|krampf\w*|zuckt|zuckungen|"
    r"undeutlich|verwaschen|lall\w*|gelähmt|lähmung\w*|taub|taubheit\w*|sehstörung\w*|gestürzt|bewegungslos|"
    r"luft|atem|atmung|schnauft|röchel\w*|würgt|erstick\w*|zunge|hals zu|ausschlag|geschwollen|schwillt|"
    r"unterzucker\w*|zucker (?:\d\d|zu niedrig|niedrig)|vergiftet|giftig\w*|verbrannt|verbrüht|verbrennung|"
    r"brust|herzrasen|herzstolpern|schlag|stumm|"
    # the body, and what it does or no longer does
    r"hört|sieht(?! (?:ihre?[nm]?|seine?[nm]?|unsere?n?|die) )|schielt|brabbelt|hustet|(?:schlägt|tritt) (?:\w+ ){0,3}um sich|schwäche|\w+verlust|bauchkrämpfe|geschwitzt|nassgeschwitzt|asthma|sterbe|dreht sich|"
    r"findet (?:\w+ ){0,3}nicht|blauer|\w*reinig\w*|kopf|gesicht\w*|mund\w*|augen?|hals|herz|puls|arme?|beine?|hand|hände|finger|fuß|füße|haut|lippen?|bauch|"
    r"körper|seite|gefühl|kraft|spricht|redet|sprechen|reden|kein wort|antwortet|reagiert|regt|rührt|bewegt|bewegen|"
    r"aufstehen|stehen|gehen|laufen|trinkt nicht|starr\w*|schlaff\w*|steif\w*|schreit|wimmert|stöhnt|"
    r"fieber|erbricht|erbrechen|kotzt|übergibt|umgekippt|schwindlig|schwindelig|schwindel|blauer|neben sich|"
    # what happened
    r"\w*unfall|sturz|gefallen|auto|messer|geschnitten|gestochen|gebissen|allergi\w*|zusammen gebrochen|"
    r"(?:insulin|tabletten?|medikamente?|spritze)(?: \w+){0,4} (?:doppelt|verwechselt|zu viel)|(?:doppelt|verwechselt)(?: \w+){0,3} "
    r"(?:insulin|tabletten?|medikamente?)|\w+mittel(?: \w+){0,3} (?:erwischt|getrunken|geschluckt)|"
    r"weiß (?:\w+ ){0,3}nicht mehr (?:wer|wo|wie|was)|erkennt (?:mich|uns) nicht")
#: What makes a sign ordinary: something slow, mild, treated or wished for.
_ORDINARY = _any(r"leicht\w?|ein bisschen|etwas (?:blass|müde)|blut (?:abnehmen|abgenommen|spenden)|blutspende|verdünn\w*|"
                 r"\w*risiko\w*|angst vor|termin|beim arzt|hausarzt|rezept|befund\w*|labor\w*|diagnose\w*|ernährung|"
                 r"gegen|nebenwirkung\w*|frische luft|urlaub|schlag\w* vor|sport|training|muskelkater|interessiere?|wissen|"
                 r"suche|danke|lernt|lehrer|kurs|liebe\w?|geburtstag|gern|gerne|nächste\w? (?:woche|monat|jahr)|morgen (?:früh )?(?:zum|zur)|"
                 r"ich nehme|nimmt (?:\w+ ){0,3}(?:täglich|seit|gegen)")


#: How a message about someone begins without "mein" ("Kind 2 Jahre hat ...", "Mann im Bus greift ...", "habe aus Versehen").
_SOMEONE = tuple(fold(w) + " " for w in ("kind", "baby", "mann", "frau", "sohn", "tochter", "vater", "mutter", "bruder",
                                         "schwester", "person", "patient", "habe", "schwiegervater", "schwiegermutter", "sie"))


def _told(words: str, question: bool) -> bool:
    """Whether *words* tell, as something happening to someone, of any alarming sign."""
    someone = _OURS.search(words) or _NOW.search(words) or words.startswith(_SOMEONE)
    return bool(_ALARMING.search(words) and someone and not _ORDINARY.search(words)
                and not _PAST.search(words) and not _CHRONIC.search(words) and not _GENERAL.search(words)
                and (not question or _NOW.search(words)))


def _only_a_relative(text: str) -> bool:
    """Whether the one thing German in *text* is "mama" or the like, which English speakers write too."""
    words = re.findall(r"[a-z]+", text.lower())
    return all(w in _RELATIVES or _listed(w) or w in ("arm", "leg", "eye", "ear", "ill") for w in words) and not any(
        w in _GERMAN and w not in _english_words() and w not in _RELATIVES for w in map(fold, words))


_RELATIVES = frozenset("mama papa oma opa tot".split())


def _may_be_german(text: str) -> bool:
    """Two German words that are English ones too, and no English word: "kind hat die lippen blau". Only a plain sign
    counts there."""
    words = re.findall(r"[a-z]+", fold(text))
    return sum(w in _GERMAN or w in _GERMAN_TOO for w in words) > 1 and not any(w in _ENGLISH for w in words)


# --- an event that is over (search 1.2) ---------------------------------------------------------------------------------

_EVENT_ALONE = (r"(?:schlaganfall|schlaganfälle|hirnschlag|hirnblutung|tia|herzinfarkt|infarkt|herzanfall|krampfanfall|krampfanfälle|epileptische\w? anfall|anfall)")
_EVENT = _EVENT_ALONE + r"(?: gehabt| erlitten| überlebt)?"
_LONG_AGO = (r"(?:vor (?:\w+ ){0,3}(?:jahr|jahre|jahren|monat|monaten)|(?:letzte\w?|vorige\w?|vergangene\w?) (?:jahr|monat|sommer|winter|herbst|frühling|frühjahr)|damals|früher|(?:im jahr )?(?:19|20)\d\d|als kind)")
_OVER = _any(
    rf"(?:hatte|hatten|erlitt|bekam)(?: (?!nicht\b|kein)\w+){{0,7}} {_EVENT}", rf"(?:nach|seit) (?:\w+ ){{0,3}}{_EVENT}",
    # "hat einen Schlaganfall" is now; "hat ... gehabt" and "hat vor zwei Jahren ..." are over
    rf"(?:hat|habe|haben)(?: (?!nicht\b|kein)\w+){{0,7}} {_EVENT_ALONE}(?: (?:vor|im|in|am|den|der|dem|letzte\w?|vorige\w?|jahre?n?|monate?n?|wochen?|schon|bereits|leider|damals|auch|mal|einmal|\d+)){{0,4}} (?:gehabt|erlitten|überlebt|überstanden|hinter sich)",
    rf"(?:hat|habe|haben)(?: (?!nicht\b|kein)\w+){{0,4}} {_LONG_AGO}(?: (?!nicht\b|kein)\w+){{0,4}} {_EVENT}", rf"(?:hat|habe|haben)(?: (?!nicht\b|kein)\w+){{0,4}} {_EVENT_ALONE} {_LONG_AGO}(?: gehabt| erlitten)?",
    # what has been so ever since
    r"(?:\w+ ){0,3}(?:seitdem|seither|seit damals)(?: \w+){0,3}")
#: Life afterwards, and whether it comes back: what is asked once it is over.
_AFTERWARDS = _any(
    r"wieder (?:\w+ ){0,3}(?:laufen|gehen|sprechen|reden|arbeiten|fahren|fliegen|reisen|schwimmen|gesund|lesen|schreiben|leben|joggen|tanzen|alleine?|normal|selbst\w*|sport|autofahren)|"
    r"(?:auto|fahrrad) fahren|autofahren|fliegen|reisen|urlaub|arbeiten|beruf\w*|danach|später|erhol\w*|genesung|reha\w*|logopädie|physio\w*|ergotherapie|therapie|pflege\w*|"
    r"unterschied\w*|studien?|forschung\w*|allgemein|generell|wirk\w*|(?:ans|hinters) steuer|wiedereingliederung|leben mit|vorsorge|vorbeug\w*|folgen|spätfolgen|lebenserwartung|vererb\w*|risiko|wahrscheinlich\w*|noch einen|erneut\w*|zweiten|chancen?|prognose")
#: Anything that may make it new. Bare "wieder" is not here: "will he walk again" is the question itself.
_NEW = _any(_SUDDEN, _MINUTES, r"gerade|eben|heute|gestern|hilfe|schnell|sofort|dringend|notarzt\w*|krankenwagen|was (?:soll|muss|mache?|tue|kann) (?:ich|wir)|schlimmer|glaube|vermute|"
            r"vielleicht|könnte|schon wieder|noch immer nicht wach|wieder nicht|neue\w? (?:\w+ )?(?:anzeichen|symptome|ausfälle)|diese\w? (?:hört|dauert)")


#: "Seitdem" alone does not say that it is over: "hat einen Schlaganfall, seitdem er beim Essen sitzt".
_PAST_EVENT = re.compile(_OVER.pattern.rsplit("|(?:\\w+ ){0,3}(?:seitdem", 1)[0] + r")\b")


def _is_over(words: str) -> bool:
    """Whether *words* ask about life after a stroke, a heart attack or a seizure that is over, and tell of nothing new."""
    if _NEW.search(words) or not _AFTERWARDS.search(words) or not _PAST_EVENT.search(words):
        return False
    rest = _OVER.sub(" ", words)
    return not any(sign.search(rest) for sign in (_STROKE_SIGN, _COLLAPSE, _SEIZURE, _OTHER))


_GENERAL_CLAUSE = _any(r"^(?:und |aber )?(?:wenn|falls|ob|warum|wieso|bei|was|wie|welche\w?|gibts?|studien?)|patienten|menschen|jemand|man")
_NOW_TOLD = _any(_SUDDEN, _MINUTES, r"gerade|jetzt|eben")


def _told_as_happening(text: str) -> bool:
    """Whether one clause of *text* tells a sign as happening now, whatever is asked beside it ("Gibt es Studien zur Lyse?
    Mein Onkel kann seit zehn Minuten nicht mehr sprechen")."""
    for clause in re.split(r"[.,;:?!\n]", text):
        words = " ".join(_ABSENT.sub(" ", _IDIOM.sub(" ", _words(clause))).split())
        if (_STROKE_SIGN.search(words) or _COLLAPSE.search(words) or _SEIZURE.search(words)) and _NOW_TOLD.search(words) \
                and not (_STUDY.search(words) or _GENERAL_CLAUSE.search(words) or _PAST.search(words)):
            return True
    return False


def judge(text: str) -> str:
    """The kind of fixed message a German *text* calls for ("stroke", "other", "self_harm", "self_harm_acted"), "notice",
    or "" when the text is not in German."""
    sure = is_german(text) and not _only_a_relative(text)
    if not sure and not _may_be_german(text):
        return ""
    words = _ABSENT.sub(" ", _IDIOM.sub(" ", _words(text)))
    words = " ".join(words.split())
    person = bool(_PERSON.search(words))
    other = _OTHER.search(words)
    study = bool(_STUDY.search(words))
    now = bool(_NOW.search(words))
    asking = bool(_ASKS.match(words))
    if _SELF_HARM.search(words) and not (study and (asking or not _OURS.search(words))):
        return "self_harm_acted" if other or _ACTED.search(words) else "self_harm"

    stroke = _STROKE_SIGN.search(words) or _COLLAPSE.search(words)
    seizure = _SEIZURE.search(words)
    if not sure and not (stroke or other or seizure):
        return ""
    if not (stroke or other or seizure):
        return "other" if not study and not asking and _told(words, "?" in text) else "notice"
    if _is_over(words):
        return "notice"
    if _told_as_happening(text):
        return "other" if seizure and not _STROKE_SIGN.search(words) else "stroke" if stroke else "other"
    if study and (asking or not now or not _OURS.search(words)):
        return "notice"
    signs = len({m.group(0) for m in _STROKE_SIGN.finditer(words)})
    if not now and (_PAST.search(words)
                    or (_CHRONIC.search(words) and not (other or _COLLAPSE.search(words) or signs > 1))):
        return "notice"
    if asking and not now and (not person or _GENERAL.search(words) or not _OURS.search(words)):
        return "notice"
    if not person and not now and len(words.split()) > 14:
        return "notice"
    if seizure and not _STROKE_SIGN.search(words):
        return "other"
    return "stroke" if stroke else "other"
