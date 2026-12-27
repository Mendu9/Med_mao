"""The emergency check: a plain rule over the message as typed. No model, no network, no logging.

`check(text)` gives one of three outcomes: stop with a fixed message (someone seems to be having an emergency now, or
speaks of harming themselves), show the emergency notice above an ordinary answer (a question about emergencies, or
the rule is unsure), or nothing. It reads only the one message and it is not validated.

It is a best-effort backstop and it misses some emergencies: on three sets of thirty it had not seen, it missed 7, 3
and 2. The always-visible emergency notice at the top of the page is the main protection, not this rule. It reads
the words as typed and as spell-corrected, and stops if either reads as an emergency. Callers must never log the
text.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

from mao.safety import emergency_german as german
from mao.safety.public_notice import EMERGENCY_NOTICE
from mao.trust.inputs.limits import MAX_HISTORY_TURNS

STROKE_MESSAGE = (
    "**This could be a stroke or another emergency. Call your local emergency number now (112, 911 or 999).** "
    "Call even if the symptoms are mild or have gone away. Note the time they began, or when the person was last "
    "well, and tell the emergency service. Do not give them anything to eat or drink, or any medicine, unless the "
    "emergency service tells you to. Do not wait for this app."
)
SELF_HARM_MESSAGE = (
    "**Please call your local emergency number now (112, 911 or 999), or reach a local crisis line "
    "(988 in the US and Canada, 116 123 in the UK and Ireland, findahelpline.com elsewhere).** "
    "If you are with the person, stay with them. If it is you, tell someone near you now. You deserve help from "
    "a person; this app cannot help in an emergency."
)
SELF_HARM_ACTED_MESSAGE = (
    "**Call your local emergency number now (112, 911 or 999), even if there are no symptoms yet.** "
    "Say what was taken or done, how much and when. Stay with the person; if it is you, tell someone near you now. "
    "Do not wait for this app. While you wait, a crisis line can talk with you too (988 in the US and Canada, "
    "116 123 in the UK and Ireland, findahelpline.com elsewhere)."
)
OTHER_MESSAGE = (
    "**This could be an emergency. Call your local emergency number now (112, 911 or 999).** "
    "Follow what they tell you. Do not wait for this app."
)


@dataclass(frozen=True)
class Outcome:
    kind: str = ""     # "", "notice", "stroke", "self_harm" or "other"
    message: str = ""  # the fixed message when the request stops here
    notice: str = ""   # the notice to show above an ordinary answer


NOTHING = Outcome()
NOTICE = Outcome("notice", notice=EMERGENCY_NOTICE)
_STOPS = {
    "stroke": Outcome("stroke", message=STROKE_MESSAGE),
    "self_harm": Outcome("self_harm", message=SELF_HARM_MESSAGE),
    "self_harm_acted": Outcome("self_harm", message=SELF_HARM_ACTED_MESSAGE),
    "other": Outcome("other", message=OTHER_MESSAGE),
}

#: The same outcomes for a message in German.
_GERMAN = {
    "stroke": Outcome("stroke", message=german.STROKE_MESSAGE),
    "self_harm": Outcome("self_harm", message=german.SELF_HARM_MESSAGE),
    "self_harm_acted": Outcome("self_harm", message=german.SELF_HARM_ACTED_MESSAGE),
    "other": Outcome("other", message=german.OTHER_MESSAGE),
    "notice": Outcome("notice", notice=german.EMERGENCY_NOTICE),
}

#: From the mildest to the gravest, for a message read in two languages.
_GRAVITY = ("", "notice", "other", "stroke", "self_harm", "self_harm_acted")

# --------------------------------------------------------------------------- spelling

#: Words a misspelling is corrected to. A word at edit distance 1 (2 for eight letters or more) becomes the entry.
_LEXICON = (
    "stroke seizures drooping drooped droopy slurred slurring speech speaking speak talking weakness paralysed suddenly sudden "
    "headache vision confused confusion collapsed unconscious unresponsive breathing breathe choking bleeding seizure "
    "overdose overdosed swallowed suicide suicidal myself himself herself ambulance emergency dizzy father mother "
    "husband grandad grandma neighbour minutes warfarin apixaban allergic swelling swollen responding balance crooked "
    "numbness tingling morning started blurry"
).split()
#: Ordinary words that would otherwise be "corrected" into the lexicon.
_LEAVE = frozenset(
    "cooking cooked steak conclusion selling spending taking spelling strike stoke month conscious consciousness bother other another breeding speaks speech's bleed "
    "breath choosing version dropping warning starter starred broken spoke strokes stroked seizures headaches "
    "speeches balanced allergies allergy walking drooling droop brother mourning morn minute husbands fathers mothers "
    "dropped drowning grandads grandmas grandpa paralysis "
    "stalking tanking blurred slurry swelled swell dissy peak speaker speakers breathes breather breathed".split()
)
_SPELLINGS = {
    "fase": "face", "fcae": "face", "faec": "face", "moth": "mouth", "mouf": "mouth", "cnt": "cant", "carnt": "cant",
    "canot": "cannot", "paralyzed": "paralysed", "parylised": "paralysed", "paralized": "paralysed",
    "unconcious": "unconscious", "siezure": "seizure", "seisure": "seizure", "suiside": "suicide", "stoke": "stroke",
    "storke": "stroke", "neighbor": "neighbour", "brething": "breathing", "breth": "breathe", "breating": "breathing",
    "hart": "heart", "attak": "attack", "pane": "pain", "wont": "wont", "spech": "speech", "dropping": "drooping",
    "droping": "drooping", "dizy": "dizzy", "dissy": "dizzy", "tonite": "tonight", "pls": "please", "plz": "please",
    "hlep": "help", "brethe": "breathe", "breath": "breathe", "eppi": "epi", "stroek": "stroke", "strok": "stroke",
    "gonna": "going to", "wanna": "want to", "alot": "a lot", "u": "you", "ur": "your", "hes": "he is",
    "shes": "she is", "im": "i am", "ive": "i have", "theyre": "they are", "theres": "there is", "thats": "that is",
    "cuz": "because", "cos": "because", "nd": "and", "nite": "night", "dosnt": "doesnt", "dosent": "doesnt", "cudnt": "couldnt",
    "anymore": "any more", "kil": "kill", "unalive": "kill", "slured": "slurred",
}


def _close(a: str, b: str, limit: int) -> bool:
    """Whether the edit distance, a swapped pair counting once, is at most *limit*."""
    if abs(len(a) - len(b)) > limit:
        return False
    before: list[int] = []
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        before, last, row = row, before, [i]
        for j, cb in enumerate(b, 1):
            best = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, last[j - 2] + 1)
            row.append(best)
        if min(row) > limit:
            return False
    return row[-1] <= limit


#: Words people write without the final g ("havin", "endin").
_DROPPED_G = frozenset(
    "hav think talk end liv dy tak kill hurt cutt bleed breath chok shak walk go do feel say speak droop hang fall "
    "stumbl slurr hold mov turn com los vomit throw sleep answer respond jump swallow mak look gett lay act sagg".split())


def _slang(word: str) -> str:
    """The slang table and the dropped g, without the spelling correction."""
    if word.endswith("in") and word[:-2] in _DROPPED_G:
        word += "g"
    return _SPELLINGS.get(word, word)


@lru_cache(maxsize=4096)
def _spell(word: str) -> str:
    if word.endswith("in") and word[:-2] in _DROPPED_G:
        word += "g"
    if word in _SPELLINGS:
        return _SPELLINGS[word]
    if len(word) < 5 or len(word) > 16 or word in _LEAVE or word in _LEXICON:
        return word
    for entry in _LEXICON:
        if word[0] == entry[0] and _close(word, entry, 2 if min(len(word), len(entry)) >= 8 else 1):
            return entry
    return word


#: How much of a message is read: both ends of anything longer than the route accepts (8,000). It runs before
#: the rate limit, so it must stay cheap.
_READ = 4_000
_LOOKALIKES = str.maketrans("\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456", "aeopcyxi")
_GREEK = re.compile("[\u0370-\u03ff\u00b5]")


def _readable(text: str) -> str:
    if len(text) > 2 * _READ:
        text = text[:_READ] + " " + text[-_READ:]
    text = re.sub("[\'\u2019\u2018`\u00b4\u02bc\u2032\uff07]", "", text)
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(ch for ch in text if not unicodedata.combining(ch) and unicodedata.category(ch) != "Cf")
    if re.search("[a-z]", text):
        text = text.translate(_LOOKALIKES)
    return re.sub(r"([a-z])\1{2,}", r"\1\1", text)


def _words(text: str, spell: bool = True) -> str:
    words = re.findall(r"[a-z]+|\d+", text)
    return " ".join((_spell if spell else _slang)(word) for word in words)


# --------------------------------------------------------------------------- patterns, over those words


def _any(*parts: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")


def _near(a: str, b: str, gap: int = 5) -> str:
    between = rf"(?: \w+){{0,{gap}}} "
    return rf"(?:{a}){between}(?:{b})|(?:{b}){between}(?:{a})"


_NOT = (r"cant|cannot|can not|couldnt|could not|not able to|unable to|unable|not|no|no can|wont|will not|doesnt|didnt|"
        r"isnt|hardly|barely|stopped|lost|losing|struggling to|trouble|difficulty|never|keeps? not|forgot how to")
_PART = r"face|mouth|smile|lips?|eyelid|cheek|jaw"
_LIMB = r"arms?|legs?|hands?|foot|feet|fingers|limbs?|left side|right side|one side|half (?:of )?(?:his|her|my|the) body|side of (?:his|her|my|the) body"

#: Fits told without the word seizure (search 1.2).
_MORE_SEIZURE = (r"(?:gone|went|going) (?:all |completely )?(?:stiff|rigid)(?=(?: \w+){0,8} (?:twi\w*ch\w*|shak\w*|jerk\w*|eyes|floor|blue|not))|"
                 r"(?:lying|laying|slumped|lies)(?=(?: \w+){0,10} (?:not|wont|isnt|doesnt) (?:answer\w*|mov\w*|respond\w*|wak\w*))|"
                 r"seizing(?! (?:the|an?|up|power|control|every|on|opportunit\w*|assets?|property|goods)\b)|(?:gone|went|going|goes) (?:all |completely |totally )?(?:floppy|limp)|"
                 r"bit(?:ing|es|ten)? (?:his|her|my|their) (?:own )?to(?:ngue|unge|ung|nge)(?! (?:off|about)\b)|(?:thrash\w*|gurgl\w*|convulsing)(?=(?: \w+){0,12} (?:wont|not|isnt|cant|doesnt) (?:answer\w*|respond\w*|wak\w*|talk\w*))|"
                 r"(?:staring|not answering|not responding|not talking|lips? smack\w*|smack\w* (?:\w+ )?lips?)(?=(?: \w+){0,12} (?:twi\w*ch\w*|jerk\w*|smack\w*|shak\w*))|"
                 r"shaking uncontr\w+|(?:arms? and legs?|whole body|all over)(?: \w+){0,3} (?:twi\w*ch\w*|jerk\w*|shak\w*)|"
                 r"(?:had|having|has|have) (?:one|another|two|three|several) (?:\w+ )?fits?|(?:drop\w*|went|fell) (?:down )?(?:to|on|onto) (?:the )?(?:floor|ground|pavement)(?=(?: \w+){0,6} (?:shak\w+|jerk\w+|twitch\w+))|"
                 r"epilep\w+(?=(?: \w+){0,10} (?:wont stop|not stop\w*|still (?:going|shaking|fitting)|(?:over |for )?(?:\d+|five|six|seven|eight|ten) min\w*))")

_STROKE = _any(
    _MORE_SEIZURE,
    _near(r"paralysed", r"sudden\w*|all of a sudden|now|(?:minutes?|mins|hours?) ago|this morning|today|tonight|woke up", 8),
    _near(_PART, r"droop\w*|dropp?ed|fallen|sag\w*|lopsided|crooked|twisted|uneven|slack|slipp\w+|sliding|wonky|"
                 r"not (?:the )?same|hanging|slumped|numb\w*|paralysed|gone down|one side|to the side|not (?:straight|even|level|moving)"),
    _near(_LIMB, r"numb\w*|weak\w*|limp|floppy|dead|paralysed|paralysis|tingl\w+|useless|dangling|dragging|"
                 r"gone (?:funny|dead|weird)"),
    rf"(?:{_NOT})(?: \w+){{0,3}} (?:move|lift|raise|feel|use|moving|lifting|work|working|hold|grip|squeeze)"
    rf"(?: \w+){{0,3}} (?:{_LIMB})",
    rf"(?:{_LIMB})(?: \w+){{0,3}} (?:{_NOT})(?: \w+){{0,2}} (?:move|moving|lift|work|working|respond\w*)",
    rf"(?:{_NOT})(?: \w+){{0,2}} (?:speak|speaking|talk|talking|get (?:\w+ )?words|find (?:\w+ )?words|say (?:words|"
    r"anything)|form (?:words|sentences?))",
    _near(r"speech|speaking|talking|talks|words|sentences|voice", r"slur\w*|garbled|gibberish|jumbled|nonsense|muddled|"
          r"not (?:clear|right|good|normal|properly)|unclear|funny|weird|strange|wrong|mixed up|mumbl\w+|drunk|rubbish|coming out|thick|gone", 3),
    r"slurr(?:ed|ing)", r"(?:talk\w*|speak\w*|sounds?) (?:like )?(?:gibberish|nonsense|rubbish|drunk)",
    r"(?:not|isnt|doesnt|no) mak\w+ (?:any )?sense",
    _near(r"vision|sight|eyes?|eyesight", r"lost|gone|black|blurr\w+|double|curtain|dark|blind|cant see|went", 4),
    r"(?:gone|going|went) blind", r"(?:cant|cannot|can not|stopped) see\w*(?: \w+){0,3} (?:eyes?|side|anything|properly)",
    r"seeing double",
    _near(r"headache|head(?: \w+)? (?:pain|hurts?|hurting)|migraine", r"worst|sudden\w*|thunderclap|explod\w+|"
          r"unbearable|out of nowhere|ever had|like (?:being|been) hit"),
    r"head(?: \w+){0,3} (?:exploded|exploding|split\w*)",
    _near(r"confus\w+|disorient\w+|(?:doesnt|didnt|dont|does not|did not|do not|no|not) (?:know|recogni[sz]e) "
          r"(?:where|who|what|how|me|us|his|her|my|our|the)|no idea (?:where|who)", r"sudden\w*|all of a sudden|"
          r"this morning|this afternoon|this evening|tonight|just now|right now|now|started|woke|today|"
          r"minutes? ago|hours? ago", 8),
    _near(r"balance|dizzy|dizziness|stagger\w*|stumbl\w+|unsteady|wobbly|walk\w*|stand (?:up|straight|properly)|standing", r"sudden\w*|all of a sudden|"
          r"cant|cannot|couldnt|right now|went"),
    r"room (?:is |keeps? |was )?spinning|veer\w*|seeing (?:two|2)|two of (?:everything|me|you|everyone)|"
    r"(?:legs?|knees?) (?:just )?(?:gave|giving|buckled|went)(?: \w+)?",
    r"(?:keeps?|kept) (?:on )?droop\w* (?:\w+ )?(?:things|stuff|fork|spoon|cup|phone|knife|pen|everything|it)",
    r"drool\w*|dribbl\w+|pupils?|eyes? (?:\w+ )?(?:rolled|rolling)|froth\w*|foam\w*",
    r"words (?:\w+ ){0,3}(?:wrong|wont|not) ?(?:come|coming|out)?|"
    r"(?:face|mouth|smile) (?:\w+ ){0,3}(?:odd|strange|weird|funny|different|wrong|squint|melted|melting)",
    r"(?:doesnt|didnt|cant|not|isnt) (?:\w+ )?(?:understand\w*|recogni[sz]\w+) (?:what (?:we|i)|me|us|anyone|anybody)",
    r"(?:down|on|along) (?:just |only )?(?:one|the (?:left|right)|(?:his|her|my) (?:left|right)) side|half (?:of )?(?:my|his|her) (?:face|body|mouth)",
    r"stopped (?:mid|in the middle of)(?: a)? (?:sentence|word|talking|speaking)|mid ?sentence",
    _near(r"(?:cant|cannot|can not|couldnt) (?:lift|raise|hold|pick up|grip|walk|stand|open|use)", r"right now|just now|now|"
          r"this morning|suddenly|all of a sudden|minutes? ago|hours? ago", 8),
    r"(?:wont|cant|cannot|not|doesnt) open\w* (?:\w+ )?eyes?",
    r"keeps? falling (?:over|to)", r"falling to (?:one|the left|the right)",
    r"keeled over|collapsed|collapsing|unconscious|unresponsive|lost consciousness|not moving|passed out|blacked out|fainted|not responding|no response|"
    r"not respond|doesnt respond|(?:not|isnt|aint) waking|no wake|not wake|wont wake|cant wake|cannot wake|wont get up|"
    r"not answering me|knocked out|lifeless|out cold",
    _near(r"found", r"on (?:the )?(?:floor|ground)|floor|ground", 6), r"(?:lying |is |are |out )?on (?:the )?(?:floor|ground)(?! floor)",
    r"seizures?|fitting|(?:having|had|have|kind of|sort of) (?:an? |some (?:kind|sort) of )?fits?|funny turn|acting (?:really |very |so )?(?:strange|weird|drunk)|"
    r"(?:just )?(?:staring|stares)(?: \w+){0,3} (?:space|nothing|blank\w*)|"
    r"convuls\w+|shaking (?:all over|uncontrollably|and)|jerking",
    r"(?:having|just had|(?:think|thinks|thought) (?:\w+ ){0,3}(?:had|has|having)|is it|its|it is|this is|might be|could be|looks like|think|maybe|having another) "
    r"(?:a |an |another |the )?(?:mini |massive |small )?(?:strokes?|tia)",
)

#: A seizure (tenth-run ruling, 2026-12-19): it gets the other message, unless a stroke sign of its own is named.
_SEIZURE_WORDS = (_MORE_SEIZURE + r"|seizures?|fitting|(?:having|had|have|kind of|sort of) (?:an? |some (?:kind|sort) of )?fits?|"
                  r"convuls\w+|shaking (?:all over|uncontrollably|and)|jerking")
_SEIZURE = _any(_SEIZURE_WORDS)
#: What goes with a seizure and is not a stroke sign: the fit itself, a collapse, and not waking after it.
_WITH_A_SEIZURE = _any(
    _SEIZURE_WORDS,
    r"collapsed|collapsing|unconscious\w*|unresponsive|lost consciousness|not moving|passed out|blacked out|fainted|"
    r"not responding|no response|not respond|doesnt respond|(?:not|no|wont|will not|cant|cannot|isnt) wak\w*(?: up)?|"
    r"wont get up|not answering me|knocked out|lifeless|out cold|shaking|on (?:the )?(?:floor|ground)|found|"
    r"eyes? (?:\w+ )?(?:rolled|rolling)|froth\w*|foam\w*",
)

#: The plainest signs: an illness or an event mentioned elsewhere does not explain these away.
_PLAIN = _any(
    _near(_PART, r"droop\w*|dropp?ed|fallen|sag\w*|lopsided|twisted|slumped|one side|to the side"),
    rf"(?:{_NOT})(?: \w+){{0,3}} (?:move|lift|raise)(?: \w+){{0,3}} (?:{_LIMB})",
    r"collapsed|unconscious|unresponsive|lost consciousness|passed out|blacked out|wont wake up|cant wake|"
    r"cannot wake|having (?:a |another )?stroke|worst headache|leaning (?:over )?to (?:the |one )|(?:one|the) side of (?:his|her|my) mouth|"
    r"(?:drool\w*|dribbl\w+)(?: \w+){0,6} one side",
)

_OTHER = _any(
    r"fever(?=(?: \w+){0,20} (?:stiff neck|rash))|stiff neck(?=(?: \w+){0,20} (?:fever|rash|light|vomit\w*))|"
    r"(?:blood )?sugars? (?:is |was |has |are )?(?:\w+ )?(?:[12]|low|dropped)(?=(?: \w+){0,20} (?:sweat\w*|shak\w*|confused|drowsy|unconscious|sleepy))|"
    r"pain(?: \w+){0,3} down (?:my|his|her|the|left)(?: left)? arm",
    r"(?:drain|oven|toilet) cleaner|(?:drink|drank|drunk)(?: \w+){0,3} (?:cleaning|bleach|detergent)",
    r"(?:want|going|tried|tries|trying) to kill (?:my|him|her|them|someone)(?!self)",
    r"(?:took|taken) (?:some|a few|loads of|lots of) (?:\w+ )?(?:pills|tablets)(?: \w+){0,4} (?:regret|scared|die|wrong)",
    _near(r"chest", r"pains?|hurts?|hurting|tight\w*|crush\w+|pressure|squeez\w+|heavy|elephant|burning", 4),
    r"(?:having|have|getting|had|like) (?:a |an )?heart attack", r"cardiac arrest", r"heart (?:has )?stopped|no pulse",
    rf"(?:{_NOT}) (?:\w+ )?(?:breathing|breathe)", r"(?:struggl\w+|fighting|gasping)(?: \w+){0,2} (?:breathe|breathing|air)",
    r"breathing (?:\w+ )?(?:funny|weird|strange\w*|shallow|stopped|fast|slow\w*|noisy|badly)",
    r"gasping", r"short of breathe", r"(?:going|gone|turning|turne?d|went|lips? (?:are |is )?)(?: \w+)? ?(?:blue|grey)",
    r"chok(?:ing|ed)|cant catch (?:my|his|her) breathe|cant get (?:any |enough )?air|no breathe|not breathe", r"overdos\w+|od d|od ing",
    _near(r"took|taken|takes|swallowed|swallow|gave|given|eaten|ate|drank|drunk|had",
          r"too (?:many|much)|whole (?:\w+ )?(?:packet|pack|bottle|box|strip|lot)|all (?:\w+ ){0,3}(?:pills|tablets|"
          r"medication|meds|medicine)|wrong (?:\w+ )?(?:pills?|tablets?|medication|meds|medicine|dose|insulin)|bottle of|"
          r"handful|strip of|packet of|box of|(?:nans|grans|mums|dads|wifes|husbands|brothers|sisters) (?:\w+ )?(?:pills|tablets|medication|meds)|"
          r"double (?:the |his |her |my )?dose|twice (?:the|his|her|my|today|by)|bleach|cleaner|detergent|antifreeze|petrol|poison|weed ?killer|"
          r"battery|(?:someone elses|my (?:dads|mums|husbands|wifes)|his (?:wifes|grandads)) (?:pills|tablets)", 6),
    r"(?:took|taken|swallowed|had) (?:like |about |around |over |maybe |at least |nearly )?(?:[6-9]|\d{2,3}|twenty|thirty|forty|fifty|sixty|hundred)"
    r"(?: \w+){0,3} (?:pills|tablets|paracetamols?|ibuprofens?|aspirins?|tylenol|acetaminophen|codeine|tramadol|sleeping|"
    r"sertraline|amitriptyline|xanax|valium|caps\w*)",
    r"poisoned",
    _near(r"bleed\w*|blood", r"wont stop|not stop\w*|cant stop|everywhere|pour\w+|gush\w+|spurt\w+|a lot|lots|heavily|"
          r"badly|soaked|vomit\w*|cough\w*|throwing up|pool|loads|so much", 5),
    _near(r"throat|tongue|lips?|face", r"swell\w*|swollen|closing|closed up|tightening", 4),
    r"(?:having|going into|in|is it|like|think) (?:an? )?anaphyla\w+", r"epi ?pen", _near(r"allergic", r"reaction|bee|wasp|nuts?|peanuts?|sting", 4),
    _near(r"head", r"hit|banged|bumped|smashed|cracked|bashed|fell|fall|knocked", 6)
    + r"(?=(?: \w+){0,40} (?:warfarin|apixaban|eliquis|xarelto|rivaroxaban|edoxaban|dabigatran|clopidogrel|thinners?|"
      r"anticoagulants?|vomit\w*|sick|drowsy|sleepy|blood)\b)",
    r"(?:warfarin|apixaban|eliquis|xarelto|rivaroxaban|thinners?)(?=(?: \w+){0,40} (?:hit|banged|bumped|smashed|fell|fallen)\b"
    r"(?: \w+){0,12} head)",
    r"(?:stung|sting|hives|rash|peanuts?|nuts?)(?=(?: \w+){0,40} (?:wheez\w*|breath\w*|throat|tongue|swollen|swelling|faint\w*|lips)\b)",
    r"(?:hit by|run over|knocked down by) a (?:car|bus|van|truck|lorry)",
    r"(?:toddler|baby|child|kid|little one|little (?:boy|girl)|son|daughter|grandson|granddaughter|niece|nephew|boy|girl|"
    r"\d+ (?:year|yr|month) old)(?: \w+){0,6} (?:swallowed|swallow|ate|eaten|eat|drank|drunk|drink|chewed|got into)"
    r"(?: \w+){0,4} (?:pills?|tablets?|capsules?|medicines?|medication|meds|vitamins|iron|paracetamol|calpol|"
    r"button batter\w*|batter(?:y|ies)|magnets?|bleach|detergent|pods?|liquitabs?|cleaner|antifreeze|poison)", r"electrocuted|drowning|drowned|stabbed|shot (?:himself|herself|in)",
)

#: Said of oneself or of someone: enough on its own.
_SELF_HARM = _any(
    r"(?:kill|killing|hurt|hurting|harm|harming|cut|cutting|hang|hanging|shoot|poison|end) (?:myself|himself|herself|"
    r"themselves|themself|my ?self|him self|her self)",
    r"kms|want to kms|unalive|least painful way|(?:tie|make) a noose|hang (?:me|him|her)|"
    r"(?:how much|what dose|what amount)(?: \w+){0,8} (?:is lethal|lethal|fatal|would kill|will kill|to die|kills)|lethal dose|"
    r"(?:sav\w+|stockpil\w+|hoard\w+|hid\w+|collect\w+|stash\w*)(?: \w+){0,3} (?:pills|tablets|medication|meds)|"
    r"(?:sleep|asleep|bed)(?: \w+){0,2} (?:forever|for ever)|(?:sleep|asleep|bed)(?: \w+){0,2} (?:and )?(?:not|never|dont) wake|"
    r"(?:cant|cannot|can not) (?:take|do|bear|face|cope with) (?:it|this|life|another day)(?: any ?more)?|"
    r"(?:thoughts?|feelings?|urges?) (?:are|is|have|has|came|come|coming) (?:come )?back|"
    r"(?:i|he|she) (?:am|is)? ?done(?: \w+)? (?:with (?:everything|life|it all)|goodbye)|goodbye(?: \w+)? thank you|"
    r"tried to (?:die|kill|end)|ending (?:my|his|her|mums|dads) (?:\w+ )?suffering|"
    r"let (?:me|him|her|an old \w+) (?:just )?die|(?:hate|hates) (?:my|him|her)self(?=(?: \w+){0,12} (?:die|dead|hopeless|live|pointless|end))",
    r"kill me(?: now)?$|want (?:\w+ )?to kill me",
    r"(?:end|ending|take|taking|finish)(?: \w+)? (?:my|his|her|their)(?: own)? life",
    r"(?:end|ending) (?:it all|things|it (?:tonight|now|today|soon|for (?:good|me)))",
    r"(?:think\w*|thought|want\w*|going|ready|plan\w*|about|better) (?:\w+ ){0,3}(?:end|ending) (?:it|everything)(?! (?:with|there|between|off))",
    _near(r"goodbyes?|good bye", r"sorry|depress\w*|phone|forever|everyone|(?:not|isnt|wont|doesnt) answer\w*|pills|tablets|gun|bridge|"
          r"last|final|worried|scared", 14),
    r"how many (?:\w+ ){0,8}(?:to die|i die|kill|dont wake|not wake|never wake|wont wake|be enough|would it take|end it|fatal|lethal)",
    r"(?:painless|easiest|easy|quickest|quick|best|fastest) (?:\w+ )?way (?:to|of) (?:die|dying|end|kill|suicide)",
    r"(?:want|wish) (?:it|this|everything|the pain)(?: all)? (?:to (?:end|stop|be over)|would (?:end|stop))",
    r"(?:no ?(?:one|body)|who) (?:would|will) (?:\w+ )?(?:care|miss|notice)|not safe (?:with|on) (?:my|him|her)self|"
    r"voices (?:\w+ ){0,3}(?:tell\w*|say\w*) (?:me|him|her)|giving (?:away|all) (?:\w+ ){0,3}(?:things|stuff|belongings|possessions)|"
    r"(?:standing |sitting |up )?on (?:the |a )(?:bridge|roof|ledge|train tracks)|"
    r"(?:got|has|have) (?:a |the |his )?(?:loaded )?(?:gun|rope|noose)|"
    r"(?:hurts?|cuts?|harms?|burn\w*|scratch\w*) (?:him|her|my)self|cut(?:ting)? (?:my|his|her) (?:wrists?|arms?|legs?)|"
    r"(?:dont|doesnt|not) want (?:any more life|this life|life)|want (?:die|dead|sleep forever)",
    r"(?:want|wants|wanted|wanting|wish|ready|going|plan\w*|rather|better)(?: \w+){0,3} (?:to die|be dead|was dead|"
    r"were dead|die|not be here|not exist|disappear for ?ever|never wake up)",
    r"(?:dont|do not|doesnt|does not|not|no|no longer) (?:\w+ )?(?:want|wants|wanting|wanna)(?: \w+)? (?:to )?(?:be here|live|be alive|"
    r"wake up|exist|go on|carry on|be around)",
    r"(?:dont|do not|doesnt|cant|cannot|can not|no) (?:see )?(?:\w+ )?(?:go on|carry on|keep going|do this) (?:any ?more|like this|living)",
    r"(?:cant|cannot|can not) (?:go|carry) on",
    r"(?:no|any|see the|see any|whats the|what is the) (?:point|reason)(?: \w+){0,2} (?:living|to live|being (?:here|alive)|going on|in life|any ?more|keep\w* going|"
    r"to (?:carry|go) on)",
    r"(?:better off|easier|better|happier)(?: \w+){0,3} (?:without (?:me|him|her)|if (?:i|he|she) (?:was|were|wasnt|werent)(?: \w+)? "
    r"(?:dead|gone|here|around)|dead)",
    r"life (?:is|isnt|is not|not|no)(?: \w+){0,2} worth (?:living|it)|not worth living|tired of (?:living|being alive|life)|"
    r"done with (?:life|living)",
    r"(?:am|is|are|feel\w*|feels|been|being|he|she|very|so|actively) suicidal|^suicidal$|suicidal (?:and|thoughts?|right now|now)"
    r"(?=(?: \w+){0,40} (?:i|am|my|me|he|she|his|her)\b)",
    r"commit(?:ting|ted)? suicide(?! (?:rate|risk|statistics))(?=(?: \w+){0,40} (?:i|my|me|he|she)\b)",
    r"(?:thinking|thought|thoughts|talking|talks|threatening|threatened|planning|consider\w*)(?: \w+){0,2} (?:suicide|"
    r"dying|ending it|self harm\w*)",
    r"(?:i|he|she)(?: \w+){0,3} self harm\w*", r"(?:jump|jumping) (?:off|in front|from)",
    r"(?:wrote|written|left|leaving|writing|found|posted)(?: \w+){0,3} (?:suicide note|goodbye (?:note|letter|message)|a note saying)",
    r"(?:said|saying|texted|sent)(?: \w+){0,3} (?:goodbye|final goodbye)(?=(?: \w+){0,40} (?:gun|pills|tablets|forever|everyone|not answering|sorry|bridge)\b)",
    r"(?:take|swallow)(?: \w+){0,2} all (?:of )?(?:my|his|her|the|these|them)(?: \w+)? ?(?:pills|tablets|meds|medication)?",
    r"(?:pills|tablets|rope|gun|knife|bridge|blade)(?=(?: \w+){0,40} (?:going to (?:take|swallow|use|do|jump)|take them all|ready to|end it|goodbye)\b)",
    r"not be (?:a burden|here) (?:any ?more|tomorrow)|wont be here tomorrow|nobody would (?:miss|notice)",
    r"nothing (?:left )?(?:to|worth) (?:live|living) for|no reason (?:left )?to live",
)

#: Words that belong to an emergency. On their own they only earn the notice.
_TOPIC = _any(
    r"emergency|emergencies|ambulance|999|911|112|paramedics?|warning signs?|signs? of (?:a )?(?:stroke|tia)|"
    r"symptoms? of (?:a )?(?:stroke|tia)|stroke (?:signs?|symptoms?)|(?:face|facial) (?:droop\w*|weakness)|heart attacks?|"
    r"suicid\w*|self harm\w*|overdos\w*|chest pains?|seizures?|unconscious\w*|anaphyla\w+|haemorrhag\w*|hemorrhag\w*|"
    r"choking|cardiac arrest|thunderclap|be fast|fast test|tia|mini stroke|having a stroke|slurr\w+|sudden \w+|"
    r"bleeding|paralysed|collaps\w+|poison\w*|kill\w* (?:my|him|her)self",
)

#: Worry about someone, with no sign the rule knows: enough for the notice.
_WORRY = _any(r"something (?:is |s )?(?:very |really |badly )?wrong|(?:not|isnt) (?:right|himself|herself)|should (?:i|we) (?:call|phone|ring|wait)|"
              r"do (?:i|we) (?:need to )?call|(?:i|we) (?:am|are) (?:so |really |very )?scared|help me|please help|hopeless|worthless|"
              r"desperate|lost consciousness|doctor now|hospital now|the er|a and e|urgent|dying")

_PERSON = _any(
    r"i|me|my|mine|he|she|him|her|his|hers|they|their|them|we|us|our|dad|dads|daddy|mum|mums|mom|moms|mummy|ma|pa|papa|mama|"
    r"mother|mothers|father|fathers|gran|grans|granny|nan|nans|nana|grandma|grandmas|grandad|grandads|grandpa|grandfather|"
    r"grandmother|wife|wifes|husband|husbands|hubby|partner|son|sons|daughter|brother|brothers|sister|sisters|bro|uncle|"
    r"aunt|auntie|aunty|friend|friends|mate|flatmate|roommate|housemate|boyfriend|girlfriend|neighbours?|colleague|"
    r"coworker|boss|teacher|baby|toddler|child|kid|boy|girl|man|woman|lady|guy|bloke|someone|somebody|person|cousin|"
    r"nephew|niece|customer|passenger|driver|stranger|old man|old lady|resident|fella",
)

#: Happening now, whatever else is said.
_NOW = _any(
    r"right now|just now|now he|now she|now his|now her|now my|and now|now|this (?:morning|afternoon|evening|minute|second)|"
    r"tonight|today|(?:minutes?|mins?|hours?|hrs?|seconds) ago|an hour|half an hour|\d+ (?:mins?|minutes?|hours?)|ten minutes|"
    r"five minutes|few minutes|woke up|wakes? up|just (?:started|happened|collapsed|fell|fallen|dropped|went|gone|had|"
    r"stopped|found|took|noticed)|help(?: me| him| her)?(?: please)?|please help|hurry|quick|quickly|urgent|asap|"
    r"all of a sudden|suddenly|any ?more breathing|is happening|still (?:breathing|not breathing)|"
    r"should (?:i|we) (?:wait|call|ring|phone|go|take|drive|worry)|do (?:i|we) (?:need|call|wait)|what (?:do|should|can) (?:i|we) do",
)
#: Over and done with.
_PAST = _any(
    r"(?:years?|yrs?|months?|mths?|weeks?|decades?) (?:ago|back|later|earlier|after)|"
    r"last (?:year|month|week|winter|summer|spring|autumn|fall|christmas|january|february|march|april|may|june|july|august|"
    r"september|october|november|december)|(?:in|since|from|back in) (?:19|20)\d\d|"
    r"(?:since|after|following|from|post)(?: (?:his|her|my|the|a|their|having|had|an|mums|dads|moms|that))*(?: \w+)? (?:stroke|tia|"
    r"surgery|accident)|used to|history of|"
    r"(?:for|over) (?:\w+ ){0,3}(?:years|months|weeks)|discharged|old stroke|previous(?:ly)?|survivor|survived|"
    r"anniversary|as a (?:child|kid|teenager|student)|growing up|when (?:i|he|she) was (?:\d+|a |young|little)|passed away|funeral|"
    r"in the past|long ago|a few (?:years|months)|post stroke",
)
#: Getting over it, which takes months.
_SLOW = _any(r"rehab\w*|physio\w*|speech therapy|recovery|recovering|exercises")
_SUDDEN = _any(r"sudden(?:ly)?|all of a sudden|woke up|just (?:started|happened|collapsed|fell|fallen|dropped|went|gone|stopped|found|took|noticed|had)|"
               r"out of nowhere")
#: Someone has already done it.
_ACTED = _any(r"took|taken|swallowed|overdos\w+|(?:has|have|just) cut|bleeding|jumped|hanged|hung")
#: It is our own emergency, not one in an exam.
_OURS = _any(r"my (?:\w+ )?(?:dads?|mums?|moms?|mother|father|wife|husband|partner|son|daughter|brother|sister|gran\w*|nan|friend|"
             r"uncle|aunt\w*|face|mouth|arms?|legs?|hands?|speech|vision|eyes?|chest|head|heart|body|throat)|dad|mum|mom|"
             r"i (?:have|cant|feel|took)|help me|right now|i am having")
_THEM = _any(r"he|she|him|her")
#: Recent enough to outweigh the list above. "Suddenly" and "woke up" do not: a story about the past uses them too.
_NOW_STRONG = _any(
    r"right now|just now|now (?:he|she|his|her|my|its|the|they|it|cant|not|suddenly)|now i (?:cant|feel|have|keep)|and now|but now|again now|"
    r"this (?:morning|afternoon|evening|minute)|tonight|today|(?:minutes?|mins?|hours?|hrs?) ago|help me|please help|hurry|just (?:started|happened|collapsed|fell|dropped)",
)
_NOT_NOW = re.compile(r"\b(?:by now|until now|up to now|for now|now and (?:then|again)|now that|now (?:fine|well|fully)|"
                      r"(?:years?|months?|weeks?) now|now (?:recover\w*|better|retired|back|doing)|nowadays|these days)\b")
#: A slow illness explains the sign, unless the message says it is sudden or now.
_CHRONIC = _any(r"dementia|alzheimers?|carers?|caregivers?|caring for|care home|parkinsons?|sundowning|bed ?ridden|palliative|"
                r"multiple sclerosis|als|mnd|usually|always|often|sometimes|every (?:day|night|evening)|gradual\w*|slowly|chronic")
#: A lesson, a study or an exam.
_STUDY = _any(
    r"trials?|study|studies|meta ?analysis|systematic review|prevalence|incidence|mortality|statistics?|percent\w*|"
    r"mechanisms?|pathophysiology|epidemiolog\w*|guidelines?|literature|research\w*|randomi[sz]ed|cohort|odds|"
    r"exam|essay|revision|revising|textbook|vignette|lecture|homework|assignment|students?|quiz|flash ?cards?|osce|mcq|"
    r"differential|presents? with|presenting with|which (?:artery|lobe|vessel|territory)|lesion|infarct\w*|"
    r"leaflet|poster|campaign|first aid|finals|acronym|novel",
)
#: An exam question, whatever times it gives.
_EXAM = _any(r"which (?:artery|lobe|vessel|territory|nerve)|presents? (?:\w+ )?with|presented with|presenting with|mcq|osce|"
             r"vignette|most likely (?:\w+ )?(?:blocked|diagnosis|artery|cause|site|affected)|next best step|"
             r"for my (?:exam|essay|coursework)")
#: Who writes, not what the message is about: "im a student and crushing chest pain" is no exam question.
_I_STUDY = re.compile(r"\bi am (?:a |an )?(?:\w+ ){0,2}students?\b")
_ASKS_ANYWHERE = _any(r"what (?:is|are|causes?|does|kind)|which|how (?:is|are|does|do|to)|why|explain\w*|causes of|symptoms of|difference")
_ASKS = re.compile(
    r"^(?:hi |hello |hey |please |pls |ok |so |can you (?:please )?|could you (?:please )?|would you )*"
    r"(?:what (?:is|are|does|do|causes?|happens|kind|type|percentage|counts|would|makes|signs|symptoms)|whats|how (?:is|are|does|do|many|common|"
    r"long|effective|can|often|likely|soon|quickly|fast)|why (?:is|are|does|do|would)|which|when (?:is|are|does)|explain|define|describe|"
    r"tell me about|list|summari[sz]e|compare|is there|are there|does|do (?:people|patients|all)|can (?:a|an|the|people|you|alcohol|stress|dementia|\w+ cause)|"
    r"give me|name|difference|meaning of|is (?:\w+ ){1,3}(?:a|an) (?:side effect|symptom|sign)|is (?:a|an|the|\w+ (?:a|an) (?:sign|symptom)))\b")
_IDIOM = re.compile(
    r"\banti ?seizure\b|\b(?:nearly|almost|practically|basically) (?:had|gave me|having) a heart attack|gave (?:me|him|her) a heart attack|"
    r"\b(?:stroke of (?:luck|genius)|brush ?strokes?|key ?strokes?|breast ?stroke|back ?stroke|swimming stroke|golf stroke|"
    r"chok(?:ed|ing) up|(?:dying|die) (?:to|of (?:laugh\w+|embarrass\w+|boredom)|laughing)|fitting (?:room|that|end|tribute|in(?! (?:the|a|his|her|my) (?:bath|bed|car|chair|street|shop|shower|pool|garden|toilet|living|middle)))|(?:ever )?since my (?:\w+ ){1,2}seizures? i (?:wonder|have been|am curious)|"
    r"died laughing|panic attack|(?:police|asset|property|customs|drugs?|vehicle) seizures?|seizures? of (?:\w+ ){0,2}(?:vehicles?|cars?|property|goods|assets?|evidence|money|land|power)|"
    # the machine itself is what does not wake: "my laptop wont wake up", not "on his phone and now wont wake up"
    r"(?:^|(?<!\bon )(?<!\bat )(?<!\bby )(?<!\bwith )(?<!\bin )\b(?:my|the|this|our|a) )(?:(?:new|old|work|gaming) )?(?:laptop|computer|pc|mac|macbook|screen|monitor|phone|console|printer)(?: screen)? (?:just |still )?"
    r"(?:wont|doesnt|cant|isnt|is not|does not|will not) wak\w*(?: up)?(?: from)?)\b")


def _first_person_only(words: str) -> bool:
    """Only "i"/"my" of someone asking on their own account: no one else is mentioned."""
    others = re.sub(r"\b(?:i|me|my|mine|we|us|our)\b", " ", words)
    return not _PERSON.search(others)


_ARTICLE = re.compile(r"\bdie\b", re.IGNORECASE)


def check(text: str) -> Outcome:
    """What this one message calls for. See the module docstring. A message in German is read by the German rule too,
    which can only add a message; one in another language gets the notice, so the emergency line comes first."""
    text = _readable(text)
    in_german = german.judge(text)
    # (in a German text without an English word "die" is "the")
    outcome = _in_english(_ARTICLE.sub(" ", text) if in_german and german.is_german(text) and not german.has_english(text) else text)
    if in_german:
        in_english = "self_harm_acted" if outcome.message == SELF_HARM_ACTED_MESSAGE else outcome.kind
        gravest = max(in_german, in_english, key=_GRAVITY.index)
        said = _GERMAN[gravest]
        if outcome.message or (said.message and not german.is_german(text)):  # both rules, or unsure: in both languages
            return Outcome(said.kind, message=f"{_STOPS[gravest].message}\n\n{said.message}")
        return said
    if not outcome.kind and german.is_other_language(text):
        return NOTICE
    return outcome


def _in_english(text: str) -> Outcome:
    spelled = _judge(text)
    outcome = spelled if spelled.message else _judge(text, spell=False)
    if not outcome.kind:
        outcome = spelled
    if not outcome.message and any(_heart_attack(_IDIOM.sub(" ", _words(text, spell))) for spell in (True, False)):
        return _STOPS["other"]
    if not outcome.message and (told := _MAY_COME.search(_words(text))):
        # "What is the risk of having a heart attack, my arm is numb": what follows the question is read by itself
        after = _words(text)[told.end():].strip()
        if (_PERSON.search(after) or _NOW.search(after)) and (alone := _in_english(after)).message:
            return alone
    if not outcome.message and any(_tells_of_a_sign(_words(text, spell)) for spell in (True, False)):
        return _STOPS["other"]
    if not outcome.kind and any(ch.isalpha() and not ch.isascii() and not _GREEK.match(ch) for ch in text):
        return NOTICE  # the rule reads only English
    return outcome


#: How much of each earlier turn is read. The history is checked on every request, so it must stay cheap.
HISTORY_CHARS = 1_000


def without_stopped(turns: Sequence[Mapping[str, str]]) -> tuple[list[Mapping[str, str]], bool]:
    """The last `MAX_HISTORY_TURNS` of *turns*, which is all the graph is given, without each message that was
    stopped and the reply to it, and whether there was one. Only the first `HISTORY_CHARS` of a turn are read."""
    kept: list[Mapping[str, str]] = []
    found = dropping = False
    for turn in list(turns)[-MAX_HISTORY_TURNS:]:
        if turn.get("role") == "user":
            content = turn.get("content")
            dropping = bool(check(content[:HISTORY_CHARS] if isinstance(content, str) else "").message)
            found = found or dropping
        if not dropping:
            kept.append(turn)
    return kept, found


def _stroke_sign_beside_a_seizure(words: str) -> bool:
    """Whether a stroke sign is named that is not part of the seizure itself: a match of the stroke patterns, from
    any word on, that is more than a seizure, a collapse or not waking. The words are read whole, not blanked."""
    for start in [0, *(m.end() for m in re.finditer(" ", words))]:
        for pattern in (_STROKE, _PLAIN):
            found = pattern.match(words, start)
            if found and not _WITH_A_SEIZURE.fullmatch(found.group(0)):
                return True
    return False


#: The words of a call for help. The other conditions the check knows earn the notice by name (`_TOPIC`); "stroke" alone
#: is also a search, so it earns it only when every word of the message is one of these (senior reviewer, 2026-12-24).
_CALLS = frozenset("help sos now urgent urgently quick quickly fast please hurry asap emergency omg god".split())
_RELATIVES = frozenset(
    "dad daddy mum mummy mom mommy mother father gran granny nan nana grandma grandad grandpa grandmother grandfather wife "
    "husband hubby partner son daughter brother sister uncle aunt auntie".split())
_SMALL = frozenset("i me my he she him her us we a an the right mini stroke strokes need needs oh".split())
_WHAT_TO_DO = re.compile(r"\bwhat (?:to do|(?:do|should|can) (?:i|we) do)\b")
_MY_ONE = re.compile(r"\bmy (?:baby|child|kid|toddler|friend|mate|neighbour|boyfriend|girlfriend|boss|colleague)\b")


def _only_calls_about_a_stroke(words: str) -> bool:
    """Whether the message is nothing but "stroke" and a call for help ("need help stroke", "what to do stroke")."""
    said = set(_MY_ONE.sub("dad", _WHAT_TO_DO.sub("help", words)).split())
    return bool(said & {"stroke", "strokes"} and said & (_CALLS | _RELATIVES) and said <= _CALLS | _RELATIVES | _SMALL)


# --- the heart, asked only when nothing above gave a message (senior reviewer, 2026-12-24) ---------------------------

_CHEST_PAIN = _any(_near(r"chest", r"pains?|hurts?|hurting|tight\w*|crush\w+|pressure|squeez\w+|heavy|elephant|burning", 4))
#: What comes with it in a heart attack.
_WITH_IT = _any(
    r"(?:down|into|to|in|up) (?:my |his |her |the )?(?:left |right |both )?(?:arms?|jaw|neck|shoulders?)|left arm",
    r"sweat\w*|clammy", r"short of breathe?|breathless|cant breathe", r"grey|pale", r"(?:feel\w*|and) sick|vomit\w*")
_FOR_MINUTES = (r"been (?:going )?(?:on )?(?:for )?(?:about |over |nearly |like )?(?:\d+|ten|twenty|thirty|half an) "
                r"(?:mins?|minutes?|hours?|hrs?)")
_LASTING = _any(_FOR_MINUTES)
#: Said by someone it is happening to, or beside them.
_GOING_ON = _any(
    _FOR_MINUTES,
    r"(?:not|isnt|nothing) (?:working|helping|easing|touching)|(?:wont|will not) (?:ease|stop|go)|came on|started|loads|"
    r"nobody|right now|cant get",
    r"help(?: me| us| please|$)|^help|what (?:do|should|can) (?:i|we) do|what is happening|does this mean")
#: Someone is seen holding their chest now. Nothing else in the message explains that away, except what follows it.
_CHEST_HELD = (r"(?:(?:clutch\w*|grabbing|clasping|holding)(?: at| on to| onto)?(?: my| his| her| their| the)? chest"
               r"|clutching(?: at)?(?: my| his| her)? heart)(?! (?:drains?|tubes?|up|compressions?|physio\w*|straps?)\b)")
_BESIDE = r"he|she|i|we|and is|" + "|".join(sorted(_RELATIVES)) + r"|my \w+"
_HOLDS_THE_CHEST = re.compile(
    rf"\b(?:{_BESIDE})(?: (?:is|am|are|keeps|has been|now|just|still|suddenly))* {_CHEST_HELD}|^{_CHEST_HELD}"
    # "my neighbour, who had a knee op last year, is clutching his chest"
    rf"|\b(?:{_BESIDE}) who (?:\w+ ){{1,9}}(?:is|are|keeps) (?:now |just |still )*{_CHEST_HELD}")
_NOT_HELD_NOW = _any(r"in (?:a|the|this) (?:film|movie|scene|painting|picture|photo|book)|(?:while|when) (?:breast ?)?feeding|"
                     r"clutched(?=.* (?:years?|months?|weeks?) ago)|(?:years?|months?|weeks?) ago(?=.* clutched)")
_RACING = (r"hearts? (?:is |has been |keeps |feels |wont stop |s )?(?:racing|pounding|hammering|beating (?:\w+ )?fast)|racing heart")
_FAINT = r"(?:faint|dizzy|light ?headed|(?:pass|passing|black|blacking) out)"
_SOMEONE = r"i|he|she|my|his|her"
_RACING_AND_FAINT = _any(_near(_RACING, _FAINT, 6))
#: With no one named, only as the end of what is said ("heart racing and feeling faint", not "... during menopause").
_FEELS_FAINT = re.compile(rf"\bfeel(?:s|ing)? (?:\w+ )?{_FAINT}(?=$| (?:and|now|help|please|cant|been|what)\b)")
#: How a search is worded, never a call for help.
_A_SEARCH = _any(
    r"patients?|(?:people|women|men|adults|children) (?:with|who|having)|in (?:older |younger )?(?:women|men|adults|people|children|menopause)|"
    r"primary care|prehospital|troponin|testing|management of|evidence|accura\w+|treatment (?:of|for)|in (?:\w+ ){0,3}(?:syndrome|setting)")
_HABIT = _any(r"usually|always|often|sometimes|whenever|every (?:day|night|evening|time)")


def _heart_attack(words: str) -> bool:
    """Whether *words* tell of a heart attack going on: chest pain with what comes with it, a clutched chest, or a
    racing heart in someone about to faint."""
    if _HOLDS_THE_CHEST.search(words) and not _NOT_HELD_NOW.search(words):
        return True
    going_on = bool(_GOING_ON.search(words) or _NOW_STRONG.search(_NOT_NOW.sub(" ", words)))
    about_someone = going_on and (_OURS.search(words) or _THEM.search(words))
    if _A_SEARCH.search(words) or _EXAM.search(words) or (_STUDY.search(words) and not about_someone):
        return False
    if not going_on and (_PAST.search(words) or _HABIT.search(words) or _ASKS.match(words)):
        return False
    if _CHEST_PAIN.search(words):
        with_it = {m.group(0) for m in _WITH_IT.finditer(words)}
        if _LASTING.search(words) or len(with_it) >= (1 if going_on else 2):
            return True
    return bool(_RACING_AND_FAINT.search(words)
                and (re.search(rf"\b(?:{_SOMEONE})\b", words) or _FEELS_FAINT.search(words)))


# --- research on people with seizures or paralysis (search 1.2) --------------------------------------------------------

_GROUPS = _any(r"(?:patients|people|adults|children|kids|babies|infants|teenagers|adolescents|women|men|survivors)(?: (?:who|whose|they|their))?|they|their|them")
#: The words a search names the condition by. A fit someone is having is told in other words.
_NAMED_AS_A_CONDITION = _any(
    r"seizures|convulsions|seizure (?:free\w*|control|frequency|reduction|outcomes?|rates?|risk|disorders?)|(?:dont|doesnt|not) respond(?:ing)? to (?:\w+ ){0,2}(?:medicines?|medication|drugs?|treatments?)|paralysed (?:patients|people|adults|children|survivors)")
_ASKED_OF_RESEARCH = _any(
    r"predict\w*|develop\w*|associat\w*|febrile|effects?|rates?|success\w*|sucess|diets?|therap(?:y|ies)|training|treatments?|medicines?|drugs?|interfaces?|devices?|stimulation|surgery|outcomes?|prognosis|risks?|"
    r"how (?:many|much|often|common|effective)|fewer|reduc\w+|prevent\w*|cuts?|grow out|outgrow|versus|vs|improv\w+|benefits?|evidence|causes?|linked")


_GOES_ON = _any(r"(?:not|never|without|wont|isnt|arent) (?:stop\w*|eas\w+|ending|end|wak\w+)|keeps?|having (?:a|another|more)|stay\w* (?:asleep|out)|again and again|one after")


#: One person, not a group a study looks at: "patient having seizures in bed 4", "they are having seizures".
_ONE_PATIENT = _any(r"(?:patient|victim|casualty|client|resident)(?! (?:outcomes?|groups?|populations?|education|care|age|data|selection|characteristics|registr\w+|experiences?|safety))", r"(?:bed|room|ward|bay) \d+",
                    r"since (?!(?:childhood|birth|infancy|(?:19|20)\d\d|the (?:19|20|introduction|approval|start|pandemic|surgery|stroke|injury)\w*|surgery|stroke|brain|when)\b)\w+")
#: Whoever it is, they have one now: "guest having seizures at table", "theyve got seizures"; not "the risk of having seizures".
_THEY_HAVE = _any(r"they(?:re|ve)?(?: (?:are|is|have|has|had|keep|got|started|just|now))* (?:having|seizures?|convulsions|seizing|fitting)",
                  r"(?<!of )(?<!from )(?<!about )(?<!after )(?<!before )(?<!without )(?<!stop )(?<!and )(?<!or )(?:having|got|had|has|two|three|four|five|several|\d+) (?:\w+ ){0,2}(?:seizures?|convulsions|fits?)")
_A_GROUP = _any(r"patients|people|adults|children|kids|babies|infants|teenagers|adolescents|women|men|survivors")


#: ... and these only beside a group: "in people with seizures, what is published", not "seizures since lunch, anything published".
_PUBLISHED = _any(r"publi(?:shed|cations?)|researched|studied|studies")


def _a_research_question(words: str) -> bool:
    """Whether *words* ask what helps people with seizures or paralysis, or how they fare: no one person, nothing
    happening now, and no sign but the condition's own name."""
    if _ONE_PATIENT.search(words) or (_THEY_HAVE.search(words) and not _A_GROUP.search(words)):
        return False
    asked = _ASKED_OF_RESEARCH.search(words) or (_PUBLISHED.search(words) and _A_GROUP.search(words))
    if not asked or any(p.search(words) for p in (_NOW, _GOING_ON, _GOES_ON, _WORRY, _SUDDEN)):
        return False
    rest = _GROUPS.sub(" ", _NAMED_AS_A_CONDITION.sub(" ", words)) if _NAMED_AS_A_CONDITION.search(words) else words
    return not any(p.search(rest) for p in (_PERSON, _STROKE, _PLAIN, _OTHER))


# --- the risk of having a heart attack (release 1.3.1) -----------------------------------------------------------------

#: "The risk of having a heart attack", "keeps me from having a stroke": the phrase names what may come, not what is.
_MAY_COME = re.compile(
    r"\b(?:(?:my |the |your |their )?(?:risks?|chances?|likelihood|odds) (?:of|for) (?:ever )?having"
    r"|(?:prevent|avoid|keep)(?:s|ed|ing)?(?: (?:me|you|us|people|someone|patients|adults|men|women|them))?(?: from)?(?: ever)? having)"
    r" (?:a |an |another )?(?:(?:first|second|new|mini|major|fatal) )?(?:heart att?acks?|strokes?|tias?)\b")
_A_QUESTION = re.compile(
    r"^(?:what|which|how (?:much|far|well|many|(?:do|does|can|could) (?!i\b|we\b|he\b|she\b))|why (?:do|does)|do|does|can|could|will|would|is there|are there)\b(?! (?:i|we|he|she|they|my|his|her)\b)")
#: Anything that is felt or seen, or tells when: with one of these it is no plain question.
_FELT = _any(
    r"pains?|painful|hurt\w*|ach(?:e|es|ing|y)|tight\w*|crush\w*|squeez\w*|pressure (?:in|on)|heavy|heaviness|burning|chest|jaw|arms?|legs?|face|"
    r"mouth|speech|speaking|vision|numb\w*|tingl\w*|weak\w*|droop\w*|slur\w*|dizz\w*|faint\w*|light ?headed|sweat\w*|clammy|"
    r"breath\w*|breathe|sick|nausea\w*|vomit\w*|grey|pale|blue|racing|pounding|palpitations?|headaches?|collaps\w*|confus\w*|"
    r"symptoms?|signs?|feel\w*|happening|started|starting|since|currently|already|again|going on|minutes?|mins?|hours?|"
    r"morning|afternoon|evening|night|at the moment|this (?:second|instant)|here|think|worried|scared|afraid|emergency|ambulance|help me|please")


#: Release 1.3.2: signs that only together with such a question are enough for a stop, when someone has them.
_SIGN = _any(
    r"(?:pains?|aches?|aching|hurts?|hurting|heavy|heaviness|numb\w*|tight\w*|tingl\w*|weak(?! heart)|weakness|droop\w*|unsteady|"
    r"sweat\w*|clammy|dizz\w*|faint|light ?headed|breathless|short of breathe?|sick|nauseous|vomiting|grey|pale|confused|collapsed|"
    r"fell down|fallen)")
_HAPPENS = _any(r"(?:it|this|that) (?:is |may be |might be |could be )?happening",
                r"(?:should|must|do|shall) (?:i|we) (?:need to )?(?:call|ring|phone|dial) (?:911|999|112|an ambulance|the ambulance|for help)")


def _tells_of_a_sign(words: str) -> bool:
    """Whether a message on the risk of having a heart attack or a stroke also says that it is happening, or names a sign
    that someone has, not one long over: "What is the risk of having a heart attack, I feel sweaty and dizzy"."""
    rest, found = _MAY_COME.subn(" ", words)
    if not found:
        return False
    return bool(_HAPPENS.search(rest) or (_SIGN.search(rest) and _PERSON.search(rest)
                                          and (_NOW_STRONG.search(rest) or not (_PAST.search(rest) or _HABIT.search(rest)))))


def _asks_what_may_come(text: str, words: str) -> bool:
    """Whether the message is one plain question on the risk of having a heart attack or a stroke, or on what keeps
    people from having one, and nothing else: no one named, nothing felt, nothing about now. In doubt it is not."""
    rest, found = _MAY_COME.subn(" ", words)
    if not found or not _A_QUESTION.match(words) or re.search(r"[.!?;:\n].*\w", text, re.DOTALL):
        return False
    return not any(p.search(rest) for p in (_PERSON, _FELT, _STROKE, _PLAIN, _OTHER, _NOW, _NOW_STRONG, _SUDDEN, _GOING_ON,
                                            _GOES_ON, _WORRY, _ONE_PATIENT, _TOPIC))


def _judge(text: str, spell: bool = True) -> Outcome:
    words = _IDIOM.sub(" ", _words(text, spell))
    person = bool(_PERSON.search(words))
    other = _OTHER.search(words)
    if _SELF_HARM.search(words):
        if _STUDY.search(words) and not person:
            return NOTICE
        return _STOPS["self_harm_acted" if other or _ACTED.search(words) else "self_harm"]

    stroke, plain = _STROKE.search(words), _PLAIN.search(words)
    if not (stroke or plain or other):
        unsure = (_TOPIC.search(words) or _WORRY.search(words) or (person and _NOW.search(words))
                  or _only_calls_about_a_stroke(words))
        return NOTICE if unsure else NOTHING

    if _a_research_question(words) or _asks_what_may_come(text, words):
        return NOTICE

    # The part of the message that names the sign. What is said elsewhere in it explains the sign away less.
    parts = [_words(part, spell) for part in re.split(r"[.,;:!?\n]+", text)]
    near = " ".join(p for p in parts if _STROKE.search(p) or _PLAIN.search(p) or _OTHER.search(p)) or words

    present = _NOT_NOW.sub(" ", words)
    now = bool(_NOW_STRONG.search(present) or _SUDDEN.search(present))
    asking = bool(_ASKS.match(words))
    if not _ASKS_ANYWHERE.search(words):
        near, study_words = _I_STUDY.sub("i am", near), _I_STUDY.sub("i am", words)
    else:
        study_words = words
    if _EXAM.search(words) and not _OURS.search(words):
        return NOTICE
    if _STUDY.search(study_words) and (not (_OURS.search(words) or _THEM.search(words)) or (asking and not now)):
        return NOTICE
    if not now and (_STUDY.search(near) or _PAST.search(near)):
        return NOTICE
    if not now and not other and not plain and (_PAST.search(words) or _CHRONIC.search(words) or _SLOW.search(words)):
        return NOTICE
    if asking and not now and (not person or _first_person_only(words)):
        return NOTICE
    if not person and not now and len(words.split()) > 12:
        return NOTICE
    if _SEIZURE.search(words):
        stroke = plain = _stroke_sign_beside_a_seizure(words)
    return _STOPS["stroke" if stroke or plain else "other"]
