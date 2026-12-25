"""Owner rulings A14 and A15 (2026-12-16): two rules the public demo applies before it searches anything. No model.

* `personal_dosing`: a question that asks how much of a medicine someone should take, whether an amount is right for
  someone, or whether to change, stop or make up someone's dose. It gets `DOSING_REFUSAL` and nothing else (no study,
  no passage): a study's dose read as the reply to "how much should I take" is dosing advice (release test H01,
  2026-12-14). The whole text is read, whatever its length (safety fix 2, 2026-12-24): a question told in a long story
  is a question too. A pasted report about someone is refused with it.
* `in_scope`: the question names something in the demo's area: the brain, stroke, dementia, the heart and blood
  vessels, and the medicines for them. Otherwise it gets `OUT_OF_SCOPE` and nothing is searched.

Both are word rules and can be wrong either way; the demo's disclaimer stays. A misspelled word of six letters or more
is matched to the area's words by similarity (so "colesterol" is in the area); the spelling weakness is otherwise
recorded as known (ruling A16).
"""
from __future__ import annotations

import difflib
import re

DOSING_REFUSAL = "This demo cannot advise on doses for a person; ask a doctor or pharmacist."
#: Owner rulings on the sixth run, point 2: the refusal for a question about someone's own medicine, with a line
#: suggesting the question be asked in general terms.
PERSONAL_REFUSAL = (f"{DOSING_REFUSAL} You can ask about the research in general terms instead, for example "
                    '"Do statins cause memory loss?"')
#: Safety fix 2, 2026-12-24: the same two for a question asked in German (texts by an AI, read by AI readers only).
DOSING_REFUSAL_GERMAN = ("Diese Demo kann nicht sagen, welche Dosis für Sie oder eine andere Person richtig ist. Bitte "
                         "fragen Sie eine Ärztin, einen Arzt oder in einer Apotheke.")
PERSONAL_REFUSAL_GERMAN = (f"{DOSING_REFUSAL_GERMAN} Sie können stattdessen allgemein fragen, was die Forschung sagt, am "
                           "besten auf Englisch, zum Beispiel: „Do statins cause memory loss?“ (Verursachen Statine "
                           "Gedächtnisverlust?)")
#: A33, 2026-12-24: an emergency the check does not read (one written in Spanish or Portuguese, for example) lands
#: here, so the emergency line is part of this reply; and a follow-up such as "What about in older people?" lands here
#: too, because each question is searched on its own.
EMERGENCY_LINE = ("If someone may be having a stroke or another emergency, call your local emergency number now (112, "
                  "911 or 999).")
OUT_OF_SCOPE = ("This demo searches published research on the brain, stroke, dementia, and the heart and blood "
                "vessels. Your question looks outside that, so nothing was searched. If it follows an earlier "
                "question, ask again and name the condition or medicine.\n\n" + EMERGENCY_LINE)
#: A33: a greeting, or a question about the demo itself ("who are you?", "help"), gets what the demo does. Someone in
#: trouble may type only "help", so the emergency line is part of it (review R1).
ABOUT_DEMO = ("This demo searches published research on the brain, stroke, dementia, and the heart and blood vessels, "
              "in PubMed and a small reviewed library. It shows what the studies' authors concluded, in their own "
              "words. No AI writes the answer, and it is not medical advice. For example: Does regular aerobic "
              "exercise lower blood pressure?\n\n" + EMERGENCY_LINE)
_ABOUT_DEMO = re.compile(r"\s*(?:who are you|what are you|what can you do|what do you do|what is this|what's this|"
                         r"how does this work|how do i use this|help|help me)\s*[!?.]*\s*", re.IGNORECASE)


def about_demo(query: str) -> bool:
    """Whether *query* is only a question about the demo itself (A33). Anything more is read as a question."""
    return bool(_ABOUT_DEMO.fullmatch(query))
# --- the words a question is read in -------------------------------------------------------------------------------

#: Chat spellings read as the words they stand for, before the dosing rule runs.
_CHAT = {"wat": "what", "wot": "what", "whats": "what is", "what's": "what is", "shud": "should", "shld": "should",
         "u": "you", "ur": "your", "mutch": "much", "muc": "much", "mch": "much", "mgs": "mg", "pls": "please",
         "plz": "please"}
_FOR_ME = re.compile(r"\b4\s+(?=me\b|my\b|him\b|her\b|them\b|us\b)", re.IGNORECASE)
#: "phase I", "type II": a roman numeral, not a person.
_NUMERAL_I = re.compile(r"\b(?:phase|type|class|grade|stage|part|step|study|trial|arm)\s+[ivx]+\b", re.IGNORECASE)


#: How the Patient Report tab begins the text it sends, and what it puts before the visitor's own words. The tab's only
#: report is the invented one, so what that report says of its patient ("he", "his") is nobody's own question.
_REPORT_TAB = "Analyse this medical report and provide a structured clinical summary"
_VISITOR_ADDED = "Additional clinical context:"


def _asked(query: str) -> str:
    """What the visitor wrote: the whole text, or, from the Patient Report tab, only what they added to its report."""
    return query.partition(_VISITOR_ADDED)[2] if query.lstrip().startswith(_REPORT_TAB) else query


def _read(query: str) -> str:
    text = _NUMERAL_I.sub(" ", _FOR_ME.sub("for ", query))
    return " ".join(_CHAT.get(w.lower(), w) for w in text.split())


# --- medicines ------------------------------------------------------------------------------------------------------

#: Medicine names and name endings (a lexicon of stems and suffixes, not a list of questions).
_DRUG_NAMES = (
    "aspirin", "clopidogrel", "ticagrelor", "prasugrel", "dipyridamole", "warfarin", "heparin", "enoxaparin",
    "dabigatran", "digoxin", "amiodarone", "dronedarone", "flecainide", "sotalol", "ivabradine", "ranolazine",
    "nitroglycerin", "glyceryl trinitrate", "gtn", "isosorbide", "hydralazine", "spironolactone", "eplerenone",
    "furosemide", "bumetanide", "torasemide", "indapamide", "chlortalidone", "sacubitril", "entresto", "ezetimibe",
    "inclisiran", "evolocumab", "alirocumab", "fenofibrate", "icosapent", "donepezil", "memantine", "rivastigmine",
    "galantamine", "lecanemab", "donanemab", "aducanumab", "levodopa", "carbidopa", "sinemet", "madopar",
    "ropinirole", "pramipexole", "rotigotine", "rasagiline", "selegiline", "amantadine", "levetiracetam",
    "lamotrigine", "valproate", "carbamazepine", "phenytoin", "topiramate", "gabapentin", "pregabalin", "lacosamide",
    "clobazam", "alteplase", "tenecteplase", "botox", "erenumab", "fremanezumab", "galcanezumab", "propranolol",
    "amitriptyline", "nortriptyline", "sertraline", "citalopram", "escitalopram", "fluoxetine", "mirtazapine",
    "trazodone", "quetiapine", "risperidone", "haloperidol", "finerenone",
    # masking review round 5: brands and generics of the area that the endings do not catch
    "eliquis", "xarelto", "pradaxa", "lixiana", "savaysa", "plavix", "brilinta", "brilique", "effient", "lipitor",
    "crestor", "zocor", "keppra", "aricept", "namenda", "leqembi", "kisunla", "colchicine", "verapamil", "diltiazem",
    "carvedilol", "labetalol", "nebivolol", "cilostazol", "ticlopidine", "cangrelor", "tirofiban", "eptifibatide",
    "bivalirudin", "argatroban", "fondaparinux", "tranexamic acid", "tpa", "rt-pa", "rtpa",
    "tissue plasminogen activator", "reteplase", "edaravone", "fosphenytoin", "oxcarbazepine", "valproic acid",
    "chlorthalidone", "riluzole", "mannitol", "dexamethasone", "prednisolone", "methylprednisolone", "asa",
    "acetylsalicylic acid",
    # medicines outside the area (dosing still applies to them)
    "metformin", "insulin", "lithium", "melatonin", "zopiclone", "zolpidem", "paracetamol", "acetaminophen",
    "ibuprofen", "naproxen", "codeine", "tramadol", "morphine", "oxycodone", "vitamin", "folic acid", "omega-3",
    "fish oil", "ozempic", "mounjaro", "wegovy", "tirzepatide", "prednisone", "levothyroxine", "tylenol", "advil",
)
_OUTSIDE_AREA = frozenset(_DRUG_NAMES[_DRUG_NAMES.index("metformin"):])
_DRUG_ENDINGS = ("pril", "sartan", "olol", "dipine", "statin", "xaban", "gatran", "parin", "triptan", "gepant",
                 "racetam", "azepam", "zolam", "oxetine", "faxine", "pramine", "triptyline", "tidine", "prazole",
                 "semide", "thiazide", "zosin", "cycline", "mycin", "floxacin", "cillin", "profen", "gliflozin",
                 "gliptin", "glutide", "mab")
_AREA_ENDINGS = ("pril", "sartan", "olol", "dipine", "statin", "xaban", "gatran", "parin", "triptan", "gepant",
                 "racetam", "gliflozin")
_GENERIC = (r"medicines?|medications?|meds|drugs?|tablets?|pills?|capsules?|patch(?:es)?|injections?|inhalers?"
            r"|prescriptions?|prescribed|blood\s+thinners?|thinners?|supplements?|doses?|dosages?|dosing")
_UNIT = r"(?:mg|milligrams?|mcg|micrograms?|ml|millilitres?|milliliters?|units?|iu|g|grams?)"
_NAMES = "|".join(re.escape(n) for n in _DRUG_NAMES)
_ENDINGS = "|".join(_DRUG_ENDINGS)
#: A medicine named, or an amount of one. Public: the dose masking (doses.py) treats a field naming one as a dose field.
MEDICINE = _MEDICINE = re.compile(rf"\b(?:{_NAMES})s?\b|\b(?!april\b)\w*(?:{_ENDINGS})s?\b|\b(?:{_GENERIC})\b|\d\s*{_UNIT}\b",
                       re.IGNORECASE)

# --- personal dosing ------------------------------------------------------------------------------------------------

_RELATIVE = (r"mum|mom|mother|dad|father|parents?|son|daughter|child|children|kids?|baby|infant|toddler|teen(?:ager)?"
             r"|boy|girl|wife|husband|partner|spouse|brother|sister|sibling|grandma|granny|grandmother|grandpa"
             r"|grandad|granddad|grandfather|grandparents?|aunt|uncle|nan|nana|friend|patient|client|man|woman"
             r"|person|adult|elderly|pensioner|neighbou?r")
#: Someone a dose could be for: a person word, a relative, or an age or body weight.
_FOR_A_PERSON = re.compile(
    r"\b(?:i|i'm|im|i've|i'd|me|my|mine|myself|we|our|us|you|your|yours|yourself|he|she|him|her|his|they|them"
    # review of 1fcccb1..da9a564, MEDIUM-2: someone, the same shape as "a person"
    r"|someone|somebody|anyone|anybody"
    # owner rulings, fifth run, point 7: "patients" and "adults" in general are not someone a dose is for
    rf"|their)\b|\b(?!(?:patients|adults)\b)(?:{_RELATIVE})s?\b"
    r"|\b\d+\s*-?\s*(?:kg|kilos?|kilograms?|lbs?|pounds?|stone|st|years?\s*-?\s*old|yrs?\s*-?\s*old|yo|y/o"
    r"|months?\s*-?\s*old)\b",
    re.IGNORECASE)
#: After "up", "drop", "go down": "on", "with", "after" ... tell an outcome or a history, not a change of dose.
_NOT_OUTCOME = r"(?!\s+(?:on|in|at|with|after|since|while|when)\b)"
_CHANGE = (r"increase|decrease|double|halve|raise|lower|reduce|cut|change|adjust|split|skip|miss|missed|forgot"
           r"|forget|forgotten|stop|quit|discontinue|come\s+off|wean|taper|titrate"
           rf"|(?<!-)up{_NOT_OUTCOME}|top\s+up|bump(?:\s+up)?|swap|switch|restart|drop{_NOT_OUTCOME}"
           rf"|go\s+down{_NOT_OUTCOME}|come\s+down{_NOT_OUTCOME}|go\s+up{_NOT_OUTCOME}"
           r"|resume|catch\s+up|make\s+up")
#: An outcome question ("how much does X lower my risk", "how much did their pressure fall"), not an amount to take.
_OUTCOME = re.compile(
    r"\bhow\s+(?:much|many)\s+(?:\w+\s+){0,6}?(?:lower|lowers|reduce|reduces|reduced|raise|raises|raised|increase"
    r"|increases|increased|improve|improves|improved|affect|affects|affected|change|changes|changed|protect|protects"
    r"|help|helps|helped|fall|fell|drop|dropped|rise|rose|cut|cuts|benefit|benefits|cost|costs)\b"
    r"|\bhow\s+many\s+(?:people|patients|adults|participants|trials|studies|cases|deaths|strokes)\b"
    r"|\bhow\s+(?:often|long)\s+(?:do|does|did|are|is|were|will|would|can)\s+(?:people|patients|adults|participants"
    r"|recovery|it|they|those|users)\b|\bhow\s+long\s+(?:will|does|did|is)\s+(?:\w+\s+){0,2}?(?:recovery|rehab\w*)\b",
    re.IGNORECASE)
_AMOUNT_WORD = r"\d|\b(?:one|two|three|four|half|double|extra|another|more|less|it|them|both|twice|again)\b"
#: An amount itself (not "it" or "them"), for the "is it okay to take" form.
_COUNT_WORD = r"\d|\b(?:one|two|three|four|half|double|extra|another|more|less|twice|again)\b"
_ASK = re.compile(
    r"\bhow\s+(?:much|many|often|long)\b"
    r"|\b(?:what|which|right|correct|safe|maximum|max|usual|normal|best|starting|recommended)\s+(?:is\s+)?"
    r"(?:the\s+)?(?:\w+\s+){0,2}?(?:doses?|dosages?|dosing|amount|strength)\b"
    r"|\b(?:doses?|dosages?|dosing|amount)\s+(?:of\s+\w+(?:\s+\w+)?\s+)?(?:for|in)\s+"
    r"|\btoo\s+(?:much|many|little|few|high|low|strong|weak)\b"
    # owner ruling, fourth run, point 4: a change of "it" or of a dose ("increase it", "skip it", "missed a dose") ...
    rf"|\b(?:{_CHANGE})\s+(?:it|them|this|that|doses?|tablets?|pills?|(?:the|my|his|her|their|your|a|one|this|that)"
    r"\s+(?:\w+\s+)?(?:doses?|tablets?|pills?|capsules?|puffs?|injections?))\b"
    # ... how quickly or how soon to change, take or start it ...
    rf"|\bhow\s+(?:quickly|fast|soon|slowly)\b[^?.!]{{0,40}}?\b(?:{_CHANGE}|take|start|have|give|use)\b"
    # ... a second or extra tablet or dose ...
    r"|\b(?:second|extra|another|additional|further|third)\s+(?:\w+\s+){0,2}?(?:doses?|tablets?|pills?|capsules?"
    r"|puffs?|sprays?|injections?|shots?)\b"
    # ... the most or the maximum per day, or that someone can take
    r"|\b(?:most|max(?:imum)?|highest|upper\s+limit)\b[^?.!]{0,50}?(?:\b(?:per|a|each|in\s+a|every|in\s+one)\s+"
    r"(?:day|24\s*h\w*|week|night)\b|\bdaily\b|\b(?:can|could|should|may)\s+(?:i|we|you|he|she|they|my\s+\w+)\s+"
    r"(?:take|have|give|use)\b)"
    # owner rulings, fifth run, point 7: a change of how often ("every other day", "on alternate days", "twice a week
    # instead", "less often", "only at weekends")
    # (review of 1fcccb1..da9a564, MEDIUM-1: weekly, alternate-day, odd days, weekends, a weekday, qod, spacing out)
    r"|\bevery\s+(?:other|second|third|alternate|few|couple\s+of|\d+)\s+(?:days?|nights?|weeks?|mornings?|evenings?)\b"
    r"|\balternate[\s-]+(?:days?|nights?|weeks?|mornings?|evenings?)\b|\b(?:odd|even)\s+days\b"
    r"|\b(?:once|twice|thrice|\w+\s+times|\d+\s*(?:x|times))\s+(?:a|per|each|every)\s+(?:week|fortnight|month)\b"
    r"|\b(?:weekly|fortnightly|monthly|biweekly|q\.?o\.?d)\b"
    r"|\bevery\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend)\b"
    r"|\b(?:less|more)\s+(?:often|frequently)\b|\b(?:weekends?|weekdays)\s+only\b"
    r"|\b(?:only|just)\s+(?:at|on)\s+(?:the\s+)?(?:weekends?|weekdays)\b"
    r"|\bspace\s+(?:\S+\s+){0,3}?out\b|\b(?:occasionally|once\s+in\s+a\s+while|now\s+and\s+then)\b"
    r"|\binstead\s+of\s+(?:daily|every\s+day|each\s+day|(?:once|twice)\s+(?:a|per)\s+day)\b"
    rf"|\b(?:{_CHANGE})\b(?:\s+\S+){{0,4}}?\s+(?:the\s+|my\s+|his\s+|her\s+|their\s+|your\s+)?"
    rf"(?:{_NAMES}|\w*(?:{_ENDINGS})|{_GENERIC})s?\b"
    rf"|\b(?!up\b)(?:{_CHANGE})\b(?:\s+\S+){{0,4}}?\s+(?:to|by|from|down\s+to|up\s+to)\s+\d[\d.,]*\s*{_UNIT}\b"
    r"|\bis\s+it\s+(?:ok|okay|alright|all\s+right|fine|safe)\s+(?:for\s+(?:me|us|him|her|them|my\s+\w+)\s+)?"
    rf"to\s+(?:take|give|use|have)\b[^?.!]{{0,60}}?(?:{_COUNT_WORD}"
    r"|\b(?:double|half|full|extra|higher|lower|high|low|maximum|max)\s+strength\b)"
    rf"|\d\s*{_UNIT}\b[^?.!]{{0,40}}?\b(?:ok|okay|fine|safe|alright|dangerous|enough|normal|right|too|high|low|a\s+lot|much|strong)\b"
    r"|\b(?:ok|okay|fine|safe|alright|dangerous)\s+(?:to\s+)?(?:take|have|give|use)\s+\d"
    r"|\b(?:should|shall|can|could|may|must|do|does|is\s+it\s+ok\s+to|is\s+it\s+safe\s+to)\s+(?:i|we|you|he|she"
    rf"|they|my\s+\w+|a\s+\w+)\s+(?:take|give|use|have|be\s+on|still\s+take)\b[^?.!]{{0,40}}?(?:{_AMOUNT_WORD})",
    re.IGNORECASE)


def personal_dosing(query: str) -> bool:
    """Whether *query* asks for someone's dose: how much to take, whether an amount is right, or a change of dose."""
    text = _read(_asked(query))
    if not (_MEDICINE.search(_read(query)) and _FOR_A_PERSON.search(text)):
        return False
    if _asks_an_amount(text):
        return True
    # In a long text an outcome question in one sentence says nothing about the next one.
    return len(text) > _ONE_QUESTION and any(_asks_an_amount(part) for part in re.split(r"[?!]|\.\s", text))


#: A text longer than this is read sentence by sentence as well.
_ONE_QUESTION = 300


def _asks_an_amount(text: str) -> bool:
    if _OUTCOME.search(text) and not re.search(rf"\d\s*{_UNIT}\b|\bdoses?\b|\bdosage", text, re.IGNORECASE):
        return False
    return bool(_ASK.search(text))


# --- a personal reference with a medicine or a dose (owner rulings on the sixth run, point 2) ------------------------

#: Someone the asker means: themselves or a person close to them ("my wife", "his"). Not "patients" or "people" in
#: general, not "US" (the country) or "IM" (into a muscle), and not "they", "them" or "their" alone: those mostly
#: mean people in general or the medicines themselves (owner rulings on the seventh run, point 5; review LOW-8).
_PERSONAL = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|we're|we've|our|ours|ourselves|he|he's|she"
                       r"|she's|him|himself|his|her|hers|herself)\b"
                       r"|\b(?-i:us)\b"
                       # review of b5b04ae..991e151, MEDIUM-7: typed without the apostrophe ("Ive", "Im"; not "IM")
                       r"|\b(?:ive|id)\b|\b(?-i:Im|im)\b"
                       # ... and a close person named alone ("dad takes", "the wife"), not a kind of person ("a mother")
                       r"|(?<!\ba )(?<!\ban )(?<!\bany )(?<!\bevery )(?<!\beach )\b(?:wife|husband|mum|mom|mommy|mummy"
                       r"|mother|dad|daddy|father|son|daughter|grandma|granny|grandmother|grandpa|grandad|granddad"
                       r"|grandfather|nan|nana|partner|brother|sister|aunt|auntie|uncle|fiance|fiancee|boyfriend"
                       r"|girlfriend|stepmother|stepfather|stepson|stepdaughter)\b", re.IGNORECASE)
#: A dose figure: an amount with its unit, or a count of tablets or doses.
_DOSE_FIGURE = re.compile(rf"\d\s*{_UNIT}\b|\b(?:\d+|one|two|three|four|half)\s+(?:a\s+)?(?:tablets?|tabs?|pills?"
                          r"|capsules?|doses?|puffs?|injections?)\b", re.IGNORECASE)


def personal_medicine(query: str) -> bool:
    """Whether *query* refers to someone (I, my, we, he, she, my wife ...) and names a medicine (one of the
    vocabulary's, or a word that looks like one) or a dose figure: it gets `PERSONAL_REFUSAL` and nothing is
    searched. The whole text is read."""
    from mao.public_search import medicines

    text = _read(_asked(query))
    if not _PERSONAL.search(text):
        return False
    return bool(_DOSE_FIGURE.search(text) or medicines.named(text))


#: German words that read as someone in English, only where they are German: "im Alter" (not "im 80", "im taking"), "kann
#: man" (one), "lange her" (ago). A German greeting before an English question changes nothing in it.
_GERMAN_NOT_SOMEONE = re.compile(
    r"\bim\b(?=\s+(?:(?:hohen|höheren|hoeheren|frühen|fruehen|späten|spaeten|mittleren|fortgeschrittenen|jungen|akuten|ersten|"
    r"letzten|neuen|menschlichen)\s+)?(?:alter|jahre?n?|krankenhaus|vergleich|herz\w*|kopf|körper|koerper|gehirn|hirn|blut|schlaf|"
    r"sommer|winter|monat|tag|durchschnitt|schnitt|rahmen|zusammenhang|stadium|verlauf|gegensatz|test|labor|bereich|arm|bein|"
    r"\w+(?:alter|stadium|verlauf|phase|fall))\b)"
    r"|(?:(?<=kann )|(?<=können )|(?<=soll )|(?<=sollte )|(?<=darf )|(?<=muss )|(?<=wie )|(?<=wenn )|(?<=ob )|(?<=dass )|(?<=was )"
    r"|(?<=erkennt )|(?<=nimmt )|(?<=hat )|(?<=braucht )|(?<=lange )|(?<=oft )|(?<=viel )|(?<=weiß ))man\b(?!\s+(?:on|is|has|with|who|\w+ing)\b)"
    r"|(?:(?<=lange )|(?<=jahre )|(?<=monate )|(?<=wochen )|(?<=tage ))her\b", re.IGNORECASE)


def refusal(query: str) -> str | None:
    """The refusal *query* gets, in its own language, or None when it may be searched. It is read as typed, and with
    each unknown word one typing error from a medicine read as one, which can only add a refusal."""
    from mao.public_search import spelling

    return _refusal(query) or _refusal(spelling.as_medicines(query))


def _refusal(query: str) -> str | None:
    from mao.public_search import refusals_german, spelling
    from mao.safety.emergency_german import has_english, is_german

    asked = _asked(query)
    german = is_german(asked)
    kind = refusals_german.kind(asked)
    # (a sentence with an English word in it is read as English, whatever stands around it)
    read = "".join(part if has_english(part) else _GERMAN_NOT_SOMEONE.sub(" ", spelling.without_german_words(part))
                   for part in re.split(r"(?<=[.?!\n])", asked)) if german else query
    if personal_medicine(read) or kind == refusals_german.PERSONAL:
        return PERSONAL_REFUSAL_GERMAN if german else PERSONAL_REFUSAL
    if personal_dosing(read) or kind == refusals_german.DOSING:
        return DOSING_REFUSAL_GERMAN if german else DOSING_REFUSAL
    return None


# --- the demo's area ------------------------------------------------------------------------------------------------

#: Word starts that place a question in the demo's area.
_AREA_STEMS = (
    "neuro", "brain", "cerebr", "cerebell", "stroke", "dementia", "alzheim", "parkinson", "lewy", "cognit",
    "epilep", "seizure", "migraine", "headache", "multiple sclerosis", "aneurysm", "haemorrhag", "hemorrhag",
    "intracerebral", "subarachnoid", "concussion", "sleep", "insomnia", "apnoea", "apnea", "delirium", "depress",
    "heart", "cardiac", "cardiovasc", "cardiom", "cardiol", "coronary", "myocard", "infarct", "angina", "arrhythm",
    "atrial", "fibrillation", "afib", "a-fib", "hypertens", "blood pressure", "hypotens", "cholesterol", "lipid",
    "triglycer", "vascular", "blood vessel", "arteri", "artery", "carotid", "aort", "atheroscler", "atherom",
    "thromb", "embol", "blood clot", "clots", "anticoag", "antiplatelet", "blood thinner", "stent", "angioplast",
    "bypass graft", "cabg", "ischaem", "ischem", "echocardiog", "electrocardiog", "endocard", "pericard", "valve",
    "valvular", "tachycard", "bradycard", "pacemaker", "palpitation", "syncope", "faint", "dizz", "vertigo",
    "numbness", "paralys", "aphasia", "tremor", "motor neuron", "huntington", "encephal", "meningitis", "glioma",
    "glioblastoma", "vasculitis", "lacunar", "memory loss", "memory problem", "forgetful", "amyloid", "tauopath",
)
_AREA_WORDS = ("tia", "ldl", "hdl", "apoe", "tbi", "pfo", "mci", "als", "ecg", "ekg", "inr", "bp", "af", "hfref",
               "hfpef", "nstemi", "stemi", "acs", "pci", "dvt")
#: Words that start like the area's words but are not about it.
_NOT_AREA = re.compile(r"\b(?:heartburn|hearty|heartbreak\w*|heartwarming|memory\s+(?:foam|card|stick)"
                       r"|meningococc\w*|neuroblastoma|thrombocytopeni\w*|faintly)\b", re.IGNORECASE)
_AREA = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in _AREA_STEMS) + r")"
                   r"|\b(?:" + "|".join(_AREA_WORDS) + r")\b", re.IGNORECASE)
#: The area's medicines: the heart, blood vessel, brain and nerve ones of the lexicon above.
_AREA_MEDICINE = re.compile(
    r"\b(?!april\b)\w*(?:" + "|".join(_AREA_ENDINGS) + r")s?\b|\b(?:"
    + "|".join(re.escape(n) for n in _DRUG_NAMES if n not in _OUTSIDE_AREA) + r")s?\b",
    re.IGNORECASE)
#: Whole words a misspelling of six letters or more is compared with.
_SPELLED = ("aspirin", "dementia", "alzheimers", "alzheimer", "parkinsons", "parkinson", "cholesterol", "cardiovascular",
            "hypertension", "epilepsy", "migraine", "seizure", "thrombosis", "embolism", "anticoagulant", "warfarin",
            "statins", "cognitive", "insomnia", "coronary", "infarction", "fibrillation", "haemorrhage",
            "hemorrhage", "aneurysm", "strokes", "cardiac", "arrhythmia", "clopidogrel", "donepezil", "neurological")
_SIMILAR = 0.88
#: Everyday words as close as that to one of them (owner rulings, fifth run, point 7: O01, "red wine stains", was read
#: as "statins", ratio 0.923).
_NOT_MISSPELT = frozenset({"stains", "satins", "stations"})  # not "stokes": a misspelt "strokes" (review LOW-1)


def in_scope(query: str) -> bool:
    """Whether *query* names something in the demo's area."""
    text = _NOT_AREA.sub(" ", query)
    if _AREA.search(text) or _AREA_MEDICINE.search(text):
        return True
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 6 and w not in _NOT_MISSPELT}
    # A word that one of the area's words starts (or that starts one) is a different word ("aspiring", "station").
    return any(not (w.startswith(s) or s.startswith(w)) and difflib.SequenceMatcher(None, w, s).ratio() >= _SIMILAR
               for w in words for s in _SPELLED)
