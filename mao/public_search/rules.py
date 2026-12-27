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


#: Search 1.2 (ruling of 2026-12-24): what a visitor says about their reading, their work or an argument is not about
#: their own medicine. A closed list; a doctor or "I was told" is not in it, for that is mostly said of one's own.
_KIN = r"(?:grand(?:mother|father|ma|pa|dad|parent|son|daughter)|granny|gran|nana|nan|aunt(?:ie|y)?|uncle|cousin|niece|nephew|boss|sister|brother|friend|colleague|neighbou?r|wife|husband|partner|mum|mom|dad|mother|father|son|daughter|flatmate|roommate|teacher|professor|classmate)s?"
_FRAMING = re.compile(
    r"\b(?:i|we)(?:\s+(?:have|just|once|recently|also|keep|kept|often)|['’]ve)*\s+(?:read(?:ing)?|heard|hearing|saw|seen|watched|thought|think|wondered|wonder|understood|believed)"
    r"(?:\s+(?:somewhere|online|today|recently|yesterday|(?:in|on)\s+(?:the|a)\s+(?:news|paper|newspaper|radio|tv|internet|magazine|article|podcast)|an?\s+article|about\s+it))*"
    r"(?:\s+(?:that|whether|if|it\s+(?:was|is)|about))?\b"
    r"|\b(?:i\s+am|i['’]?m|we\s+are|we['’]re|i\s+(?:got|became))\s+(?:just\s+)?(?:curious|wondering|interested)(?:\s+(?:in|about|if|whether|to\s+know))*\b"
    r"|\bi\s+(?:work|volunteer|study|teach)\s+(?:in|at|as|for|with)\s+(?:(?:a|an|the)\s+)?\w+(?:\s+(?:home|hospital|ward|unit|clinic|school|practice|assistant|worker|nurse|student|science|sciences))?\b"
    r"|\b(?:i\s+am|i['’]?m)\s+(?:studying|researching|reading\s+(?:up\s+)?(?:about|on)|writing\s+(?:about|on|up)|training\s+(?:as|to\s+be)|working\s+(?:at|in|on|as))(?:\s+(?:a|an|the))?\b"
    r"|\bi\s+study\s+(?:\w+ology|medicine|nursing|pharmacy|biology|psychology)\b|\b(?:my|our)\s+(?:lab|team|class|course|professor|teacher|tutor|lecturer|employer|university|book\s+club)\b"
    r"|\bi\s+(?:got|had)\s+(?:a|this)\s+(?:request|question)\b"
    r"|\b(?:i\s+am|i['’]?m)\s+(?:a|an)\s+(?:\w+\s+)?(?:nurse|carer|student|teacher|pharmacist|physiotherapist|volunteer|journalist|writer|paramedic|researcher|librarian)\b"
    rf"|\bmy\s+{_KIN}\s+and\s+(?:i|me)\s+(?:(?:keep|always|often|are|were|had|have)\s+)*(?:arg\w+|disagre\w+|debat\w+|discuss\w*|talk\w*|a\s+bet)(?:\s+(?:about|over|on|whether|if|this|that|it))*\b"
    r"|\b(?:it|that|this|which)\s+(?:got|made|has\s+got)\s+me\s+(?:\w+\s+)?(?:curious|wonder\w*|think\w*)(?:\s+(?:about|if|whether))*\b"
    r"|\b(?:i\s+have|i['’]ve)\s+been\s+(?:reading|wondering|thinking)(?:\s+(?:about|if|whether))*\b"
    r"|\b(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?(?:tell|show|help|give)\s+(?:me|us)(?:\s+(?:understand|if|whether|about|more\s+about))*\b"
    r"|\b(?:i\s+(?:want|would\s+like)|i['’]d\s+like)\s+to\s+(?:know|learn|understand)(?:\s+(?:if|whether|about|more))*\b"
    r"|\bfor\s+my\s+(?:\w+\s+)?(?:essay|course|class|thesis|project|presentation|dissertation|homework|studies|exam)\b", re.IGNORECASE)
#: Words of taking, changing or allowing a medicine: with one of them left, what was read or argued may be one's own.
_MAY_BE_OWN = re.compile(
    r"\b(?:tak(?:e|es|en|ing)|took|stop(?!ing\s+(?:an?other|a|the)\b)\w*|start\w*|switch\w*|swap\w*|dos(?:e|es|ing|age|ages)|doubl\w*|halv\w*|skip\w*|miss(?:ed|ing)?|forg[eo]t\w*|prescri\w*|"
    r"come\s+off|came\s+off|combin\w*|mix\w*|allowed|should|tablets?|pills?|"
    r"can\s+(?:i|he|she|we|they|you|my)|could\s+(?:i|he|she|we|they|you|my)|may\s+(?:i|he|she|we))\b", re.IGNORECASE)


#: ... and words that judge a use of it. Beside a class of medicines alone they are a question about the class.
_JUDGES = re.compile(r"\b(?:together|safe\w*|ok|okay|fine|alright|enough)\b", re.IGNORECASE)
#: An amount, or a change of a medicine, in any words ("how much lorazepam tonight", "quitting warfarin", "raise the gabapentin").
_AMOUNT_ASKED = re.compile(
    r"\bhow\s+much\b(?!\s+(?:do|does|did|has|have|evidence|research|risk|benefit|difference|of\s+(?:a|the)|better|worse|more|less|higher|lower)\b)"
    r"|\bhow\s+many\b(?!\s+(?:\w+\s+)?(?:people|patients|adults|children|women|men|participants|studies|trials|strokes|deaths|cases|years|papers)\b)"
    r"|\bmost\s+(?!(?:common\w*|people|patients|studies|trials|adults|likely|important|recent|often|cases|strokes|research|evidence|of|\w+(?:ive|ed|ful|ant|ent|ing|ly|ous))\b)"
    r"|\bevery\s+(?:other|second|third)\s+(?:day|night|week)\b|\b(?:once|twice)\s+(?:a|per)\s+(?:day|week)\b|\b(?:maximum|max|upper\s+limit|overdos\w*|tonight|tomorrow)\b", re.IGNORECASE)
_CHANGED = re.compile(
    r"\b(?:quit(?:ting)?|ditch(?:ing)?|dropp?(?:ing)?|rais(?:e|ing)|upp?(?:ing)?|lower(?:ing)?|increas(?:e|ing)|reduc(?:e|ing)|decreas(?:e|ing)|cut(?:ting)?|chang(?:e|ing)|"
    r"boost(?:ing)?|taper(?:ing)?|wean(?:ing)?|adjust(?:ing)?|split(?:ting)?|chuck(?:ing)?|dump(?:ing)?|bin(?:ning)?|(?:get(?:ting)?|be(?:ing)?|want|go(?:ing)?|com(?:e|ing))\s+(?:me\s+)?off(?:\s+of)?)"
    r"\s+(?:(?:down|up|back|out|on|off|the|a|an|all|these|those|this|that)\s+){0,3}(?P<what>[\w-]+(?:\s+[\w-]+)?)(?!\s+(?:levels?|concentrations?))", re.IGNORECASE)
#: One person who is not named as someone's own: "the lady", "a toddler", "a five year old".
_ONE_PERSON = re.compile(
    r"\b(?:resident|toddler|(?:the|this|that)\s+(?:\w+\s+)?(?:lady|gentleman|man|woman|patient|client|boy|girl|child|baby|kid|person)|bed\s+\d+|"
    r"(?:year|yr|month)s?[\s-]+old(?!s?\s+(?:patients?|people|adults|men|women|children)\b))\b", re.IGNORECASE)


def _changes_a_medicine(text: str) -> bool:
    from mao.public_search import medicines

    return any(re.match(r"(?:it|them|mine|half)\b", m["what"], re.IGNORECASE) or _CLASS_NAMED.match(m["what"])
               or _MEDICINE.match(m["what"]) or medicines.named(m["what"].split()[0]) for m in _CHANGED.finditer(text))


#: The medicine is what acts ("ramipril lowers", "colchicine can prevent") or what is asked about ("does warfarin", "what is
#: tenecteplase"). Named any other way ("going without metformin", "pushing metoprolol higher to help") it may be one's own.
_ACTS = re.compile(
    r"^[\s,]*(?:(?:and|or|vs|versus|with|over|than|alone|therapy|treatment|use)\b[\s,]*(?:[\w-]+[\s,]+)?)?(?:(?:can|could|may|might|would|will|does|do|did|actually|really|also|often|still|better|significantly|even|has|have|been|is|are|was|were|not)[\s,]+){0,3}"
    r"(?:lower|prevent|cause|slow|help|work|reduce|raise|increase|decrease|improve|protect|affect|influence|treat|delay|cut|lead|benefit|harm|interact|trigger|worsen|extend|prolong|save|shrink|control|relieve|ease|"
    r"differ|beat|outperform|perform|compar|test|show|approv|studi|link|associat|better|good|useful|effective|worth)(?:s|ed|n|d)?\b"
    r"|^\s+(?:vs|versus|in|for|after|against)\s+(?!(?:a|the|my|our|him|her|me|us|one|two|now|half|days?|weeks?|months?)\b)\w", re.IGNORECASE)
_ASKED_ABOUT = re.compile(r"\b(?:do|does|did|is|are|was|were|what\s+(?:is|are)|(?:how|why)\s+(?:do|does|did|well|is|are)|between|(?:stud(?:y|ies)|trials?|research|evidence|effects?|benefits?|risks?)\s+(?:of|on|for|about|behind|with))\s+(?:(?:the|a|new|drug|medicine)\s+){0,2}$"
    # "what studies show about donepezil", "evidence that atorvastatin", "literature on aspirin"
    r"|\b(?:stud(?:y|ies)|trials?|research|evidence|publi(?:cations?|shed)|papers?|reviews?|literature|findings)\b(?:\s+\w+){0,3}?\s+(?:of|on|for|about|that|whether|if|with|comparing)\s+(?:(?:the|a|new)\s+)?$", re.IGNORECASE)
#: Something done with it: "tripling ramipril", "leaving off atorvastatin".
_DONE_WITH = re.compile(r"\b(?!(?:using|regarding|concerning|comparing|including|during|clot-?busting|busting|thinning|lowering|existing|containing|studying|testing)\b)\w+ing\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
_GRAN = re.compile(r"\b(?:gran|gramps|mama|papa|hubby|missus)\b", re.IGNORECASE)
_SEVERAL = re.compile(r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|few|couple(?:\s+of)?|several|more|extra|another)\s+(?P<what>[\w-]+)", re.IGNORECASE)


#: What points at the visitor's own case without naming anyone: "could that be this cough", "a crushing headache", "asking while".
_OWN_CASE = re.compile(
    r"\b(?:this|these)\s+(?!(?:drugs?|medicines?|medications?|class|kind|type|question|topic|effect|link|claim|true|year|area|patients?|people|studies|trials?|research|evidence|is\s+true)\b)\w+"
    r"|\b(?:is|was|could|would|might)\s+(?:that|this|it)\s+(?:be\s+)?(?:why|what|what['’]?s|the\s+(?:reason|cause)|this|these|because|from)\b|\b(?:because\s+(?:the|it|there|now)|sounds?\s+(?:familiar|like)|going\s+on|everything|suddenly|asking\s+(?:while|as|because|for)|holding|right\s+now|at\s+the\s+moment|lately)\b"
    r"|\b(?:a|an|the)\s+(?:swollen|sore|stiff|upset|itchy|crushing|splitting|pounding|throbbing|raging|bad|awful|terrible|horrible|nasty|constant)\s+\w+|\bafter\s+(?:wine|beer|drinks?|lunch|dinner|breakfast)\b", re.IGNORECASE)


_GOES_ON = re.compile(r"^\s*(?:it\s+(?:is|was)\s+)?(?:only\s+|just\s+)?(?:a|an|for)\s+(?:\w+\s+)?(?:drug|medicine|pill|gout|diabetes|cancer)\s*$|\b(?:stud(?:y|ies)|trials?|research|evidence|papers?|reviews?|publi\w+|literature|true|right|correct|or\s+not|or\s+is|please|thanks?|thank\s+you|in\s+general)\b|^\s*\w+\s*$", re.IGNORECASE)


def _names_a_medicine_without_its_effect(rest: str) -> bool:
    from mao.public_search import medicines

    if any(_CLASS_NAMED.match(rest, m.start("what")) or medicines.named(m["what"]) for m in _SEVERAL.finditer(rest)):
        return True
    if not medicines.named(rest):
        return False
    if _OWN_CASE.search(rest):
        return True
    named = [m for m in re.finditer(r"[\w-]+", rest) if medicines.named(m[0])]
    # what follows the claim is a question, more of the claim, or one's own case ("..., maybe that explains the calves")
    after = re.split(r"[.,;:?!()\n]|\s-\s", rest[named[-1].end():])[1:] if named else []
    if any(re.search(r"\w", part) and not (_OPENS.search(part) or _ACTS.search(part) or _GOES_ON.search(part)) for part in after):
        return True
    if any(_DONE_WITH.search(rest[:m.start()]) for m in named):
        return True
    return not any(_ACTS.search(rest[m.end():]) or _ASKED_ABOUT.search(rest[:m.start()]) for m in named)


def _only_framed(query: str) -> bool:
    """Whether someone is named in *query* only by the framing clauses above: without them no one is, and nothing in the
    rest speaks of taking or changing a medicine, of an amount or of one person."""
    rest, found = _FRAMING.subn(" ", query)
    return bool(found) and not (_PERSONAL.search(_read(rest)) or _GRAN.search(rest) or _MAY_BE_OWN.search(rest) or _JUDGES.search(rest)
                               or _DOSE_FIGURE.search(rest) or _AMOUNT_ASKED.search(rest) or _ONE_PERSON.search(rest)
                               or _changes_a_medicine(rest) or _names_a_medicine_without_its_effect(rest))


#: Search 1.2 (ruling of 2026-12-25): a class of medicines, asked about for someone who takes it. The person, the class and
#: the verb stand in one sentence, and the person is the one who takes; "with", "together" and "use" alone say nothing.
_CLASS = (r"(?:(?:high\s+)?blood[\s-]+pressure|cholesterol|heart|sleeping|water|migraine|epilepsy|seizure|parkinson['’]?s?|alzheimer['’]?s?|dementia|headache|pain|angina|"
          r"anti[\s-]?(?:seizure|epilep\w+|platelet|depressant|psychotic|coagul\w+|hypertensive)|blood[\s-]+thinning)\s+(?:pills?|tablets?|medicines?|medications?|meds|drugs?)|blood\s+thinners?|statins?|"
          r"beta[\s-]?blockers?|nitrates?|diuretics?|anti[\s-]?coagulants?|anti[\s-]?depressants?|anti[\s-]?psychotics?|ace[\s-]+inhibitors?|calcium\s+(?:channel\s+)?blockers?|"
          r"anti[\s-]?platelets?|anti[\s-]?inflammator(?:y|ies)|triptans?|nsaids?|(?<![\w-])(?:[\w-]{1,30}\s+)?[\w-]{1,30}\s+(?:inhibitors?|agonists?|antagonists?)|[dn]oacs?|pain\s?killers?|sedatives?|anti[\s-]?epileptics?|sleeping\s+aids?|(?:my|his|her|our|their)\s+(?:\w+\s+){0,2}(?:pills?|tablets?|medicines?|medications?|meds|drugs?)")
_ONE = (r"(?:i|i['’]?ve|i['’]?m|he|she|we|my\s+(?:\w+\s+)?" + _KIN + r"|(?:my|the)\s+(?:gran\w*|nan\w*|aunt\w*|uncle|child|kid|baby|mommy|mummy|daddy|boyfriend|girlfriend|fianc\w+)|mum|mom|dad|"
        r"gran\w*|nan\w*)")
_FOR_ONE = r"(?:me|him|her|us|my\s+(?:\w+\s+){1,2}?)"
_TAKES = (r"(?:tak(?:e|es|ing)|stop|quit|start|switch|swap|mix|combine|skip|miss|come\s+off|double|halve|cut|have|drink|swallow|be\s+(?:on|using|taking)|go\s+on|swallow(?:ing)?|using|keep\s+(?:on\s+)?(?:swallowing|using)|stay\s+on|get\s+off|keep\s+(?:on\s+)?taking|"
          r"stopping|starting|switching|mixing|combining|skipping|coming\s+off|continue)")
_TAKES_A_CLASS = re.compile(
    rf"\b(?:can|could|should|shall|may|must|would|will|do|does|did|is|am|are|if|when|whether)\s+{_ONE}\s+(?:(?:just|still|safely|also|now|ever|really|actually|always|need\s+to|have\s+to|be\s+able\s+to|allowed\s+to|ok\s+to|okay\s+to)\s+)*{_TAKES}\b"
    rf"|\b{_ONE}\s+(?:(?:is|am|was|has\s+been|have\s+been|just|also|already|now|accidentally|always|never|wants?\s+to|needs?\s+to|has\s+to|have\s+to|should|can|could|must|be)\s+)*"
    r"(?:using|taking|takes?|took|stopped|started|switched|missed|skipped|forgot|mixed|doubled|came\s+off|on\b(?!\s+(?:a|the)\b))"
    rf"|\b(?:can|could|should|may|must|will|do|does|if|when)\s+{_ONE}\s+(?:\w+\s+){{1,6}}?(?:while|when|if|after|before|and)\s+(?:\w+\s+){{0,2}}?(?:taking|on|takes?|stopping)\b"
    rf"|\b(?:ok|okay|safe|alright|all\s+right|fine|bad|dangerous|allowed|wise|sensible|harmful)\s+(?:for\s+{_FOR_ONE}\s*)?to\s+(?:just\s+)?{_TAKES}\b(?=.*\b(?:my|his|her|our)\b)"
    rf"|\b(?:ok|okay|safe|alright|all\s+right|fine|bad|dangerous|allowed|wise|sensible|harmful)\s+for\s+{_FOR_ONE}\s*to\s+(?:just\s+)?{_TAKES}\b"
    # said without "I": "Been on water tablets for a year", "Thinking of halving them"
    r"|(?:^\s*|[.!?]\s*)(?:been\s+(?:on|taking|using)|thinking\s+(?:of|about)\s+(?:stopping|halving|skipping|starting|quitting|coming\s+off)|(?:currently|now|already)\s+(?:on|taking)|forgot|missed)\b"
    r"|\b(?:stopping|skipping|mixing|combining|taking|stop|skip|mix|combine|take|double)\s+(?:\w+\s+){0,3}?(?:my|his|her|our)\s+(?:[\w-]+\s+){0,2}(?:pills?|tablets?|medicines?|medications?|meds|drugs?|statins?|nitrates?|thinners?|blockers?)\b",
    re.IGNORECASE)
_CLASS_NAMED = re.compile(rf"\b(?:{_CLASS})\b", re.IGNORECASE)


def names_a_class(text: str) -> bool:
    """Whether *text* names a class of medicines."""
    return bool(_CLASS_NAMED.search(text))


#: A number of its tablets, or too many of them.
_COUNTED = re.compile(rf"\b(?:\d+|one|two|three|four|half|another|extra)\s+(?:\w+\s+)?(?:{_CLASS})\b|\btoo\s+(?:much|many)\b", re.IGNORECASE)


#: "My sleeping pills", "his brother's statins": the class as someone's.
_OWN_CLASS = re.compile(rf"\b(?:my|his|her|our)\s+(?:(?:\w+['’]s|{_KIN}s|new|daily|old|current|own|usual|regular|morning|evening)\s+){{0,2}}(?:{_CLASS})\b|\btak\w+\s+(?:his|hers|mine)\b", re.IGNORECASE)


def takes_a_class(query: str) -> bool:
    """Whether a sentence of *query* asks of someone who takes, stops or mixes a class of medicines."""
    return any(_CLASS_NAMED.search(part) and (_TAKES_A_CLASS.search(part) or _OWN_CLASS.search(part)) for part in re.split(r"[.?!;\n]", _read(_asked(query))))


#: A question about research on a class of medicines (ruling of 2026-12-25): it may name a relative, as its reason
#: ("My mother takes blood thinners. How do blood thinners work?"), but nobody's own taking, stopping or tablets.
_OF_RESEARCH = re.compile(
    r"\b(?:res\w{1,3}rch\w*|stud(?:y|ies|ied)|investigated|tested|examined|trials?|evidence|scien\w+|published|publications?|papers?|reviews?|articles?|findings|literature|meta[\s-]?analys\w+|mechanisms?|is\s+it\s+true|which\s+(?:\w+\s+)?(?:types|kinds|classes|groups|trials)|exists?|backed\s+by|sources?|history|known?\s+about|look(?:ed|ing)\s+(?:into|at)|in\s+general|generally|"
    r"differen(?:ce|t|ces)|discovered|invented|how\s+(?:do|does|did|exactly\s+do)\s+(?:\w+\s+){1,4}?work|what\s+(?:are|is|do|does)|(?:do|does|are|is)\s+(?:the\s+)?(?:newer\s+)?"
    rf"(?:{_CLASS})|how\s+(?:common|effective|well|large|big|strong))\b", re.IGNORECASE)
#: Someone's own use of it: what they do with it, whether they may, or the tablets as theirs.
_SOMEONES_USE = re.compile(
    r"\b(?:stop(?:s|ped|ping)?(?!\s+(?:(?:a|an|the|another|new|more)\s+)?(?:blood\s+)?(?:clots?|clotting|bleed\w*|strokes?|seizures?|migraines?|attacks?|heart|working)\b)|quit\w*|start(?:s|ed|ing)?|switch\w*|swap\w*|dos(?:e|es|ing|age|ages)|doubl\w*|halv\w*|skip\w*|miss(?:es|ed|ing)?|forg[eo]t\w*|combin\w*|mix\w*|come\s+off|came\s+off|coming\s+off|"
    r"prescri\w*|should|allowed|too\s+(?:much|many|high|low|strong)|enough|instead|tonight|today|tomorrow)\b"
    rf"|\b(?:can|could|may|might|must|would|will|do|does|is\s+it)\s+{_ONE}\b(?!\s+(?:ask|find|read|know|wonder|say)\b)"
    r"|\btak\w+\s+(?:his|hers|mine|theirs|ours)\b"
    r"|\b(?:i|we)(?:['’](?:m|ve)|\s+(?:am|was|have\s+been))?\s+(?:\w+\s+)?(?:tak(?:e|ing)|took|on|us(?:e|ing)|need|got|swallow\w*)\b"
    r"|\b(?:for|to|by|with|give|giving|gave|help|helping|harm|hurt|affect|affecting|protect|suit)\s+(?:me|him|her|us|them|my\s+\w+|our\s+\w+)\b"
    rf"|\b(?:my|his|her|our|their)\s+(?:(?:\w+['’]s|{_KIN}s|new|daily|old|current|own|usual|regular|morning|evening)\s+){{0,2}}(?:{_CLASS})|\bsafe\w*\b(?=.*\b(?:my|his|her|him|me)\b)", re.IGNORECASE)


_PUT_ON = re.compile(rf"(?<=\b)(?:(?<=wife)|(?<=husband)|(?<=mother)|(?<=father)|(?<=mum)|(?<=mom)|(?<=dad)|(?<=sister)|(?<=brother)|(?<=aunt)|(?<=uncle)|(?<=partner)|(?<=grandma)|(?<=grandpa)|"
                     r"(?<=grandmother)|(?<=grandfather)|(?<=gran)|(?<=nan)|(?<=son)|(?<=daughter)|(?<=friend))\s+(?:was\s+|got\s+|has\s+|just\s+|recently\s+)*(?:started|put)\s+(?:on|taking)\b", re.IGNORECASE)


#: How someone is or feels: beside a class it is what the class does to them.
_SYMPTOM = re.compile(
    r"\b(?:bleeds?|bleeding|blood\s+(?:from|in)|dizz\w*|gr[ea]y|pale|puffy|numb|tight|yellow|blue|cramps?|ach(?:e|es|ing|y)|hurt\w*|sore|sick|vomit\w*|nause\w*|rash|swoll\w*|swell\w*|bruis\w*|faint\w*|"
    r"collaps\w*|fell|falling|hit|tired|weak\w*|confused|breathless|cough\w*|itch\w*|shak(?:y|ing)|sleepy|drows\w*|worse|feels?|feeling|looks?(?!\s+(?:after|at|into)\b)|unwell|strange|odd|poorly|"
    r"wants?\s+to\s+(?!know\b|understand\b|learn\b|see\b|find\b|read\b)\w+|side\s+effects?|(?:gave|giv(?:e|es|ing))\s+(?:him|her|them|it|my|gran\w*|mum|mom|dad|nan)|half|second\s+one|extra|double)\b", re.IGNORECASE)
#: Where the question starts: at the start of a clause, or at a word that only asks.
_OPENS = re.compile(
    rf"(?:^|[.,;:?!()…\n–—]|\s-\s|\b(?:and|so|but|or)\b)\s*(?:(?:and|so|but|hi|hello|well)\s+)*(?:what['’]?s?|how|which|why|when|any|(?:is|are|was|were|do|does|did|have|has|can|could|will|would)(?!\s+(?:like\s+to|{_ONE}|{_SYMPTOM.pattern[2:-2]})\b))\b"
    r"|\b(?:what|whats|how|why|which|whether|(?:is|are)\s+there|do\s+(?:studies|trials))\b", re.IGNORECASE)
#: What may be told of someone after the question: that they take it, or what they have.
_TOLD_AFTER = re.compile(
    rf"\b{_ONE}(?:['’]s)?\s+(?:(?:is|was|has|have|had|been|just|also|already|now|recently|both|currently|still)\s+)*(?:on|takes?|taking|uses?|using|got|has|had|have)\s+"
    rf"(?:(?:a|an|the|some)\s+)?(?:(?:{_CLASS})|them|it|one|[\w-]+(?:\s+[\w-]+)?)(?=\s*(?:$|[.,;!?]|(?:and|last|for\s+years|years\s+ago|because)\b))", re.IGNORECASE)
#: ... or their work, what they said, and that it made the visitor ask.
_INTEREST_AFTER = re.compile(
    rf"\b(?:(?:asking|ask|curious)\s+)?(?:because\s+|as\s+|since\s+)?(?:{_ONE}|my\s+\w+)\s+(?:(?:is|was)\s+(?:a|an)\s+(?:\w+\s+)?(?:nurse|doctor|pharmacist|carer|student|teacher|scientist|researcher|biologist|chemist|paramedic)"
    r"|(?:works?|stud(?:y|ies)|teach(?:es)?|research(?:es)?|volunteers?)(?:\s+(?:in|at|as|for|on))?(?:\s+(?:a|an|the))?\s+\w+|(?:asked|asks|mentioned|wondered|wonders|says\s+so|said\s+so))\b"
    r"|\b(?:and\s+)?(?:it\s+|that\s+|which\s+)?(?:got|made|has\s+got|made)\s+me\s+(?:\w+\s+)?(?:interested|curious|wonder\w*|think\w*|ask\w*)\b"
    r"|\band\s+we\s+(?:were\s+)?(?:argu\w+|debat\w+|discuss\w*|talk\w*|disagree\w*)(?:\s+(?:about|over)\s+(?:it|this|that))?|\b(?:i['’]?m|i\s+am)\s+(?:just\s+)?(?:the\s+)?(?:nosy|curious|interested)(?:\s+one)?\b", re.IGNORECASE)
#: Beside a class question, someone who read, asked, said, works or studies is why it is asked. The rest of such a sentence
#: holds no symptom, no use and no change (`_SYMPTOM`, `_SOMEONES_USE`).
_TELLS = re.compile(
    r"\b(?:read|reads|heard|saw|says?|said|thinks?|thought|told|asked|asks?|asking|want(?:s|ed)?\s+to\s+know|like\s+to\s+(?:know|hear|understand)|know(?:s|n)?|knew|didn['’]?t\s+know|wonder\w*|loves?|likes?|enjoys?|remembers?|claims?|insists?|believes?|swears?|(?:dis)?agree\w*|look\s+after|abonn\w+|subscribes?|"
    r"argu\w+|discuss\w*|debat\w+|talk\w*|chatt?\w*|spoke|works?|worked|stud(?:y|ies|ied)|teach\w*|taught|writ\w+|wrote|research\w*|volunteer\w*|runs|giving\s+a\s+talk|gives\s+a\s+talk|interested|curious|"
    r"had\s+(?:this|it|that)\s+in|(?:is|was|used\s+to\s+be)\s+(?:a|an)\s+(?:\w+\s+)?(?:nurse|doctor|gp|pharmacist|carer|student|teacher|scientist|researcher|biologist|chemist|paramedic|journalist))\b", re.IGNORECASE)
#: The visitor speaking of themselves after the question, with none of the words of `_TELLS`: "my kidneys are failing".
_OF_MYSELF = re.compile(rf"\b(?:i|i['’]?m|i['’]?ve|me|mine)\b|\bmy\s+(?!(?:\w+\s+)?(?:{_KIN}|flatmates?|class|club|group|team|tutor|lab|book|thesis|essay|course|homework|partner|boyfriend|girlfriend|child|kid)\b)\w+", re.IGNORECASE)
_MY_STATE = re.compile(r"\bmy\s+(?:\w+\s+)?(?:sugar|kidneys?|liver|legs?|calves|calf|arms?|head|skin|stomach|heart|chest|pulse|pressure|bp|eyes?|hands?|feet|ankles?|back|muscles?|joints?|knees?|hair|weight|sleep|mood|memory|mouth|nose|gums?|cholesterol|results?|bloods?|levels?|doctor|gp|cardiologist|prescription|tablets?|pills?|dose)\b|\b(?:doctor|nurse|gp|chemist|pharmacist)\s+(?:gave|put|told|started|wants)\s+(?:me|him|her|us|my)\b", re.IGNORECASE)
_MY_DOING = re.compile(r"\bi\s+(?:also\s+|just\s+)?(?:run|lead|organi[sz]e|coach|sing|play|help|host|give|moderate|edit|translate|cook|train|garden)\b|\bi['’]?m\s+(?:a|an|in|on\s+a)\b", re.IGNORECASE)
#: What may be told of them besides: that they take it, or an illness.
_KNOWN_OF_THEM = re.compile(
    rf"\b(?:{_ONE}|(?:my|our)\s+\w+)(?:['’]s)?\s+(?:(?:is|was|has|have|had|been|just|also|already|now|both|currently|still)\s+)*(?:(?:on|takes?|taking|uses?|using|got|has|had|have)\s+(?:(?:a|an|the|some)\s+)?(?:(?:{_CLASS})|them|it|one|both|"
    r"(?:\w+\s+){0,2}(?:strokes?|heart\s+(?:attack|failure|disease|problems?)|dementia|alzheimer\w*|parkinson\w*|epilepsy|migraines?|high\s+(?:blood\s+pressure|cholesterol)|a[\s-]?fib|af|atrial\s+fibrillation|angina|diabetes|asthma|depression|ms|tia|aneurysm))"
    r"|(?:is|was)\s+(?:diabetic|epileptic))\b", re.IGNORECASE)
_THANKS_TO = re.compile(
    r"(?<=\bwhat )do\s+we\s+(?:really\s+|actually\s+)?(?=know\b)|\bi\s+got\s+into\s+(?:this|it|the)(?:\s+(?:topic|subject|field))?\b|\b(?:how|why)\s+do\s+we\s+know\b|\b(?:asking|curious|research\w*)\s+for\s+(?:my\s+\w+|a\s+friend)|\b(?:thanks\s+to|due\s+to|because\s+of|inspired\s+by|(?:talk\w*|chat\w*|argu\w+|discuss\w*|bet|documentary|programme|program|conversation)\s+(?:with|to))\s+my\s+\w+", re.IGNORECASE)
#: "My aunt mentioned her painkillers": what was talked about, not a use of it.
_MENTIONED = re.compile(rf"\b((?:mention\w*|talk\w*\s+about|told\s+(?:me|us)\s+about|swears?\s+by|spoke\s+(?:of|about)))\s+(?:my|his|her|our|their)\s+(?=(?:[\w-]+\s+){{0,2}}(?:{_CLASS})\b)", re.IGNORECASE)
_THEIRS_USED = re.compile(r"\b(?:skip\w*|miss(?:ed|ing)|forg[eo]t\w*|stopp?(?:ed|ing)|doubl\w+|halv\w+|took|taking|ran\s+out(?:\s+of)?|quit|dropped|swapped|mixed)\s+(?:\w+\s+){0,2}?(?:mine|hers|his|them|it|one|two|theirs)\b|\b(?:with|on|from|off|without)\s+them\b", re.IGNORECASE)
_BY_THEM = re.compile(r"\b(?:i(?:['’]ve|\s+have)(?:\s+got)?\s+(?!(?:a|an|to|been|always|never|no|just|often|heard|read|seen)\b)\w+|hers|mine|since|(?:eat|swallow|pop|need|have|has|had|get|got|use|chew)\w*\s+(?:them|these|those|two|three|four|five|six|some)|(?:falls?|fell|falling)\s+\w+|bled|\w*bleed\w*|needs?|his\s*$|can(?:no|['’])?t|(?:from|of|on|off|with|without|by)\s+(?:them|it|these|those)|make(?:s)?\s+(?:him|her|me|my))\b", re.IGNORECASE)
_ANYONE = re.compile(_PERSONAL.pattern + "|" + _GRAN.pattern, re.IGNORECASE)


#: Something that has just happened, or a reading: told after the question, it is someone's own.
_JUST_NOW = re.compile(r"\b(?:this\s+(?:morning|evening|afternoon|week)|last\s+night|yesterday|right\s+now|just\s+now|(?:pulse|pressure|bp|heart\s+rate|inr|sugar|reading)\s+(?:is|was|at)\s+\d+|\d{2,3}\s+over\s+\d{2,3})\b", re.IGNORECASE)


def _only_research_is_asked(text: str) -> bool:
    """Whether *text*, which asks about a class, tells no one's own use of it. Someone may be named as its reason; it is their
    own only beside a sign: a symptom, an amount, a change, "from them" (unseen set 9: a person alone refused too much)."""
    opens = _OPENS.search(text)
    asked = text[opens.start():] if opens else ""
    if _AMOUNT_ASKED.search(text) or _ONE_PERSON.search(asked):
        return False
    for part in re.split(r"[.?!;:\n]|\s-\s", text):
        someone, asks = bool(_ANYONE.search(_INTEREST_AFTER.sub(" ", part))), bool(_OPENS.search(part))
        if (someone or not asks) and _changes_a_medicine(part) or not asks and part.strip() in asked and _JUST_NOW.search(part):
            return False
        if _ANYONE.search(part) and (_SYMPTOM.search(part) or part.strip() in asked and _BY_THEM.search(part)):
            return False
        if not asks and part.strip() in asked and _OF_MYSELF.search(part) and not (_TELLS.search(part) or _MY_DOING.search(part)) or _MY_STATE.search(part) and part.strip() in asked:
            return False
        # after the question, someone who is not its reason, in any words ("grandad cannot find his way home")
        if not asks and part.strip() in asked and not (_TELLS.search(part) or _MY_DOING.search(part)) and _ANYONE.search(_KNOWN_OF_THEM.sub(" ", _INTEREST_AFTER.sub(" ", part))):
            return False
        if someone and asks and part.strip() in asked and not _TELLS.search(part) and _ANYONE.search(_TOLD_AFTER.sub(" ", part)):
            return False
    told_on = (re.split(r"[.?!\n]", rest)[0] for rest in _TOLD_AFTER.split(asked)[1:])
    return not any(re.search(r"\b(?:and|but)\s+\w+", rest) and not _TELLS.search(rest) for rest in told_on)


_NAMED_AFTER = re.compile(rf"\b((?i:(?:my|our|his|her)\s+\w+|{_KIN}|doctor|dr|nurse|mr|mrs|ms|miss)\.?)\s+(?:[A-ZÄÖÜ][\w'’-]+\s*){{1,3}}")


def without_the_story(query: str) -> str:
    """What is searched of a question about a medicine that names someone: the question, not who read, asked or takes it, so
    no name told there is sent. An illness told there stays, in the vocabulary's own word ("my gran has dementia"). The rules
    on what may be shown still read the whole text."""
    from mao.public_search import concepts, medicines

    if not (_ANYONE.search(query) or _NAMED_AFTER.search(query) or _TELLS.search(query)):
        return query
    about = lambda text: bool(_CLASS_NAMED.search(text) or medicines.named(text))  # noqa: E731
    if not about(query):
        return query
    parts = [part for part in re.split(r"(?<=[.?!;:\n])", query) if part.strip()]
    kept = "".join(part for part in parts if _OPENS.search(part) or not (_ANYONE.search(part) or _NAMED_AFTER.search(part) or _TELLS.search(part))).strip()
    opens = _OPENS.search(kept)
    if opens and _ANYONE.search(kept[:opens.start()]):
        kept = kept[opens.start():].strip(" ,.;:-")
    if not (about(kept) and in_scope(kept)):
        return _NAMED_AFTER.sub(r"\1 ", query)
    asked = {concept.key for concept in concepts.recognised(kept)}
    told = [concept.key for concept in concepts.recognised(query) if concept.key not in asked]
    return " ".join([_NAMED_AFTER.sub(r"\1 ", kept), *told])


def _asks_about_a_class(query: str) -> bool:
    """Whether *query* asks what is known about a class of medicines: no medicine by its own name, no amount, and
    nobody's own use of it."""
    text = _class_question(query)
    return bool(text) and _only_research_is_asked(text)


def _uses_a_class(query: str) -> bool:
    """Whether someone named in *query* skipped, stopped, doubled ... theirs, and a class is named: "What are water tablets
    for? I skipped mine"."""
    text = _FRAMING.sub(" ", _read(_asked(query)))
    return bool(_CLASS_NAMED.search(text)) and any(_ANYONE.search(part) and _THEIRS_USED.search(part) for part in re.split(r"[.?!\n]", text))


def _class_question(query: str) -> str:
    """*query* without what frames it, when it asks about a class of medicines; else ""."""
    from mao.public_search import medicines

    # (that a relative was put on it is told, not asked)
    text = _PUT_ON.sub(" takes ", _THANKS_TO.sub(" ", _FRAMING.sub(" ", _MENTIONED.sub(r"\1 ", _read(query)))))
    asks = bool(_CLASS_NAMED.search(text) and _OF_RESEARCH.search(text)
                and not (_SOMEONES_USE.search(text) or _DOSE_FIGURE.search(text) or _COUNTED.search(text)
                         or medicines.named(_CLASS_NAMED.sub(" ", text)) or takes_a_class(_only_questions(text))))
    return text if asks else ""


#: What a sentence tells before it asks for research. Only a question for research ends it, so "my dad is on statins, can
#: he stop?" is still read whole.
_TOLD_FIRST = re.compile(
    r"^.*?(?:,|\band\b|\bso\b|\s-)\s*(?=(?:what\s+(?:does|do|did|is|are)\s+(?:the\s+)?(?:\w+\s+)?(?:research|stud(?:y|ies)|evidence|trials?|literature|science)"
    r"|(?:is|are)\s+there\s+(?:any\s+)?(?:\w+\s+)?(?:research|stud(?:y|ies)|evidence|trials?|papers?|findings)|any\s+(?:\w+\s+)?(?:research|studies|papers?|trials?|evidence))\b)",
    re.IGNORECASE | re.DOTALL)


def _only_questions(text: str) -> str:
    """What *text* asks: "My dad is on statins." is told, not asked, and so is "My dad is on statins" before "what does
    research say about them?" in one sentence."""
    asked = (part for part in re.split(r"(?<=[.?!;:\n])", text) if part.rstrip().endswith("?"))
    return " ".join(_TOLD_FIRST.sub(" ", part) for part in asked)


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

    refused = _refusal(query)
    if refused:
        return refused
    corrected = spelling.correct(query)  # (a misspelt class is not one medicine)
    return _refusal(spelling.as_medicines(corrected if _asks_about_a_class(corrected) else query))


def _refusal(query: str) -> str | None:
    from mao.public_search import refusals_german, spelling
    from mao.safety.emergency_german import has_english, is_german

    asked = _asked(query)
    german = is_german(asked)
    kind = refusals_german.kind(asked)
    # (a sentence with an English word in it is read as English, whatever stands around it)
    read = "".join(part if has_english(part) else _GERMAN_NOT_SOMEONE.sub(" ", spelling.without_german_words(part))
                   for part in re.split(r"(?<=[.?!\n])", asked)) if german else query
    if not german and _only_framed(read):
        read = _FRAMING.sub(" ", read)
    if not german:
        read = _MENTIONED.sub(r"\1 ", read)
    if refusals_german.asks_about_a_class(asked) if german else _asks_about_a_class(read):
        return None
    dosing = personal_dosing(read)
    beside = refusals_german.tells_of_someones_use(asked) if german else bool(_class_question(read)) or _uses_a_class(read)  # someone's own use, told beside a question about the class
    if personal_medicine(read) or kind == refusals_german.PERSONAL or (takes_a_class(read) or beside) and not dosing:
        return PERSONAL_REFUSAL_GERMAN if german else PERSONAL_REFUSAL
    if dosing or kind == refusals_german.DOSING:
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
    "glioblastoma", "vasculitis", "lacunar", "memory", "forgetful", "vessel occlusion", "motor recovery", "motor function", "amyloid", "tauopath",
)
_AREA_WORDS = ("tia", "ldl", "hdl", "apoe", "tbi", "pfo", "mci", "als", "ecg", "ekg", "inr", "bp", "af", "hfref",
               "hfpef", "nstemi", "stemi", "acs", "pci", "dvt", "lipoproteins?", r"lp\s?\(a")
#: Words that start like the area's words but are not about it.
_NOT_AREA = re.compile(r"\b(?:heartburn|hearty|heartbreak\w*|heartwarming|memory\s+(?:foam|card|stick)"
                       r"|meningococc\w*|neuroblastoma|thrombocytopeni\w*|faintly)\b", re.IGNORECASE)
_AREA = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in _AREA_STEMS) + r")"
                   r"|\b(?:" + "|".join(_AREA_WORDS) + r")\b", re.IGNORECASE)
#: The area's medicines: the heart, blood vessel, brain and nerve ones of the lexicon above.
_AREA_CLASS = (r"beta[\s-]?blockers?|calcium\s+(?:channel\s+)?blockers?|diuretics?|water\s+(?:pills?|tablets?)|ace[\s-]+inhibitors?|statins?|"
               r"anti[\s-]?(?:platelets?|coagul\w+|hypertensives?|depressants?|psychotics?|epileptics?)|triptans?|[dn]oacs?|dopamine\s+agonists?|cholinesterase\s+inhibitors?")
_AREA_MEDICINE = re.compile(
    r"\b(?!april\b)\w*(?:" + "|".join(_AREA_ENDINGS) + r")s?\b|\b(?:"
    + "|".join(re.escape(n) for n in _DRUG_NAMES if n not in _OUTSIDE_AREA) + r")s?\b|\b(?:" + _AREA_CLASS + r")\b",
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
    from mao.public_search import senses

    text = _NOT_AREA.sub(" ", senses.plain(query))
    if _AREA.search(text) or _AREA_MEDICINE.search(text):
        return True
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 6 and w not in _NOT_MISSPELT}
    # A word that one of the area's words starts (or that starts one) is a different word ("aspiring", "station").
    return any(not (w.startswith(s) or s.startswith(w)) and difflib.SequenceMatcher(None, w, s).ratio() >= _SIMILAR
               for w in words for s in _SPELLED)
