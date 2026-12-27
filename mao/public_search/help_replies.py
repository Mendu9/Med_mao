"""Fixed replies to questions about the demo itself: what it is, how to use it, personal data, a fault, its sources, and
greetings, in English and German (search 1.2).

Only a question that names nothing in the area is read here. No model, no network, no logging, and nothing of the
question is in a reply. Someone in trouble may
type only "help", so every reply ends with the emergency line.
"""
from __future__ import annotations

import re

from mao.public_search.rules import ABOUT_DEMO, EMERGENCY_LINE
from mao.safety.emergency_german import is_german

ISSUES_URL = "https://github.com/Mendu9/Med_mao/issues"
EMERGENCY_LINE_GERMAN = ("Wenn jemand vielleicht einen Schlaganfall oder einen anderen Notfall hat, rufen Sie sofort den "
                         "Notruf an (112).")

USE = ("Type a question in your own words and send it. Name the condition or the medicine each time, because each question "
       "is searched on its own. The demo shows up to five studies with their authors' conclusions and a link to each. For "
       "example: Does regular aerobic exercise lower blood pressure?\n\n" + EMERGENCY_LINE)
PRIVACY = ("There are no accounts. Your question, with the personal details the app recognises removed, is sent to PubMed "
           "and, turned into search terms, to the database that holds the library. Please do not enter personal or medical "
           "details. The full notice is on this page, under the privacy heading.\n\n" + EMERGENCY_LINE)
REPORT = (f"You can report a problem on [our GitHub page]({ISSUES_URL}). Please do not include medical details; what you write there is "
          "public.\n\n" + EMERGENCY_LINE)
SOURCES = ("The demo searches PubMed, the database of medical studies of the US National Library of Medicine, and a small "
           "reviewed library. Each study is shown with its authors' own conclusion and a link to its record. No AI writes "
           "the answer.\n\n" + EMERGENCY_LINE)

ABOUT_GERMAN = ("Diese Demo durchsucht veröffentlichte Forschung zu Gehirn, Schlaganfall, Demenz, Herz und Blutgefäßen, in "
                "PubMed und in einer kleinen geprüften Bibliothek. Sie zeigt, was die Autorinnen und Autoren der Studien "
                "schließen, in deren eigenen Worten. Keine KI schreibt die Antwort, und sie ist kein ärztlicher Rat. Bitte "
                "fragen Sie auf Englisch, zum Beispiel: „Does regular aerobic exercise lower blood pressure?“\n\n"
                + EMERGENCY_LINE_GERMAN)
USE_GERMAN = ("Schreiben Sie eine Frage in eigenen Worten, am besten auf Englisch, und nennen Sie jedes Mal die Krankheit "
              "oder das Medikament: Jede Frage wird für sich gesucht. Sie sehen bis zu fünf Studien mit dem Schluss ihrer "
              "Autorinnen und Autoren und einem Link.\n\n" + EMERGENCY_LINE_GERMAN)
PRIVACY_GERMAN = ("Es gibt keine Konten. Ihre Frage geht ohne die persönlichen Angaben, die die App erkennt, an PubMed und, "
                  "in Suchbegriffe umgewandelt, an die Datenbank der Bibliothek. Bitte geben Sie keine persönlichen oder "
                  "medizinischen Angaben ein. Der ganze Hinweis steht auf dieser Seite unter „Privacy“ (auf Englisch).\n\n"
                  + EMERGENCY_LINE_GERMAN)
REPORT_GERMAN = (f"Einen Fehler können Sie auf [unserer GitHub-Seite]({ISSUES_URL}) melden. Bitte ohne medizinische Angaben; was Sie dort "
                 "schreiben, ist öffentlich.\n\n" + EMERGENCY_LINE_GERMAN)
SOURCES_GERMAN = ("Die Demo durchsucht PubMed, die Studiendatenbank der National Library of Medicine der USA, und eine "
                  "kleine geprüfte Bibliothek. Zu jeder Studie sehen Sie den Schluss ihrer Autorinnen und Autoren und "
                  "einen Link. Keine KI schreibt die Antwort.\n\n" + EMERGENCY_LINE_GERMAN)

# --- which of them a question gets ----------------------------------------------------------------------------------
# Read only for a question that would otherwise be told it is outside the area: a rule here chooses between two fixed
# texts, never whether something is searched or refused. So the rules may be loose.

_IT = r"(?:this|that|the|your|ur) (?:\w+ )?(?:app|demo|site|website|page|tool|chat ?bot|bot|service|program(?:me)?|system|thing|search|assistant)|med ?mao"
_TYPED = r"(?:i|we|people) (?:type|typed|write|wrote|enter|entered|ask|asked|put|send|search)"
_MINE = r"(?:my|our|personal|private|user|users) (?:\w+ )?(?:data|details|info\w*|questions?|searches|search|chats?|messages?|history|input|name|entries)"
_SAVED = r"(?:sav|stor|keep|kept|log|track|record|shar|sell|sold|collect|train|delet|process|handl|protect|remember|us)(?:e|es|ed|ing|ged|s)?"
_ENGLISH = (
    ("privacy", rf"\b(?:privacy|gdpr|data protection|cookies?|anonymous\w*|personal (?:data|info\w*|details))\b|\b{_MINE}\b.*\b(?:{_SAVED}|safe|secure|private|go|goes|happens?|see|read)\b"
                rf"|\b(?:{_SAVED}|happens?|safe|see|read|do with)\b.*\b(?:{_MINE}|{_TYPED})\b|\b{_TYPED}\b.*\b(?:{_SAVED}|safe|private)\b"),
    ("report", r"\b(?:report|submit|send|give|leave|flag|found|noticed?|think|seems?|is|got)\b(?: \w+){0,5} (?:bugs?|problems?|errors?|faults?|broken|wrong|mistakes?|feedback|complaints?|issues?)\b"
               rf"|\b(?:contact|reach|email|write to) (?:you|them|the (?:team|developers?|makers?|owner|author)|someone|support)\b|\b(?:{_IT}|it|link|button)\b.*\b(?:not|doesn t|does not|isn t|stopped) (?:work\w*|load\w*|open\w*)\b"),
    ("sources", rf"\b(?:results?|sources?|studies|collection|articles?|papers?)\b.*\b(?:ranked|sorted|ordered|chosen|selected|picked|peer reviewed|current|updated|old)\b|\b(?:current|updated|recent)\b.*\byour\b|\b(?:current|up to date|old|big|large)\b.*\b(?:collection|library|database)\b"
                rf"|\b(?:sources?|databases?|pubmed|google|wikipedia)\b.*\b(?:you|use|used|this|it|here)\b|\b(?:you|does it|{_IT})\b.*\b(?:sources?|databases?|pubmed|google|wikipedia)\b"
                rf"|\b(?:answers?|results?|information|info|articles?|papers?|passages?|studies)\b.*\b(?:come|coming|from|up to date|reliable|accurate|trust\w*|here|{_IT})\b"
                rf"|\b(?:trust|rely on|up to date|reliable|accurate|trustworthy)\b.*\b(?:you|answers?|results?|articles?|here|{_IT})\b"),
    ("use", rf"\bhow (?:do|can|should|to|would|does) (?:\w+ )?(?:use|work|ask|search|start|operate)\b(?: with)?(?: (?:{_IT}|it|this|here|you|a question))+|\bhow to (?:use|ask|start)$"
            rf"|\bwhat (?:am i|are we) supposed to\b|\b(?:text|search|question) box\b|\bin the box\b|\bexample (?:questions?|searches)\b|\b(?:questions?|something) (?:i|to) (?:could |can )?(?:try|ask)\b|\bwhat (?:can|should|do|could|may) i (?:ask|type|write|search|enter|do here)\b|\b(?:languages?|english|german|french|spanish|topics?|questions?|subjects?)\b.*\b(?:cover\w*|(?:can|may|should|could) i|support\w*|(?:do|can) you|{_IT})\b"
            r"|\b(?:can|may|do|must) (?:i|you)\b.*\b(?:ask|write|type|speak|understand)\b.*\b(?:english|german|french|spanish|another language)\b"),
    ("about", rf"\b(?:{_IT})\b|^(?:(?:hi|hello|so|ok|and|please) )?(?:who|what) (?:are|is|do|does|can|could) (?:you|this)(?: \w+){{0,4}}$|\bhow (?:do|does|can|could) (?:you|this|it) (?:work|function|know|find|decide|handle|answer|choose)\w*\b|\b(?:excerpts?|passages?|abstracts?|quotes?)\b.*\b(?:answers?|instead)\b|\b(?:are|is) (?:you|this|it|there)\b.*\b(?:doctor|nurse|human|person|robot|bot|ai|chat ?gpt|machine|free|real|advice)\b"
              r"|\bam i (?:talking|speaking|chatting|writing)\b|\bwho (?:made|built|created|runs|owns|developed|wrote|is behind|is responsible)\b.*\b(?:you|this|it)\b|\bmedical advice\b|\byour (?:limits?|limitations?|purpose)\b|\bwhy (?:didn t|did not|don t|do not|won t|can t) (?:you|it)\b"
              r"|\b(?:need|have|create|make) (?:to )?(?:an? )?(?:account|log ?in|sign ?up|register|pay)\b|^(?:please )?help(?: me)?(?: please)?$|^test(?:ing)?$|^(?:please )?introduce yourself$"),
)
_ES = r"(?:die|der|das|diese\w*|dieses|eure?|ihre?|deine?|dem|den|hier) (?:\w+ )?(?:app|demo|seite|webseite|website|tool|chat ?bot|bot|dienst|programm|system|angebot|suche|ding|assistent)|med ?mao"
_MEINE = r"(?:meine?[nrm]?|unsere?[nrm]?|persönliche[nr]?|personenbezogene[nr]?) (?:\w+ )?(?:daten|fragen?|angaben|eingaben?|informationen|suchen|chats?|verlauf|namen?)"
_GERMAN = (
    ("privacy", rf"\b(?:datenschutz\w*|dsgvo|cookies?|anonym\w*|persönliche[nr]? (?:daten|angaben))\b|\b{_MEINE}\b.*\b(?:\w*speicher\w*|weiter\w*|sicher|passiert|verarbeit\w*|geteilt|gelesen|sehen|verkauft|gelöscht|geschützt)\b"
                rf"|\b(?:\w*speicher\w*|passiert|sammel\w*|verkauf\w*|teil(?:t|en|st)|sicher|geht|gehen|sieht|liest|macht)\b.*\b(?:{_MEINE}|(?:ich|man) (?:\w+ )?(?:schreib\w*|eingeb\w*|eintipp\w*|frag\w*))\b|\bich (?:\w+ )?(?:schreibe|eingebe|eintippe|frage)\b.*\b\w*speicher\w*"),
    ("report", rf"\b(?:fehler|bug|problem|störung|feedback|rückmeldung|beschwerde)\b.*\b(?:melde\w*|gefunden|schick\w*|geben|mitteil\w*|entdeckt)\b|\b(?:melde|meldet|melden|gefunden|habe)\b.*\b(?:fehler|bug)\b|\b(?:kontakt|kontaktier\w*|erreiche\w*)\b.*\b(?:euch|sie|entwickler\w*|team|betreiber\w*|{_ES})\b"
               rf"|\b(?:{_ES}|link|irgendwas|etwas)\b.*\b(?:funktioniert|geht|lädt|klappt)\b.*\bnicht\b"),
    ("sources", rf"\b(?:quellen?|datenbank(?:en)?|pubmed|google|wikipedia)\b.*\b(?:ihr|sie|du|hier|nutzt|nutzen|verwende\w*|benutz\w*|{_ES})\b|\b(?:woher|wo)\b.*\b(?:antworten?|informationen|infos?|daten|studien|ergebnisse|artikel)\b"
                rf"|\b(?:antworten?|ergebnisse|informationen|studien|artikel|{_ES})\b.*\b(?:zuverlässig|aktuell?|verlässlich|vertrauen|trauen|genau|stammen|kommen)\b|\b(?:zuverlässig|aktuell?|verlässlich|vertrauen|trauen)\b.*\b(?:daten|antworten?|ergebnisse|artikel|studien|hier|{_ES})\b"),
    ("use", rf"\bwie (?:ich|man) (?:das|es|dies|hier|die|sie)\b.*\b(?:benutz\w*|nutz\w*|bedien\w*|verwend\w*)\b|\bwie (?:benutz\w*|nutz\w*|verwend\w*|bedien\w*|stell\w*|such\w*|frag\w*|geht|kann|soll|muss|funktioniert)\b.*\b(?:{_ES}|eine frage|hier|das hier)\b|\b(?:was|(?:zu )?welche[nrs]? (?:fragen|themen)|worüber|wonach) (?:kann|darf|soll|muss) (?:ich|man)\b.*\b(?:fragen|stellen|eingeben|suchen|schreiben)\b"
            r"|\bwas (?:ich|man) hier (?:\w+ )?(?:machen|tun|eingeben|schreiben|fragen)\b|\b(?:auf|in|sprech\w*|sprichst|versteh\w*) (?:\w+ )?(?:deutsch|englisch|türkisch|sprachen?)\b|\bwelche\w* sprachen?\b"),
    ("about", rf"\b(?:{_ES})\b|\bwas (?:ist|macht) das (?:hier )?(?:für|eigentlich)?|\b(?:ärztlichen?|medizinischen?) rat\b|\b(?:bekomme|kriege|finde) ich hier\b|\b(?:wer|was|wozu|wofür) (?:bist|seid|sind|kannst|können|könnt|macht|machst|ist) (?:du|ihr|sie|das|dies)(?: (?:hier|genau|eigentlich|denn|alles|machen|tun|für mich tun))*$|\b(?:bist|sind|ist|rede|schreibe|spreche)\b.*\b(?:arzt|ärztin|mensch\w*|roboter|ki|bot|maschine|chat ?gpt|kostenlos|gratis|computer)\b"
              r"|\b(?:kostet|kosten|anmeld\w*|registrier\w*|konto|bezahl\w*)\b.*\b(?:das|es|ich|man|hier|etwas)\b|\b(?:muss|brauche|kostet) (?:ich|man|das|es)\b.*\b(?:anmeld\w*|registrier\w*|konto|bezahl\w*|etwas|geld)\b|^(?:bitte )?(?:hilfe|hilf mir)(?: bitte)?$|\b(?:können sie|kannst du) mir (?:bitte )?helfen$"),
)
#: A greeting or thanks opens the text; a short text that opens so is nothing more.
_GREETING = (re.compile(r"(?:(?:ok|okay|oh|yes|right) )?(?:hi+|hel+o+|hey+|hiya|howdy|greetings|good (?:morning|afternoon|evening|night|day)|how are you|bye|goodbye|see you|cheers|thanks?|thank you|thx|ty|many thanks|"
                        r"cool|nice|awesome|perfect|great|(?:that|this) (?:was|is) (?:really |very |so )?(?:helpful|useful|great|good|nice))\b"),
             re.compile(r"(?:hallo|moin|servus|grüß gott|gruess gott|grüezi|guten (?:tag|morgen|abend)|gute nacht|danke\w*|(?:vielen|herzlichen|besten|tausend|lieben) dank|super|prima|toll|"
                        r"tschüss|tschüß|tschau|ciao|auf wiedersehen|schönen (?:tag|abend)|alles klar|bis bald)\b"))
_GREETING_WORDS = (9, 9)
_REPLIES = {"about": (ABOUT_DEMO, ABOUT_GERMAN), "use": (USE, USE_GERMAN), "privacy": (PRIVACY, PRIVACY_GERMAN),
            "report": (REPORT, REPORT_GERMAN), "sources": (SOURCES, SOURCES_GERMAN)}
_RULES = tuple(tuple((topic, re.compile(rule)) for topic, rule in rules) for rules in (_ENGLISH, _GERMAN))
#: Words of these questions; a word with the same letters in another order is read as one ("waht", "serach").
_KNOWN = ("what", "your", "this", "that", "with", "search", "report", "question", "questions", "data", "source", "sources", "privacy", "hello", "thanks",
          "thank", "website", "store", "results", "answers", "anmelden", "hallo", "danke", "quellen", "daten", "fehler", "melden", "fragen", "speichern", "gespeichert")
_BY_LETTERS = {"".join(sorted(word)): word for word in _KNOWN}
_SHORT = {"u": "you", "r": "are", "ur": "your", "whats": "what is", "whos": "who is", "wat": "what", "pls": "please", "plz": "please"}
#: No question about the demo is longer.
_LONGEST = 250


def _read(query: str) -> str:
    words = re.findall(r"[^\W_]+", query.lower())
    return " ".join(_SHORT.get(w) or (_BY_LETTERS.get("".join(sorted(w)), w) if len(w) > 3 else w) for w in words)


def reply(query: str) -> str | None:
    """The fixed reply to a question about the demo, a greeting or thanks; otherwise None. For a question that names
    nothing in the area (see above)."""
    if len(query) > _LONGEST:
        return None
    text = _read(query)
    german = is_german(query)
    for language in ((1, 0) if german else (0, 1)):
        for topic, rule in _RULES[language]:
            if rule.search(text):
                return _REPLIES[topic][language]
        if _GREETING[language].match(text) and len(text.split()) <= _GREETING_WORDS[language]:
            return _REPLIES["about"][language]
    return None
