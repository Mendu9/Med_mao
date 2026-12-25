"""Build the frozen list of ordinary German words that the refusal's misspelt-medicine step must not read as medicines
(senior reviewer, 2026-12-24: "nicht" was read as one).

Run once, by hand; the request path reads only the committed file `mao/data/german_words.json`. It reads one file that
was downloaded before, and sends nothing. Of the source's 685,829 words, only those are kept that equal a medicine's name
or are one typing error away from one, each spelt with ae/oe/ue and with a/o/u. A German name of a medicine or
substance is left out (`_medicine`; its exceptions and additions were read by hand from what the build found). Run it again whenever a medicine list changes.

Usage: python scripts/build_german_words.py WORDS_FILE
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mao.public_search import medicines, spelling  # noqa: E402

OUT = ROOT / "mao" / "data" / "german_words.json"
URL = "https://github.com/enz/german-wordlist/blob/1071d87d9535b57b80ec076c699f2578a28ee9dc/words"
_SPELLINGS = tuple(str.maketrans(dict(zip("äöüß", way))) for way in (("ae", "oe", "ue", "ss"), ("a", "o", "u", "ss")))
#: Medicines the source lists as German words, with their endings.
_MEDICINES = re.compile(
    r"(?:adiuretin|adrenalin|amphetamin|ass|aspirin|atropin|azidothymidin|chinidin|chinin|chloroquin|clenbuterol|clotrimazol|"
    r"cobalamin|codein|colchicin|cortison|desomorphin|digitalis|digitoxin|digoxin|disulfiram|dopamin|ephedrin|epoetin|ergonovin|"
    r"ergotamin|erythropoetin|heparin|hydrocortison|immunglobulin|insulin|kodein|kortison|lidocain|melatonin|methadon|morphin|"
    r"nandrolon|nitroglyzerin|nitroglycerin|nystatin|oxytozin|papaverin|penizillin|penicillin|statin|strophanthin|sumatriptan|"
    r"testosteron|tetrahydrocannabinol|theophyllin|thiamin|yohimbin|zidovudin|abciximab|azithromycin|astatin|belladonna|berberin|carotin|carotinoid|cumarin|curcuma|darob|digitalisat|guarana|"
    r"kreatin|laxative|lecithin|magnesia|meskalin|nitrate|opiate|propolis|psilocybin|pyridoxin|valeriana|betablocker|botox|"
    r"botulinumtoxin|estrogen|oestrogen|lithium|niacin|nitroprussid)(?:e|s|en|es|n)?")

#: German writes a substance without the English e at the end ("Adenosin"); these are everyday words all the same.
_SUBSTANCE = re.compile(r"\w{3,}(?:in|on|an|ol|at|id|it|yl|am|il|en)")
_EVERYDAY = frozenset(
    "automobil dynamit febril hormon machet membran montan primaten sardin serpentin substrat uterin versen volatil "
    "steril metadat anemon format tangerin graphit ultramarin metabolit prosten nomine triell steller guttat iriden felden anatas".split())


def _medicine(word: str, names: frozenset[str]) -> bool:
    if _MEDICINES.fullmatch(word):
        return True
    stems = {word.removesuffix(end) for end in ("", "s", "n", "en", "es")}
    return any(s + "e" in names and _SUBSTANCE.fullmatch(s) and s not in _EVERYDAY for s in stems)


def main(path: Path) -> None:
    source = path.read_bytes()
    german = {word.lower().translate(way) for word in source.decode("utf-8").split() for way in _SPELLINGS}
    known = spelling.english_words()
    names = spelling.any_medicine()
    near = names.union(*(spelling.one_error_from(name) for name in names))
    # and the ones that are a brand name as they stand ("rufen", to call)
    near |= {word for word in german if medicines.named(word)}
    words = sorted(w for w in german & near if w.isascii() and w.isalpha() and w not in known and not _medicine(w, names))
    print("left out as a substance:", *sorted(w for w in german & near if w not in known and _medicine(w, names)))
    OUT.write_text(json.dumps({
        "purpose": "Ordinary German words that equal a medicine's name or are one typing error away from one; the public "
                   "search's refusal never reads them as medicines. Frozen: built once by scripts/build_german_words.py.",
        "source": {"name": "enz/german-wordlist, the file `words`", "url": URL, "licence": "CC0-1.0",
                   "sha256": hashlib.sha256(source).hexdigest(), "read": "2026-12-24"},
        "words": " ".join(words)}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(german), "German spellings,", len(words), "kept,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
