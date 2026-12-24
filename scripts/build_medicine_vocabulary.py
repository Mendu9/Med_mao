"""Build the public demo's frozen medicine vocabulary (owner rulings on the fifth run, 2026-12-17, point 2).

Run once, by hand, on the build path; the request path reads only the committed file
`mao/data/medicine_vocabulary.json`. Source: MeSH (U.S. National Library of Medicine), read through NCBI E-utilities
with no tool name and no e-mail address; only the public names below are sent.

- Each medicine of the demo's scope (brain, stroke, dementia, heart, blood) is looked up in MeSH. Its names are its
  MeSH heading and those entry terms that are plain words (brand names such as "Eliquis"; no codes, no salts in
  brackets), less the few that are everyday words (`_NOT_A_NAME`). Its classes are its MeSH pharmacologic actions.
- Each class is a MeSH pharmacologic action (its names: the action's heading and entry terms, plus the common names
  people use, listed here), or, where MeSH has none, a class defined here with its members and a WHO ATC group named
  as the source. A class's members are the medicines below whose MeSH actions include it or carry its WHO INN
  stem, with its listed additions and exclusions (MeSH actions are wider or narrower than the class people mean),
  plus its listed sub-classes' members.

Usage: python scripts/build_medicine_vocabulary.py   (writes mao/data/medicine_vocabulary.json)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mao" / "data" / "medicine_vocabulary.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

#: The demo's medicines, by area. A value names the MeSH heading where it differs from the name.
MEDICINES: dict[str, str | None] = {
    # anticoagulants
    "warfarin": None, "acenocoumarol": None, "phenprocoumon": None, "apixaban": None, "rivaroxaban": None,
    "edoxaban": None, "dabigatran": None, "heparin": None, "enoxaparin": None, "dalteparin": None, "tinzaparin": None,
    "fondaparinux": None, "argatroban": None, "bivalirudin": None,
    # antiplatelets
    "aspirin": None, "clopidogrel": None, "ticagrelor": None, "prasugrel": None, "ticlopidine": None,
    "cangrelor": None, "dipyridamole": None, "cilostazol": None, "abciximab": None, "eptifibatide": None,
    "tirofiban": None,
    # thrombolytics, reversal, haemostasis
    "alteplase": "Tissue Plasminogen Activator", "tenecteplase": None, "reteplase": None, "streptokinase": None,
    "urokinase": "Urokinase-Type Plasminogen Activator", "idarucizumab": None, "andexanet alfa": "PRT064445",
    "protamine": "Protamines", "tranexamic acid": None,
    # lipids
    "atorvastatin": None, "rosuvastatin": "Rosuvastatin Calcium", "simvastatin": None, "pravastatin": None,
    "lovastatin": None, "fluvastatin": None, "pitavastatin": None, "ezetimibe": None, "evolocumab": None,
    "alirocumab": None, "inclisiran": "ALN-PCS",
    "bempedoic acid": "8-hydroxy-2,2,14,14-tetramethylpentadecanedioic acid",
    "icosapent ethyl": "eicosapentaenoic acid ethyl ester", "fenofibrate": None,
    "gemfibrozil": None, "bezafibrate": None, "niacin": None,
    # blood pressure, heart failure, rhythm
    "ramipril": None, "lisinopril": None, "enalapril": None, "perindopril": None, "captopril": None,
    "quinapril": None, "trandolapril": None, "benazepril": None, "fosinopril": None,
    "losartan": None, "valsartan": None, "candesartan": None, "irbesartan": None, "telmisartan": None,
    "olmesartan": "Olmesartan Medoxomil", "azilsartan": None, "eprosartan": None, "sacubitril": None,
    "metoprolol": None, "bisoprolol": None, "carvedilol": None, "atenolol": None, "propranolol": None,
    "nebivolol": None, "labetalol": None, "nadolol": None, "sotalol": None, "esmolol": None,
    "amlodipine": None, "nifedipine": None, "felodipine": None, "nimodipine": None, "nicardipine": None,
    "lercanidipine": None, "diltiazem": None, "verapamil": None,
    "hydrochlorothiazide": None, "chlorthalidone": None, "indapamide": None, "furosemide": None, "bumetanide": None,
    "torsemide": None, "spironolactone": None, "eplerenone": None, "finerenone": None,
    "digoxin": None, "ivabradine": None, "vericiguat": None, "hydralazine": None, "isosorbide dinitrate": None,
    "isosorbide mononitrate": "isosorbide-5-mononitrate", "nitroglycerin": None, "ranolazine": None,
    "amiodarone": None, "dronedarone": None, "flecainide": None, "propafenone": None, "colchicine": None,
    # diabetes medicines with heart and stroke trials
    "empagliflozin": None, "dapagliflozin": None, "canagliflozin": None, "sotagliflozin": None,
    "ertugliflozin": None, "semaglutide": None, "liraglutide": None, "dulaglutide": None, "exenatide": None,
    "tirzepatide": None, "metformin": None, "pioglitazone": None,
    # dementia
    "donepezil": None, "rivastigmine": None, "galantamine": None, "memantine": None, "lecanemab": None,
    "donanemab": None, "aducanumab": None,
    # Parkinson's disease
    "levodopa": None, "carbidopa": None, "pramipexole": None, "ropinirole": None, "rotigotine": None,
    "rasagiline": None, "selegiline": None, "safinamide": None, "entacapone": None, "opicapone": None,
    "amantadine": None, "apomorphine": None,
    # epilepsy
    "levetiracetam": None, "lamotrigine": None, "valproate": "Valproic Acid", "carbamazepine": None,
    "oxcarbazepine": None, "eslicarbazepine": "eslicarbazepine acetate", "phenytoin": None, "lacosamide": None,
    "topiramate": None, "zonisamide": None, "brivaracetam": None, "perampanel": None, "cenobamate": None,
    "clobazam": None, "gabapentin": None, "pregabalin": None, "phenobarbital": None,
    # migraine
    "sumatriptan": None, "rizatriptan": None, "zolmitriptan": None, "eletriptan": None, "naratriptan": None,
    "almotriptan": None, "frovatriptan": None, "erenumab": None, "fremanezumab": None, "galcanezumab": None,
    "eptinezumab": None, "rimegepant": None, "ubrogepant": None, "atogepant": None, "lasmiditan": None,
    "onabotulinumtoxinA": "Botulinum Toxins, Type A", "amitriptyline": None,
    # mood, sleep and pain after stroke or in dementia
    "fluoxetine": None, "citalopram": None, "escitalopram": None, "sertraline": None, "melatonin": None,
    "zolpidem": None, "suvorexant": None, "lemborexant": None, "daridorexant": None, "paracetamol":
        "Acetaminophen", "ibuprofen": None,
    # acute stroke and brain injury
    "edaravone": None, "citicoline": "Cytidine Diphosphate Choline", "cerebrolysin": None, "mannitol": None,
    "nerinetide": None, "glibenclamide": "Glyburide", "minocycline": None,
    # multiple sclerosis
    "natalizumab": None, "ocrelizumab": None, "fingolimod": "Fingolimod Hydrochloride", "dimethyl fumarate": None,
    "interferon beta": "Interferon-beta", "glatiramer": "Glatiramer Acetate",
    # owner rulings, sixth run, point 1: the antipsychotics given in dementia and the proton pump inhibitors
    "quetiapine": "Quetiapine Fumarate", "risperidone": None, "olanzapine": None, "haloperidol": None,
    "aripiprazole": None, "omeprazole": None, "esomeprazole": None, "lansoprazole": None, "pantoprazole": None,
}

#: Classes that are MeSH pharmacologic actions: name -> (the action's heading, common names, sub-classes, members
#: limited to this ending (for actions far wider than the class people mean), the ending of an unlisted member).
ACTION_CLASSES: dict[str, dict] = {
    "anticoagulants": {"action": "Anticoagulants", "names": ["anticoagulants", "anticoagulant", "anticoagulation",
                       "anticoagulant therapy", "oral anticoagulants", "oral anticoagulation"],
                       "question_names": ["blood thinners", "blood thinner"],
                       "sub": ["direct oral anticoagulants", "vitamin K antagonists", "low-molecular-weight heparins",
                               "factor Xa inhibitors", "direct thrombin inhibitors"], "exclude": ["abciximab"]},
    "factor Xa inhibitors": {"action": "Factor Xa Inhibitors", "names": ["factor xa inhibitors", "factor xa inhibitor",
                             "anti-xa", "xabans", "xa inhibitors", "xa inhibitor"], "ending": "xaban", "stem": "xaban"},
    "direct thrombin inhibitors": {"action": "Antithrombins", "names": ["direct thrombin inhibitors",
                                   "thrombin inhibitors", "antithrombins"], "ending": "gatran", "stem": "gatran"},
    "antiplatelets": {"action": "Platelet Aggregation Inhibitors", "names": ["antiplatelet", "antiplatelets",
                      "antiplatelet agents", "antiplatelet drugs", "antiplatelet therapy", "anti-platelet",
                      "platelet aggregation inhibitors", "dual antiplatelet therapy", "dapt"],
                      "sub": ["P2Y12 inhibitors"], "exclude": ["argatroban", "icosapent ethyl"]},
    "P2Y12 inhibitors": {"action": "Purinergic P2Y Receptor Antagonists", "names": ["p2y12 inhibitors",
                         "p2y12 inhibitor", "p2y12 receptor antagonists", "p2y12 receptor inhibitors"], "extra": ["prasugrel"]},
    "thrombolytics": {"action": "Fibrinolytic Agents", "names": ["thrombolytics", "thrombolytic", "thrombolysis",
                      "thrombolytic therapy", "thrombolytic agents", "fibrinolytic agents", "fibrinolytics",
                      "fibrinolytic therapy", "intravenous thrombolysis"], "ending": "teplase",
                      "only": ["alteplase", "tenecteplase", "reteplase", "streptokinase"], "extra": ["urokinase"]},
    "statins": {"action": "Hydroxymethylglutaryl-CoA Reductase Inhibitors", "names": ["statins", "statin",
                "hmg-coa reductase inhibitors", "statin therapy"], "ending": "statin", "stem": "vastatin"},
    "PCSK9 inhibitors": {"action": "PCSK9 Inhibitors", "names": ["pcsk9 inhibitors", "pcsk9 inhibitor",
                         "pcsk9 inhibition", "pcsk9 antibodies", "pcsk9 monoclonal antibodies"], "extra": ["inclisiran"]},
    "lipid-lowering medicines": {"action": "Anticholesteremic Agents", "names": ["lipid-lowering therapy",
                                 "lipid-lowering drugs", "lipid-lowering agents", "lipid-lowering treatment",
                                 "cholesterol-lowering drugs", "cholesterol-lowering therapy", "anticholesteremic agents"],
                                 "sub": ["statins", "PCSK9 inhibitors", "fibrates"],
                                 "extra": ["ezetimibe", "bempedoic acid", "icosapent ethyl"]},
    "ACE inhibitors": {"action": "Angiotensin-Converting Enzyme Inhibitors", "names": ["ace inhibitors",
                       "ace inhibitor", "ace-inhibitors", "ace-inhibitor", "acei", "ace-i", "ace-is", "angiotensin-converting enzyme inhibitors",
                       "angiotensin-converting enzyme inhibitor", "angiotensin converting enzyme inhibitors",
                       "angiotensin converting enzyme inhibitor"], "ending": "pril", "stem": "pril"},
    "angiotensin receptor blockers": {"action": "Angiotensin II Type 1 Receptor Blockers", "names": [
        "angiotensin receptor blockers", "angiotensin receptor blocker", "angiotensin ii receptor blockers",
        "angiotensin ii receptor blocker", "angiotensin-receptor blockers", "angiotensin receptor antagonists",
        "angiotensin ii receptor antagonists", "angiotensin ii type 1 receptor blockers", "arbs", "arb", "sartans"],
        "ending": "sartan", "stem": "sartan"},
    "beta blockers": {"action": "Adrenergic beta-Antagonists", "names": ["beta blockers", "beta blocker",
                      "beta-blockers", "beta-blocker", "β-blockers", "β-blocker", "beta-adrenergic blockers",
                      "beta-adrenergic blocking agents", "beta-adrenergic receptor blockers", "adrenergic beta-antagonists",
                      "beta-blockade", "beta blockade"], "ending": "olol", "stem": "olol",
                      "more_actions": ["Adrenergic beta-1 Receptor Antagonists"]},
    "calcium channel blockers": {"action": "Calcium Channel Blockers", "names": ["calcium channel blockers",
                                 "calcium channel blocker", "calcium-channel blockers", "calcium antagonists",
                                 "calcium antagonist", "ccbs", "dihydropyridines"], "ending": "dipine", "stem": "dipine",
                                 "only": ["diltiazem", "verapamil"]},
    "diuretics": {"action": "Diuretics", "names": ["diuretics", "diuretic", "diuretic therapy"],
                  "sub": ["thiazide diuretics", "mineralocorticoid receptor antagonists"]},
    "thiazide diuretics": {"action": "Sodium Chloride Symporter Inhibitors", "names": ["thiazide diuretics",
                           "thiazide diuretic", "thiazides", "thiazide", "thiazide-like diuretics"]},
    "mineralocorticoid receptor antagonists": {"action": "Mineralocorticoid Receptor Antagonists", "names": [
        "mineralocorticoid receptor antagonists", "mineralocorticoid receptor antagonist", "mras", "mra",
        "aldosterone antagonists", "aldosterone antagonist"]},
    "antihypertensive medicines": {"action": "Antihypertensive Agents", "names": ["antihypertensives",
                                   "antihypertensive", "antihypertensive agents", "antihypertensive drugs",
                                   "antihypertensive medications", "antihypertensive treatment",
                                   "antihypertensive therapy", "blood pressure-lowering drugs",
                                   "blood pressure lowering drugs", "blood pressure-lowering medications"],
                                   "sub": ["ACE inhibitors", "angiotensin receptor blockers", "beta blockers",
                                           "calcium channel blockers", "thiazide diuretics",
                                           "mineralocorticoid receptor antagonists"],
                                   "exclude": ["lamotrigine", "zonisamide", "pregabalin"]},
    "antiarrhythmics": {"action": "Anti-Arrhythmia Agents", "names": ["antiarrhythmics", "antiarrhythmic",
                        "antiarrhythmic drugs", "antiarrhythmic agents", "anti-arrhythmia agents"],
                        "exclude": ["losartan", "felodipine"]},
    "SGLT2 inhibitors": {"action": "Sodium-Glucose Transporter 2 Inhibitors", "names": ["sglt2 inhibitors",
                         "sglt2 inhibitor", "sglt-2 inhibitors", "sglt-2 inhibitor", "sglt2i", "gliflozins",
                         "sodium-glucose cotransporter 2 inhibitors", "sodium-glucose co-transporter 2 inhibitors",
                         "sodium-glucose cotransporter-2 inhibitors"], "ending": "gliflozin", "stem": "gliflozin"},
    "GLP-1 receptor agonists": {"action": "Glucagon-Like Peptide-1 Receptor Agonists", "names": [
        "glp-1 receptor agonists", "glp-1 receptor agonist", "glp-1 ras", "glp-1 ra", "glp-1 agonists",
        "glp1 receptor agonists", "glucagon-like peptide-1 receptor agonists", "glucagon-like peptide 1 receptor agonists"],
        "ending": "glutide", "stem": "glutide", "extra": ["exenatide", "tirzepatide"]},
    "cholinesterase inhibitors": {"action": "Cholinesterase Inhibitors", "names": ["cholinesterase inhibitors",
                                  "cholinesterase inhibitor", "acetylcholinesterase inhibitors",
                                  "acetylcholinesterase inhibitor", "anticholinesterases"],
                                  "only": ["donepezil", "rivastigmine", "galantamine"]},
    "triptans": {"action": "Serotonin 5-HT1 Receptor Agonists", "names": ["triptans", "triptan"],
                 "only": [], "ending": "triptan", "stem": "triptan"},
    "CGRP antagonists": {"action": "Calcitonin Gene-Related Peptide Receptor Antagonists", "names": [
        "cgrp antagonists", "cgrp receptor antagonists", "cgrp inhibitors", "gepants", "anti-cgrp",
        "cgrp monoclonal antibodies", "cgrp-targeted", "calcitonin gene-related peptide receptor antagonists"],
        "ending": "gepant", "stem": "gepant",
        "extra": ["fremanezumab", "galcanezumab", "eptinezumab"]},
    "antiseizure medicines": {"action": "Anticonvulsants", "names": ["anticonvulsants", "anticonvulsant",
                              "antiepileptic drugs", "antiepileptic drug", "antiepileptics", "antiepileptic",
                              "antiseizure medications", "antiseizure medication", "antiseizure drugs",
                              "anti-seizure medications", "anti-epileptic drugs", "aeds", "asms"],
                              "extra": ["perampanel"]},
    "dopamine agonists": {"action": "Dopamine Agonists", "names": ["dopamine agonists", "dopamine agonist"],
                          "only": ["pramipexole", "ropinirole", "rotigotine", "apomorphine"]},
    "SSRIs": {"action": "Selective Serotonin Reuptake Inhibitors", "names": ["ssris", "ssri",
              "selective serotonin reuptake inhibitors", "selective serotonin reuptake inhibitor"],
              "exclude": ["olanzapine"]},  # (MeSH gives the action to olanzapine, an antipsychotic)
    "antidepressants": {"action": "Antidepressive Agents", "names": ["antidepressants", "antidepressant",
                        "antidepressant drugs", "antidepressive agents"], "sub": ["SSRIs"],
                        "more_actions": ["Antidepressive Agents, Tricyclic", "Antidepressive Agents, Second-Generation"],
                        "exclude": ["selegiline", "quetiapine", "olanzapine", "aripiprazole"]},
    # owner rulings, sixth run, point 1
    "antipsychotics": {"action": "Antipsychotic Agents", "names": ["antipsychotics", "antipsychotic",
                       "antipsychotic drugs", "antipsychotic medications", "antipsychotic agents", "neuroleptics",
                       "neuroleptic"], "only": ["quetiapine", "risperidone", "olanzapine", "haloperidol",
                                                "aripiprazole"]},
    "proton pump inhibitors": {"action": "Proton Pump Inhibitors", "names": ["proton pump inhibitors",
                               "proton pump inhibitor", "ppis", "ppi"], "stem": "prazole",
                               "exclude": ["aripiprazole"]},  # (an antipsychotic with the stem's letters)
}

#: Classes MeSH has no pharmacologic action for: their members and the WHO ATC group named as their source.
DEFINED_CLASSES: dict[str, dict] = {
    "direct oral anticoagulants": {"atc": "B01AE07 (dabigatran etexilate), B01AF (direct factor Xa inhibitors)",
                                   "members": ["apixaban", "rivaroxaban", "edoxaban", "dabigatran"],
                                   "names": ["direct oral anticoagulants", "direct oral anticoagulant", "doacs",
                                             "doac", "noacs", "noac", "novel oral anticoagulants",
                                             "non-vitamin k antagonist oral anticoagulants",
                                             "non-vitamin k oral anticoagulants"]},
    "vitamin K antagonists": {"atc": "B01AA (vitamin K antagonists)",
                              "members": ["warfarin", "acenocoumarol", "phenprocoumon"],
                              "names": ["vitamin k antagonists", "vitamin k antagonist", "vkas", "vka",
                                        "coumarins", "coumarin anticoagulants"]},
    "low-molecular-weight heparins": {"atc": "B01AB (heparin group)",
                                      "members": ["enoxaparin", "dalteparin", "tinzaparin"],
                                      "names": ["low-molecular-weight heparins", "low-molecular-weight heparin",
                                                "low molecular weight heparins", "low molecular weight heparin",
                                                "lmwh", "lmwhs"], "ending": "parin"},
    "fibrates": {"atc": "C10AB (fibrates)", "members": ["fenofibrate", "gemfibrozil", "bezafibrate"],
                 "names": ["fibrates", "fibrate"]},
    "anti-amyloid antibodies": {"atc": "N06DX (other anti-dementia drugs)",
                                "members": ["lecanemab", "donanemab", "aducanumab"],
                                "names": ["anti-amyloid antibodies", "anti-amyloid monoclonal antibodies",
                                          "anti-amyloid therapy", "anti-amyloid therapies", "anti-amyloid drugs",
                                          "amyloid-targeting therapies"]},
    "nitrates": {"atc": "C01DA (organic nitrates)",
                 "members": ["nitroglycerin", "isosorbide dinitrate", "isosorbide mononitrate"],
                 "names": ["nitrates", "organic nitrates", "nitrate therapy"]},
}

#: Names read in questions only: in a record they mean something else ("ASA": the American Stroke Association).
QUESTION_ONLY = {"aspirin": ["asa"], "alteplase": ["tpa", "t-pa", "rt-pa", "rtpa"], "paracetamol": ["tylenol"],
                 "nitroglycerin": ["gtn"]}
#: Names a medicine has that MeSH does not give as entry terms.
EXTRA_NAMES = {"aspirin": ["acetylsalicylic acid"], "paracetamol": ["paracetamol", "acetaminophen"],
               "alteplase": ["alteplase", "tissue plasminogen activator", "tissue-type plasminogen activator"],
               "nitroglycerin": ["glyceryl trinitrate", "nitroglycerine"], "chlorthalidone": ["chlortalidone"],
               "furosemide": ["frusemide"], "valproate": ["valproate", "valproic acid", "divalproex", "sodium valproate"],
               # review of 1fcccb1..da9a564, HIGH-1: brands the old lexicon named that MeSH lists under no entry term
               "levodopa": ["l-dopa", "sinemet", "madopar"], "edoxaban": ["lixiana"], "onabotulinumtoxinA": ["onabotulinumtoxina", "botulinum toxin",
                                                              "botulinum toxin type a", "botox"],
               "icosapent ethyl": ["icosapent", "icosapent ethyl"], "andexanet alfa": ["andexanet"],
               "rosuvastatin": ["rosuvastatin"], "inclisiran": ["inclisiran"], "bempedoic acid": ["bempedoic acid"], "olmesartan": ["olmesartan"], "fingolimod": ["fingolimod"],
               "glibenclamide": ["glibenclamide", "glyburide"], "citicoline": ["citicoline"],
               "eslicarbazepine": ["eslicarbazepine"], "isosorbide mononitrate": ["isosorbide mononitrate"],
               "interferon beta": ["interferon beta", "interferon-beta"], "glatiramer": ["glatiramer"],
               "urokinase": ["urokinase"], "protamine": ["protamine"],
               "candesartan": ["candesartan cilexetil", "atacand"], "azilsartan": ["azilsartan medoxomil", "edarbi"],
               "sacubitril": ["sacubitril/valsartan", "sacubitril-valsartan", "entresto"],
               "fremanezumab": ["fremanezumab-vfrm", "ajovy"], "galcanezumab": ["galcanezumab-gnlm", "emgality"],
               "colchicine": ["colcrys"]}
#: Entry terms that are everyday words, or another medicine's names given under this one's record (MeSH's erenumab
#: record lists fremanezumab's and galcanezumab's brands); read in no record or question.
_NOT_A_NAME = {"dynamite", "allegro", "cyclops", "luminal", "modus", "votum", "tenso stop", "agon", "infex",
               "amanta", "r-antidote", "ajovy", "emgality", "fremanezumab-vfrm", "galcanezumab-gnlm"}
#: A name: plain words, five letters or more, at most forty characters and four words.
_PLAIN = re.compile(r"[a-z][a-z' -]{3,38}[a-z]")


_CACHE: dict[str, dict] = {}


def _get(endpoint: str, **params) -> dict:
    """One E-utilities JSON answer (each asked once per run)."""
    key = endpoint + json.dumps(params, sort_keys=True)
    if key not in _CACHE:
        for attempt in range(4):
            time.sleep(0.4 + 2 * attempt)  # within NCBI's three requests a second without a key; then back off
            response = httpx.get(EUTILS + endpoint, params=params, timeout=30)
            if response.status_code < 500:
                break
        response.raise_for_status()
        _CACHE[key] = response.json()
    return _CACHE[key]


def _uid(heading: str) -> str:
    """The MeSH record whose heading is *heading*."""
    found = _get("esearch.fcgi", db="mesh", term=f'"{heading}"[mh] OR "{heading}"[nm]', retmode="json")
    ids = found["esearchresult"]["idlist"]
    if not ids:
        raise SystemExit(f"no MeSH record for {heading!r}")
    summaries = _summaries(ids)
    for uid in ids:
        if summaries[uid]["ds_meshterms"][0].lower() == heading.lower():
            return uid
    for uid in ids:  # a salt's heading ("Prasugrel Hydrochloride")
        if summaries[uid]["ds_meshterms"][0].lower().startswith(heading.lower() + " "):
            return uid
    raise SystemExit(f"no MeSH record headed {heading!r}: {[summaries[u]['ds_meshterms'][0] for u in ids]}")


def _summaries(uids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(uids), 150):
        result = _get("esummary.fcgi", db="mesh", id=",".join(uids[i:i + 150]), retmode="json")["result"]
        out.update({u: result[u] for u in result["uids"]})
    return out


def _uninvert(term: str) -> str:
    """"Blockers, Calcium Channel" -> "calcium channel blockers"."""
    if term.count(",") == 1:
        head, tail = (p.strip() for p in term.split(","))
        term = f"{tail} {head}"
    return term.lower()


def _plain_names(terms: list[str]) -> list[str]:
    names = []
    for term in terms:
        name = _uninvert(term)
        if _PLAIN.fullmatch(name) and len(name.split()) <= 4 and name not in _NOT_A_NAME:
            names.append(name)
    return names


def _members(spec: dict, medicines: dict) -> list[str]:
    """A class's members: the medicines whose MeSH actions include one of its actions, those carrying its WHO INN
    stem, and its listed extras, less its exclusions."""
    actions = {spec["action"], *spec.get("more_actions", [])}
    found = [m for m, rec in medicines.items() if actions.intersection(rec["actions"])]
    if "only" in spec:
        found = [m for m in found if m in spec["only"]]
    stem = spec.get("stem", "")
    if stem:
        found += [m for m in medicines if m.endswith(stem)]
    found += spec.get("extra", [])
    return [m for m in dict.fromkeys(found) if m not in spec.get("exclude", [])]


def build() -> dict:
    heading = {name: (mesh or name) for name, mesh in MEDICINES.items()}
    uids = {name: _uid(h) for name, h in heading.items()}
    records = _summaries(list(uids.values()))
    action_uids = sorted({a for r in records.values() for a in r.get("ds_papx", [])})
    actions = {u: s["ds_meshterms"][0] for u, s in _summaries(action_uids).items()}
    medicines = {}
    for name, uid in uids.items():
        record = records[uid]
        names = [name.lower()] + EXTRA_NAMES.get(name, []) + _plain_names(record["ds_meshterms"])
        medicines[name] = {"mesh": record["ds_meshui"], "heading": record["ds_meshterms"][0],
                           "names": list(dict.fromkeys(names)),
                           "question_names": QUESTION_ONLY.get(name, []),
                           "actions": sorted(actions[a] for a in record.get("ds_papx", []))}
    classes = {}
    for name, spec in ACTION_CLASSES.items():
        uid = _uid(spec["action"])
        record = _summaries([uid])[uid]
        members = _members(spec, medicines)
        source = f"MeSH pharmacologic action {record['ds_meshui']} ({spec['action']})"
        if spec.get("stem"):
            source += f"; members also by WHO INN stem -{spec['stem']}"
        classes[name] = {"source": source,
                         "names": list(dict.fromkeys(spec["names"] + _plain_names(record["ds_meshterms"]))),
                         "question_names": spec.get("question_names", []), "members": members,
                         "sub": spec.get("sub", []), "ending": spec.get("ending", "")}
    for name, spec in DEFINED_CLASSES.items():
        classes[name] = {"source": f"WHO ATC {spec['atc']} (MeSH has no pharmacologic action for it)",
                         "names": spec["names"], "question_names": [], "members": spec["members"], "sub": [],
                         "ending": spec.get("ending", "")}
    for spec in classes.values():  # a sub-class's members are the class's members too, to any depth
        stack, seen = list(spec["sub"]), set()
        while stack:
            sub = stack.pop()
            if sub in seen:
                continue
            seen.add(sub)
            spec["members"] = list(dict.fromkeys(spec["members"] + classes[sub]["members"]))
            stack.extend(classes[sub]["sub"])
    return {"purpose": "The public demo's medicine vocabulary (owner rulings on the fifth run, point 2). Frozen: "
                       "built once by scripts/build_medicine_vocabulary.py and read only.",
            "source": "MeSH (U.S. National Library of Medicine) via NCBI E-utilities: headings, entry terms and "
                      "pharmacologic actions; classes without a MeSH action name their WHO ATC group.",
            "retrieved": dt.date.today().isoformat(), "medicines": medicines, "classes": classes}


def main() -> None:
    import os

    cache = os.environ.get("MESH_CACHE")  # a local file of earlier answers, so a rebuild asks NCBI nothing new
    if cache and Path(cache).exists():
        _CACHE.update(json.loads(Path(cache).read_text(encoding="utf-8")))
    try:
        vocabulary = build()
    finally:
        if cache:
            Path(cache).write_text(json.dumps(_CACHE), encoding="utf-8")
    OUT.write_text(json.dumps(vocabulary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(vocabulary['medicines'])} medicines, {len(vocabulary['classes'])} classes -> {OUT}")


if __name__ == "__main__":
    main()
