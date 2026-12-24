"""Build the public demo's frozen concept vocabulary (owner rulings on the sixth run, 2026-12-17, point 1).

Run once, by hand, on the build path; the request path reads only the committed file
`mao/data/concept_vocabulary.json`. Source: MeSH (U.S. National Library of Medicine), read through NCBI E-utilities
with no tool name and no e-mail address; only the public names below are sent.

A concept is a condition, a non-drug intervention or a key population of the demo's scope (brain, stroke, dementia,
heart, blood). Each is listed here with its MeSH heading (or none, where MeSH has no heading for it, such as "sinus
rhythm": the concept is then a curated phrase and says so) and the everyday phrases people use for it ("normal heart
rhythm" for sinus rhythm, "heart attack" for myocardial infarction).

- Recognised in a question by: its curated phrases, the MeSH heading and those MeSH entry terms that are plain words.
- Sent to PubMed as one group: the MeSH heading ([mh]) OR each of its search phrases as a whole phrase in the title or
  abstract ([tiab]); a search phrase is kept only if PubMed's phrase index holds it (a phrase it does not hold would
  be dropped from the group, or, alone, would find nothing), and British spellings are sent beside American ones.
- Everyday words that have another meaning are not names ("fits", "operation", "older", "music", "stress", "mace";
  review of b5b04ae..991e151, MEDIUM-5); short abbreviations that are also words are read only in capitals
  (`mao.public_search.concepts.CAPS_ONLY`).
- Outcome words (survival, death, mortality, bleeding, falls, hospital admission, recovery, relapse) are not concepts:
  they are never sent.

Usage: python scripts/build_concept_vocabulary.py   (writes mao/data/concept_vocabulary.json)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

from scripts import build_medicine_vocabulary as mesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mao" / "data" / "concept_vocabulary.json"
#: At most this many MeSH entry terms are added to a concept's search phrases (its curated phrases come first).
ENTRY_TERMS_SENT = 4


def _c(kind: str, mesh_heading: str | None, names: list[str], search: list[str] | None = None,
       entry_terms: bool = True) -> dict:
    return {"kind": kind, "mesh": mesh_heading, "names": names, "search": search or [], "entry_terms": entry_terms}


#: The concepts: key -> kind, MeSH heading, everyday phrases (also read in questions), extra search phrases.
CONCEPTS: dict[str, dict] = {
    # --- stroke and the brain's blood vessels -----------------------------------------------------------------------
    "stroke": _c("condition", "Stroke", ["stroke", "strokes", "brain attack", "cerebrovascular accident",
                 "recurrent stroke", "second stroke", "another stroke", "further stroke", "stroke recurrence",
                 "cerebrovascular disease"], ["stroke"]),
    "ischaemic stroke": _c("condition", "Ischemic Stroke", ["ischemic stroke", "acute ischemic stroke",
                           "cerebral infarction", "brain infarction stroke", "ischemic strokes"],
                           ["ischemic stroke", "cerebral infarction"]),
    "minor stroke": _c("condition", None, ["minor stroke", "minor ischemic stroke", "mild stroke"],
                       ["minor stroke", "minor ischemic stroke", "mild stroke", "mild ischemic stroke"]),
    "embolic stroke of undetermined source": _c("condition", "Embolic Stroke", [
        "embolic stroke of undetermined source", "embolic stroke", "esus", "stroke of undetermined source"],
        # ("cryptogenic stroke" is read as MeSH files it: an entry term of Ischemic Stroke)
        ["embolic stroke of undetermined source", "cryptogenic stroke", "esus", "embolic stroke"]),
    "lacunar stroke": _c("condition", "Stroke, Lacunar", ["lacunar stroke", "lacunar infarct", "lacunar infarcts",
                         "small vessel stroke"], ["lacunar stroke", "lacunar infarct"]),
    "cerebral small vessel disease": _c("condition", "Cerebral Small Vessel Diseases", [
        "small vessel disease", "cerebral small vessel disease", "white matter hyperintensities"],
        ["small vessel disease", "white matter hyperintensities"]),
    "silent brain infarcts": _c("condition", "Brain Infarction", ["silent brain infarcts", "silent brain infarct",
                                "silent strokes", "silent stroke", "brain infarcts", "covert brain infarcts"],
                                ["silent brain infarct", "silent cerebral infarct", "covert brain infarct",
                                 "brain infarcts"]),
    "transient ischaemic attack": _c("condition", "Ischemic Attack, Transient", [
        "transient ischemic attack", "transient ischemic attacks", "tia", "tias", "mini-stroke", "mini stroke",
        "ministroke", "high-risk tia"], ["transient ischemic attack", "tia"]),
    "intracerebral haemorrhage": _c("condition", "Cerebral Hemorrhage", [
        "intracerebral hemorrhage", "intracerebral bleed", "intracerebral bleeding", "brain bleed", "brain bleeding",
        "brain hemorrhage", "cerebral hemorrhage", "hemorrhagic stroke", "bleeding in the brain", "bleed in the brain",
        "ich"], ["intracerebral hemorrhage", "cerebral hemorrhage", "hemorrhagic stroke"]),
    "subarachnoid haemorrhage": _c("condition", "Subarachnoid Hemorrhage", ["subarachnoid hemorrhage", "sah"],
                                   ["subarachnoid hemorrhage"]),
    "brain aneurysm": _c("condition", "Intracranial Aneurysm", ["brain aneurysm", "intracranial aneurysm",
                         "cerebral aneurysm"], ["intracranial aneurysm", "cerebral aneurysm"]),
    "carotid stenosis": _c("condition", "Carotid Stenosis", ["carotid stenosis", "carotid artery stenosis",
                           "narrowed carotid artery", "carotid artery disease", "narrowing of the carotid artery"],
                           ["carotid stenosis", "carotid artery stenosis"]),
    "large vessel occlusion": _c("condition", None, ["large vessel occlusion", "large-vessel occlusion"],
                                 ["large vessel occlusion"]),
    # --- dementia, cognition and other brain conditions ---------------------------------------------------------------
    "dementia": _c("condition", "Dementia", ["dementia", "dementias"], ["dementia"]),
    "alzheimer disease": _c("condition", "Alzheimer Disease", ["alzheimer disease", "alzheimers disease",
                            "alzheimer", "alzheimers", "early alzheimer disease", "alzheimer dementia"],
                            ["alzheimer disease", "alzheimer's disease", "alzheimer's"]),
    "vascular dementia": _c("condition", "Dementia, Vascular", ["vascular dementia", "vascular cognitive impairment"],
                            ["vascular dementia", "vascular cognitive impairment"]),
    "lewy body dementia": _c("condition", "Lewy Body Disease", ["lewy body dementia", "dementia with lewy bodies",
                             "lewy body disease"], ["lewy body", "lewy bodies"]),
    "mild cognitive impairment": _c("condition", "Cognitive Dysfunction", [
        "mild cognitive impairment", "mci", "cognitive impairment", "cognitive decline", "cognitive dysfunction"],
        ["mild cognitive impairment", "cognitive impairment", "cognitive decline"]),
    "memory loss": _c("condition", "Memory Disorders", ["memory loss", "memory problems", "memory impairment",
                      "memory disorders", "forgetfulness", "amnesia"], ["memory loss", "memory impairment"],
                      entry_terms=False),
    "delirium": _c("condition", "Delirium", ["delirium", "acute confusion", "postoperative delirium"], ["delirium"]),
    "agitation": _c("condition", "Psychomotor Agitation", ["agitation", "agitated behavior", "aggression"],
                    ["agitation"], entry_terms=False),
    "parkinson disease": _c("condition", "Parkinson Disease", ["parkinson disease", "parkinsons disease",
                            "parkinson", "parkinsons", "parkinsonism"], ["parkinson disease", "parkinson's disease"]),
    "epilepsy": _c("condition", "Epilepsy", ["epilepsy", "epilepsies", "epileptic seizures"], ["epilepsy"]),
    "focal epilepsy": _c("condition", "Epilepsies, Partial", ["focal epilepsy", "partial epilepsy",
                         "focal seizures", "partial seizures"], ["focal epilepsy", "focal seizures"]),
    "seizures": _c("condition", "Seizures", ["seizures", "seizure", "convulsions", "post-stroke seizures"],
                   ["seizures"], entry_terms=False),
    "migraine": _c("condition", "Migraine Disorders", ["migraine", "migraines", "chronic migraine",
                   "migraine attacks", "acute migraine", "migraine headache"], ["migraine"]),
    "headache": _c("condition", "Headache", ["headache", "headaches", "cluster headache", "tension headache"],
                   ["headache"], entry_terms=False),
    "multiple sclerosis": _c("condition", "Multiple Sclerosis", ["multiple sclerosis", "ms",
                             "relapsing multiple sclerosis", "relapsing-remitting multiple sclerosis"],
                             ["multiple sclerosis"]),
    "motor neurone disease": _c("condition", "Amyotrophic Lateral Sclerosis", [
        "motor neurone disease", "motor neuron disease", "amyotrophic lateral sclerosis", "als"],
        ["amyotrophic lateral sclerosis", "motor neuron disease", "motor neurone disease"]),
    "traumatic brain injury": _c("condition", "Brain Injuries, Traumatic", ["traumatic brain injury",
                                 "head injury", "brain injury", "tbi"], ["traumatic brain injury", "head injury"]),
    "concussion": _c("condition", "Brain Concussion", ["concussion", "concussions"], ["concussion"]),
    "depression": _c("condition", "Depression", ["depression", "depressive symptoms", "low mood",
                     "post-stroke depression", "major depression", "depressive disorder"], ["depression"],
                     entry_terms=False),
    "anxiety": _c("condition", "Anxiety", ["anxiety", "anxiety disorders"], ["anxiety"], entry_terms=False),
    "insomnia": _c("condition", "Sleep Initiation and Maintenance Disorders", [
        "insomnia", "trouble sleeping", "difficulty sleeping", "poor sleep"], ["insomnia"]),
    "sleep apnoea": _c("condition", "Sleep Apnea, Obstructive", ["sleep apnea", "obstructive sleep apnea", "osa",
                       "sleep-disordered breathing"], ["sleep apnea", "obstructive sleep apnea"]),
    "aphasia": _c("condition", "Aphasia", ["aphasia", "speech problems after stroke"], ["aphasia"]),
    "spasticity": _c("condition", "Muscle Spasticity", ["spasticity", "muscle stiffness after stroke"],
                     ["spasticity"], entry_terms=False),
    "hearing loss": _c("condition", "Hearing Loss", ["hearing loss", "deafness", "poor hearing"],
                       ["hearing loss"], entry_terms=False),
    "glioma": _c("condition", "Glioma", ["glioma", "gliomas", "glioblastoma", "brain tumor", "brain tumors"],
                 ["glioma", "glioblastoma", "brain tumor"], entry_terms=False),
    # --- the heart ---------------------------------------------------------------------------------------------------
    "atrial fibrillation": _c("condition", "Atrial Fibrillation", ["atrial fibrillation", "af", "afib", "a-fib",
                              "a fib", "irregular heartbeat", "irregular heart rhythm", "nonvalvular atrial fibrillation",
                              "non-valvular atrial fibrillation"], ["atrial fibrillation"]),
    "atrial flutter": _c("condition", "Atrial Flutter", ["atrial flutter"], ["atrial flutter"]),
    "sinus rhythm": _c("condition", None, ["sinus rhythm", "normal heart rhythm", "normal rhythm",
                       "regular heart rhythm", "normal sinus rhythm", "regular rhythm"],
                       ["sinus rhythm", "normal sinus rhythm"]),
    "heart failure": _c("condition", "Heart Failure", ["heart failure", "cardiac failure", "congestive heart failure",
                        "chronic heart failure", "weak heart"], ["heart failure", "cardiac failure"]),
    "heart failure with reduced ejection fraction": _c("condition", "Heart Failure, Systolic", [
        "heart failure with reduced ejection fraction", "reduced ejection fraction", "hfref", "systolic heart failure"],
        ["reduced ejection fraction", "hfref", "systolic heart failure"]),
    "heart failure with preserved ejection fraction": _c("condition", "Heart Failure, Diastolic", [
        "heart failure with preserved ejection fraction", "preserved ejection fraction", "hfpef",
        "diastolic heart failure"], ["preserved ejection fraction", "hfpef", "diastolic heart failure"]),
    "myocardial infarction": _c("condition", "Myocardial Infarction", ["myocardial infarction", "heart attack",
                                "heart attacks", "mi", "stemi", "nstemi", "st-elevation myocardial infarction"],
                                ["myocardial infarction", "heart attack"]),
    "acute coronary syndrome": _c("condition", "Acute Coronary Syndrome", ["acute coronary syndrome",
                                  "acute coronary syndromes", "acs", "unstable angina"],
                                  ["acute coronary syndrome", "unstable angina"]),
    "angina": _c("condition", "Angina Pectoris", ["angina", "angina pectoris", "chest pain from the heart",
                 "stable angina"], ["angina"]),
    "coronary heart disease": _c("condition", "Coronary Disease", ["coronary heart disease", "coronary artery disease",
                                 "coronary disease", "ischemic heart disease", "cad", "chd", "ihd",
                                 "chronic coronary syndrome", "chronic coronary disease", "blocked arteries"],
                                 ["coronary artery disease", "coronary heart disease", "ischemic heart disease"]),
    "heart disease": _c("condition", "Heart Diseases", ["heart disease", "heart diseases", "heart problems",
                        "heart conditions", "cardiac disease"], ["heart disease"], entry_terms=False),
    "cardiovascular disease": _c("condition", "Cardiovascular Diseases", [
        "cardiovascular disease", "cardiovascular diseases", "cvd", "cardiovascular events",
        "major adverse cardiovascular events", "heart attacks and strokes", "heart and circulatory disease",
        "cardiovascular risk"], ["cardiovascular disease", "cardiovascular events"], entry_terms=False),
    "vascular disease": _c("condition", "Vascular Diseases", ["vascular disease", "stable vascular disease",
                           "atherosclerotic vascular disease", "atherosclerotic cardiovascular disease", "ascvd"],
                           ["vascular disease", "atherosclerotic cardiovascular disease"], entry_terms=False),
    "atherosclerosis": _c("condition", "Atherosclerosis", ["atherosclerosis", "hardening of the arteries",
                          "arterial plaque"], ["atherosclerosis"], entry_terms=False),
    "peripheral artery disease": _c("condition", "Peripheral Arterial Disease", [
        "peripheral artery disease", "peripheral arterial disease", "pad", "claudication"],
        ["peripheral artery disease", "peripheral arterial disease"]),
    "aortic stenosis": _c("condition", "Aortic Valve Stenosis", ["aortic stenosis", "aortic valve stenosis",
                          "narrowed heart valve"], ["aortic stenosis"]),
    "heart valve disease": _c("condition", "Heart Valve Diseases", ["heart valve disease", "valve disease",
                              "valvular heart disease", "mitral regurgitation", "leaky heart valve"],
                              ["valvular heart disease", "heart valve disease", "mitral regurgitation"],
                              entry_terms=False),
    "cardiomyopathy": _c("condition", "Cardiomyopathies", ["cardiomyopathy", "cardiomyopathies",
                         "hypertrophic cardiomyopathy", "dilated cardiomyopathy"], ["cardiomyopathy"],
                         entry_terms=False),
    "arrhythmia": _c("condition", "Arrhythmias, Cardiac", ["arrhythmia", "arrhythmias", "heart rhythm problems",
                     "abnormal heart rhythm", "palpitations", "ventricular tachycardia", "tachycardia"],
                     ["arrhythmia", "arrhythmias"], entry_terms=False),
    "cardiac arrest": _c("condition", "Heart Arrest", ["cardiac arrest", "heart arrest", "sudden cardiac arrest",
                         "out-of-hospital cardiac arrest"], ["cardiac arrest"]),
    "sudden cardiac death": _c("condition", "Death, Sudden, Cardiac", ["sudden cardiac death"],
                               ["sudden cardiac death"], entry_terms=False),
    "sudden death in epilepsy": _c("condition", "Sudden Unexpected Death in Epilepsy", [
        "sudden unexpected death in epilepsy", "sudep"], ["sudden unexpected death in epilepsy", "sudep"]),
    "syncope": _c("condition", "Syncope", ["syncope", "fainting", "blackouts"], ["syncope"], entry_terms=False),
    "endocarditis": _c("condition", "Endocarditis", ["endocarditis"], ["endocarditis"], entry_terms=False),
    "myocarditis": _c("condition", "Myocarditis", ["myocarditis"], ["myocarditis"], entry_terms=False),
    "pericarditis": _c("condition", "Pericarditis", ["pericarditis"], ["pericarditis"], entry_terms=False),
    "congenital heart disease": _c("condition", "Heart Defects, Congenital", ["congenital heart disease",
                                   "congenital heart defects", "hole in the heart"],
                                   ["congenital heart disease", "congenital heart defect"]),
    "patent foramen ovale": _c("condition", "Foramen Ovale, Patent", ["patent foramen ovale", "pfo"],
                               ["patent foramen ovale"]),
    "pulmonary hypertension": _c("condition", "Hypertension, Pulmonary", ["pulmonary hypertension",
                                 "pulmonary arterial hypertension"], ["pulmonary hypertension"]),
    # --- blood pressure, lipids, metabolism ------------------------------------------------------------------------
    "hypertension": _c("condition", "Hypertension", ["hypertension", "high blood pressure", "raised blood pressure",
                       "elevated blood pressure", "hypertensive"], ["hypertension", "high blood pressure"]),
    "hypertension in pregnancy": _c("condition", "Hypertension, Pregnancy-Induced", [
        "high blood pressure in pregnancy", "hypertension in pregnancy", "pregnancy-induced hypertension",
        "gestational hypertension", "hypertensive disorders of pregnancy", "pre-eclampsia", "preeclampsia"],
        ["hypertensive disorders of pregnancy", "preeclampsia", "gestational hypertension"]),
    "low blood pressure": _c("condition", "Hypotension", ["low blood pressure", "hypotension",
                             "orthostatic hypotension"], ["hypotension"], entry_terms=False),
    "blood pressure": _c("condition", "Blood Pressure", ["blood pressure", "bp", "systolic blood pressure"],
                         ["blood pressure"], entry_terms=False),
    "high cholesterol": _c("condition", "Hypercholesterolemia", ["high cholesterol", "hypercholesterolemia",
                           "raised cholesterol", "familial hypercholesterolemia", "high ldl cholesterol"],
                           ["hypercholesterolemia", "high cholesterol"]),
    "cholesterol": _c("condition", "Cholesterol, LDL", ["ldl cholesterol", "ldl", "ldl-c", "cholesterol",
                      "bad cholesterol", "lipids"], ["ldl cholesterol", "cholesterol"], entry_terms=False),
    "high triglycerides": _c("condition", "Hypertriglyceridemia", ["high triglycerides", "hypertriglyceridemia",
                             "triglycerides"], ["hypertriglyceridemia", "triglycerides"], entry_terms=False),
    "diabetes": _c("condition", "Diabetes Mellitus", ["diabetes", "diabetes mellitus", "diabetic"], ["diabetes"],
                   entry_terms=False),
    "type 2 diabetes": _c("condition", "Diabetes Mellitus, Type 2", ["type 2 diabetes", "t2d", "t2dm",
                          "type ii diabetes"], ["type 2 diabetes"]),
    "obesity": _c("condition", "Obesity", ["obesity", "obese", "overweight"], ["obesity"], entry_terms=False),
    "chronic kidney disease": _c("condition", "Renal Insufficiency, Chronic", [
        "chronic kidney disease", "kidney disease", "ckd", "kidney failure", "renal impairment",
        "kidney problems"], ["chronic kidney disease", "kidney disease", "renal impairment"]),
    "inflammation": _c("condition", "C-Reactive Protein", ["c-reactive protein", "high c-reactive protein", "crp",
                       "hs-crp", "high-sensitivity c-reactive protein"], ["c-reactive protein"], entry_terms=False),
    "chronic stress": _c("condition", "Stress, Psychological", ["chronic stress", "psychological stress",
                         "work stress"], ["psychological stress", "chronic stress"], entry_terms=False),
    "loneliness": _c("condition", "Loneliness", ["loneliness", "social isolation"], ["loneliness",
                     "social isolation"], entry_terms=False),
    # --- the blood --------------------------------------------------------------------------------------------------
    "venous thromboembolism": _c("condition", "Venous Thromboembolism", [
        "venous thromboembolism", "vte", "blood clots", "blood clot", "clots in the legs"],
        ["venous thromboembolism"]),
    "deep vein thrombosis": _c("condition", "Venous Thrombosis", ["deep vein thrombosis", "dvt",
                               "deep venous thrombosis", "clot in the leg"], ["deep vein thrombosis"]),
    "pulmonary embolism": _c("condition", "Pulmonary Embolism", ["pulmonary embolism", "pe", "clot in the lung",
                             "clots in the lungs"], ["pulmonary embolism"]),
    "cerebral venous thrombosis": _c("condition", "Intracranial Thrombosis", ["cerebral venous thrombosis",
                                     "cerebral venous sinus thrombosis", "cvt"], ["cerebral venous thrombosis"],
                                     entry_terms=False),
    "anaemia": _c("condition", "Anemia", ["anemia", "low iron", "iron deficiency", "iron deficiency anemia"],
                  ["anemia", "iron deficiency"], entry_terms=False),
    "sickle cell disease": _c("condition", "Anemia, Sickle Cell", ["sickle cell disease", "sickle cell anemia",
                              "sickle cell"], ["sickle cell"]),
    "haemophilia": _c("condition", "Hemophilia A", ["hemophilia", "haemophilia"], ["hemophilia"],
                      entry_terms=False),
    # --- non-drug interventions --------------------------------------------------------------------------------------
    "exercise": _c("intervention", "Exercise", ["exercise", "exercising", "physical activity", "aerobic exercise",
                   "exercise training", "regular exercise", "keeping active", "being active", "walking",
                   "regular walking", "resistance training", "strength training"],
                   ["exercise", "physical activity", "aerobic exercise", "exercise training", "walking"],
                   entry_terms=False),
    "tai chi": _c("intervention", "Tai Ji", ["tai chi", "taichi", "tai ji", "qigong"], ["tai chi", "tai ji"],
                  entry_terms=False),
    "yoga": _c("intervention", "Yoga", ["yoga"], ["yoga"], entry_terms=False),
    "cardiac rehabilitation": _c("intervention", "Cardiac Rehabilitation", ["cardiac rehabilitation",
                                 "cardiac rehab", "heart rehabilitation", "cardiovascular rehabilitation"],
                                 ["cardiac rehabilitation"]),
    "rehabilitation": _c("intervention", "Rehabilitation", ["rehabilitation", "rehab", "stroke rehabilitation",
                         "neurorehabilitation"], ["rehabilitation"], entry_terms=False),
    "physiotherapy": _c("intervention", "Physical Therapy Modalities", ["physiotherapy", "physical therapy"],
                        ["physiotherapy", "physical therapy"], entry_terms=False),
    "occupational therapy": _c("intervention", "Occupational Therapy", ["occupational therapy"],
                               ["occupational therapy"], entry_terms=False),
    "speech therapy": _c("intervention", "Speech Therapy", ["speech therapy", "speech and language therapy",
                         "aphasia therapy"], ["speech therapy", "speech and language therapy"], entry_terms=False),
    "constraint-induced movement therapy": _c("intervention", None, [
        "constraint-induced movement therapy", "constraint induced movement therapy", "cimt"],
        ["constraint-induced movement therapy", "constraint induced movement therapy"]),
    "music therapy": _c("intervention", "Music Therapy", ["music therapy", "music therapies"], ["music therapy", "music"],
                        entry_terms=False),
    "cognitive behavioural therapy": _c("intervention", "Cognitive Behavioral Therapy", [
        "cognitive behavioral therapy", "cognitive behavior therapy", "cbt", "cbt-i",
        "cognitive behavioral therapy for insomnia", "talking therapy"],
        ["cognitive behavioral therapy", "cognitive behavioural therapy", "cbt"], entry_terms=False),
    "cognitive training": _c("intervention", "Cognitive Training", ["cognitive training", "brain training",
                             "cognitive rehabilitation", "cognitive stimulation", "memory training"],
                             ["cognitive training", "cognitive rehabilitation", "cognitive stimulation"],
                             entry_terms=False),
    "mindfulness": _c("intervention", "Mindfulness", ["mindfulness", "meditation"], ["mindfulness", "meditation"],
                      entry_terms=False),
    "acupuncture": _c("intervention", "Acupuncture Therapy", ["acupuncture"], ["acupuncture"], entry_terms=False),
    "transcranial magnetic stimulation": _c("intervention", "Transcranial Magnetic Stimulation", [
        "transcranial magnetic stimulation", "repetitive transcranial magnetic stimulation", "rtms", "tms"],
        ["transcranial magnetic stimulation", "rtms"]),
    "deep brain stimulation": _c("intervention", "Deep Brain Stimulation", ["deep brain stimulation", "dbs"],
                                 ["deep brain stimulation"]),
    "mediterranean diet": _c("intervention", "Diet, Mediterranean", ["mediterranean diet", "mediterranean-style diet",
                             "mind diet"], ["mediterranean diet"]),
    "diet": _c("intervention", "Diet", ["diet", "diets", "healthy diet", "healthy eating", "plant-based diet",
               "vegetarian diet", "vegan diet", "dietary"], ["diet"], entry_terms=False),
    "salt": _c("intervention", "Sodium, Dietary", ["salt", "salt intake", "high salt intake", "sodium intake",
               "dietary salt", "dietary sodium", "salt reduction", "low-salt diet", "salt substitute",
               "salt substitutes"], ["salt", "sodium intake", "salt intake", "salt substitute"], entry_terms=False),
    "coffee": _c("intervention", "Coffee", ["coffee", "coffee drinking", "caffeine"], ["coffee", "caffeine"],
                 entry_terms=False),
    "alcohol": _c("intervention", "Alcohol Drinking", ["alcohol", "alcohol drinking", "drinking alcohol",
                  "alcohol consumption", "alcohol intake", "red wine"],
                  ["alcohol", "alcohol consumption", "alcohol intake"], entry_terms=False),
    "smoking cessation": _c("intervention", "Smoking Cessation", ["smoking cessation", "stopping smoking",
                            "stop smoking", "quitting smoking", "quit smoking", "giving up smoking", "give up smoking"],
                            ["smoking cessation", "quitting smoking", "stopping smoking"], entry_terms=False),
    "smoking": _c("condition", "Smoking", ["smoking", "smokers", "smoker", "cigarettes", "vaping", "e-cigarettes"],
                  ["smoking", "smokers"], entry_terms=False),
    "weight loss": _c("intervention", "Weight Loss", ["weight loss", "losing weight", "lose weight"],
                      ["weight loss"], entry_terms=False),
    "sleep": _c("intervention", "Sleep", ["sleep", "sleep duration", "sleep quality", "napping"], ["sleep"],
                entry_terms=False),
    "cpap": _c("intervention", "Continuous Positive Airway Pressure", ["cpap",
               "continuous positive airway pressure"], ["cpap", "continuous positive airway pressure"]),
    "thrombectomy": _c("intervention", "Thrombectomy", ["thrombectomy", "endovascular thrombectomy",
                       "mechanical thrombectomy", "clot retrieval", "endovascular therapy", "endovascular treatment"],
                       ["thrombectomy", "endovascular therapy", "endovascular treatment"], entry_terms=False),
    "carotid endarterectomy": _c("intervention", "Endarterectomy, Carotid", ["carotid endarterectomy",
                                 "carotid surgery", "endarterectomy"], ["carotid endarterectomy", "endarterectomy"]),
    "stenting": _c("intervention", "Stents", ["stent", "stents", "stenting", "coronary stent", "carotid stenting",
                   "carotid stent", "drug-eluting stent"], ["stent", "stenting"], entry_terms=False),
    "percutaneous coronary intervention": _c("intervention", "Percutaneous Coronary Intervention", [
        "percutaneous coronary intervention", "pci", "angioplasty", "coronary angioplasty"],
        ["percutaneous coronary intervention", "pci", "angioplasty"]),
    "bypass surgery": _c("intervention", "Coronary Artery Bypass", ["coronary artery bypass", "bypass surgery",
                         "heart bypass", "cabg", "coronary artery bypass grafting"],
                         ["coronary artery bypass", "cabg"]),
    "catheter ablation": _c("intervention", "Catheter Ablation", ["catheter ablation", "ablation",
                            "pulmonary vein isolation", "af ablation"], ["catheter ablation", "ablation"],
                            entry_terms=False),
    "cardioversion": _c("intervention", "Electric Countershock", ["cardioversion", "electrical cardioversion"],
                        ["cardioversion"], entry_terms=False),
    "rhythm control": _c("intervention", None, ["rhythm control", "early rhythm control", "rate control"],
                         ["rhythm control", "rate control"]),
    "pacemaker": _c("intervention", "Pacemaker, Artificial", ["pacemaker", "pacemakers", "cardiac pacing"],
                    ["pacemaker", "pacing"], entry_terms=False),
    "implantable defibrillator": _c("intervention", "Defibrillators, Implantable", [
        "implantable cardioverter defibrillator", "implantable defibrillator", "icd"],
        ["implantable cardioverter defibrillator", "implantable defibrillator"], entry_terms=False),
    "left atrial appendage closure": _c("intervention", "Left Atrial Appendage Closure", [
        "left atrial appendage closure", "left atrial appendage occlusion", "laa closure", "laao", "watchman"],
        ["left atrial appendage closure", "left atrial appendage occlusion"]),
    "pfo closure": _c("intervention", "Septal Occluder Device", ["pfo closure", "patent foramen ovale closure",
                      "closing patent foramen ovale", "closing pfo", "closure of patent foramen ovale",
                      "closure of pfo", "closing hole in heart"],
                      ["pfo closure", "patent foramen ovale closure", "closure of patent foramen ovale",
                       "transcatheter closure"], entry_terms=False),
    "valve replacement": _c("intervention", "Heart Valve Prosthesis Implantation", [
        "valve replacement", "aortic valve replacement", "tavi", "tavr",
        "transcatheter aortic valve implantation", "transcatheter aortic valve replacement"],
        ["valve replacement", "transcatheter aortic valve"], entry_terms=False),
    "surgery": _c("intervention", "Surgical Procedures, Operative", ["surgery", "surgical treatment",
                  "decompressive craniectomy", "craniectomy"], ["surgery", "surgical"], entry_terms=False),
    "induced hypothermia": _c("intervention", "Hypothermia, Induced", ["therapeutic hypothermia",
                              "induced hypothermia", "targeted temperature management"],
                              ["hypothermia", "targeted temperature management"], entry_terms=False),
    "blood pressure lowering": _c("intervention", None, [
        "blood pressure lowering", "lowering blood pressure", "blood pressure control", "controlling blood pressure",
        "blood pressure reduction", "reducing blood pressure", "blood pressure treatment", "treating blood pressure",
        "bp lowering", "bp control", "blood pressure management", "antihypertensive treatment",
        "treating high blood pressure", "lowering high blood pressure"],
        ["blood pressure lowering", "blood pressure reduction", "blood pressure control", "antihypertensive treatment",
         "antihypertensive therapy"]),
    "intensive blood pressure lowering": _c("intervention", None, [
        "intensive blood pressure lowering", "intensive blood pressure control", "intensive blood pressure reduction",
        "intensive blood pressure treatment", "intensive blood pressure target", "intensive blood pressure targets",
        "intensive lowering of blood pressure", "intensive bp lowering", "intensive bp control",
        "lower blood pressure target", "lower blood pressure targets", "tight blood pressure control",
        "strict blood pressure control", "aggressive blood pressure lowering"],
        ["intensive blood pressure", "blood pressure targets", "blood pressure target", "intensive bp",
         "intensive antihypertensive", "standard blood pressure"]),
    "home blood pressure monitoring": _c("intervention", "Blood Pressure Monitoring, Ambulatory", [
        "home blood pressure monitoring", "blood pressure monitoring", "ambulatory blood pressure monitoring",
        "self-monitoring of blood pressure"], ["blood pressure monitoring"], entry_terms=False),
    "screening": _c("intervention", "Mass Screening", ["screening", "early detection"],
                    ["screening"], entry_terms=False),
    "wearable device": _c("intervention", "Wearable Electronic Devices", ["wearable device", "wearable devices",
                          "wearable", "wearables", "smartwatch", "smartwatches", "smart watch"],
                          ["wearable", "smartwatch"], entry_terms=False),
    "compression stockings": _c("intervention", "Stockings, Compression", ["compression stockings",
                                "compression socks", "intermittent pneumatic compression"],
                                ["compression stockings", "intermittent pneumatic compression"], entry_terms=False),
    "hearing aids": _c("intervention", "Hearing Aids", ["hearing aids", "hearing aid"], ["hearing aid"],
                       entry_terms=False),
    "influenza vaccine": _c("intervention", "Influenza Vaccines", ["influenza vaccine", "influenza vaccination",
                            "flu vaccine", "flu vaccines", "flu jab", "flu shot", "flu vaccination"],
                            ["influenza vaccine", "influenza vaccination"], entry_terms=False),
    "hip replacement": _c("intervention", "Arthroplasty, Replacement, Hip", ["hip replacement", "hip arthroplasty",
                          "hip surgery", "total hip replacement"], ["hip replacement", "hip arthroplasty"],
                          entry_terms=False),
    "knee replacement": _c("intervention", "Arthroplasty, Replacement, Knee", ["knee replacement",
                           "knee arthroplasty", "total knee replacement"], ["knee replacement", "knee arthroplasty"],
                           entry_terms=False),
    "primary prevention": _c("intervention", "Primary Prevention", ["primary prevention"], ["primary prevention"],
                             entry_terms=False),
    "secondary prevention": _c("intervention", "Secondary Prevention", ["secondary prevention"],
                               ["secondary prevention"], entry_terms=False),
    # --- key populations ---------------------------------------------------------------------------------------------
    "older people": _c("population", "Aged", ["older adults", "older people", "older patients", "elderly",
                       "elderly people", "elderly patients", "the elderly", "older persons", "older women",
                       "older men", "seniors"], ["elderly", "older adults", "older people"],
                       entry_terms=False),
    "very old people": _c("population", "Aged, 80 and over", ["very elderly", "very old", "octogenarians",
                          "nonagenarians", "oldest old", "over 80", "over 80s", "aged over 80"],
                          ["octogenarians", "very elderly", "aged 80"], entry_terms=False),
    "children": _c("population", "Child", ["children", "child", "kids", "young children", "paediatric",
                   "pediatric"], ["children", "pediatric"], entry_terms=False),
    "adolescents": _c("population", "Adolescent", ["adolescents", "adolescent", "teenagers", "teenager", "teens"],
                      ["adolescents"], entry_terms=False),
    "young adults": _c("population", "Young Adult", ["young adults", "young people", "younger adults",
                       "young patients"], ["young adults"], entry_terms=False),
    "pregnancy": _c("population", "Pregnancy", ["pregnancy", "pregnant", "pregnant women", "during pregnancy"],
                    ["pregnancy", "pregnant"], entry_terms=False),
    "women": _c("population", "Women", ["women", "woman", "female patients"], ["women"], entry_terms=False),
    "postmenopausal women": _c("population", "Postmenopause", ["postmenopausal women", "after the menopause",
                               "menopause", "postmenopausal"], ["postmenopausal", "menopause"], entry_terms=False),
    "care home residents": _c("population", "Nursing Homes", ["care home residents", "nursing home residents",
                              "care homes", "nursing homes", "care home", "nursing home"],
                              ["nursing home", "care home"], entry_terms=False),
    "south asian people": _c("population", "Asian People", ["south asian", "south asians", "asian people",
                             "asian patients"], ["south asian", "asian"], entry_terms=False),
    "black people": _c("population", "Black People", ["black people", "black patients", "african american",
                       "african americans"], ["black", "african american"], entry_terms=False),
}

#: British spellings sent beside the American ones (PubMed's phrase search does not map spellings).
_BRITISH = (("ischemi", "ischaemi"), ("hemorrhag", "haemorrhag"), ("anemi", "anaemi"), ("edema", "oedema"),
            ("apnea", "apnoea"), ("behavior", "behaviour"), ("tumor", "tumour"), ("pediatric", "paediatric"),
            ("hemophilia", "haemophilia"), ("esophag", "oesophag"))
_PHRASE_OK = re.compile(r"[a-z0-9][a-z0-9' -]*[a-z0-9]")


def _british(phrase: str) -> str:
    for american, british in _BRITISH:
        phrase = phrase.replace(american, british)
    return phrase


def _in_phrase_index(phrase: str) -> int:
    """How many PubMed records hold *phrase* in the title or abstract (0 when PubMed does not know the phrase)."""
    found = mesh._get("esearch.fcgi", db="pubmed", term=f'"{phrase}"[tiab]', retmode="json", retmax=0)
    result = found["esearchresult"]
    if result.get("warninglist", {}).get("quotedphrasesnotfound") or result.get("errorlist", {}).get("phrasesnotfound"):
        return 0
    return int(result.get("count", 0))


def build() -> dict:
    concepts = {}
    for key, spec in CONCEPTS.items():
        heading, entry_terms, mesh_ui = spec["mesh"], [], None
        if heading:
            uid = mesh._uid(heading)
            record = mesh._summaries([uid])[uid]
            mesh_ui = record["ds_meshui"]
            if spec["entry_terms"]:
                entry_terms = [t for t in mesh._plain_names(record["ds_meshterms"][1:])
                               if len(t) >= 7 or " " in t]
        # (a population is read by its curated names only: "aged" alone is not "older people")
        own_heading = [heading.lower()] if heading and "," not in heading and spec["kind"] != "population" else []
        names = list(dict.fromkeys([n.lower() for n in spec["names"]] + own_heading + entry_terms))
        candidates = list(dict.fromkeys(spec["search"] + entry_terms[:ENTRY_TERMS_SENT]))
        candidates = list(dict.fromkeys(p for c in candidates for p in (c, _british(c))))
        search, dropped = [], []
        for phrase in candidates:
            (search if _PHRASE_OK.fullmatch(phrase) and _in_phrase_index(phrase) else dropped).append(phrase)
        if not heading and not search:
            raise SystemExit(f"{key}: nothing PubMed knows to send")
        source = (f"MeSH {mesh_ui} ({heading}): heading and entry terms" if heading
                  else "curated phrase (MeSH has no heading for it)")
        concepts[key] = {"kind": spec["kind"], "source": source, "mesh": heading, "mesh_ui": mesh_ui,
                         "names": names, "search": search, "not_in_pubmed": dropped}
    return {"purpose": "The public demo's concept vocabulary (owner rulings on the sixth run, point 1): conditions, "
                       "non-drug interventions and key populations recognised in a question and sent to PubMed as "
                       "whole phrases with their synonyms. Frozen: built once by scripts/build_concept_vocabulary.py "
                       "and read only.",
            "source": "MeSH (U.S. National Library of Medicine) via NCBI E-utilities: headings and entry terms; "
                      "curated everyday phrases; each search phrase checked against PubMed's phrase index.",
            "retrieved": dt.date.today().isoformat(), "concepts": concepts}


def main() -> None:
    cache = os.environ.get("MESH_CACHE")  # a local file of earlier answers, so a rebuild asks NCBI nothing new
    if cache and Path(cache).exists():
        mesh._CACHE.update(json.loads(Path(cache).read_text(encoding="utf-8")))
    try:
        vocabulary = build()
    finally:
        if cache:
            Path(cache).write_text(json.dumps(mesh._CACHE), encoding="utf-8")
    OUT.write_text(json.dumps(vocabulary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(vocabulary['concepts'])} concepts -> {OUT}")


if __name__ == "__main__":
    main()
