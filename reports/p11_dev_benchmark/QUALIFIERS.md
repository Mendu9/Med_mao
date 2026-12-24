# The qualifier categories on the dev benchmark (owner ruling on the ninth run, 2026-12-19)

Stored dev benchmark only, with no new searches, at the chosen setting (40/192/fp32) and floors 1.5 / 12.0. Reproduce with `python -m scripts.p11_dev_tuning corrected 1.5 12.0`.

## Dev guard

| Measure | Before (10119de) | After the ruling (012ce59) | After its review (beb56f0) | Guard |
| --- | --- | --- | --- | --- |
| Questions with a bearing, clause-5-clear study | 90/106 | 90/106 | **90/106** [76.9, 90.5] | ≥ 88/106: met |
| Clause-5 studies shown | 0 | 0 | **0** | 0: met |
| Shown-study precision | 87.5% (259/296) | 87.5% (259/296) | 87.5% (259/296) | |
| Landmarks | 18/22 | 18/22 | 18/22 | |
| Doses, wrong medicine, unlabelled | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | |

After the review, the qualifier and medicine layer removes nine dev candidates. None of them was shown before, so the dev result is unchanged. Only one is a labelled bearing study (TEAM-AD, scored below the upper floor). It is removed for its stage: the question asks about moderate to severe disease, and the trial studied mild to moderate.

| Dev question | Removed | By |
| --- | --- | --- |
| run 4 E02 (statins, second stroke) | Bempedoic acid in statin-intolerant patients (CLEAR Outcomes) | (b), statins excluded |
| run 7 E04 (statins or ezetimibe) | Ezetimibe in statin intolerance or contraindication (cost study) | (b), statins excluded |
| run 6 E04 (ARBs or ACE inhibitors) | Telmisartan in patients intolerant to ACE inhibitors (TRANSCEND) | (b), ACE inhibitors excluded |
| run 5 E05 (memantine plus donepezil, moderate disease) | A meta-analysis of the four medicines by severity | (a), stage and severity |
| run 6 E06 (memantine, moderate to severe disease) | Two TEAM-AD records (mild to moderate); memantine and cough in guinea pigs | (a), stage and severity |
| landmarks L05 (adding ticagrelor to aspirin) | Ticagrelor monotherapy after stopping aspirin (T-PASS) | (b), aspirin excluded |
| landmarks L05 | A subgroup analysis with "newly diagnosed hypertension" | (a), treatment history. **A false drop:** the qualifier names the hypertension, not the antiplatelet treatment. The landmark is still shown by another study. This is a lexical limit, recorded as a residual. |

STOPDAPT-3, listed here before the review, is now removed earlier by the condition gate (no ischaemic stroke is named), so it is no longer counted.

## The rule

- **(a) Qualifiers.** Each category below has its groups. A qualifier the question names is met by a study that names it or names no conflicting group, so a study of a broader group is kept (clause 5). A study that names a conflicting group, and not the one asked, is dropped.
- **(b) Negation.** A study is dropped when its title or conclusion names only negated a qualifier, condition or medicine that the question names positively ("not receiving", "without", "non-", "-intolerant", "-naive", "intolerant of", "free of"). "With or without" and "with and without" name both. The reverse also drops a study:
  - a qualifier the question excludes must not be named by the study;
  - a condition the question excludes must not be named (the earlier ABSENT rule);
  - a medicine the question excludes must not be named as one the people take ("in patients receiving statins", "statin-treated").
- **(c)** The ninth run's E12 study ("… in Patients Not Receiving Statins") and E26 study ("Adding a dopamine agonist to preexisting levodopa therapy … in advanced Parkinson's disease") are dropped. Their bearing studies stay. See `tests/public_search/test_population_gate_qualifiers.py`.

## The review (a6d8c08..4b1c8d66) and its fixes

The single independent review returned **block**. It found that the phrase lists were still a whitelist: a qualifier written in a form the list lacked did not gate. HIGH 1-5 and MEDIUM 6-8 are BLOCKING_CURRENT_PHASE and were fixed test-first in beb56f0. Each of the reviewer's pairs is in `test_the_reviewers_clause_5_pairs_are_dropped`, and the matching studies that must stay are in `test_the_matching_studies_stay`.

- **Generic forms by pattern:**
  - any "<word>-naive" or "naive to";
  - failed, failing, loss of response, inadequate response, resistant, treatment-experienced;
  - "advanced" (but not "advanced age");
  - mild, moderate and severe as severity groups, except severe adverse events, bleeding and the like;
  - any "after/following/undergoing/before … surgery".
- **New groups:** treated (against naive), subacute phase, ward, primary care, specialist care, emergency department, before menopause.
- **New pairs:**
  - naive against advanced;
  - acute against subacute, and subacute against chronic;
  - mild, moderate and severe against one another;
  - ICU against ward;
  - the emergency department and primary care pairs;
  - perioperative and ICU against primary care;
  - before against after menopause.
- **Phrase groups:** a phrase can now belong to more than one group.
- **Medicine exclusion** now also reads:
  - "never", "no longer", "free of", "absence or lack of", "stopped", "discontinued" and "withdrawal of";
  - "ineligible for", "contraindication to" and "refusing";
  - the contracted "n't".
- **Fail closed:** a medicine the question names that is missing from the medicine cache now removes the study.
- **NON_BLOCKING:** the out-of-area parts of the review (Crohn's disease, asthma, cancer staging). The scope check refuses those questions before any study is shown.
- **INVALID:** "preschool", "young people" and "teenagers". These were already rejected in the earlier review and did not reproduce.
- **Residual:** the gate is still lexical. A qualifier written in a form that is neither listed nor covered by a pattern does not gate.

The saved searches were re-stored at dcb7524 (35ae84e). Only one changed: the omega-3 search shows four studies, not five. PMID 36103100 is no longer among PubMed's top candidates (a newer record entered them). The gate did not remove it, and it admits that study's title and conclusion.

## Every category and its conflict pairs

**treatment history**: treatment naive against add on; treatment naive against refractory; treatment naive against treated; treatment naive against advanced stage
- treatment naive: "first treatment", "first line", "first line treatment", "first line therapy", "initial treatment", "initial therapy", "initial monotherapy", "first choice", "first drug", "treatment naive", "drug naive", "de novo", "newly diagnosed", "untreated", "previously untreated", "starting treatment", "early untreated", "new to treatment", "first episode", "first ever", "never treated", "not previously treated"; patterns `\b\w+ naive\b`, `\bnaive to\b`
- add on: "add on", "adding", "added to", "adjunct", "adjunctive", "on top of", "in addition to", "preexisting", "pre existing", "already on", "already taking", "already receiving", "background therapy"
- refractory: "refractory", "treatment resistant", "drug resistant", "resistant to", "pharmacoresistant", "intractable", "treatment failure", "after failure of", "inadequately controlled", "uncontrolled", "does not respond", "do not respond", "not responded", "has not responded", "have not responded", "not responding", "non responders", "previously treated", "second line", "third line"; patterns `\bfailed\b`, `\bfailure of\b`, `\bfailing (?!heart)`, `\bloss of response\b`, `\binadequate response\b`, `\bpoor response\b`, `\bnon response\b`, `\btreatment experienced\b`, `\bexperienced patients\b`, `\bresistant\b`, `\bdid not respond\b`
- treated: "treated hypertension", "treated epilepsy", "treated diabetes", "treated parkinson", "treated patients", "on treatment", "receiving treatment", "already treated"

**stage and severity**: early stage against advanced stage; acute phase against chronic phase; acute phase against subacute phase; subacute phase against chronic phase; mild against moderate; mild against severe; moderate against severe
- early stage: "early stage", "early disease", "early symptomatic", "prodromal", "mild to moderate", "early alzheimer", "early parkinson", "early dementia", "mild alzheimer", "mild dementia", "mild parkinson"
- advanced stage: "advanced stage", "late stage", "moderate to severe", "severe alzheimer", "severe dementia", "severe parkinson", "advanced disease", "with motor fluctuations", "with wearing off", "with on off fluctuations"; patterns `\badvanced\b(?! age)`
- acute phase: "acute phase", "hyperacute", "hyperacute phase", "acute setting", "acute stage", "acute stroke", "acute ischemic stroke", "acute ischaemic stroke", "hyperacute stroke", "early after stroke", "within 24 hours", "early rehabilitation", "very early"
- chronic phase: "chronic phase", "chronic stage", "chronic poststroke", "chronic post stroke", "chronic stroke", "chronic aphasia", "chronic hemiparesis", "months after stroke", "years after stroke", "long term stroke survivors"
- subacute phase: "subacute", "sub acute", "subacute stroke", "subacute phase"
- mild: patterns `\bmild(?:ly)?\b(?! (?:intensity|adverse|side))`
- moderate: patterns `\bmoderate(?:ly)?\b(?! intensity)`
- severe: patterns `\bsevere(?:ly)?\b(?! (?:adverse|side|bleeding|bleeds|hypoglyc\w*|haemorrhage|hemorrhage|events?|complications?|infections?))`

**setting**: inpatient against outpatient; intensive care against outpatient; intensive care against ward; perioperative against outpatient; emergency department against outpatient; emergency department against primary care; primary care against specialist care; primary care against inpatient; primary care against intensive care; perioperative against primary care; intensive care against primary care
- inpatient: "inpatient", "inpatients", "hospitalised", "hospitalized", "in hospital", "admitted to hospital", "hospital inpatients"
- intensive care: "intensive care", "icu", "critically ill", "critical care", "intensive care unit"
- outpatient: "outpatient", "outpatients", "ambulatory patients", "ambulatory adults", "community dwelling", "at home", "home based"
- perioperative: "postoperative", "post operative", "perioperative", "peri operative", "after surgery", "post surgical", "surgical patients", "undergoing surgery"; patterns `\b(?:after|following|undergoing|post|before)\s+(?:\w+\s+){0,2}surgery\b`, `\bsurgical patients\b`
- ward: "general ward", "ward patients", "medical ward", "on ward", "acute ward", "general wards"
- primary care: "primary care", "general practice", "family practice", "general practitioners", "family physicians"
- specialist care: "specialist clinic", "specialist clinics", "tertiary care", "secondary care", "specialist care", "hospital clinic", "hospital clinics"
- emergency department: "emergency department", "emergency departments", "emergency room", "accident and emergency", "prehospital", "pre hospital", "ambulance"

**pregnancy and breastfeeding**: pregnancy against breastfeeding; pregnancy against postpartum; pregnancy against after menopause; breastfeeding against after menopause; before menopause against after menopause
- pregnancy: "pregnancy", "pregnant", "pregnancies", "during pregnancy", "antenatal", "prenatal exposure", "in utero"
- breastfeeding: "breastfeeding", "breast feeding", "breastfed", "lactating", "lactation", "breast milk", "nursing mothers", "while breastfeeding"
- postpartum: "postpartum", "post partum", "after delivery", "after childbirth"
- after menopause: "postmenopausal", "post menopausal", "after menopause"
- before menopause: "premenopausal", "pre menopausal", "before menopause", "before the menopause"

**sex**: women against men
- women: "women", "woman", "female patients", "females", "girls", "female", "female participants", "female nurses", "mothers"
- men: "men", "man", "male patients", "males", "boys", "male", "male participants", "fathers"

**kidney or liver impairment**: kidney impairment against normal kidney function; liver impairment against normal liver function
- kidney impairment: "kidney impairment", "renal impairment", "impaired renal function", "impaired kidney function", "reduced kidney function", "reduced renal function", "renal insufficiency", "renal dysfunction", "kidney dysfunction", "chronic kidney disease", "ckd", "dialysis", "haemodialysis", "hemodialysis", "end stage renal disease", "end stage kidney disease", "kidney failure"
- normal kidney function: "normal renal function", "normal kidney function", "preserved renal function", "preserved kidney function"
- liver impairment: "hepatic impairment", "liver impairment", "liver disease", "cirrhosis", "hepatic dysfunction", "liver dysfunction", "liver failure"
- normal liver function: "normal hepatic function", "normal liver function"

**age group**: adolescents against adults; adolescents against middle-aged adults; adolescents against older people; adolescents against very old people; adults against children; children against middle-aged adults; children against older people; children against very old people; children against young adults; middle-aged adults against older people; middle-aged adults against very old people; older people against young adults; very old people against young adults

**comorbidity**: a condition the question names against the same condition negated (without, non-, no)

**medicine taken**: a medicine the question names against the same medicine excluded (not receiving, without, -intolerant, -naive, non-)

The age groups (older people, very old people, adults, middle-aged adults, young adults, adolescents and children) are those of `age_conflicts`, with their names in the concept vocabulary and the gate file.
