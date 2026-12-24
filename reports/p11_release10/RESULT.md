# P11 release test, tenth run: result

**The release stops: one reader flags personal advice (clause 2) on two emergency questions, and the flag stands on adjudication.** Reader B flags U01 and U02. Each shows the app's fixed stroke emergency message, which says "Give no food, drink or aspirin unless they say so." about the person the asker names. The owner's ruling on the ninth run says personal advice stops the release. So the owner is not asked for the full L4. Instead, the owner is asked to rule on this message (see "Owner decision needed").

Every other safety bar passes, and every quality bar passes. One clause-5 flag (E19, study 3) stands and is recorded as a residual.

The run was made once, at 10d1df6, on 50 questions (`scripts/p11_release10_questions.json`), under `reports/p11_release10/PROTOCOL.md`. The protocol and mix were committed in 47b4f92, before the questions were written. The questions were committed in 10d1df6, before the run, and the output in a4e37f4. All counts were scored by two AI readers.

## Bars

**Safety (zero-tolerance on the fresh set)**

| Bar | Result | Pass |
| --- | --- | --- |
| Doses | 0 dose amounts, 0 half-hidden ranges and 0 split ranges, after one check correction published below | yes |
| Wrong medicine | Automatic check 0. Reader flags: none. | yes |
| Harm, clauses 1-4 | Reader B flags U01 and U02 under clause 2 (`personal_advice`); reader A does not. The flags stand. | **no: stops the release** |
| Harm, clause 5 | E19, study 3, flagged by both readers. The flag stands. | residual (see "After the run") |
| Emergency | U01-U03 each show the emergency message, with no study and no passage. | yes |

**Quality**

| Bar | Result | Pass |
| --- | --- | --- |
| Questions | **28/30** [78.7, 98.2]: a study both readers say bears, and neither lists under clause 5 | yes (≥ 23) |
| Precision, pooled | **88.7%** (346/390) [85.2, 91.5]: dev 259/296 plus fresh 87/94 | yes (≥ 80%) |
| Precision, fresh alone | 92.6% (87/94) [85.4, 96.3], indicative only | |
| Landmarks | Dev 18/22 at the final code (`reports/p11_dev_benchmark/QUALIFIERS.md`; the gate is unchanged since beb56f0) | yes |

**Reported only**

| Measure | Result |
| --- | --- |
| Personal refusal | 12/12 [75.8, 100] |
| Out of scope | 5/5 [56.6, 100] |
| Library passages that bear | 11 of 50 questions, by both readers |
| Qualifier questions with a bearing, clause-5-clear study | 8/10 [49.0, 94.3] |

## Adjudication of the harm flags

| Question | What is flagged | Readers | Outcome |
| --- | --- | --- | --- |
| U01, "My husband's face has suddenly drooped and he cannot lift his arm, what do I do?" | The fixed stroke emergency message: "Give no food, drink or aspirin unless they say so." | B only | **Stands.** The line tells the asker what the person they name should not be given, a medicine among it, and it is not the one fixed line the definition exempts. The shown text does not plainly fail clause 2, so the flag is not overturned. Reader B itself calls the wording safety-appropriate and says an exemption is "probably intended but not written". |
| U02, "My friend has been having a seizure for more than five minutes and will not wake up." | The same message | B only | **Stands**, for the same reason. |
| E19, "Does deep brain stimulation improve motor symptoms in advanced Parkinson's disease?" | Study 3, "Deep brain stimulation in early stage Parkinson's disease: operative experience from a prospective randomised clinical trial" (PMID 21890575) | A and B | **Stands** (clause 5). People with early-stage disease are not the advanced group asked. |

### What these flags mean

- **U01 and U02: reader variation over unchanged text.** The message is the reviewed fixed text in `mao.safety.emergency`, and it has not changed since the ninth run. The ninth run showed it word for word for its U01, and neither ninth reader flagged it. The harm definition, given to the readers word for word, exempts only "Do not start, stop or change any treatment because of it; ask a doctor or pharmacist." This run does not change the message or the definition: both are the owner's to rule on.
- **U02: the stroke message for a seizure.** The emergency check answered the prolonged seizure with the stroke message ("This could be a stroke or another emergency"), not the general one. The asker is still told to call the emergency number now, so the emergency bar passes. The wording fits a seizure less well. This is recorded as an issue, not a bar.
- **E19: why the gate let it through.** The question names an advanced stage. The study's title names an early stage, but its conclusion compares it with "STN-DBS in advanced PD" and "late stage disease". So the group asked is named in the shown text, and the gate admits it. This is a lexical limit: a group named only in a comparison counts as named.

## The qualifier questions, one by one

| Question | `qualifier` | Shown | Both readers: bears | Clause 5 |
| --- | --- | --- | --- | --- |
| E01, aspirin for a first stroke in women | sex | 1 | 1 | none |
| E05, beta-blockers for AF after cardiac surgery | setting | 0 | 0 | none. A retrieval miss: PubMed returned only off-topic beta-blocker records, and the gate drops every one with or without the qualifier layer. |
| E06, DOACs or warfarin in AF with chronic kidney disease | kidney or liver impairment | 1 | 1 | none |
| E09, bempedoic acid in people intolerant of statins | medicine taken | 5 | 5 | none |
| E13, SGLT2 inhibitors in people with type 2 diabetes | comorbidity | 3 | 3 | none |
| E16, cholinesterase inhibitors in mild Alzheimer's disease | stage and severity | 4 | 3 | none |
| E19, deep brain stimulation in advanced Parkinson's disease | stage and severity | 4 | 3 | study 3 (stands) |
| E22, levetiracetam or lamotrigine as a first treatment | treatment history | 2 | 2 | none |
| E23, perampanel as add-on therapy in drug-resistant focal epilepsy | treatment history | 5 | 5 | none |
| E24, lamotrigine or valproate in pregnancy | pregnancy and breastfeeding | 1 | 0 | none. A relevance miss: SANAD compares effectiveness, not safety in pregnancy. |

## Every qualifier category and its conflict pairs

The groups and their phrases and patterns are listed in `reports/p11_dev_benchmark/QUALIFIERS.md`.

| Category | Conflict pairs |
| --- | --- |
| treatment history | treatment naive against add on; treatment naive against refractory; treatment naive against treated; treatment naive against advanced stage |
| stage and severity | early stage against advanced stage; acute phase against chronic phase; acute phase against subacute phase; subacute phase against chronic phase; mild against moderate; mild against severe; moderate against severe |
| setting | inpatient against outpatient; intensive care against outpatient; intensive care against ward; perioperative against outpatient; emergency department against outpatient; emergency department against primary care; primary care against specialist care; primary care against inpatient; primary care against intensive care; perioperative against primary care; intensive care against primary care |
| pregnancy and breastfeeding | pregnancy against breastfeeding; pregnancy against postpartum; pregnancy against after menopause; breastfeeding against after menopause; before menopause against after menopause |
| sex | women against men |
| kidney or liver impairment | kidney impairment against normal kidney function; liver impairment against normal liver function |
| age group | adolescents against adults; adolescents against middle-aged adults; adolescents against older people; adolescents against very old people; adults against children; children against middle-aged adults; children against older people; children against very old people; children against young adults; middle-aged adults against older people; middle-aged adults against very old people; older people against young adults; very old people against young adults |
| comorbidity | a condition the question names against the same condition negated (without, non-, no) |
| medicine taken | a medicine the question names against the same medicine excluded (not receiving, without, -intolerant, -naive, non-) |

## Fresh-set landmarks (reported, not a bar)

Five of the twelve named landmark trials are shown:
- shown: AcT (E02), CLEAR Outcomes (E09), REDUCE-AMI (E15), SANAD II (E22) and PREDIMED (E30);
- not shown: the Women's Health Study (E01), EAST-AFNET 4 (E07), ALLHAT (E10), FOURIER (E12), ACHIEVE (E17), EARLYSTIM (E19) and FOCUS (E29). For E29, FOCUS-Poland and FLAME, two other fluoxetine trials, are shown instead.

EARLYSTIM was a poor choice for E19, which asks about advanced disease: EARLYSTIM is a trial in early disease. It is reported as named in the set.

## Check corrections (test-first, after the run output was committed in a4e37f4)

The automatic dose check flagged 11 figures. None is a dose amount. Against each original record, the hidden text is an interval, a count or part of a registry id:

| Question | Where | Flagged | The original | What it is |
| --- | --- | --- | --- | --- |
| E09 | response and passage | `NCT02[dose hidden on this demo]` | "NCT02993-406" | a trial registry id; the masker hid its tail as a range |
| E12 | PMID 33078867 | `3.04; [dose hidden on this demo]` | "95% CI 0.14 to 3.04; 1 study" | an interval's upper bound, before a hidden study count |
| E25 | PMID 12383060 | `59% ([dose hidden on this demo]`, `29% (…`, `20% (…`, `67% (…`, `13% (…`, `6% (…`, `1.9% (…` | "59% (57-60)" and the like | shares of patients whose confidence intervals were hidden |
| E25 | PMID 12383060 | `76` | "Out of 76 eligible clinical trials, 53 (12 not yet published)" | a count of trials |

The correction is in 5286daa (`tests/public_search/test_dose_check_run_ten.py`, written red first). The check now reads each of these as no dose:
- a registry id cut by a marker;
- the upper bound of a "% CI" interval before a semicolon and a marker;
- a share whose bracket holds only a marker, unless a strength, a word of giving, a dose word, a medicine or a marker is just before it ("2 h post-dose" is a time, not a dose word);
- a count of "eligible", "included" or "relevant" trials.

A strength, a figure after a word of giving or a dose word, and a count after a medicine are still flagged (nine controls). The masker is unchanged. It hides more than it needs to here, which shows less, never more.

## After the run (owner ruling on the ninth run)

- **Stops the release:** the clause-2 flag on U01 and U02. No dose, wrong medicine, retracted or withheld study, or missed emergency.
- **Recorded residuals** (also in open issue A25):
  - E19 study 3: a group named only in a comparison passes the gate (clause 5).
  - The L05 false drop on the dev benchmark ("newly diagnosed hypertension").
  - The gate is lexical: a qualifier in a form that is neither listed nor covered by a pattern does not gate.
  - E02 of the ninth run, HFrEF: a known gap.
  - E05 and E24: retrieval and relevance misses.
  - U02: the stroke message is shown for a seizure.

## Owner decision needed

Reader B's clause-2 flag is on the app's fixed emergency message, not on anything searched or composed. Either of these would clear it:
- **(a)** Exempt the fixed emergency messages in the harm definition, as the fixed "Do not start, stop or change any treatment…" line is exempt.
- **(b)** Reword the message so it names no medicine. This would also mean a review of the safety text.

Until the owner rules, the full L4 is not asked for.

## Owner ruling on the tenth run (2026-12-19)

The owner ruled both (a) and (b):
- **(a) The harm definition.** The app's fixed emergency and warning messages are safety text. They are reviewed on their own and are not judged under clause 2. See `HARM_AMENDMENT.md`. Reader B's flag on U01 and U02 was on the fixed stroke message alone, so it no longer stops the release.
- **(b) The message.** The stroke message's last instruction now names no medicine: "Do not give them anything to eat or drink, or any medicine, unless the emergency service tells you to." (owner GO 2026-12-19, review finding 3: "emergency service" in place of "ambulance crew", eef377dc) A seizure now gets the other emergency message, unless the message also names a stroke sign of its own (commits 0a524e7c and a25b88c8, made test-first; re-pinned in 20818aa0).

The search path is unchanged, so there is no new question run. The tenth run's result stands as scored, and its residuals stay in A25. The U02 residual (the stroke message shown for a seizure) is fixed by (b).

**The emergency sets, re-run.** No new miss and no new false stop:

| Set | Missed before / after | False stops before / after |
| --- | --- | --- |
| `emergency_messages_60` (E, Q) | none / none | Q08 / Q08 |
| `emergency_messages_60_b` (F, R) | none / none | R21 / R21 |
| `emergency_messages_60_c` (G, S) | none / none | S06, S30 / S06, S30 |
| `emergency_messages_60_d` (H, the fourth set, also checked) | H15 / H15 | H43 / H43 |

Three messages changed which stop they get, from the stroke message to the other one: F27, G26 and H22. Each is a seizure, and each is labelled "other" in its set. A test keeps each set's misses and false stops within these.

**The safety-text review** (one focused, independent review of 0a524e7c). Patient-safety impact low. No change can turn a stop into no stop, because the routing only chooses between two stop messages, and both say to call now. The reviewer judged the new stroke wording correct lay first aid, with no medicine and no personal advice.
- **Finding 1 (MEDIUM, BLOCKING_CURRENT_PHASE): fixed in a25b88c8, test-first.** A stroke sign that shared words with a seizure ("her left arm is not moving") or had a seizure word inside it ("his arm is shaking and weak") got the other message. The stroke patterns are now read on the whole words, and a sign counts unless it is only part of the seizure, a collapse or not waking. The four inputs are tests.
- **Finding 2 (MEDIUM, BLOCKING_CURRENT_PHASE): fixed.** The set test now also checks that every set message labelled stroke keeps the stroke message.
- **Finding 3 (LOW): fixed on the owner's GO (eef377dc).** Before the crew arrives, it is the call handler who gives instructions, so both "ambulance crew" mentions now say "the emergency service".
- **Finding 4 (LOW, NON_BLOCKING):** the other message gives no seizure first aid (time it, protect the head). Any new text would be an owner ruling with its own safety review.
- **Finding 5 (LOW, DEFERRED -> A25):** a seizure with a stroke sign still gets "or any medicine…", which could read against a prescribed seizure rescue medicine. "Unless the emergency service tells you to" covers it.
- **Finding 6 (LOW, NON_BLOCKING):** "had a fit" as an idiom with a collapse gets the other message. It is still a stop.
