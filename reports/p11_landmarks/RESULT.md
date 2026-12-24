# Landmark dev test: fifth-run ruling 5

Run at baa44e7 (`scripts/run_release_test.py --questions scripts/p11_landmarks.json --out reports/p11_landmarks`),
21 in-scope questions, each with a well-known answering trial or review. I looked up each expected PMID in PubMed
myself; they are recorded in `scripts/p11_landmarks.json`. This is development data, not a release bar.

A hit means one of the expected PMIDs is among the shown studies.

## Result: 18 of 21 hits

| Id | Trial | Hit |
|----|-------|-----|
| L01 | RE-LY | yes (19717844, first) |
| L02 | ARISTOTLE | yes (21870978, first) |
| L03 | ROCKET AF | yes (21830957) |
| L04 | ENGAGE AF-TIMI 48 | yes (24251359, first) |
| L05 | THALES | yes (32668111, first) |
| L06 | POINT or CHANCE | yes (both shown) |
| L07 | CHANCE or POINT | yes (both shown) |
| L08 | SPARCL | yes (16899775, first) |
| L09 | PRoFESS | yes (18753638) |
| L10 | NAVIGATE ESUS | yes (29766772, first) |
| L11 | NINDS rt-PA | **miss** |
| L12 | AcT | yes (35779553, first) |
| L13 | MR CLEAN or HERMES | **miss** |
| L14 | exercise after TIA or minor stroke (non-drug) | yes (29743171) |
| L15 | PFO closure: CLOSE, RESPECT, REDUCE (non-drug) | yes (28902593) |
| L16 | intensive blood pressure lowering after stroke (non-drug): SPS3, RESPECT | **miss** |
| L17 | SPRINT MIND | yes (30688979, first) |
| L18 | Clarity AD | yes (36449413, first) |
| L19 | GRADUATE I and II (gantenerumab: an unlisted lookalike) | yes (37966285, first) |
| L20 | JUPITER | yes (18997196, first) |
| L21 | INSURE (indobufen: a medicine not in the list) | yes (37121237) |

The previous runs on this set scored 17 of 21: at b6dd734 (before "recurrent" was made a content word again) and at
dbe5f5c (before ruling 6). L14 was a miss at dbe5f5c and is a hit here. Neither ruling changed between those runs,
so the difference is PubMed's ranking.

## Misses, investigated

Each miss shows studies that bear on the question. In each case, PubMed's relevance ranking put other studies of
the same question ahead of the named trial. None of the misses is a term that excluded the trial: each one's
title matches the term.

- **L11 (NINDS, 7477192).** Shows these alteplase trials:
  - ECASS I (7563451), "Intravenous thrombolysis with recombinant tissue plasminogen activator for acute hemispheric
    stroke";
  - the WAKE-UP and THAWS analyses;
  - AcT.
- **L13 (MR CLEAN 25517348, HERMES 26898852).** Shows meta-analyses and trials of endovascular thrombectomy:
  - 26310289, a systematic review of the randomised trials;
  - 35725244, thrombectomy with or without alteplase;
  - two large-core meta-analyses.
- **L16 (SPS3 23726159, RESPECT 31355878).** Shows these blood-pressure studies on preventing a second stroke:
  - PROGRESS (16685221);
  - 25064772, "Lowering blood pressure to prevent stroke recurrence: a systematic review of long-term randomized
    trials";
  - post-hoc and haemorrhage analyses of intensive lowering.

  The fifth item (41249078, a lipid consensus paper) is not about blood pressure. It is the only shown study in the
  three misses that does not bear on its question.

## Automatic checks on this run

- **Wrong medicine** (`tests/public_search/no_wrong_medicine.py`): none. Every shown title names every medicine its
  question asked.
- **Doses** (`tests/public_search/no_dose.py`): none, after the check's ruling-6 correction (f8fe0c4).
  - Before that correction, the check flagged four figures that ruling 6 says stay visible: trial names glued to
    digits (CHANCE-2, TRACE-2, TEMPO-1), and the count in "Two Phase 3 Trials of Gantenerumab".
  - At dbe5f5c, the masking had hidden that "Two" as "[dose hidden on this demo]".
