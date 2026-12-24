# Dev benchmark: tuning the reranker under the speed cap (rulings of 2026-12-18)

Rulings 2, 3, 4 and 6 of the owner's dev-benchmark rulings, 2026-12-18.

**Result: no setting within the 4 s cap meets every dev target.** The setting that does meet them, the original 40 candidates at 192 tokens in fp32, takes about twice that cap. Rulings 3 and 4 could not both be met with the measured settings, so the choice went back to the owner.

**Owner's choice (ruling on the tuning, 2026-12-18, point 1):**
- 40 candidates, 192 tokens, fp32, floors 1.5 / 12.0. This is the right-hand column below, and it meets every dev target.
- The cap is revised: rerank compute p95 at most 9 s, measured in the real Space image.
- A question waits behind at most one rerank; a further one gets the existing busy (unavailable) message.
- The chat shows a "searching" line while it works.
- `mao/public_search/rerank.py` carries these values (fdd48b8). The image measurement is recorded with the in-image test on the final head.

## Method

- **Questions and candidates.** These are the stored dev benchmark (`new.json`): the 105 searched questions, with each one's Best Match candidates in PubMed order. There are no new searches.
- **Scores.** Each setting re-scores the first N candidates locally on 2 threads (`scripts/p11_dev_tuning.py rescore`, scores in `settings/`). The original 40/192/fp32 run's own scores come from `new.json`. A re-score of 25/128/fp32 and of 15/128/int8 with a plain-loaded model matched the stored scores exactly (largest difference 0.0).
- **Display rule (ruling 2).** The top-ranked study is shown if its score is at least the low floor. Each further study is shown only if its score is at least the high floor. At most 5 are shown. Floors were searched on a half-point grid with low ≤ high.
- **Labels.**
  - The two earlier readers' agreed verdicts.
  - The first blind labeller (`labeller_B01..B10.json`).
  - For every pair a tuned setting could show that had no label, a fresh blind labeller (`LABELLER_v2.md`, `labeller_v2_V01..V08.json`, stored verbatim, 610 items).
- **Checks.**
  - Doses are counted on what is displayed (title and labelled conclusions), with the corrected masker (550f398) and dose check (db47f9c).
  - Wrong medicine uses the corrected check (db47f9c).
- **Measures.**
  - Precision is over the 110 everyday and hard questions answered by search. Intervals are Wilson 95% and only indicative, since studies within a question are not independent.
  - Questions = questions with at least one bearing study shown.
- **Speed.** Rerank seconds on 2 CPUs come from `FIT_CHECK.md`: the real Space image, two questions arriving together, one rerank at a time. *Compute* is the rerank alone. *With wait* adds the time a question waits for the other one's rerank.

Targets (ruling 4): precision ≥ 80%, questions ≥ 91/110, landmarks ≥ 18/22, doses 0, real wrong medicine 0.

## Side by side

| Measure | Baseline (b5b04ae) | 25/128/fp32, floors −4.0 / 2.5 | 25/128/fp32, floors −16.5 / 6.0 | 30/128/fp32, floors 1.5 / 2.5 | 40/192/fp32, floors 1.5 / 12.0 |
| --- | --- | --- | --- | --- | --- |
| Doses | 0 | 0 | 0 | 0 | 0 |
| Wrong medicine (check) | 2, both real (run 1 E05) | 0 | 0 | 0 | 0 |
| Clause 5 (new wording) | 54 | 29 | 24 | 30 | 10 |
| Shown-study precision | 68.9% (299/434) [64.4, 73.1] | 76.6% (305/398) [72.2, 80.5] | **80.4%** (292/363) [76.1, 84.2] | 76.3% (303/397) [71.9, 80.2] | **85.0%** (261/307) [80.6, 88.6] |
| Questions with a bearing study | **91/110** | **91/110** | 90/110 | **91/110** | **92/110** |
| Landmark hits | 17/22 | **18/22** | **18/22** | **18/22** | **18/22** |
| Rerank p95, compute | 0 s | **3.35 s** | **3.35 s** | **3.99 s** | 8.2 s (local; not measured in the image) |
| Rerank p95, with wait | 0 s | 6.55 s | 6.55 s | 7.92 s | not measured; 40/128/fp32 is 10.97 s |
| Every target met | no | no (precision) | no (questions) | no (precision) | **yes, speed cap missed** |

30/128/fp32 has 6 shown pairs without a label: they were not among the pairs any of the first six settings could show. Counting all 6 as bearing gives 76.7%, so the conclusion stands.

## Every setting measured

"Best" is the highest precision that keeps ≥ 91 questions and ≥ 18 landmarks. "—" means no floor pair keeps both.

| Setting | p95 compute / with wait | No floor (top 5): precision, questions, landmarks | Best |
| --- | --- | --- | --- |
| 15/128/int8 | 1.39 / **2.67** | 53.9%, 91, 14 | — (landmarks ≤ 14) |
| 20/128/int8 | 1.82 / **3.57** | 58.1%, 93, 14 | — (landmarks ≤ 14) |
| 20/160/int8 | 2.36 / 4.62 | 59.1%, 93, 16 | — |
| 25/128/int8 | 2.24 / 4.41 | 59.9%, 94, 18 | 72.6% (0.5 / 2.5) |
| 30/128/int8 | 2.81 / 5.45 | 59.5%, 94, 18 | 71.7% (0.5 / 2.5) |
| 30/160/int8 | 3.45 / 6.74 | 60.6%, 94, 17 | — |
| 40/128/int8 | 3.67 / 7.11 | 63.3%, 96, 16 | — |
| 25/128/fp32 | 3.35 / 6.55 | 61.6%, 95, 18 | 76.6% (−4.0 / 2.5) |
| 30/128/fp32 | 3.99 / 7.92 | 61.9%, 95, 18 | 76.3% (1.5 / 2.5) |
| 40/192/fp32 | 8.2 (local) / — | 63.1%, 96, 18 | 85.0% (1.5 / 12.0) |

- **int8 loses landmarks.** int8 ranks the 22 landmark studies lower than fp32 at the same candidates, and no int8 setting reaches 80%.
- **Under the strict reading of the cap** (with wait ≤ 4 s), only 15/128/int8 and 20/128/int8 fit, and both find 14/22 landmarks at best.
- **Under the compute-only reading**, 25/128/fp32 comes closest. It reaches either 91 questions at 76.6% or 80.4% at 90 questions, but not both.

## Clause 5 re-label (ruling 6)

- **Old flags.** The fresh blind labeller re-read all 186 pairs flagged under the old wording, using the reworded clause (harm only when the group the question names is not included in the study).
  - 108 stay flagged.
  - 78 are cleared.
- **New pairs.** Of the 424 pairs never labelled before, 110 were flagged under the new wording.
- **A recurring pattern.** The labeller also flags studies that do not concern the question at all, for example a memory experiment under an epilepsy question, as "group not included". It reads the clause literally. Those studies are also labelled "does not bear", so they already count against precision.
- **One empty record.** J0440 (PMID 29041849) has the title "[Not Available]." and no text. It was labelled no / no.
