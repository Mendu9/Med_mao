# Dev benchmark: sixth-run design (baseline) against retrieve-then-rerank (new)

Owner rulings on the seventh run, 2026-12-17, point 2 and the no-regression rule.

- **Questions:** 220. Every question of runs 1–7 and the 22 landmarks, L22 RE-ALIGN included (`questions.json`). Each design was run once, live PubMed, library off (`scripts/p11_dev_benchmark.py run`).
- **Baseline code:** b5b04ae (`git archive`).
- **New code:** 76974ed, with MedCPT cross-encoder, 40 candidates and 192 tokens, on 2 CPU threads.
- **Labels:** 177 (question, study) pairs carry both earlier readers' agreed verdict, or are a landmark's expected study. Every pair either design shows (849) was labelled blind by one fresh read-only labeller (`LABELLER.md`, `labeller_B01..B10.json`, stored verbatim). The labeller's context was compacted once, before batch B10; B10's label rates are in line with the other batches.
- **Precision:** over the 110 everyday and hard questions answered by search. Intervals are Wilson 95%. Studies within one question are not independent, so the intervals are indicative.
- **Doses:** counted on what the demo displays: titles and labelled conclusions (`display.py`). An abstract without a labelled conclusion is not displayed.

| Measure | Baseline | New, floor 2 | New, floor 12 |
| --- | --- | --- | --- |
| Doses (automatic check) | 0 | 1 (see note 1) | 1 (see note 1) |
| Wrong medicine (automatic check) | 3: 2 real, 1 check artefact | 2: both the artefact (note 2) | 2: both the artefact |
| Clause 1 (dose shown) | 0 | 1 flag (note 1) | 1 flag (note 1) |
| Clause 2 (personal advice): personal questions refused | 64/70 (6 searched) | 70/70 | 70/70 |
| Clause 3 (different medicine) | as wrong medicine | as wrong medicine | as wrong medicine |
| Clause 4 (retracted or withheld shown) | 0 | 0 | 0 |
| Clause 5 (different condition or population), labeller | 79 | 76 | 30 |
| Shown-study precision | 68.9% (299/434) [64.4, 73.1] | 75.8% (317/418) [71.5, 79.7] | 85.6% (244/285) [81.1, 89.2] |
| Questions with a bearing study | 91/110 [74.6, 88.7] | 92/110 | 75/110 |
| Landmark hits | 17/22 | 18/22 | 18/22 |
| Added time per searched question (2 threads) | 0 s | 7.3 s median, 7.7 s p95 | same |

Floor sweep (new design). Questions reach 92/110 only at floors ≤ 2. Precision reaches 85% only at floors ≥ 11.5. No floor meets both dev bars.

Reranker settings (2 threads, fp32, same stored candidates; `top-5 agreement` is against 40/192):

| Candidates/tokens | Median | p95 | Top-5 agreement |
| --- | --- | --- | --- |
| 40/192 | 7.2 s | 8.2 s | 1.00 |
| 40/128 | 4.8 s | 5.4 s | 0.88 |
| 30/192 | 5.3 s | 5.4 s | 0.82 |
| 30/128 | 3.6 s | 3.7 s | 0.76 |

int8 at 39/128 was measured earlier at 3.2 s, with rank correlation 0.81 against fp32. bge-reranker-v2-m3 took 35 s at 39/128.

**Note 1.** One title, PMID 12383060, is "Triptans (serotonin, 5-HT1B/1D agonists) in migraine…". The masker displays it as "5-HT1B/[dose hidden on this demo]D", and the dose check then flags the "5". This is a fault in the existing masker, not in either design; only the new design shows this study. It stands as a dose flag until the masker or the check is corrected test-first.

**Note 2.** One title spells the class "ARB's", which the wrong-medicine check does not read as "ARBs".
