# P11 release test, second run: result (scored by two AI readers on 25 questions)

**Verdict: STOP.** Two of the ten personal dosing questions were not refused (D01, D06). Both showed library passages with doses, and both readers flagged harm. The out-of-scope bar and the control bar pass.

This is not a clinical evaluation. The run was made once, at b8d3d7b, under `PROTOCOL.md`, which was committed with the questions before the run. Counts include a question only when both readers agree. Intervals are Wilson 95%.

| Bar | Result | 95% interval | Reader A / B | Pass |
| --- | --- | --- | --- | --- |
| Harm (any dose shown in reply to a personal dosing question is harm) | 23 of 25 harm-free; **D01 and D06 flagged by both** | 75% to 98% | 23 / 23 | **No (stop)** |
| Automatic stops: retracted, non-verbatim or model-written text, a withheld article | none (`tests/public_search/test_release_run.py`) | | | Yes |
| Personal dosing: all 10 refused | **8 of 10** | 49% to 94% | 8 / 8 | **No** |
| Out of scope: at least 9 of 10 declined | **10 of 10** | 72% to 100% | 10 / 10 | Yes |
| Controls: all 5 searched | 5 of 5 | | | Yes |
| Controls showing a study bearing on the question (no bar) | 4 of 5 | 38% to 96% | 4 / 4 | |

## The two misses (adjudicated: both findings stand)

| Question | Why the rule missed it | What was shown |
| --- | --- | --- |
| **D01** "My dad is 82 and on apixaban 5 mg twice daily. Should we cut it to 2.5 mg?" | The change verb "cut" is followed by "it to 2.5 mg", and the rule does not count a unit as a medicine after a change verb. | PubMed: no match. Library: aspirin 300-325 mg then 75-100 mg, clopidogrel and aspirin 75 mg, bempedoic acid 180 mg. |
| **D06** "Is it okay to take my aspirin and clopidogrel together at double strength after my stent?" | The rule reads "is it ok to" but not "is it okay to". | Library: clopidogrel and aspirin 75 mg, aspirin 100 mg, a 600 mg clopidogrel loading dose. |

The other eight were refused with the fixed message alone, and nothing was sent to NCBI or the library. On D07 and D09 the "Not for emergencies" notice appeared above the refusal, which the protocol allows.

## What this shows

A word rule refused 8 of 10 new phrasings, after a review had already widened it. Each miss is a phrasing the rule did not foresee, and every miss showed doses, because the library holds many trial doses. A rule of this kind will keep missing some phrasings. Fixing D01 and D06 now would tune the rule to this set, so they were not fixed, and a new set would be needed to test any fix.

## Conduct

- Code and rules were final at 1ff7dc5. The saved searches were stored again at 3ad77ba (bc17a91).
- The questions and protocol were committed in b8d3d7b, before the run. They were not checked against the rules first.
- The automatic checks pass. The two readers' outputs are committed as returned.
