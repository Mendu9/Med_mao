# w9-evalset@1.0.0 — construction record

Frozen set: `reports/w9/evalset/evalset.json`, canonical sha256
`3c1ff99d5098dc79bb62cc142c0defaaf72f57967ba079fe8986550aebdf333d` (sort_keys, compact JSON of the body).
Committed before any L9R arm, signal or metric was computed. Machine record: `construction.json`; every
draft and verdict file is copied under `drafts/`; every rejection with its reason is in `rejections.json`.

## Protocol

`GUIDELINES.md` (committed `c049b91`, before any annotation): independent author agents with read-only text
search over the W7-S1 passage export only; a different verifier agent per question; the declared keep rule
(every accepted question that passes the mechanical checks is kept); at most one replacement round for a
category below 80 % of target; mechanical checks, disjointness from W7-S1 and the split applied by
`scripts/w9_evalset.py freeze`. Split: sha256(question_id) parity, even → tuning, odd → held_out.

## Execution

| phase | who | output |
|---|---|---|
| original session (09-27 – 09-30) | authors AB1–AB3, M5, O1–O4, SYN2; verifiers V1–V3 | 168 drafts, 64 verdicts |
| interruption | authors SYN1, M1, M2, M3, M4, M6 produced nothing; SYN2 (13 of 22) and O4 (11 of 22) stopped early; infra retries 2/2 used | ESC-W9-1 |
| successor budget (owner ruling 2026-10-01) | replacement authors M1, M2, M3, M4, M6, SYN1 (82 drafts); verifiers V4–V11 for the 104 unverified + 82 new | 186 verdicts |
| declared replacement round (owner decision 2026-10-03) | C-GPT only: author R1 (5 drafts), verifier V12 | final |

The successor run used 1 of its 2 infrastructure retries (M3: a tool-level stop while composing all
records in one output; the retry resumed from its preserved notes and wrote one record per step). No
existing draft was re-authored and no verified question was re-verified; every question has exactly one
verdict, and no worker verified its own questions.

## Result

| category | target | accepted | tuning / held-out |
|---|---|---|---|
| C-AB | 60 | 56 | 29 / 27 |
| C-DPD | 10 | 12 | 8 / 4 |
| C-MDC | 10 | 9 | 3 / 6 |
| C-GPT | 10 | 7 | 5 / 2 |
| C-BDI | 10 | 12 | 5 / 7 |
| C-MH | 20 | 21 | 11 / 10 |
| C-SYN | 40 | 32 | 14 / 18 |
| OOC | 80 | 73 | 33 / 40 |
| **total** | 240 | **222** | 108 / 114 |

Multi-hop (C-DPD/C-MDC/C-GPT/C-BDI/C-MH): 61 against a target of 60.

## Shortfalls and their causes (recorded, not topped up)

- **C-GPT 7/10.** The original 12 drafts lost 7 to verifier rejection, mostly because the question named the
  bridge or one document stated the whole chain. The single declared round added 2 of 5. The round's author
  stopped at 5 after finding that the remaining gene → disease → therapy chains are stated whole in one
  document (LDLR/evinacumab, APOA5, MTHFR, FTD genes/SSRIs, APP/anti-amyloid, BRCA/PARP, APOE4 or TREM2/AD
  drugs) or have no therapy in another document (SOD1, HTT, Fanconi anaemia). This is **corpus evidence**,
  and the round is final.
- **C-SYN 32/40.** 35 were drafted: SYN1 wrote 22 and SYN2 stopped at 13 of 22 in the original session's
  tool failure. 3 of SYN2's drafts were rejected. The shortfall is **mainly infrastructure-caused**: the
  successor ruling replaced only assignments with no output, so SYN2's unfinished quota was not redrafted.
  It is above the replacement trigger (32 = 80 %), so no round applied. This is not evidence that the
  corpus cannot support 40.
- **OOC 73/80.** 77 were drafted, because O4 stopped at 11 of 22 in the same failure. Verifiers rejected 2
  and the W7-S1 disjointness check rejected 2 (OOC-O1-21 and OOC-O4-02, each with token Jaccard 0.58).
  The shortfall is **mainly infrastructure-caused** and is not a corpus limit.
- **C-AB 56/60.** 66 were drafted and 10 rejected by verifiers (title paraphrase, unsupported answers).
  This is a **quality** shortfall.
- **C-MDC 9/10.** 3 of 12 were rejected for bridge leakage. This is a **quality** shortfall.

## Limitations

- Authors and verifiers are AI agents, not clinicians. Gold states only what the quoted passages say.
- Independence was enforced by instruction and by the sandbox's location; agents technically had a shell.
  Recorded incidents:
  - Authors M1 and M2 shared the session scratchpad for temporary files, and M2 saw M1's temporary file
    names. From M3 on, every agent had a private `work/<TAG>/` directory.
  - Author M6 grepped the sandbox `titles.tsv` once instead of using the helpers.
  - Neither incident gave any access to system output or earlier evaluation sets.
- The original seed slices of the six lost assignments were not recorded. The replacement slices were
  declared in the successor plan, chosen to complement the surviving drafts.
- Verifiers in different rounds applied the same guideline with individual judgement, for example how
  strictly to read "question names the bridge". Every verdict and reason is preserved.
- Corpus V1 is dementia/neurology-heavy, with cardiology and hepatology.
- Relevance beyond the cited gold needs blind pooled judgment, done in L9R and recorded separately.
