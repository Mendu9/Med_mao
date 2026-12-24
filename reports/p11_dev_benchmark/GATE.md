# The population gate on the dev benchmark (owner rulings on the eighth run, 2026-12-18, point 2)

The gate was tuned on the stored dev benchmark only, with no new searches. The scores are the chosen setting's own (40/192/fp32, `new.json`), and the floors are unchanged at 1.5 / 12.0. Reproduce with `python -m scripts.p11_dev_tuning gate 1.5 12.0`.

## The rule

The code is `mao/public_search/populations.py`. Its data are the concept vocabulary and `mao/data/population_gate.json`.

- **Named.** Each condition or population phrase of the question (a recognised concept) must be named, with its synonyms, in the shown title or conclusions. A study with no labelled conclusion is read on its title and the abstract it is shown with.
- **Subtypes.** A subtype must be named itself: the gate file's subtypes, and every concept in a conflict group. Other concepts are also met by a study of a broader group, which includes the group asked; for example, "after stroke or TIA" meets an ischaemic-stroke question.
- **Conflicts.** A study naming a conflicting subtype is dropped. The conflict groups are:
  - reduced, mildly reduced, preserved or normal ejection fraction;
  - episodic and chronic migraine;
  - atrial fibrillation, atrial flutter and VTE;
  - minor and large-vessel stroke.
- **Not gated.** An unrecognised phrase does not gate. Phrases joined by "or" in the question form one group.
- **Passages.** Library passages are gated on their own text, which is all that is shown of them.
- **Negation (review HIGH-1).** A phrase just after "non", "pre", "not (on)", "without", "no (history of)" or "excluding" does not name its group, so "non-dialysis" cannot meet a dialysis question. "With or without" names both. A question that negates a group ("no history of stroke") drops studies naming that group.
- **Siblings (review HIGH-2).** A study naming a sibling subtype without the one asked is dropped: ischaemic stroke against intracerebral or subarachnoid haemorrhage, and type 2 against type 1 diabetes. Named beside it, for example as an outcome, it is kept. Bipolar disorder conflicts with depression, and a phrase inside a conflicting concept's phrase does not name its concept ("bipolar depression").

## Result, side by side

| Measure | Current (no gate) | With the gate |
| --- | --- | --- |
| Shown-study precision | 85.0% (261/307) [80.6, 88.6] | 86.6% (240/277) [82.1, 90.2] |
| Questions with a bearing study | 92/110 [75.6, 89.4] | 87/110 [70.5, 85.6] |
| Landmarks | 18/22 | 18/22 |
| Clause 5 flags | 10 (at least 9 real) | **0** |
| Doses, wrong medicine | 0, 0 | 0, 0 |
| Unlabelled pairs | 0 | 0 (3 newly shown pairs labelled blind, `labeller_v3_W01.json`: all bear, none clause 5) |

The dose count reads the stored text as the fixed masker shows it (ruling 1: a range with a hidden part is hidden whole).

## Variants tried (same floors; measured before the review fixes)

| Variant | Precision | Questions | Landmarks | Clause 5 |
| --- | --- | --- | --- | --- |
| As built (subtypes exact, broader groups otherwise) | 87.0% | 88 | 18 | 0 |
| Literal (only the concept itself, never a broader one) | 86.6% | 84 | 18 | 0 |
| Relaxed (a broader group meets a subtype too) | 86.6% | 88 | 18 | 1 (STRIVE, episodic migraine, returns) |

The floors were also searched with the gate on, from −3 to 6 low and 0 to 14 high. None gave more than 88 questions at 0 clause-5 flags.

## The questions lost

Before the review fixes, five questions lost every bearing study.

- **Correctly dropped.** The study was in a different group:
  - run 5 E09: falls in community-dwelling older people, for a stroke question;
  - run 7 E08: Alzheimer's disease, for a high-blood-pressure question.
- **Lost to strictness.** The population or outcome named is not in the shown text:
  - run 6 E05: older adults;
  - run 6 E07: elderly people with AF; the ENGAGE studies are in all ages;
  - run 6 E12: strokes; the CPAP trial's text says "cardiovascular events".

One question is answered that was not before. The review fixes cost one more: K02's only bearing study (SPARCL, "after stroke or TIA") reports haemorrhagic strokes and does not name an ischaemic one, so the sibling rule drops it.

The HFrEF question (run 1 E02) now shows nothing. Before, it showed four clause-5 studies. Its HFrEF trials (CIBIS-II, COPERNICUS) are titled "heart failure" only, and reduced ejection fraction must be named.
