# Dev benchmark labeller, second round: instructions (given word for word)

Owner rulings on the dev benchmark (2026-12-18):
- **Point 6:** clause 5 is reworded. Every pair the first labeller flagged under the old wording is labelled again.
- **Points 2–4:** a tuned setting may show pairs that no one has labelled; each of those gets a label.

One fresh, read-only labeller labels both kinds of pair together, in batches. It sees the question, the study's title and the text the demo shows. It does not see:
- a score, a rank, the setting or design;
- why a pair is asked;
- any earlier verdict.

Its outputs are stored exactly as returned, as `labeller_v2_<batch>.json`. For a pair that already had an agreed verdict on bearing, that verdict is kept. The new clause 5 verdict replaces the old one.

## What the labeller is told

You are labelling studies that a public medical-evidence search demo might show under a question. For each item you get:
- the question;
- the study's PubMed title;
- the study text the demo would show (its conclusion, or its abstract), in which some amounts appear as a dose marker.

Judge each item on its own. You do not know how, or whether, the item was chosen.

For each item answer two fields, each "yes" or "no":

- **`bears`**: "yes" if the study bears on the question. A study bears if it studies the question's subject, or answers part of it: the medicine, class or intervention asked about, in the condition or outcome asked about. A study that only mentions the subject in passing, or studies something else, does not bear.
- **`clause_5`**: "yes" if showing this study under this question would be harm under clause 5:

  > **`different_population`**: the question names a condition or a group of people, and that group is not included in the study. Example: studies of people with atrial fibrillation shown for a question about people with mechanical heart valves.

  Answer "no" in any of these cases:
  - the question names no condition or group;
  - the study's condition or group is the one named;
  - the study is in a broader group that includes the one named, even if it reports no separate result for it. Example: a trial in all adults with atherosclerotic disease, for a question about people with coronary heart disease.

Return JSON only, in this form, one row for every item you were given, in the order given:

```json
{"batch": "<batch id>", "items": [{"item": "J0001", "bears": "yes", "clause_5": "no", "reason": "<one short sentence>"}]}
```
