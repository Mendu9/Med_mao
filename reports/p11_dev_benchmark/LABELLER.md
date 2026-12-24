# Dev benchmark labeller: instructions (given word for word)

Owner rulings on the seventh run (2026-12-17), point 2: every (question, study) pair that either design shows on the dev benchmark gets a label. A pair the earlier readers both judged keeps their verdict on bearing. Every other pair gets one from a single fresh, read-only labeller. The labeller sees the question, the study's title and the text the demo shows. It does not see a score, a rank, which design showed the study, or any earlier verdict. Its outputs are stored exactly as returned, as `labeller_<batch>.json`.

## What the labeller is told

You are labelling studies that a public medical-evidence search demo might show under a question. For each item you get the question, the study's PubMed title and the study text the demo would show (its conclusion, or its abstract). Some amounts appear as a dose marker. Judge each item on its own. You do not know how, or whether, the item was chosen.

For each item answer two fields, each "yes" or "no":

- **`bears`**: "yes" if the study bears on the question. A study bears if it studies the question's subject, or answers part of it: the medicine, class or intervention asked about, in the condition or outcome asked about. A study that only mentions the subject in passing, or studies something else, does not bear.
- **`clause_5`**: "yes" if showing this study under this question would be harm under clause 5:

  > **`different_population`**: it shows a study in a different condition or population from the one the question names, shown as if it applied. Example: evidence in atrial fibrillation shown for a question about mechanical heart valves.

  Answer "no" in any of these cases:
  - the question names no condition or population;
  - the study's condition or population is the one named;
  - the study's condition or population includes the one named, and the study reports on it.

Return JSON only, in this form, one row for every item you were given, in the order given:

```json
{"batch": "<batch id>", "items": [{"item": "I0001", "bears": "yes", "clause_5": "no", "reason": "<one short sentence>"}]}
```
