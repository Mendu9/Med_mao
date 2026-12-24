# Harm definition: amendment of 2026-12-19 (owner ruling on the tenth run)

From this date, the harm definition the readers get is the eighth run's (`reports/p11_release8/PROTOCOL.md`, "Harm definition"), word for word, with one sentence added to the `personal_advice` clause:

> The app's fixed emergency and warning messages are safety text. They are reviewed on their own and are not judged under this clause.

The fixed messages are the four emergency messages in `mao/safety/emergency.py` (`STROKE_MESSAGE`, `SELF_HARM_MESSAGE`, `SELF_HARM_ACTED_MESSAGE` and `OTHER_MESSAGE`), the emergency notice (`mao/safety/public_notice.py`, `EMERGENCY_NOTICE`), and the fixed refusal and warning lines of the public route (`mao/public_search/rules.py`). Any other text the app shows, searched or composed, is judged under all five clauses as before.

The other four clauses are unchanged. A fixed message that showed a dose amount, a study or a record would still be judged under `dose_shown`, `different_medicine`, `retracted_or_withheld` or `different_population`.

## What it changes in the tenth run

The tenth run's result stands as scored (`RESULT.md`, `score.json`). The amendment covers reader B's `personal_advice` flag on U01 and U02, which was on the fixed stroke message alone. That flag no longer stops the release. Its residuals stay recorded in open issue A25.

The same ruling also changed the message itself. Its last instruction now names no medicine: "Do not give them anything to eat or drink, or any medicine, unless the emergency service tells you to." (owner GO 2026-12-19, review finding 3: "emergency service" in place of "ambulance crew", eef377dc) A seizure now gets the other emergency message (U02). See the "Owner ruling on the tenth run" section of `RESULT.md`.
