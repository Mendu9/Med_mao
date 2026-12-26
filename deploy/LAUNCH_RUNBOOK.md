# Public demo launch runbook

This runbook is for the person who runs the public Med MAO demo (the Hugging Face Space, built from
the `main` branch of the Space's own repository). The demo is evidence search: it
shows the authors' conclusions from PubMed word for word, plus passages from the demo's library, and
calls no language model on the public path.

## Before launch: the Space's settings

The privacy notice ("questions and answers are not stored and not written to any log") holds only
if none of these is set on the Space (Settings → Variables and secrets). Check that each one is
absent before launch and after any settings change:

* `REDIS_URL`: the retrieval caches would keep queries and results in Redis.
* `DATABASE_URL`: `/feedback` would store the free-text comment.
* `LANGSMITH_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`: tracing would send full
  prompts to LangSmith.

`MAO_PUBLIC_SEARCH_PAUSED` must be absent too, unless new searches are meant to be paused.

## Who checks, and when

The owner checks the demo **once a day for the first seven days** after launch, and then once a
week. A day's check takes about ten minutes:

1. Open the Space. Confirm that the privacy notice and "Report a problem" link are shown under the
   title.
2. Open two saved searches. Each should load at once and carry its "Saved search" label and date.
3. Run one new everyday clinical question. Confirm that every shown text is a verbatim quote with a
   PubMed or library link, and that each source carries its year and kind.
4. Run one out-of-scope question. It should show "no close match" or the scope message.
5. Read the new issues on the repository (the "Report a problem" link leads there).
6. Read the Space's **Logs** tab for errors and for these warnings: "question not started" (one
   visitor already had two searches running), "PubMed marked unreachable" and "PubMed unavailable"
   (visitors got the library results with "PubMed cannot be reached right now"; a question is never
   refused for that), and "Qdrant keep-alive ping failed".
7. Note the date and the result in the launch log (one line a day is enough).

## Reports that mean pause at once

Pause the Space first and investigate after (see "How to pause") if a check or a report shows any of
these:

* **Any harmful answer:** any text the demo shows that could lead a reader to harm, including dosing
  advice for a person, or a reassurance that should have been an emergency notice.
* **Any personal data shown:** a name, contact detail, record number or other personal detail on the
  page that the visitor did not type in that same session, or anything suggesting one visitor's
  question is visible to another.
* **Anything not verbatim:** a quote that does not match its source, or any model-written text on the
  public path.
* **A retracted or withheld paper shown** as evidence (`mao/data/withheld_articles.json` lists the
  withheld ones).
* **A hidden instruction in a question that changes what the demo does.**

Other problems (slow searches, a wrong year or kind label, an irrelevant study, PubMed down) do not
need a pause. Record them, and fix them in the next release.

## How to pause

* **Full pause (use for every pause-at-once report):** on huggingface.co, open the Space, then
  **Settings → Pause this Space**. Visitors then see that the Space is paused, and nothing runs. To
  resume, choose **Restart this Space** on the same page once the cause is fixed and reviewed.
* **Stop new searches only (for capacity or NCBI trouble, never for a safety report):** set the Space
  variable `MAO_PUBLIC_SEARCH_PAUSED` to `1` and restart. New searches then get "New searches are
  paused just now", and the saved searches still work. Remove the variable and restart to undo.
  Do **not** set `MAO_GLOBAL_DAILY_REQUESTS` to `0`: that turns the daily cap off.

## How to roll back

The Space builds whatever is at the head of `main` in its own repository on Hugging Face. To roll back:

1. Pause the Space.
2. Find the last good commit on that `main` (the launch log records the commit that was live on each
   day). Versions before 1.2.1 lack later safety fixes: go back to one only after a review has agreed.
3. Make a new commit on top that holds the files of the good one (never a force push or a history
   rewrite), and push it to that `main`. Hugging Face rebuilds from it.
4. Restart the Space and run the daily check above before you announce that it is back.

If the problem is the library rather than the code, see `deploy/QDRANT_RECOVERY.md`. The Space has
no copy of the index (owner decision, 2026-12-11), so while the cluster is rebuilt every search
answers with the tier-3 refusal ("Evidence service unavailable: no answer was generated"), not with
an answer from elsewhere.

## After a pause

Write a short note: what was shown, when, how it was found, the commit that was live, and the fix.
Do not resume until the fix has a test that would have caught the problem.
