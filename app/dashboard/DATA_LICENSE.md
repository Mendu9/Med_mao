# Evaluation evidence summaries: CC BY 4.0

`app/dashboard/data/evidence.json` and `app/dashboard/data/MANIFEST.json` are licensed under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

Attribution: "MAO evaluation evidence summaries, Mendu9 (2026)", with a link to the source repository.

The licence covers the project's own work in these files: the numbers, intervals, verdicts, decisions, labels
and wording that summarise the project's own evaluations, and the provenance pins (paths, commits, blob ids).

It does not cover, and grants no rights in:

* third-party models, datasets, ontologies, benchmarks or articles, which the files name or reference only;
* any PubMed Central article text. The files are screened at build time against the text that the Phase-2
  publication withheld: no eight-word run of it may appear (`app/dashboard/build.py`, recorded in
  `MANIFEST.json` under `screen`).
