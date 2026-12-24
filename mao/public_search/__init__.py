"""P04J (owner, 2026-12-13, Tier A): the public demo is evidence search, not an answer.

On the public demo (`mao.safety.public_notice.on_public_space`) both chat routes skip the graph. After the emergency
check, a question is searched in PubMed (systematic reviews, meta-analyses, randomised trials and practice guidelines
only) and in the reviewed library, and what is shown is fixed text from code, the studies' own conclusions verbatim,
library passages verbatim, and links. No model is called anywhere on this path.

`pubmed` is the NCBI client, `library` the library section, `display` the fixed text and layout, `respond` the one
entry both routes call. Off the public demo nothing here runs.
"""
