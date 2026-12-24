# Blind edge judging

Each item names two entities (with their ontology labels), a candidate relation label, and ONE sentence from a
biomedical article. Judge ONLY from the sentence text. For each item write one JSON line to verdicts.jsonl:

{"edge_id": "...", "verdict": "supported" | "entity_error" | "unrelated", "relation_label_correct": true|false|null, "reason": "..."}

- entity_error: either entity (as its label names it) is not what the sentence actually refers to - e.g. an
  abbreviation or word matched to the wrong concept, a word used in another sense, or a concept the sentence
  does not mention at all.
- unrelated: both entities are correctly identified, but the sentence does not state a relationship between
  THEM (e.g. they merely appear in the same list or in different clauses about other things).
- supported: both entities are correctly identified AND the sentence states a relationship between them.
  Then set relation_label_correct to whether the relation label (treats / inhibits / increases_risk /
  reduces_risk / contraindicated / associated_with / biomarker_of, possibly several joined by '+') describes
  that relationship; otherwise null.

Judge strictly from the sentence; no outside knowledge beyond knowing what words mean.
