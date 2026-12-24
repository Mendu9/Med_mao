"""Evaluation Lab v1 (P2-14; MAO-P2-W9D3): the evaluation and promotion substrate.

Off the request path: nothing under ``mao/`` outside this package imports it (tested). It reuses
``mao.eval`` (metrics, paired bootstrap, BETTER/WORSE/INCONCLUSIVE) and never changes the promoted
retrieval package, its alias or the sufficiency policy - it records evidence and PROPOSES.

Modules: identity (IDENT-1), canonical (digests, source pins), datasets (versioning), registry
(BenchmarkRegistry), metrics (metric registry), compare (paired comparison), pareto, experiment
(EXP-1), promotion (proposal records), history (regression history), runs (private RE-1 writer),
runner, store (the Lab store under reports/w9/lab), importers (W4-W7S1 history), arenas.
"""
