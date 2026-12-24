"""History importers (L9I): W4-W7, W7-S1, the S1 decision matrix, run records and the baseline.

Import, not reconstruction: every record is parsed from a tracked file pinned by path + sha256 +
git blob; every imported number is addressed by a JSON pointer into its pinned source and re-derives
from it; a row the parser cannot parse is REPORTED in the import manifest, never hand-typed.
"""
