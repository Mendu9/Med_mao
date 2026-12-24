"""Evaluation dashboard: a read-only, evidence-pinned view of the accepted Phase-2 evaluation record.

The dashboard never reads ``reports/`` at render time. ``scripts/dashboard_bundle.py build`` extracts every
value it shows from tracked records at one pinned commit (by JSON pointer, never typed by hand), records each
source's path and git blob, screens the result against the public data policy and writes the bundle under
``app/dashboard/data/``. The Streamlit page (``app/dashboard/dashboard_app.py``) renders only that bundle,
after checking it against its manifest.
"""
