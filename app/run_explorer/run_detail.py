"""Run Explorer - run detail page. ``?run_id=run_...`` selects a run; otherwise pick one from the list."""
from __future__ import annotations

import streamlit as st

from app.run_explorer.render import load_runs, render_run_detail

st.title("Run detail")
include = st.checkbox("Include imported W4-W7S1 history", value=False)
runs, _ = load_runs(include)
by_id = {run.run_id: run for run in runs}
wanted = st.query_params.get("run_id")
if not by_id:
    st.info("No runs to show.")
else:
    ids = sorted(by_id)
    index = ids.index(wanted) if wanted in by_id else 0
    run_id = st.selectbox("Run", ids, index=index)
    render_run_detail(by_id[run_id])
