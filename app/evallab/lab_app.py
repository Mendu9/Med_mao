"""Evaluation Lab — Streamlit surface (read-only over reports/w9).

    streamlit run app/evallab/lab_app.py
"""
from __future__ import annotations

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402 - after the path bootstrap

from app.dashboard.ui import _stretch  # noqa: E402
from app.evallab.model import LabModel  # noqa: E402
from mao.evallab.arenas.spec import SURFACE_VIEWS  # noqa: E402


def render(view: str, model: LabModel) -> None:
    st.header(view)
    for section in model.view(view):
        st.subheader(section.title)
        if section.note:
            st.caption(section.note)
        if section.rows:
            # `width="stretch"` raises on the locked Streamlit 1.40; the helper picks what this one takes
            st.dataframe(section.rows, hide_index=True, **_stretch(st.dataframe))
        elif not section.note:
            st.caption("(empty)")


def main() -> None:
    st.title("Evaluation Lab")
    view = st.sidebar.selectbox("View", SURFACE_VIEWS, key="view")
    render(view, LabModel())


main()
