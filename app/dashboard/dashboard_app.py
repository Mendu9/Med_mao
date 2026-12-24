"""MAO evaluation dashboard, standalone development page. ``streamlit run app/dashboard/dashboard_app.py``

The release surface is the Evals tab of the Med MAO app (``app/streamlit_app.py``); both render the public
sections through :mod:`app.dashboard.ui`, which reads only the verified bundle in ``app/dashboard/data``. The
operator views here reuse the W9 Evaluation Lab and the W10 Run Explorer pages, and exist only when
``MAO_OPERATOR_API_KEY`` is configured and the key has been entered in the session (the same gate as
``app/streamlit_app.py``).
"""
from __future__ import annotations

import hmac
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402

from app.dashboard.ui import BANNER, DF, chart, load_model, md, render_view  # noqa: E402, F401

OPERATOR_KEY_ENV = "MAO_OPERATOR_API_KEY"
OPERATOR_VIEWS = ("Operator: Evaluation Lab (W9)", "Operator: Run Explorer (W10)")
MAX_KEY_ATTEMPTS = 5


def operator_unlocked() -> bool:
    configured = os.getenv(OPERATOR_KEY_ENV, "").strip()
    if not configured:
        return False
    if st.session_state.get("_operator_unlocked"):
        return True
    attempts = st.session_state.get("_operator_attempts", 0)
    if attempts >= MAX_KEY_ATTEMPTS:
        st.sidebar.caption("Operator key: too many attempts in this session.")
        return False
    presented = st.sidebar.text_input("Operator key", type="password", key="_dash_operator_key").strip()
    if not presented:
        return False
    if hmac.compare_digest(presented.encode("utf-8"), configured.encode("utf-8")):
        st.session_state["_operator_unlocked"] = True
        return True
    st.session_state["_operator_attempts"] = attempts + 1
    return False


def operator(view: str) -> None:
    """Reuse the W9 Lab view model and the W10 run list. Imported here only: a public tree may not carry them.
    (``app.evallab.lab_app`` is not imported: it renders its own page at import.)"""
    try:
        if view == OPERATOR_VIEWS[0]:
            from app.evallab.model import LabModel  # noqa: PLC0415 - operator-only import
            from mao.evallab.arenas.spec import SURFACE_VIEWS  # noqa: PLC0415

            for section in LabModel().view(st.selectbox("Lab view", SURFACE_VIEWS, key="_lab_view")):
                st.subheader(section.title)
                if section.note:
                    st.caption(section.note)
                if section.rows:
                    st.dataframe(section.rows, hide_index=True, **DF)
        else:
            from app.run_explorer.render import render_run_list  # noqa: PLC0415

            render_run_list()
    except ImportError as exc:
        st.error(f"Operator pages are not part of this deployment ({exc.name}).")


def main() -> None:
    st.set_page_config(page_title="MAO evaluation dashboard", layout="wide")
    st.title("MAO evaluation dashboard")
    st.caption(BANNER)
    model = load_model()
    if model is None:
        st.stop()
        return
    views = list(model.views())
    unlocked = operator_unlocked()
    if unlocked:
        views += list(OPERATOR_VIEWS)
    view = st.sidebar.radio("View", views, key="view")
    st.header(view)
    if view in OPERATOR_VIEWS:
        if unlocked:
            operator(view)
    else:
        render_view(model, view)


main()
