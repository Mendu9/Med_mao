"""No Streamlit call in app/ passes a string width the locked Streamlit rejects.

The lock pins Streamlit 1.40.0, where `st.dataframe(width=...)` takes an
integer. `width="stretch"` arrived in a later release, and on 1.40 it raises
"'str' object cannot be interpreted as an integer": the Evaluation Lab's every
view, the Run Explorer's tables and the operator page all crashed in the
lock-exact container L4 at 81122921 (A26), while the host's newer Streamlit
passed them. `app/dashboard/ui.py:_stretch` already picks `width="stretch"` or
`use_container_width=True` from the installed signature; every full-width call
goes through it.
"""
from __future__ import annotations

import ast
from pathlib import Path

import streamlit as st

from app.dashboard.ui import _stretch

APP = Path(__file__).resolve().parents[2] / "app"


def _is_column_config(call: ast.Call) -> bool:
    """`st.column_config.TextColumn(width="large")`: 1.40 accepts a named column width."""
    return "column_config" in ast.unparse(call.func)


def _string_widths() -> list[str]:
    found = []
    for path in sorted(APP.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or _is_column_config(node):
                continue
            for keyword in node.keywords:
                if keyword.arg in ("width", "height") and isinstance(keyword.value, ast.Constant) \
                        and isinstance(keyword.value.value, str):
                    found.append(f"{path.relative_to(APP.parent).as_posix()}:{node.lineno}")
    return found


def test_no_call_passes_a_string_width_literally() -> None:
    assert _string_widths() == []


def test_the_helper_gives_a_keyword_the_installed_streamlit_accepts() -> None:
    keyword = _stretch(st.dataframe)
    assert keyword in ({"width": "stretch"}, {"use_container_width": True})
