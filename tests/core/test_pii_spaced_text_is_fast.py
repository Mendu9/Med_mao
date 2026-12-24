"""Spaced-out text must not stall the scrubber: 200 characters of `0` and spaces once took minutes.

The token separator could split one run of spaces many ways, and the address
grammar repeats it, so the work multiplied with every run. A pasted table is
enough to reach it, and the public search box passes through this code.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

SPACED = ["0" + " " * 50, "12 " + " " * 40 + "a", "12 High" + " " * 60, "1 ," + " " * 30, "Flat 1" + "\t" * 40]


@pytest.mark.parametrize("unit", SPACED)
def test_spaced_text_is_scrubbed_quickly(unit: str) -> None:
    """In a child process, because a stuck regex cannot be interrupted in this one."""
    code = f"from mao.core.pii_scrubber import scrub_pii; scrub_pii(({unit!r} * 200)[:2000])"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
