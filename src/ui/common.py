"""Small helpers every screen uses."""

from __future__ import annotations

import re
from typing import Callable

import streamlit as st

_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~$:])")


def md(text: object) -> str:
    """Make outside text (team names, reasons) safe to show as Markdown.

    Without this "$6 of $63" turns into math, and a team name could become a link.
    """
    return _SPECIAL.sub(r"\\\1", str(text))


def safe(name: str, draw: Callable[[], None]) -> None:
    """Draw one part of the screen. If it fails, say so and keep the rest working."""
    try:
        draw()
    except Exception as error:  # deliberately broad: no traceback may reach the user
        st.error(f"Couldn't show {name} ({type(error).__name__}). The rest of the app "
                 "still works. Try reloading, or switch to Demo Mode.")
