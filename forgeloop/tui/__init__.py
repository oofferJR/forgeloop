"""ForgeLoop's full-screen terminal UI — the face of the tool.

The package is layered deliberately, and this module re-exports only the bottom layer:

  * :mod:`forgeloop.tui.theme` — semantic colour roles, three-tier terminal capability detection,
    SGR emission, and :func:`~forgeloop.tui.theme.visible_len`, the single owner of "how many
    columns will this print". Nothing above this layer is allowed to write a hex value or to measure
    a string with ``len()``.
  * :mod:`forgeloop.tui.logo` — the block-letter FORGELOOP wordmark, its ASCII fallback for consoles
    on a legacy codepage, and the dim version string that tucks under the wordmark's right edge.
  * the screen and event layers above them, which compose those primitives.

Importing this package is cheap and side-effect-free: pure stdlib, no terminal is touched, no
console mode is changed, nothing is printed. Colour detection (and, on Windows, enabling
virtual-terminal processing) happens on the first *render*, not on import, so that a caller can set
``NO_COLOR`` / ``FORCE_COLOR`` or pass a ``--no-color`` flag and still be obeyed.

``main`` is resolved lazily through the module-level ``__getattr__`` below rather than imported at
the top, so that ``from forgeloop.tui import theme`` keeps working — and keeps costing nothing —
whether or not the application layer is present in the tree yet.
"""
from __future__ import annotations

from typing import Any

from forgeloop.tui import logo, theme
from forgeloop.tui.logo import WORDMARK
from forgeloop.tui.theme import (
    TOKYONIGHT,
    Color,
    ColorMode,
    Theme,
    style,
    visible_len,
)

__all__ = [
    "logo",
    "theme",
    "Color",
    "ColorMode",
    "Theme",
    "TOKYONIGHT",
    "WORDMARK",
    "style",
    "visible_len",
    "main",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute access for the application entry point.

    ``forgeloop.tui.main(argv)`` is the one function the CLI needs, and it lives in the application
    module. Resolving it here on first access (instead of importing it at module scope) keeps this
    package importable — and free — for anything that only wants the theme or the wordmark, and
    means the primitives layer has no import-time dependency on the layer above it.
    """
    if name == "main":
        from forgeloop.tui.app import main as _main  # noqa: PLC0415 — deliberate lazy import

        return _main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
