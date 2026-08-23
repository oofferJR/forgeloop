"""The assistant tool surface — the only actions a language model may take on the user's behalf.

Batch 13 lets a beginner *talk* to ForgeLoop instead of memorizing ``forgeloop fleet`` subcommands.
That means a language model is in the loop, and a model in the loop is an untrusted party sitting
between the user and their filesystem, their network connection and their GPU. This package is the
airlock. :mod:`forgeloop.fleet.assistant.tools` defines a small, closed, typed set of actions; every
argument is validated before it reaches a fleet function; and everything that costs the user
something is structurally incapable of happening without a human saying yes.

Importing this package is cheap and side-effect free: it pulls in
:mod:`forgeloop.fleet.assistant.tools`, which imports the fleet's pure contract modules and defers
every module that touches the world (:mod:`forgeloop.fleet.hardware`,
:mod:`forgeloop.fleet.session`, :mod:`forgeloop.fleet.runtimes`) to the moment a handler actually
runs. Nothing here detects hardware, opens a socket, spawns a process or reads a model file at
import time.

There is deliberately **no conversation loop in this package**. Prompting, turn management and the
human confirmation prompt itself belong to the surface that owns the terminal; this package owns the
question "may that surface do this, with these arguments, right now?" and nothing else. Keeping the
two apart is what lets the whole security boundary be tested without a model, a network or a GPU.

See :mod:`forgeloop.fleet.assistant.tools` for the full design, including why there is no shell
tool, no file-read tool and no arbitrary-path write.
"""
from __future__ import annotations

from forgeloop.fleet.assistant.tools import (
    CHANGES_SYSTEM,
    CONSEQUENCES,
    DIALECTS,
    READ_ONLY,
    SPENDS_DISK,
    SPENDS_NETWORK,
    TOOLS,
    ConfirmationRequired,
    Deps,
    Param,
    SurfaceState,
    Tool,
    ToolError,
    invoke,
    render_fleet_config,
    render_schemas,
    rough_fit,
    tier_words,
    tool,
    tool_names,
)

__all__ = [
    "CHANGES_SYSTEM",
    "CONSEQUENCES",
    "DIALECTS",
    "READ_ONLY",
    "SPENDS_DISK",
    "SPENDS_NETWORK",
    "TOOLS",
    "ConfirmationRequired",
    "Deps",
    "Param",
    "SurfaceState",
    "Tool",
    "ToolError",
    "invoke",
    "render_fleet_config",
    "render_schemas",
    "rough_fit",
    "tier_words",
    "tool",
    "tool_names",
]
