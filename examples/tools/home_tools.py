"""Example tool module for the tool-call data factory (``forgeloop.generators.toolgen``).

A "tool module" you supply is just real (or faithful-mock) Python callables plus their schemas. This one
mirrors the smart-home / assistant tools from the Cactus Needle demo, chosen so their arguments are
MACHINE-CHECKABLE — enums (unit, action), typed scalars, and one fully computable tool whose RETURN value
grounds the strongest verification (and enables value-level hard negatives).

``build_tools()`` returns the :class:`~forgeloop.generators.toolgen.ToolSpec` list; ``SEEDS`` is a small
set of (query -> gold call) examples, each with an ``expected_return`` where the tool is deterministic so
the RETURN check applies. A real harvest would have >=120 seeds/tool (see Needle's overfitting note); this
is a runnable demonstration, not a training-sized corpus.
"""
from __future__ import annotations

from forgeloop.generators.toolgen import ToolCallSeed, ToolSpec


# --------------------------------------------------------------------------------------------
# The tools (plain Python callables — the executable oracles)
# --------------------------------------------------------------------------------------------
def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a temperature between units (from_unit/to_unit are one of C, F, K)."""
    to_celsius = {"C": lambda v: v, "F": lambda v: (v - 32) * 5 / 9, "K": lambda v: v - 273.15}
    from_celsius = {"C": lambda c: c, "F": lambda c: c * 9 / 5 + 32, "K": lambda c: c + 273.15}
    celsius = to_celsius[from_unit](value)
    return round(from_celsius[to_unit](celsius), 4)


def control_light(room: str, action: str) -> dict:
    """Turn a light on or off in a room (action is 'on' or 'off')."""
    return {"room": room, "action": action, "ok": True}


def set_timer(duration_minutes: int, label: str = "timer") -> dict:
    """Start a countdown timer for a number of minutes, with an optional label."""
    return {"label": label, "duration_minutes": duration_minutes, "started": True}


# --------------------------------------------------------------------------------------------
# Their schemas (enums + per-arg docs the signature can't express)
# --------------------------------------------------------------------------------------------
def build_tools() -> list[ToolSpec]:
    return [
        ToolSpec.from_function(
            convert_temperature,
            param_docs={
                "value": "The numeric temperature to convert.",
                "from_unit": "Source unit.",
                "to_unit": "Target unit.",
            },
            enums={"from_unit": ["C", "F", "K"], "to_unit": ["C", "F", "K"]},
        ),
        ToolSpec.from_function(
            control_light,
            param_docs={"room": "Room whose light to control.", "action": "Turn the light on or off."},
            enums={"action": ["on", "off"]},
        ),
        ToolSpec.from_function(
            set_timer,
            param_docs={"duration_minutes": "How many minutes to count down.",
                        "label": "Optional label for the timer."},
        ),
    ]


# --------------------------------------------------------------------------------------------
# Seeds (query -> gold call). expected_return pins the result where the tool is deterministic.
# --------------------------------------------------------------------------------------------
SEEDS: list[ToolCallSeed] = [
    ToolCallSeed("What's 100 degrees Celsius in Fahrenheit?",
                 "convert_temperature",
                 {"value": 100, "from_unit": "C", "to_unit": "F"}, expected_return=212.0),
    ToolCallSeed("Convert 32 F to Celsius.",
                 "convert_temperature",
                 {"value": 32, "from_unit": "F", "to_unit": "C"}, expected_return=0.0),
    ToolCallSeed("How many kelvin is 0 celsius?",
                 "convert_temperature",
                 {"value": 0, "from_unit": "C", "to_unit": "K"}, expected_return=273.15),
    ToolCallSeed("Turn off the lights in the living room, please.",
                 "control_light",
                 {"room": "living room", "action": "off"}),
    ToolCallSeed("Switch the kitchen light on.",
                 "control_light",
                 {"room": "kitchen", "action": "on"}),
    ToolCallSeed("Set a timer for 10 minutes.",
                 "set_timer",
                 {"duration_minutes": 10}),
    ToolCallSeed("Give me a 5 minute pasta timer.",
                 "set_timer",
                 {"duration_minutes": 5, "label": "pasta"}),
]
