"""Dependency-free check harness so the example runs on a bare Python install.
A real task would use `pytest -q` here instead."""
import sys

from parser import parse


def check(name, condition):
    if condition:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name}", file=sys.stderr)
        sys.exit(1)


check("parses_leading_int", parse("42,foo") == 42)
check("empty_returns_none", parse("") is None)
print("ALL PASS")
