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
check("single_value", parse("7") == 7)
print("ALL PASS")
