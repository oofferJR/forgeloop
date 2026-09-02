"""Generate ``apps/desktop/src/styles/tokens.css`` from ``forgeloop.tui.theme``.

**Why this file exists.** The desktop app and the terminal UI are meant to look like siblings, and
the only way two programs written in two languages stay the same colour is if one of them is the
owner and the other is downstream. :mod:`forgeloop.tui.theme` is the owner. This script imports it —
it does not read it as text for the colour values, does not re-type the hex, and does not keep a
copy — and writes the CSS custom properties the stylesheets consume. Re-running it after a palette
change is the entire migration path. This repo has been bitten four separate times by a constant
that was correct in two places until it wasn't; a second hand-maintained palette would be the fifth.

**The generated file is committed.** That is deliberate and it is not a contradiction of the above.
The app must start on a machine with no Python interpreter, no checkout of ``forgeloop/``, and no
build step — Tauri serves ``src/`` as static files and a missing ``tokens.css`` is an unstyled
window. So the artifact ships, and ``tests/test_desktop_theme.py`` asserts that the committed bytes
are exactly what this script produces today. Editing ``tokens.css`` by hand therefore fails the
Python suite, which is the property that makes "generated" true rather than aspirational.

**Provenance is carried across, not re-asserted.** ``theme.py``'s palette comment is a table:
eight roles whose values are the published tokyonight "night" values, and one — ``selection`` —
that is explicitly a chosen-by-eye prior. That distinction matters to anyone who later wants to
check our colours against upstream, so it must survive the trip into CSS. Rather than hardcoding
"the published ones are these eight" here (which would be a *second* copy of a fact, i.e. exactly
the failure this script exists to prevent), :func:`parse_provenance` reads the comment block out of
``theme.py``'s source and **checks it against the live dataclass**. If somebody changes a hex value
and forgets the comment, or documents a role that no longer exists, generation fails loudly with a
diff instead of emitting a plausible-looking lie. The comment block is thereby promoted from prose
to a checked assertion, which is the only kind of comment that stays true.

**What is NOT generated here.** Only the palette and the two things that are pure restatements of it
(an ``r g b`` triple per colour, so a stylesheet can write ``rgb(var(--fl-rgb-accent) / .12)`` for a
tint without inventing a tenth hex value; and the role aliases ``prompt``/``cursor`` that
``theme.py`` itself defines as assignments). Surfaces, hovers, spacing, type scale and radii are
*design* decisions, not palette data, and they live in ``layout.css`` where they are derived from
these tokens with ``color-mix()`` — visible, reviewable, and adding no new colour literals.

**Honest limits.**

* One palette, dark. ``theme.py`` carries the tokyonight *night* variant and nothing else, so there
  is no light variant to generate. The app does not pretend otherwise: it declares
  ``color-scheme: dark`` and ignores ``prefers-color-scheme`` rather than shipping a light mode
  built from numbers nobody chose. Generating one here by inverting lightness would be inventing
  data, which is the one thing this file is for not doing.
* The parse is a regex over a comment block whose shape is fixed by the ``_PROVENANCE_RE`` below. It
  is not a Python parser. If someone reformats that comment into a different shape the script fails
  (loudly, with the roles it could not account for) rather than silently mislabelling anything — the
  failure mode was chosen on purpose, because a wrong provenance label is worse than no file.

Usage::

    python apps/desktop/tools/gen_theme.py            # write src/styles/tokens.css
    python apps/desktop/tools/gen_theme.py --check    # exit 1 if the committed file is stale
    python apps/desktop/tools/gen_theme.py --stdout   # print, write nothing
"""
from __future__ import annotations

import argparse
import inspect
import re
import sys
from pathlib import Path
from typing import Dict, Mapping, NamedTuple, Tuple

# The desktop app lives at apps/desktop/; the Python package is three levels up from this file
# (apps/desktop/tools/gen_theme.py -> apps/desktop/tools -> apps/desktop -> apps -> repo root).
# Inserting the repo root on sys.path is what lets this run from a bare checkout without an install,
# which is the state a contributor is in the first time they touch the palette.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forgeloop.tui import theme as tui_theme  # noqa: E402  (path shim above must run first)

#: Where the generated stylesheet goes. Relative to this file, so the script is runnable from any
#: working directory — a generator whose output location depends on ``os.getcwd()`` will eventually
#: write into somebody's home directory.
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "src" / "styles" / "tokens.css"

#: Prefix for every custom property. Short, namespaced, and not a word anyone would collide with.
PREFIX = "fl"

#: One line of ``theme.py``'s palette comment: ``#     background  #1a1b26   (bg)``. The trailing
#: parenthesised name is upstream tokyonight's own name for the colour, which is the thing a reader
#: checking us against folke/tokyonight.nvim actually needs.
_PROVENANCE_RE = re.compile(
    r"^#\s{2,}(?P<role>[a-z_]+)\s{2,}(?P<hex>#[0-9a-fA-F]{6})\s{2,}\((?P<upstream>[a-z_]+)\)\s*$"
)


class Provenance(NamedTuple):
    """Where one role's colour came from.

    ``published`` roles are values printed in the tokyonight "night" palette, and ``upstream`` is
    the name that palette gives them. Everything else is a prior somebody chose, and ``upstream`` is
    empty. ``alias_of`` is set for a role that introduces no new number at all — it is another
    role's value under a second name — which is how ``theme.py`` defines ``prompt`` and ``cursor``.
    """

    published: bool
    upstream: str = ""
    alias_of: str = ""


def parse_provenance(source: str, roles: Mapping[str, "tui_theme.Color"]) -> Dict[str, Provenance]:
    """Classify every role in ``roles`` using the palette comment in ``source``.

    Raises :class:`ValueError` if the comment and the code disagree, which is the whole point:

    * a documented role that the dataclass no longer has (the comment outlived the code);
    * a documented hex that does not equal the role's actual value (someone edited one of the two);
    * a role that is neither documented nor an exact duplicate of a documented one (a new colour
      arrived with no provenance at all, and we refuse to guess whether it is canonical).

    Aliases are detected by *value*, not by a list: a role with no comment entry whose hex equals a
    published role's hex is that role under another name. That is exactly how ``theme.py`` describes
    ``prompt`` (= accent) and ``cursor`` (= foreground), and detecting it rather than declaring it
    means the day someone gives ``prompt`` its own hex, it stops being labelled an alias by itself.
    """
    documented: Dict[str, str] = {}
    upstream_names: Dict[str, str] = {}
    for line in source.splitlines():
        m = _PROVENANCE_RE.match(line)
        if m:
            role = m.group("role")
            documented[role] = m.group("hex").lower()
            upstream_names[role] = m.group("upstream")

    if not documented:
        raise ValueError(
            "gen_theme: found no palette provenance comment in forgeloop/tui/theme.py. The comment "
            "block above TOKYONIGHT is load-bearing (it is what tells a reader which values are "
            "upstream's and which are ours); refusing to emit tokens.css without it."
        )

    stale = sorted(set(documented) - set(roles))
    if stale:
        raise ValueError(
            f"gen_theme: theme.py's palette comment documents role(s) {stale} that the Theme "
            f"dataclass no longer has. The comment has outlived the code; fix theme.py."
        )

    mismatched = [
        f"{role}: comment says {documented[role]}, code says {roles[role].hex}"
        for role in sorted(documented)
        if documented[role] != roles[role].hex
    ]
    if mismatched:
        raise ValueError(
            "gen_theme: theme.py's palette comment disagrees with theme.py's values — "
            + "; ".join(mismatched)
            + ". One of the two was edited without the other; a generated stylesheet must not "
              "guess which."
        )

    by_hex = {documented[role]: role for role in documented}
    out: Dict[str, Provenance] = {}
    undocumented: list[str] = []
    for role, colour in roles.items():
        if role in documented:
            out[role] = Provenance(published=True, upstream=upstream_names[role])
            continue
        alias = by_hex.get(colour.hex)
        if alias is not None:
            out[role] = Provenance(published=True, upstream=upstream_names[alias], alias_of=alias)
            continue
        undocumented.append(role)
        out[role] = Provenance(published=False)

    # An undocumented role is allowed — `selection` is one, on purpose — but only because theme.py's
    # comment says so in prose. What is NOT allowed is silence: if the count of undocumented roles
    # grows, someone added a colour without saying where it came from, and the generator should not
    # be the component that decides it is fine.
    if len(undocumented) > 1:
        raise ValueError(
            f"gen_theme: roles {sorted(undocumented)} have no provenance in theme.py's palette "
            f"comment and are not aliases of a documented value. Every colour the fleet shows has "
            f"to be attributable; document them (published value, or a stated prior) and re-run."
        )
    return out


def _line(role: str, colour: "tui_theme.Color", prov: Provenance) -> str:
    """One ``--fl-<role>`` declaration with its provenance as a trailing comment."""
    if prov.alias_of:
        note = f"tokyonight {prov.upstream}, same value as --{PREFIX}-{prov.alias_of}"
    elif prov.published:
        note = f"tokyonight {prov.upstream}"
    else:
        note = "PRIOR: chosen by eye, not a published tokyonight value"
    return f"  --{PREFIX}-{role.replace('_', '-')}: {colour.hex}; /* {note} */"


def render(theme: "tui_theme.Theme" = tui_theme.TOKYONIGHT) -> str:
    """The full text of ``tokens.css`` for ``theme``. Pure: no I/O, so it can be diffed in a test.

    Emits three blocks, in this order and for these reasons:

    1. ``--fl-<role>`` — the hex, one per semantic role, in dataclass field order so the file reads
       in the same order as ``theme.py`` and a diff between the two is followable by eye.
    2. ``--fl-rgb-<role>`` — the same colour as space-separated channels. Not a second palette: it
       is the same numbers in the form CSS needs for ``rgb(var(--fl-rgb-accent) / .12)``, which is
       how every tint and every focus glow in the app is built. Without it, a stylesheet that wants
       a 12%-opacity accent has to write a tenth hex value, and that value is a fork.
    3. ``--fl-theme-name`` — the theme's own name, so a screen (or a bug report) can say which
       palette is on screen without a literal.
    """
    roles = theme.roles()
    prov = parse_provenance(inspect.getsource(tui_theme), roles)

    published = sum(1 for p in prov.values() if p.published and not p.alias_of)
    aliased = sum(1 for p in prov.values() if p.alias_of)
    priors = sum(1 for p in prov.values() if not p.published)

    head = f"""/* GENERATED FILE — DO NOT EDIT BY HAND.
 *
 * Written by apps/desktop/tools/gen_theme.py from forgeloop/tui/theme.py's `{theme.name.upper()}`
 * theme, which is the single owner of ForgeLoop's palette. The terminal UI and this window are the
 * same colours because one of them is downstream of the other, not because two files agree today.
 *
 * To change a colour: edit forgeloop/tui/theme.py, then run
 *
 *     python apps/desktop/tools/gen_theme.py
 *
 * tests/test_desktop_theme.py asserts this file still matches the generator, so a hand edit here
 * fails the Python suite rather than quietly forking the palette.
 *
 * {published} of these are published tokyonight "night" values and {aliased} are role assignments of
 * those same values under a second name; {priors} is a stated prior, chosen by eye. Each line says
 * which it is. That distinction is not decoration — anyone checking ForgeLoop against upstream
 * tokyonight needs to know which values they should expect to find there.
 *
 * ONE PALETTE, DARK. theme.py carries the "night" variant and no other, so there is nothing to
 * generate a light variant from. The app declares `color-scheme: dark` and does not react to
 * `prefers-color-scheme`; see the note in layout.css. A light mode built by inverting these
 * numbers would be a palette nobody designed, which is worse than not having one.
 *
 * Palette + the same values as `r g b` channel triples for alpha compositing. Everything else the
 * UI needs — surfaces, hovers, borders-on-hover — is DERIVED from these in layout.css with
 * color-mix(), so there is exactly one place where a colour literal exists, and it is upstream.
 */
:root {{
  --{PREFIX}-theme-name: "{theme.name}";

"""
    body = "\n".join(_line(role, colour, prov[role]) for role, colour in roles.items())
    rgb = "\n".join(
        f"  --{PREFIX}-rgb-{role.replace('_', '-')}: {c.r} {c.g} {c.b};"
        for role, c in roles.items()
    )
    return head + body + "\n\n  /* Same colours, channel-separated, for rgb(... / alpha). */\n" \
        + rgb + "\n}\n"


def write(path: Path = OUTPUT_PATH) -> Tuple[Path, bool]:
    """Write the generated CSS to ``path``. Returns ``(path, changed)``.

    Skips the write when the bytes are already identical, so re-running the generator does not
    churn a file's mtime and make a build system think something happened.
    """
    text = render()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return path, False
    path.write_text(text, encoding="utf-8", newline="\n")
    return path, True


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        prog="gen_theme.py",
        description="Generate the desktop app's CSS palette from forgeloop/tui/theme.py.",
    )
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the committed tokens.css is not what the generator produces")
    ap.add_argument("--stdout", action="store_true", help="print the CSS and write nothing")
    args = ap.parse_args(argv)

    try:
        text = render()
    except ValueError as exc:  # provenance disagreement — the message is the whole point
        print(str(exc), file=sys.stderr)
        return 2

    if args.stdout:
        sys.stdout.write(text)
        return 0

    if args.check:
        if not OUTPUT_PATH.exists():
            print(f"{OUTPUT_PATH} is missing; run: python {Path(__file__).name}", file=sys.stderr)
            return 1
        if OUTPUT_PATH.read_text(encoding="utf-8") != text:
            print(f"{OUTPUT_PATH} is stale; run: python {Path(__file__).name}", file=sys.stderr)
            return 1
        print(f"{OUTPUT_PATH} is up to date.")
        return 0

    path, changed = write()
    print(f"{'wrote' if changed else 'unchanged'} {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main() in tests
    raise SystemExit(main())
