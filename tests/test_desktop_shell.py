"""Structural invariants of the desktop app's frontend shell.

There is no bundler here and no JavaScript test runner in this repo's normal suite, which is a
deliberate trade — a static frontend removes a whole class of toolchain fragility — but it means the
mistakes a build step would have caught have to be caught somewhere else. These are the three that
would actually happen, each checked by reading the files as text:

1. **A sidebar link pointing at a route that does not exist**, or a route with no link. The nav is
   static markup in ``index.html`` (so the chrome is visible before any script runs and cannot be
   blanked by a screen's bug) and the route table is in ``main.js``. That is two lists of the same
   thing. ``main.js`` checks them against each other at start-up; this checks them without starting
   anything, so the mistake fails a test run rather than waiting for someone to open the app.
2. **A route with no screen module.** Screens are lazily imported, so a missing module is not a
   syntax error anywhere — it is a route that shows the router's failure pane when clicked, and
   nothing before that.
3. **A colour literal outside the generated palette.** ``tokens.css`` is generated from
   ``forgeloop/tui/theme.py`` precisely so there is one palette; a ``#1f2335`` typed into
   ``layout.css`` because it "looked right" is the start of the second one. Every other shade in the
   app is a ``color-mix()`` over a generated token, and this is what keeps that true.

These are text assertions, not a JavaScript runtime. They cannot tell you the app works — that is
what opening it does. They can tell you it is still wired the way it says it is.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP = REPO_ROOT / "apps" / "desktop"
SRC = APP / "src"

#: The screens batch 17 promised. Written out rather than derived, because the point of this list is
#: to fail when one of them disappears — a list derived from the app would happily agree with an app
#: that had lost a screen.
REQUIRED_ROUTES = ("home", "models", "run", "chat", "connect", "advanced")

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="apps/desktop/src is not present")


def read(*parts: str) -> str:
    return SRC.joinpath(*parts).read_text(encoding="utf-8")


#: One quoted run that opens and closes on the SAME line: a same-line string literal. Applied by
#: :func:`code_lines` to blank a label like ``"session_status · endpoint.measured.decode_tps"``
#: while leaving the code around it readable. Anchored on a backreference so a line holding both an
#: apostrophe-in-prose and a real string does not pair the wrong two quotes.
QUOTED_ON_ONE_LINE = re.compile(r"""(['"`])(?:\\.|(?!\1).)*\1""")


def code_lines(text: str) -> list[str]:
    """The lines of a JavaScript file that are code, with same-line string contents blanked.

    For the checks that ask "does this file *do* X", where a docstring naming X or a label
    containing X is not doing it: ``advanced.js`` carries the literal
    ``"session_status · endpoint.measured.decode_tps"`` as a provenance label and ``home.js``
    names the field in a module docstring, and a check that counted those would demand a guard in
    two files that render nothing.

    **Deliberately line-oriented, with no cross-line state.** The obvious implementation, a scanner
    that tracks whether it is inside a comment or a string, is wrong on this codebase and was:
    JavaScript regex literals can contain quote and backtick characters, ``chat.js`` has one
    (``const INLINE = /`([^`]+)`|...`` ), telling a regex from a division needs the parser's own
    state, and a scanner that guesses desynchronises and blanks the rest of the file. That failure
    is invisible in the worst way: the check goes on passing while reading nothing. Working a line
    at a time cannot desynchronise, and is enough for every question asked here."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("//", "*", "/*", "*/")):
            out.append("")
            continue
        # Blank what is between matching quotes ON THIS LINE. A string that spans lines keeps its
        # content, which is the safe direction: this is used to find reads, so a false positive is
        # a visible failed assertion while a false negative is a check that proves nothing.
        out.append(QUOTED_ON_ONE_LINE.sub(lambda m: m.group(1) * 2, line))
    return out


#: One `id: "..."` entry in main.js's exported ROUTES array. Read positionally rather than parsed:
#: this is a JavaScript object literal in a file with no build step, and the alternative to a regex
#: is a JavaScript parser as a test dependency. `re.findall` preserves source order, which three of
#: the tests below depend on — the route table's order is also the sidebar's and the Alt+N order.
ROUTE_ID = re.compile(r"""\bid:\s*["']([a-z0-9-]+)["']""")

#: One sidebar anchor in index.html. The nav is static markup on purpose (see the module docstring),
#: so it is a second list of the same routes and this is how the two are compared.
NAV_ROUTE = re.compile(r"""data-route=["']([a-z0-9-]+)["']""")


def route_ids() -> list[str]:
    """The route ids from `main.js`'s ROUTES table, **in table order**.

    Order is part of the contract, not incidental: the comment above ROUTES says "the order here is
    the order in the sidebar and the order of the shortcuts", and
    :func:`test_the_sidebar_is_in_route_table_order` is what holds that. So this returns a list and
    never a set.

    Scoped to the ROUTES array rather than the whole file, so an `id:` in some later object literal
    cannot silently become a route."""
    text = read("main.js")
    body = text.split("export const ROUTES = [", 1)[1].split("\n];", 1)[0]
    return ROUTE_ID.findall(body)


def nav_routes() -> list[str]:
    """The `data-route` values of the sidebar links in `index.html`, in document order.

    The sidebar is static markup so the chrome paints before any script runs and cannot be blanked
    by a screen's bug; the price is that it repeats the route table, and these two functions are
    how that repetition is checked instead of trusted."""
    return NAV_ROUTE.findall(read("index.html"))


def test_the_six_promised_screens_are_routes():
    ids = route_ids()
    missing = [r for r in REQUIRED_ROUTES if r not in ids]
    assert not missing, f"routes missing from main.js's ROUTES table: {missing}"


def test_the_styleguide_is_reachable():
    """`#/styleguide` is how the later screens get built without guessing; it has to be a route."""
    assert "styleguide" in route_ids()


def test_every_route_has_a_screen_module_exporting_mount():
    for route in route_ids():
        module = SRC / "screens" / f"{route}.js"
        assert module.exists(), f"route '{route}' has no screens/{route}.js"
        text = module.read_text(encoding="utf-8")
        assert re.search(r"export\s+(async\s+)?function\s+mount\b", text), (
            f"screens/{route}.js must export mount(container, ctx) — the router calls nothing else"
        )


def test_every_sidebar_link_has_a_route():
    """The asymmetric half of the invariant, and the one that is always a bug.

    A link with no route behind it is a dead click that logs nothing. The converse — a route with no
    sidebar link — is *not* asserted, deliberately: a detail route reached from a list
    (`#/plan/Qwen%2FQwen3-4B-GGUF`) is a legitimate thing to add, and a test that forbade it would
    push whoever needs one into either a pointless nav entry or deleting the check.
    """
    ids, nav = set(route_ids()), nav_routes()
    orphans = sorted(set(nav) - ids)
    assert not orphans, f"sidebar links with no route in main.js's ROUTES: {orphans}"


def test_the_sidebar_is_in_route_table_order():
    """Sidebar order is also Alt+N order, so the two lists must agree about sequence.

    Compared over the routes that are actually in the nav, so adding a detail route to the table
    does not fail this. What it does catch is the real mistake: reordering one list and not the
    other, which silently moves every shortcut after the change.
    """
    ids, nav = route_ids(), nav_routes()
    expected = [i for i in ids if i in set(nav)]
    assert nav == expected, (
        "the sidebar order and the route table order differ; the sidebar order is also the Alt+N "
        f"shortcut order.\n  sidebar: {nav}\n  routes:  {expected}"
    )


def test_the_promised_screens_are_all_in_the_sidebar():
    """Reachable by route is not the same as reachable by a user. The six have to be clickable."""
    nav = set(nav_routes())
    missing = [r for r in (*REQUIRED_ROUTES, "styleguide") if r not in nav]
    assert not missing, f"screens with no sidebar link: {missing}"


def test_sidebar_links_are_real_anchors_with_hrefs():
    """Real ``<a href="#/...">`` elements, not click handlers.

    This is what makes Tab order match reading order, middle-click work, and the platform's Back
    button do the obvious thing — none of which survive a nav built out of divs.
    """
    html = read("index.html")
    for route in nav_routes():
        assert f'href="#/{route}"' in html, f"sidebar entry for '{route}' has no href"


# =================================================================================================
# The one-palette rule
# =================================================================================================

# Hex colours are forbidden outside tokens.css. `#000` is the single documented exception: black is
# not a palette entry, it is the absence of light, and it appears only in shadows and the dialog
# scrim where mixing a hue would tint whatever the shadow falls on.
_HEX = re.compile(r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6,8})\b")
_ALLOWED_HEX = {"#000"}


@pytest.mark.parametrize("sheet", ["layout.css", "components.css"])
def test_no_colour_literals_outside_the_generated_palette(sheet):
    """Every shade is a token or a color-mix() over one. See the header of layout.css."""
    text = read("styles", sheet)
    found = {m for m in _HEX.findall(text)} - _ALLOWED_HEX
    assert not found, (
        f"{sheet} contains colour literals {sorted(found)}. The palette is generated from "
        f"forgeloop/tui/theme.py into tokens.css; derived shades belong here as color-mix() over "
        f"those tokens, so that changing theme.py changes the whole app."
    )


def test_stylesheets_are_linked_in_dependency_order():
    """tokens.css defines the custom properties the other two consume; order is load-bearing.

    CSS custom properties resolve at use time rather than at parse time, so the wrong order does not
    break anything today — which is exactly why it would be reordered by someone tidying up, and why
    the intent is asserted rather than left to a comment.
    """
    html = read("index.html")
    positions = [html.index(f'href="./styles/{name}"') for name in
                 ("tokens.css", "layout.css", "components.css")]
    assert positions == sorted(positions), "stylesheets must load tokens -> layout -> components"


# =================================================================================================
# The rules the modules are supposed to hold themselves to
# =================================================================================================

def test_format_js_points_at_its_owner():
    """format.js is a port; it has to name the thing it is a port of.

    A reader who finds a rounding rule surprising must be one grep away from the module that owns
    it, and a future editor must be told there is a second implementation to keep in step.
    """
    text = read("lib", "format.js")
    assert "forgeloop/fleet/util.py" in text


def test_only_ipc_js_touches_the_tauri_global():
    """`window.__TAURI__` appears in exactly one module.

    ipc.js exists to be the only boundary to Rust — that is what makes "every call returns a result"
    and "no screen shows a raw Rust error" enforceable claims rather than conventions. A second
    module reaching for the global would quietly opt out of both.
    """
    offenders = []
    for path in SRC.rglob("*.js"):
        if path.name == "ipc.js":
            continue
        if "__TAURI__" in path.read_text(encoding="utf-8"):
            offenders.append(str(path.relative_to(SRC)))
    assert not offenders, (
        f"{offenders} reach for window.__TAURI__ directly. Go through lib/ipc.js, which is the one "
        f"place that converts a rejection into a renderable result."
    )


def test_the_ipc_names_agree_with_the_commands_rust_registers():
    """`COMMANDS` in ipc.js and `generate_handler![...]` in main.rs are the same list.

    They are one list written twice in two languages with **no compiler between them**: a name that
    exists on only one side is not a build error, it is a screen that reports "Command <x> not
    found" the first time a user clicks the control that calls it. Nothing else in this repository
    catches that. `apps/desktop/README.md` used to hold the two lists side by side "checked against
    each other by eye", and by Batch 17 the README and `main.rs` both still described a
    disagreement (`serve_start`/`chat_send`) that the frontend had already resolved — which is what
    a by-eye check is worth. So it is read out of both files instead.

    Both lists are extracted from source rather than restated here on purpose: a third copy would
    be one more thing to keep in step, and this test would then pass while both real lists drifted
    together away from it.
    """
    js = read("lib", "ipc.js")
    frozen = js.split("COMMANDS = Object.freeze({", 1)[1].split("});", 1)[0]
    frontend = set(re.findall(r':\s*"([a-z_]+)"', frozen))

    main_rs = (APP / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")
    handler = main_rs.split("generate_handler![", 1)[1].split("])", 1)[0]
    registered = set(re.findall(r"::([a-z_]+)\s*,", handler))

    assert frontend, "no command names parsed out of ipc.js — the frozen map moved or was renamed"
    assert registered, "no command names parsed out of main.rs — generate_handler! moved"
    assert frontend == registered, (
        "the IPC surface disagrees with itself.\n"
        f"  in ipc.js but not registered in main.rs: {sorted(frontend - registered)}\n"
        f"  registered in main.rs but not in ipc.js: {sorted(registered - frontend)}\n"
        "A name only the frontend knows fails at runtime as 'Command <x> not found'; a name only "
        "Rust knows is a command nothing can reach."
    )


def test_the_event_vocabulary_agrees_with_the_rust_enum():
    """`EVENT_KINDS` and `EVENT_CHANNEL` in ipc.js against `UiEvent` and `EVENT_CHANNEL` in events.rs.

    The same untyped-string problem as the commands, one step worse in its symptom: a screen that
    subscribes to a `kind` Rust never emits does not fail, it just never updates. A log pane that
    stays empty, a token stream that never appears, a "starting" spinner that runs forever — and
    nothing anywhere says why, because `listenEvents` ignores an unhandled kind on purpose (a new
    Rust variant must not break screens that predate it).

    The channel name is checked for the same reason and is worse still: get it wrong and *nothing*
    arrives, on every screen, with no error on either side.

    `UiEvent` is `#[serde(rename_all = "camelCase")]` on the `kind` tag, so a variant `Progress`
    serialises as `progress`; this applies that rule rather than restating the list.
    """
    js = read("lib", "ipc.js")
    kinds = set(
        re.findall(r':\s*"([a-z]+)"', js.split("EVENT_KINDS = Object.freeze({", 1)[1].split("});", 1)[0])
    )

    events_rs = (APP / "src-tauri" / "src" / "events.rs").read_text(encoding="utf-8")
    body = events_rs.split("pub enum UiEvent {", 1)[1].split("\n}", 1)[0]
    variants = re.findall(r"^\s{4}([A-Z][A-Za-z]*)\s*\{", body, re.M)
    emitted = {v[0].lower() + v[1:] for v in variants}

    assert kinds, "no kinds parsed out of ipc.js — EVENT_KINDS moved or was renamed"
    assert emitted, "no variants parsed out of events.rs — UiEvent moved or changed shape"
    assert kinds == emitted, (
        "the event vocabulary disagrees with itself.\n"
        f"  listened for in ipc.js, never emitted by Rust: {sorted(kinds - emitted)}\n"
        f"  emitted by Rust, unknown to ipc.js:            {sorted(emitted - kinds)}\n"
        "A kind only the frontend knows is a pane that silently never updates."
    )

    js_channel = re.search(r'EVENT_CHANNEL = "([^"]+)"', js)
    rs_channel = re.search(r'EVENT_CHANNEL: &str = "([^"]+)"', events_rs)
    assert js_channel and rs_channel, "one side no longer declares EVENT_CHANNEL as a literal"
    assert js_channel.group(1) == rs_channel.group(1), (
        f"the event channel differs: ipc.js says {js_channel.group(1)!r}, "
        f"events.rs says {rs_channel.group(1)!r} — nothing would arrive at all"
    )


def test_every_reader_of_the_measured_block_checks_that_it_succeeded():
    """A `measured` block whose `ok` is false must never be rendered as a measurement.

    This is the one number the app is allowed to show WITHOUT an "est." badge — everything else on
    every screen carries one — so it is also the one number where being wrong is worst: a reader
    has no way to tell an unbadged figure from a fact, because that is precisely what the badge's
    absence means.

    It is not hypothetical. Measured on the development machine with the Run screen's own defaults
    (`bench: true, auth: true`), `serve --json` returns::

        "measured": {"ok": false, "sane": false, "decode_tps": 0.0,
                     "error": "decode phase failed: ... (HTTP 401): Invalid API Key"}

    `fleet serve --api-key <id>` locks llama-server itself with `--api-key-file`, and the
    benchmarker talks to the model server directly and has no key for it — so on the app's default
    path the measurement always fails and `decode_tps` is a zero. `run.js` and `chat.js` both gate
    on `ok !== false` today and correctly show "not measured for this run"; drop that guard and the
    app confidently reports **0.0 tok/s as a measured fact**.

    Checked as text because there is no JS runtime in this suite: a file that *reads* the field
    must also contain the guard. Comments and string literals are stripped first, and that is not
    fussiness — `advanced.js` carries the literal `"session_status · endpoint.measured.decode_tps"`
    as a provenance label and `home.js` names the field in a docstring, and a check that counted
    those would demand a guard in two files that render nothing.

    File-level rather than expression-level, deliberately: proving the guard *dominates* the read
    needs a parser, and a parser for one assertion is a dependency and a second thing to be wrong.
    What this catches is the mistake that would actually be made — a third screen growing a speed
    tile by copying the read and not the condition.
    """
    offenders = []
    for path in SRC.rglob("*.js"):
        code = "\n".join(code_lines(path.read_text(encoding="utf-8")))
        if "measured.decode_tps" not in code:
            continue
        if "measured.ok !== false" not in code:
            offenders.append(str(path.relative_to(SRC)))
    assert not offenders, (
        f"{offenders} render `measured.decode_tps` without checking `measured.ok !== false`. "
        f"A failed benchmark reports decode_tps 0.0, and this app's whole discipline is that an "
        f"unbadged number is a measurement."
    )


def test_no_innerhtml_assignment_anywhere_in_the_frontend():
    """Model names, file paths and Rust error strings all reach the DOM; none of them are trusted.

    `components.el()` has no HTML-string path at all, so there is nothing to remember. This asserts
    nobody added one back.
    """
    offenders = []
    for path in SRC.rglob("*.js"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"\.innerHTML\s*=", text) or "insertAdjacentHTML" in text:
            offenders.append(str(path.relative_to(SRC)))
    assert not offenders, f"{offenders} assign HTML from a string; use components.el() instead"


def test_motion_is_bounded_and_reducible():
    """No transition over 150 ms, and everything stops for someone who asked it to.

    Both halves are promises the app makes about itself, and both are the kind that decay quietly:
    a `300ms` copied from a web snippet looks fine in isolation, and a reduced-motion block is
    invisible until the one user who needs it opens the window. Asserting them costs nothing.

    Loops (the indeterminate shimmer, the busy dot) are exempt from the duration bound and are named
    here so the exemption is deliberate rather than an escape hatch: a loop is a claim that something
    is alive, and a 120 ms pulse is a strobe. They are covered by the reduced-motion half.
    """
    css = read("styles", "layout.css") + read("styles", "components.css")

    durations = [float(m) for m in re.findall(r"transition-duration:\s*([\d.]+)ms", css)]
    durations += [
        float(m)
        for m in re.findall(r"transition:[^;]*?(\d+(?:\.\d+)?)ms", css)
    ]
    too_slow = [d for d in durations if d > 150]
    assert not too_slow, f"transitions longer than 150ms: {too_slow}ms"

    # The regex above only sees literal durations, and almost every transition in the app uses
    # `var(--fl-dur)` instead — so the two token values are what actually bound the app, and the
    # regex is the backstop for a literal someone types in a hurry. Both halves are needed; neither
    # alone would catch the realistic mistake.
    assert "--fl-dur: 120ms;" in css and "--fl-dur-fast: 80ms;" in css

    assert "prefers-reduced-motion: reduce" in css, "no reduced-motion block"
    block = css.split("prefers-reduced-motion: reduce", 1)[1][:400]
    assert "animation-duration: 1ms !important" in block
    assert "transition-duration: 1ms !important" in block


def test_the_app_declares_one_dark_palette_and_says_so():
    """We ship the tokyonight night variant and nothing else, and the window states that.

    An app that silently ignores `prefers-color-scheme` looks broken to a light-mode user. An app
    that declares `color-scheme: dark` is telling the platform the truth, and gets correct native
    scrollbars and form controls for it.
    """
    html = read("index.html")
    assert 'name="color-scheme" content="dark"' in html
    assert "color-scheme: dark" in read("styles", "layout.css")


# =================================================================================================
# The duplicated constants — every copy in this app gets an executable check or it does not exist
#
# Four things in the desktop app restate something whose owner is elsewhere. Three of the four were
# already policed when this file was written: the interpreter search order (test_packaging.py), the
# formatters (test_desktop_format_parity.py), the IPC and event names (above). The three below were
# not, and one of them is a sentence about how wrong a number is.
# =================================================================================================

def test_the_moe_speed_caveat_is_word_for_word_the_planners():
    """`run.js`'s `MOE_STREAM_SPEED_CAVEAT` still matches the sentence `plan.py` writes.

    This is the copy that matters most and it was the only one with no check. ``Plan.summary()``
    composes the caveat into the human rendering of ``fleet plan``; ``Plan.to_dict()`` exports
    fields and not prose, so the GUI cannot read it out of the ``--json`` document and keeps a copy
    instead. ``run.js`` argues for that copy at length and names the correct fix (a ``speed_caveat``
    string in ``to_dict()``), which is right — but an unchecked copy of a *sentence* is worse than
    an unchecked copy of a number, because nothing about a screen looks wrong when it drifts.

    What it says is that the predicted decode rate for a mixture-of-experts split has measured
    several times optimistic on this hardware — roughly 20 tok/s predicted against 2.08 measured. If
    somebody improves that wording in ``plan.py`` and this copy stays, the window keeps a warning
    the fleet has stopped making, in words the fleet has stopped using.
    """
    js = read("screens", "run.js")
    match = re.search(r"const MOE_STREAM_SPEED_CAVEAT\s*=([^;]*);", js)
    assert match, "run.js no longer defines MOE_STREAM_SPEED_CAVEAT the way this test reads it"
    # The declaration is a `+`-joined run of plain double-quoted fragments. No escape handling: the
    # sentence is prose, and a caveat that needed a backslash in it would be a different problem.
    copied = "".join(re.findall(r'"([^"]*)"', match.group(1)))
    assert copied, f"no string fragments in the declaration: {match.group(1)!r}"

    plan_py = (REPO_ROOT / "forgeloop" / "fleet" / "plan.py").read_text(encoding="utf-8")
    # Both sides wrap the sentence across source lines as adjacent literals, so both sides get the
    # joins removed before the comparison: collapse whitespace, then delete every `" "` seam. The
    # owner's copy also carries a leading separator the GUI renders itself, hence the lstrip.
    def unwrap(text: str) -> str:
        return re.sub(r'"\s*"', "", re.sub(r"\s+", " ", text))

    normalised = unwrap(copied).strip().lstrip("- ").rstrip(".")
    assert normalised in unwrap(plan_py), (
        "the GUI's mixture-of-experts speed caveat is no longer the sentence forgeloop/fleet/plan.py "
        f"writes. The GUI says:\n  {normalised!r}\nUpdate the copy in run.js, or better, export the "
        "sentence from Plan.to_dict() and delete the copy."
    )


def test_the_moe_mode_token_is_the_one_the_planner_emits():
    """The caveat is gated on `config.mode === "moe_stream"`, and that token has an owner.

    Gating on a structural field rather than on prose is the right call and `run.js` says so. It is
    only right while the token is spelled the way ``ExecutionMode`` spells it — otherwise the
    condition is simply never true and the warning silently stops appearing, which is the failure
    mode with no symptom.
    """
    js = read("screens", "run.js")
    match = re.search(r'const MOE_STREAM_MODE\s*=\s*"([^"]+)"', js)
    assert match, "run.js no longer defines MOE_STREAM_MODE"

    from forgeloop.fleet.types import ExecutionMode

    assert match.group(1) == ExecutionMode.MOE_STREAM.value


def test_the_meta_csp_is_no_looser_than_the_one_tauri_enforces():
    """`index.html`'s meta CSP and `tauri.conf.json`'s are the same policy, or the meta is stricter.

    Two copies again, and `index.html` states the rule itself: the meta exists for the case where
    the frontend is opened directly in a browser for design work, and it must not be *more*
    permissive than the header Tauri injects — otherwise a page that works during design work is
    the one that breaks in the window, which is the wrong way round to find out.

    ``frame-ancestors`` is the one directive allowed to be missing from the meta: a browser ignores
    it in a meta element and warns about it, and a console warning nobody can act on is how people
    learn to stop reading the console.
    """
    import json

    conf = json.loads(
        (APP / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    )
    html = read("index.html")
    meta = re.search(
        r'http-equiv="Content-Security-Policy"\s*\n?\s*content="([^"]+)"', html
    )
    assert meta, "index.html no longer carries a meta CSP"

    def directives(policy: str) -> dict[str, set[str]]:
        out = {}
        for part in policy.split(";"):
            tokens = part.split()
            if tokens:
                out[tokens[0]] = set(tokens[1:])
        return out

    enforced = directives(conf["app"]["security"]["csp"])
    design = directives(meta.group(1))

    missing = sorted(set(enforced) - set(design) - {"frame-ancestors"})
    assert not missing, (
        f"the meta CSP is missing directives the packaged app enforces: {missing}. The meta must "
        f"never be the permissive one."
    )
    for name, sources in design.items():
        assert name in enforced, f"the meta CSP has a directive the conf does not: {name}"
        extra = sorted(sources - enforced[name])
        assert not extra, (
            f"the meta CSP allows {extra} for {name} and the packaged app does not. A page that "
            f"works in a browser and fails in the window is the failure this rule prevents."
        )


def test_the_rust_key_scrubber_mirrors_the_python_one():
    """`src-tauri/src/redact.rs` masks what `forgeloop.fleet.keys.redact_keys` masks.

    A fourth copy, and the one where being wrong is a credential in a screenshot. The Rust side
    cannot import the Python constants, so the pattern is restated — hand-rolled rather than a
    second regex dialect, which makes it readable but does not make it right. This reads the three
    values that define it back out of the source and compares them to ``keys.py``, the same way
    ``test_packaging.py`` polices the interpreter search order.
    """
    rust = (APP / "src-tauri" / "src" / "redact.rs").read_text(encoding="utf-8")

    from forgeloop.fleet import keys as keys_mod

    replacement = re.search(r'KEY_REDACTION: &str = "([^"]+)"', rust)
    assert replacement, "redact.rs no longer declares KEY_REDACTION"
    assert replacement.group(1) == keys_mod.KEY_REDACTION

    floor = re.search(r"KEYISH_MIN_CHARS: usize = (\d+)", rust)
    assert floor, "redact.rs no longer declares KEYISH_MIN_CHARS"
    python_floor = int(re.search(r"\{(\d+),\}", keys_mod.KEYISH_RE.pattern).group(1))
    assert int(floor.group(1)) == python_floor, (
        "the Rust scrubber's minimum token length has drifted from KEYISH_RE's. A floor that is too "
        "high lets a short key through into an error detail the window renders into a copy field."
    )

    separators = re.search(r"KEYISH_SEPARATORS: &\[char\] = &\[([^\]]+)\]", rust)
    assert separators, "redact.rs no longer declares KEYISH_SEPARATORS"
    rust_separators = set(re.findall(r"'(.)'", separators.group(1)))
    python_separators = set(re.search(r"fl\[([^\]]+)\]", keys_mod.KEYISH_RE.pattern).group(1))
    assert rust_separators == python_separators, (
        f"Rust masks fl{sorted(rust_separators)} and Python masks fl{sorted(python_separators)}."
    )


# =================================================================================================
# A registered command with no caller
#
# `test_the_ipc_names_agree_with_the_commands_rust_registers` compares two lists and passed for a
# whole batch while `versions` and `recheck_interpreter` were invoked by nothing. Two lists can
# agree perfectly and both be unused: agreement is not usage, and the check that would have caught
# it is this one.
# =================================================================================================

#: Names a screen references that `COMMANDS` deliberately does not define. Each is checked with
#: `typeof COMMANDS.X === "string"` rather than called, so the pane says "not available yet"
#: instead of failing on a command that does not exist. `apps/desktop/README.md` has the table of
#: what each would cost to add.
KNOWN_ABSENT_COMMANDS = {"CACHE_REMOVE", "DOCTOR"}


def frontend_js() -> dict[str, str]:
    """Every frontend module except `ipc.js`, which is where the names are declared."""
    return {
        str(p.relative_to(SRC)): p.read_text(encoding="utf-8")
        for p in SRC.rglob("*.js")
        if p.name != "ipc.js"
    }


def declared_commands() -> set[str]:
    """The keys of the frozen `COMMANDS` map."""
    text = read("lib", "ipc.js")
    body = re.search(r"export const COMMANDS = Object\.freeze\(\{(.*?)\n\}\);", text, re.S)
    assert body, "COMMANDS is no longer a frozen object literal this test can read"
    return set(re.findall(r"^\s{2}([A-Z_0-9]+):", body.group(1), re.M))


def test_every_registered_command_is_called_by_a_screen():
    """A command nobody invokes is a feature nobody has.

    This is the check that was missing. `versions` and `recheck_interpreter` were registered in
    `main.rs`, listed in `COMMANDS`, spelled identically on both sides — and called by nothing, for
    a batch, while the test comparing the two lists stayed green. What that cost was concrete:
    `PythonError`'s `attempts` and `remedies`, the most detailed failure report in the application,
    were rendered nowhere, and `rediscover()`'s whole reason to exist (so a user who installs Python
    because the app told them to does not have to restart it) was unreachable.

    Registering an IPC command is not free. It is surface: a name the webview can invoke, in an
    application whose commands start processes and mint credentials. One that nothing calls is
    reach the app does not need and a promise it does not keep.
    """
    unused = []
    modules = frontend_js()
    for name in sorted(declared_commands()):
        if not any(f"COMMANDS.{name}" in text for text in modules.values()):
            unused.append(name)
    assert not unused, (
        f"these commands are declared in COMMANDS and registered in main.rs but no screen calls "
        f"them: {unused}. Either wire one up or remove it from both sides — a registered command "
        f"with no caller is IPC surface with no purpose."
    )


def test_a_screen_never_references_a_command_name_that_does_not_exist():
    """The other direction: `COMMANDS.TYPO` is `undefined`, and `invoke(undefined)` is a dead click.

    Two names are referenced on purpose without existing (`CACHE_REMOVE`, `DOCTOR`) because the
    fleet CLI cannot answer them yet; both are `typeof`-checked rather than called, which is what
    turns the absence into an honest "not available yet" pane. Anything else in this position is a
    typo, and a typo here fails at runtime on the first click and nowhere else.
    """
    declared = declared_commands()
    strays = {}
    for path, text in frontend_js().items():
        for name in set(re.findall(r"COMMANDS\.([A-Z_0-9]+)", text)):
            if name in declared or name in KNOWN_ABSENT_COMMANDS:
                continue
            strays.setdefault(path, []).append(name)
    assert not strays, (
        f"screens reference command names that COMMANDS does not define: {strays}. If the absence "
        f"is deliberate, add it to KNOWN_ABSENT_COMMANDS here and to the table in "
        f"apps/desktop/README.md; otherwise it is a typo that fails on the first click."
    )


def test_the_deliberately_absent_commands_are_checked_before_they_are_called():
    """`COMMANDS.DOCTOR` etc. must be `typeof`-guarded, not invoked and allowed to fail.

    `invoke(undefined)` reaches Rust, fails, and renders as an error about a command that does not
    exist — which tells the user their machine is broken when the honest answer is "this window
    cannot ask that yet". The guard is what makes the difference, and it is one line somebody could
    drop while refactoring the pane around it.
    """
    for path, text in frontend_js().items():
        code = "\n".join(code_lines(text))
        for name in KNOWN_ABSENT_COMMANDS:
            if f"COMMANDS.{name}" not in code:
                continue
            assert f'typeof COMMANDS.{name} ' in code, (
                f"{path} uses COMMANDS.{name}, which is deliberately undefined, without a "
                f"`typeof COMMANDS.{name} === \"string\"` guard. Calling it would report a missing "
                f"command instead of an absent feature."
            )
