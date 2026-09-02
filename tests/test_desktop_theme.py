"""The desktop app's palette is generated from the TUI's, and this is what keeps that true.

``apps/desktop/src/styles/tokens.css`` is a committed artifact: the window must open on a machine
with no Python, so the CSS ships rather than being built at start-up. A committed generated file is
only honestly "generated" if something fails when it stops matching its generator — otherwise it is
just a second hand-maintained copy of the palette with a comment claiming otherwise, which is the
exact failure this repo has hit four times.

So these tests assert three separate things, and it is worth being clear about which is which:

1. **The committed bytes equal the generator's output** (:func:`test_committed_tokens_css_is_current`).
   This is the anti-drift assertion. Edit ``tokens.css`` by hand, or change a colour in
   ``theme.py`` without re-running the generator, and the Python suite goes red.
2. **The generator's output actually contains the palette** — every role, its exact hex, and its
   channel triple. A generator that emitted an empty ``:root {}`` would pass (1) trivially, because
   both sides would be equally empty.
3. **The provenance cross-check has teeth** (:class:`TestProvenanceRefusesToGuess`). ``gen_theme``
   reads ``theme.py``'s palette comment and validates it against ``theme.py``'s values. Those tests
   feed it deliberately-inconsistent source and assert it *raises* rather than emitting a stylesheet
   with a wrong "published tokyonight value" label on a colour nobody published.

These run in the normal suite (no node, no cargo, no network, no window).
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GEN_THEME_PATH = REPO_ROOT / "apps" / "desktop" / "tools" / "gen_theme.py"
TOKENS_CSS_PATH = REPO_ROOT / "apps" / "desktop" / "src" / "styles" / "tokens.css"


def _load_gen_theme():
    """Import ``gen_theme.py`` by path.

    It is a script in ``apps/desktop/tools/``, not a module of the ``forgeloop`` package, and it
    should stay that way — it is a build tool for the desktop app, not part of the library the app
    shells out to. Loading it by path is how a test exercises a script without making it importable
    from everywhere and inviting someone to depend on it at runtime.
    """
    spec = importlib.util.spec_from_file_location("forgeloop_desktop_gen_theme", GEN_THEME_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gen_theme():
    if not GEN_THEME_PATH.exists():  # pragma: no cover - only if the app tree is deleted
        pytest.skip(f"{GEN_THEME_PATH} is missing")
    return _load_gen_theme()


# =================================================================================================
# 1. The committed file is current
# =================================================================================================

def test_committed_tokens_css_is_current(gen_theme):
    """The checked-in stylesheet is byte-identical to what the generator produces today.

    If this fails you did one of two things, and the fix is the same for both::

        python apps/desktop/tools/gen_theme.py

    Either you changed the palette in ``forgeloop/tui/theme.py`` (correct — regenerate), or you
    edited ``tokens.css`` directly (not correct — the change belongs in ``theme.py``, so that the
    terminal UI gets it too).
    """
    assert TOKENS_CSS_PATH.exists(), (
        f"{TOKENS_CSS_PATH} is missing. The desktop app ships its palette as a committed file so "
        f"it can start without Python; regenerate with: python {GEN_THEME_PATH}"
    )
    expected = gen_theme.render()
    actual = TOKENS_CSS_PATH.read_text(encoding="utf-8")
    assert actual == expected, (
        "apps/desktop/src/styles/tokens.css has drifted from apps/desktop/tools/gen_theme.py. "
        "Run: python apps/desktop/tools/gen_theme.py"
    )


def test_check_mode_agrees_with_the_committed_file(gen_theme):
    """``--check`` is what a pre-commit hook or CI step would call; it must agree with the test."""
    assert gen_theme.main(["--check"]) == 0


# =================================================================================================
# 2. The output really carries the palette
# =================================================================================================

def test_every_theme_role_appears_with_its_exact_value(gen_theme):
    """Each role in the live ``Theme`` dataclass is emitted as ``--fl-<role>: <its hex>;``.

    Iterating ``theme.roles()`` rather than a list written here is deliberate: a role added to
    ``theme.py`` is automatically required of the stylesheet, instead of being silently absent until
    a screen asks for a custom property that does not exist and renders in the browser default.
    """
    from forgeloop.tui.theme import TOKYONIGHT

    css = TOKENS_CSS_PATH.read_text(encoding="utf-8")
    for role, colour in TOKYONIGHT.roles().items():
        prop = f"--fl-{role.replace('_', '-')}"
        assert f"{prop}: {colour.hex};" in css, f"{prop} missing or wrong in tokens.css"
        assert f"--fl-rgb-{role.replace('_', '-')}: {colour.r} {colour.g} {colour.b};" in css


def test_the_prior_is_labelled_as_a_prior(gen_theme):
    """``selection`` is the one value nobody published, and the CSS has to say so.

    The whole reason provenance is carried into the generated file is so that a reader comparing
    ForgeLoop to upstream tokyonight is not left to discover by hand that one of the eleven is ours.
    """
    css = TOKENS_CSS_PATH.read_text(encoding="utf-8")
    line = next(l for l in css.splitlines() if l.strip().startswith("--fl-selection:"))
    assert "PRIOR" in line, f"the chosen-by-eye value lost its provenance label: {line!r}"

    # ...and the published ones are labelled with the upstream name, not as priors.
    for role in ("background", "foreground", "accent", "error"):
        line = next(l for l in css.splitlines() if l.strip().startswith(f"--fl-{role}:"))
        assert "tokyonight" in line and "PRIOR" not in line


def test_generated_css_declares_no_colour_the_theme_did_not(gen_theme):
    """No hex literal in the file is absent from the theme.

    This is the assertion that stops a well-meaning future edit to ``render()`` from adding "just
    one" surface colour. Derived shades belong in ``layout.css`` as ``color-mix()`` over these
    tokens, where they are visibly derived; a raw hex here would be a new, unowned colour.
    """
    from forgeloop.tui.theme import TOKYONIGHT

    known = {c.hex for c in TOKYONIGHT.roles().values()}
    css = TOKENS_CSS_PATH.read_text(encoding="utf-8")
    found = {m.lower() for m in re.findall(r"#[0-9a-fA-F]{6}\b", css)}
    assert found <= known, f"tokens.css contains colours absent from theme.py: {sorted(found - known)}"


def test_no_light_variant_is_claimed(gen_theme):
    """We ship one palette and say so.

    ``theme.py`` has only the "night" variant. The app therefore has no light mode, and the honest
    move is to state that in the artifact rather than emit a ``prefers-color-scheme: light`` block
    full of numbers derived by inverting somebody else's design. This test exists so that a future
    "quick light mode" has to delete a sentence that explains why it is wrong.
    """
    css = TOKENS_CSS_PATH.read_text(encoding="utf-8")
    # The words appear in the header comment, which is where the decision is explained. What must
    # not appear is the at-rule that would act on them.
    assert "@media" not in css
    assert "ONE PALETTE, DARK" in css


# =================================================================================================
# 3. The provenance cross-check refuses to guess
# =================================================================================================

class TestProvenanceRefusesToGuess:
    """``parse_provenance`` compares ``theme.py``'s comment table to ``theme.py``'s values.

    Each test hands it a doctored source string plus the real roles mapping and asserts it raises.
    The doctoring is done on a *copy* of the source text — nothing on disk is touched — because the
    property under test is "the generator notices", not "the palette is currently consistent" (that
    is :func:`test_committed_tokens_css_is_current`'s job).
    """

    @staticmethod
    def _real_source_and_roles(gen_theme):
        import inspect

        from forgeloop.tui import theme as tui_theme

        return inspect.getsource(tui_theme), tui_theme.TOKYONIGHT.roles()

    def test_accepts_the_real_thing(self, gen_theme):
        source, roles = self._real_source_and_roles(gen_theme)
        prov = gen_theme.parse_provenance(source, roles)
        assert set(prov) == set(roles)
        assert prov["accent"].published and prov["accent"].upstream == "blue"
        assert prov["prompt"].alias_of == "accent"      # a role assignment, not a new colour
        assert prov["cursor"].alias_of == "foreground"
        assert not prov["selection"].published          # the stated prior

    def test_raises_when_the_comment_and_the_value_disagree(self, gen_theme):
        """Someone edits the hex in ``TOKYONIGHT`` and leaves the comment table saying the old one.

        This is the realistic drift, and the generated file must not paper over it by emitting the
        code's value under the comment's "published tokyonight value" label.
        """
        source, roles = self._real_source_and_roles(gen_theme)
        doctored = source.replace("#     accent      #7aa2f7", "#     accent      #123456")
        assert doctored != source, "the palette comment block moved; update this test"
        with pytest.raises(ValueError, match="disagrees with"):
            gen_theme.parse_provenance(doctored, roles)

    def test_raises_when_the_comment_documents_a_role_that_is_gone(self, gen_theme):
        source, roles = self._real_source_and_roles(gen_theme)
        doctored = source.replace("#     accent      #7aa2f7", "#     ghost       #7aa2f7")
        with pytest.raises(ValueError, match="no longer has"):
            gen_theme.parse_provenance(doctored, roles)

    def test_raises_when_a_new_colour_arrives_with_no_provenance(self, gen_theme):
        """A second undocumented, non-alias colour is refused.

        One undocumented role is tolerated because ``theme.py``'s prose documents ``selection`` as a
        deliberate prior. A second one means a colour was added with nothing said about where it
        came from, and this generator's entire job is to carry that information forward — so it
        stops rather than labelling the new value however the first one happens to be labelled.
        """
        from forgeloop.tui.theme import Color

        source, roles = self._real_source_and_roles(gen_theme)
        extra = dict(roles)
        extra["mystery"] = Color.from_hex("#010203")
        with pytest.raises(ValueError, match="no provenance"):
            gen_theme.parse_provenance(source, extra)

    def test_raises_when_the_comment_block_is_gone_entirely(self, gen_theme):
        source, roles = self._real_source_and_roles(gen_theme)
        stripped = "\n".join(
            l for l in source.splitlines() if not re.match(r"^#\s{2,}[a-z_]+\s{2,}#[0-9a-f]{6}", l)
        )
        with pytest.raises(ValueError, match="no palette provenance"):
            gen_theme.parse_provenance(stripped, roles)
