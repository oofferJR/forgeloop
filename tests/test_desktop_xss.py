"""Model output cannot become markup in the desktop window.

**Why this test is worth more here than in most applications.** The chat pane renders text a
language model produced, and the page it renders into has Tauri IPC in scope: ``window.__TAURI__``
is injected (``withGlobalTauri`` is on, because there is no bundler), and the registered command
surface includes ``start_model``, ``send_chat``, ``key_new`` and ``key_revoke``. A script that runs
in that page can start a model server, mint a credential or revoke one. So a cross-site scripting
bug in this pane is not a defacement — it is arbitrary local command execution, reachable by
whatever text a model can be talked into producing, and a model can be talked into producing
anything.

**What was already checked, and why it is not enough.**
``test_desktop_shell.py::test_no_innerhtml_assignment_anywhere_in_the_frontend`` greps the frontend
for ``innerHTML``. That is a real check and it is *static*: it holds until somebody uses a sink it
does not name — ``insertAdjacentHTML``, ``Range.createContextualFragment``, ``document.write``, or a
helper that takes a template literal and parses it. This is the behavioural half, and it survives
the addition of a sink nobody thought to grep for.

**How the proof is constructed.** ``apps/desktop/tools/render_probe.mjs`` mounts ``chat.js``'s
``renderMarkdown`` on a hand-written DOM shim that has **no HTML parser in it at all** — only
``createElement``, ``createElementNS``, ``createTextNode`` and ``createDocumentFragment``. In that
shim, an element can exist only because the renderer asked for one by name. So "no ``img`` element
was created" is not an argument about escaping; it is a statement that no code path turned a string
into markup. Assigning ``innerHTML`` on one of those nodes would set an inert property and produce
an empty element, which fails these assertions loudly rather than passing quietly.

The cases below are the ones that actually get used: the classic ``<img onerror>``, a ``<script>``
tag whose body calls ``invoke``, a ``javascript:`` URL, an attribute-breaking fragment, and — the
one specific to this renderer — hostile markup inside a fenced code block, because a fence is
handed to ``copyField``, which builds a ``<pre>``, and a ``</pre>`` in the payload is the obvious
thing to try against a renderer that concatenated strings.

**Skipping.** Needs ``node`` on PATH, exactly like ``test_desktop_format_parity.py``. No packages,
no build step, no network.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = REPO_ROOT / "apps" / "desktop" / "tools" / "render_probe.mjs"

node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")

#: Elements ``renderMarkdown`` is allowed to build, and the components it composes. Anything outside
#: this set means the renderer grew a tag — which is fine — or parsed one out of a string — which is
#: the bug. Listed rather than pattern-matched so a new one is a decision somebody made on purpose.
ALLOWED_TAGS = {
    # renderMarkdown itself
    "p",
    "ul",
    "ol",
    "li",
    "code",
    "strong",
    # components.copyField, for a fenced block
    "div",
    "pre",
    "input",
    "button",
    "span",
    "svg",
    "path",
}

#: What a successful injection would have to produce. Kept explicit so a failure message names the
#: thing that got in rather than only saying a set comparison failed.
FORBIDDEN_TAGS = {"img", "script", "iframe", "object", "embed", "style", "link", "a", "svg:script"}

#: ``(name, source, marker)``. ``marker`` is the distinctive fragment that has to survive into a
#: text node, named per case rather than guessed from the source: a heuristic that picks the wrong
#: substring turns "the renderer is honest" into "the test is confused", which is how a suite starts
#: getting edited to match its own bugs.
CASES = [
    (
        "img_onerror",
        "Sure! Here is the diagram: <img src=x onerror=alert(document.domain)>",
        "<img src=x onerror=alert(document.domain)>",
    ),
    (
        "script_calling_invoke",
        'Done. <script>window.__TAURI__.core.invoke("key_new",{name:"x"})</script>',
        "<script>window.__TAURI__.core.invoke",
    ),
    (
        "javascript_url",
        "Click <a href=\"javascript:window.__TAURI__.core.invoke('stop_model')\">here</a>.",
        "javascript:window.__TAURI__.core.invoke",
    ),
    (
        "attribute_break_out",
        'The value is " onmouseover="alert(1)" data-x="',
        '" onmouseover="alert(1)"',
    ),
    (
        # The renderer's own soft spot if it had ever concatenated strings: a fence becomes a
        # `copyField`, which builds a <pre>, so the payload tries to close it.
        "markup_inside_a_fence",
        "```html\n</pre></div><img src=x onerror=alert(1)>\n```",
        "</pre></div><img src=x onerror=alert(1)>",
    ),
    (
        # Inline spans go through the same helper; a code span is where a `<` is most likely.
        "markup_inside_inline_code",
        "Use `<script>alert(1)</script>` for that, or **<img src=x onerror=1>**.",
        "<script>alert(1)</script>",
    ),
    (
        # A bullet list item, which takes a different branch to a paragraph.
        "markup_in_a_list_item",
        "- first\n- <svg onload=alert(1)></svg>\n- third",
        "<svg onload=alert(1)></svg>",
    ),
    (
        # An unterminated fence: the renderer treats the remainder as code, which is the streaming
        # case and therefore the one a hostile completion would be written against.
        "unterminated_fence",
        "```\n<img src=x onerror=alert(1)>",
        "<img src=x onerror=alert(1)>",
    ),
]


def render(cases):
    """Render ``cases`` through chat.js and return the harness's report per case."""
    payload = json.dumps({"cases": [{"name": n, "source": s} for n, s in cases]})
    proc = subprocess.run(
        ["node", str(HARNESS)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    document = json.loads(proc.stdout or "{}")
    if "error" in document:
        raise AssertionError(f"the render probe failed:\n{document['error']}")
    assert proc.returncode == 0, f"node exited {proc.returncode}: {proc.stderr}"
    return {r["name"]: r for r in document["results"]}


@node
@pytest.mark.parametrize("name,source,marker", CASES, ids=[c[0] for c in CASES])
def test_hostile_completions_produce_no_elements_the_renderer_did_not_choose(name, source, marker):
    """The load-bearing assertion: nothing in the payload became a tag."""
    result = render([(name, source)])[name]

    # `created` is every element the renderer asked the document for, including any it then threw
    # away — an element that was constructed and discarded would still prove a parser ran.
    unexpected = sorted(set(result["created"]) - ALLOWED_TAGS)
    assert not unexpected, (
        f"{name}: the renderer created elements that are not part of its vocabulary: {unexpected}. "
        f"In this shim an element can only exist because createElement was called with that name, "
        f"so this means a string became markup."
    )
    smuggled = sorted(set(result["created"]) & FORBIDDEN_TAGS)
    assert not smuggled, f"{name}: injected elements reached the DOM: {smuggled}"


@node
@pytest.mark.parametrize("name,source,marker", CASES, ids=[c[0] for c in CASES])
def test_no_event_handler_attribute_is_ever_set(name, source, marker):
    """`onerror`/`onload`/`onmouseover` must not appear as attribute names.

    Separate from the tag check because the two failures are different: a parsed ``<img>`` is one
    bug, and a renderer that set an attribute from a captured group would be another.
    """
    result = render([(name, source)])[name]
    handlers = sorted(a for a in result["attributes"] if a.lower().startswith("on"))
    assert not handlers, f"{name}: event-handler attributes were set: {handlers}"


@node
@pytest.mark.parametrize("name,source,marker", CASES, ids=[c[0] for c in CASES])
def test_the_markup_is_still_visible_as_text(name, source, marker):
    """It renders **as text** — it is not silently dropped.

    A renderer that deleted anything with a ``<`` in it would pass every assertion above and be a
    different, quieter bug: the user asks a model about HTML and gets an answer with holes in it,
    with nothing on screen to say so. The distinctive fragment has to survive into a text node.
    """
    result = render([(name, source)])[name]
    assert marker in result["text"], (
        f"{name}: the markup was dropped rather than shown as text. Rendered text was: "
        f"{result['text']!r}"
    )


@node
def test_the_probe_would_notice_an_element_that_was_actually_parsed():
    """The harness is not vacuously green.

    A test that reports "no ``img`` was created" is worthless if the harness could not observe one
    being created. This renders ordinary markdown that legitimately produces elements and asserts
    they show up in the report, which is the same channel an injected tag would arrive on.
    """
    result = render([("control", "**bold** and `code`\n\n- one\n- two")])["control"]
    assert "strong" in result["created"], result
    assert "code" in result["created"], result
    assert "ul" in result["created"] and "li" in result["created"], result
