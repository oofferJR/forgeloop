"""``forgeloop fleet`` — the command surface over :mod:`forgeloop.fleet`.

Every stage of the fleet is already a library: :mod:`~forgeloop.fleet.hardware` profiles the
machine, :mod:`~forgeloop.fleet.plan` turns a model reference into a launchable configuration,
:mod:`~forgeloop.fleet.session` turns that configuration into a running endpoint,
:mod:`~forgeloop.fleet.autotune` measures its neighbourhood and keeps the winner. This module adds
NO decision logic on top of them. It parses argv, calls one of those functions, and renders the
result. That division is deliberate and load-bearing: a CLI that quietly re-ranked, re-estimated or
re-interpreted would produce output that disagreed with the library's own, and the user would have
no way to tell which one was lying.

**Three renderings of the same object, and why there are three.**

* The **default** view is written for somebody who has a graphics card and a problem, not a mental
  model of block-quantized transformers. It contains no acronym, no format name, no flag name —
  the module enforces that on itself: :data:`PLAIN_BANNED_TERMS` is the list, :func:`plain_jargon`
  is the checker, and ``tests/test_fleet_cli.py`` runs it over the real output of every default
  view. That is a test, not a style guide, because the failure mode here is gradual: one "just this
  once" ``Q4_K_M`` in a table header and the plain view is gone.
* The **advanced** view (``--advanced``) is the debugging surface and uses the fleet's own
  vocabulary on purpose — VRAM, KV cache, gpu_layers, bits per weight — because its reader is
  looking for exactly those words. It is mostly a delegation to the records' own ``advanced()`` /
  block renderers.
* The **JSON** view (``--json``) writes ONE strict JSON object to stdout and moves every byte of
  human chatter to stderr, so ``forgeloop fleet plan X --json | jq .config`` works even while the
  planner is narrating what it is doing. Each command's documented key set is listed on its
  handler; the envelope is always ``{"command": ..., "ok": bool, ...}`` and carries ``"error"``
  when ``ok`` is false.

**Rich is optional, exactly as in** :mod:`forgeloop.ui`. It is imported lazily inside
:meth:`Out.table`, a failure to import falls through to an aligned plain-text table with identical
cell text, and ``--plain`` (or ``--json``) forces that path. Nothing in this module requires rich to
be installed, and no output depends on it being present.

**Consent, and what counts as consent.** Two things in this file cost the user something they
cannot get back cheaply: a download (gigabytes over their connection) and a launch (their GPU, for
as long as it runs). Both print what they are about to do — the size, the placement, the estimated
speed — and then ask. ``--yes`` is the only way to skip the question, a non-TTY stdin answers
"no" rather than hanging or assuming, and an offline machine is told so politely instead of
watching a socket time out. This is why :attr:`Deps.confirm` is an injection seam: a test that
could not decline a launch could not prove the launch was gated.

**Injection.** :class:`Deps` is the seam for the whole module. Every external effect — hardware
detection, planning, launching, the Hub, the benchmark, the two caches, the confirmation prompt,
the wait-for-Ctrl-C — is a field on it, defaulted lazily to the real implementation. ``main(argv,
deps=Deps(...))`` therefore runs the entire command surface with no subprocess, no socket and no
GPU, which is what makes ``tests/test_fleet_cli.py`` hermetic and fast.

**Honest limitations.**

* ``search`` annotates each hit with a fit verdict derived from the model's NAME (a parameter count
  parsed out of a marketing string) at one assumed format. It is a guess about a guess, it says so
  in the output and carries ``"basis": "estimated-from-name"`` in the JSON, and the only way to get
  a real answer is ``forgeloop fleet model <ref>``, which reads the actual file listing.
* ``scan`` without ``--bench`` reports no memory bandwidth at all rather than a spec-sheet figure.
  ``--bench`` spends about a second measuring one, and the result is labelled as measured.
* ``bench`` measures the configuration the cache says won. If nothing was ever tuned on this
  machine there is nothing to measure, and the command says so instead of inventing a baseline.
* Every speed shown before something has been measured is the planner's arithmetic, and every
  such line carries the word "estimated". The fleet's rule is that provenance travels with the
  number.

**Batch 13 — the two commands that make the rest reachable.**

``install`` and ``setup`` are here rather than in modules of their own for the same reason every
other handler is: they are renderings. :mod:`forgeloop.fleet.install` decides which llama.cpp build
this machine wants and fetches it; :mod:`forgeloop.fleet.assistant` decides what the setup
conversation may do. This file prints what those two are about to do, asks, and prints what they
did. It adds no policy of its own to either — in particular it never sets ``confirm=True`` on an
install except immediately after a human answered the question, and it never marks a setup stage
reached (:class:`forgeloop.fleet.assistant.loop.Goal` is the only thing allowed to do that, and it
only listens to tool results).

``setup`` is the one handler that owns a terminal for more than a moment, and two of its properties
are load-bearing rather than cosmetic:

* **It works with no key, no model and no network.** The bottom rung of
  :func:`forgeloop.fleet.assistant.backends.select_backend` is a scripted wizard with nothing behind
  it, and ``--no-llm`` pins it. A setup flow that needs a model in order to install a model would be
  unavailable to exactly the person it exists for.
* **It never blocks on a terminal that is not there.** A non-TTY stdin gets one paragraph explaining
  how to run it interactively and a non-zero exit, because a REPL that hangs in CI is worse than one
  that refuses.

**A note on what "plain" means for a model reference.** The default views were audited on this
machine in Batch 13 and two of them were found to be hiding the ANSWER in the name of avoiding
jargon: ``search`` printed "a publisher ForgeLoop recognises" where the repository id belonged, and
``model`` printed six rows of "high quality | 10.8 GB" that no human could tell apart or name to the
next command. Both are fixed here, and the rule they are fixed under is worth writing down, because
it is the rule the plain-view guarantee was always supposed to encode: *jargon-avoidance may not
delete information.* ``unsloth/gpt-oss-20b-GGUF`` is a NAME — the reader has to be able to copy it
into the next command — and :func:`is_model_reference` has always exempted it. A version label the
reader can pass back to ``fleet plan`` is likewise information, so the default table now carries one
(``v1``, ``v2``, ...) while the exact format tag stays in ``--advanced`` / ``--json`` where its
reader is.

**Batch 14 — the commands that make a running model reachable by everything else the user owns.**

Batches 12-13 got a model running at ``http://127.0.0.1:PORT/v1``, reachable by ForgeLoop and by
nothing else, because it had no authentication and spoke one API shape. :mod:`forgeloop.fleet.keys`
and :mod:`forgeloop.fleet.gateway` fixed both of those below this file. What this file adds is the
part the user actually touches:

* ``fleet key new|list|revoke|show`` — issue a credential, see what you have, withdraw one. The key
  is printed **once**, at creation, and that is not a policy this module enforces: the keystore
  holds a SHA-256 digest, so ``list`` and ``show`` *cannot* print a key even in ``--json``. The one
  asymmetry — ``key new --json`` does carry the plaintext — is documented in the parser's own help
  text, because a programmatic caller minting a key has nowhere else to get it.
* ``fleet serve --api-key / --no-auth / --lan / --port`` — put the authenticated, dual-shape front
  door in front of the model, optionally on the network. ``--lan`` without a key is refused with a
  paragraph rather than a warning, and a routable bind prints exactly what is being published, to
  whom, and in the clear, before the socket exists.
* ``fleet connect`` — the copy-pasteable setup for the OpenAI SDK, the Anthropic SDK, ``curl`` and
  the environment variables that almost everything else reads, built from the endpoint that is
  actually running.

Two rules run through all of it. The first: **a recipe the user must edit is a recipe that fails**,
so every value in every snippet comes from the live session — the real host, the real port, the real
model id, and the real key where ForgeLoop legitimately holds one. The second: **the key appears in
exactly one place**, which is why the recipes carry a conspicuous placeholder rather than a
plausible-looking fake when the plaintext is not in hand, and why the endpoint note this module
leaves on disk for a second terminal contains a port and a model id and no credential at all.

Where ForgeLoop does not know a tool's configuration format it says so and prints the environment
variables instead of inventing a schema — see :func:`unknown_tool_note`. A config file that nearly
works costs the reader more than no config file does.

None of it happens unless it is asked for: ``fleet serve`` with no new flag opens no listener, reads
no keystore and behaves exactly as it did in Batch 12.

PURE STDLIB.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

from forgeloop.fleet.types import (
    BenchmarkResult,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    Profile,
    RuntimeProfile,
    UserPreference,
    dc_to_dict,
)
from forgeloop.fleet.util import fmt_bytes, human_duration, pct

__all__ = [
    "ANTHROPIC_RECIPE_MAX_TOKENS",
    "DEFAULT_OPTIMIZE_BUDGET_S",
    "ENDPOINT_FILENAME",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "KEY_PLACEHOLDER",
    "MAX_KEY_LIFETIME_DAYS",
    "NO_AUTH_KEY",
    "PLAIN_BANNED_TERMS",
    "RECIPE_TOOLS",
    "SECONDS_PER_DAY",
    "SERVE_KEY_NAME",
    "SETUP_OPENING",
    "TOOL_NOTES",
    "TOOL_SENTENCES",
    "WORKLOAD_CHOICES",
    "Check",
    "Deps",
    "Endpoint",
    "Out",
    "Recipe",
    "backend_words",
    "build_parser",
    "connection_recipes",
    "doctor_checks",
    "format_recipes",
    "friendly_name",
    "is_model_reference",
    "main",
    "model_options",
    "plain_jargon",
    "resolve_reference",
    "status_summary",
    "unknown_tool_note",
    "version_label",
]

#: The runtime the fleet plans for. Duplicated from :data:`forgeloop.fleet.plan.DEFAULT_RUNTIME`
#: rather than imported, because importing ``plan`` pulls in the whole pipeline and this constant is
#: needed by ``forgeloop doctor``, which must stay cheap on a machine that has never used the fleet.
DEFAULT_RUNTIME: str = "llama.cpp"

#: Words the DEFAULT human view is not allowed to contain. Not a style preference — a contract,
#: checked by :func:`plain_jargon` and asserted in the test suite against the real rendered output.
#: The list is the vocabulary a user has to already know in order to parse the sentence; the
#: ``--advanced`` view uses all of it freely.
#:
#: The guarantee covers ForgeLoop's OWN prose. It does not cover a string the user typed: a
#: reference like ``bartowski/Qwen3-8B-GGUF`` is echoed verbatim in the "run this next" hints so the
#: command can be copied, and mangling it to protect the vocabulary would break the copy-paste,
#: which is worth more. Model NAMES that ForgeLoop chooses to display go through
#: :func:`friendly_name` and are clean.
PLAIN_BANNED_TERMS: Tuple[str, ...] = (
    "gguf", "quant", "quants", "quantization", "quantizations", "quantized",
    "kv", "ngl", "n_gpu_layers", "gpu_layers", "vram", "ubatch", "batch",
    "flash_attn", "tensor_split", "mmap", "mlock", "bpw", "tok/s", "ttft",
)

_JARGON_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in PLAIN_BANNED_TERMS) + r")\b", re.IGNORECASE
)

#: A quantization tag as it appears in a filename (``Q4_K_M``, ``IQ3_XXS``, ``Q8_0``). Format names
#: are jargon even though none of them literally contains the word "quantization", so the plain-view
#: check looks for the SHAPE as well as the words.
_QUANT_TAG_RE = re.compile(r"\b(?:IQ|Q)\d+(?:_[A-Z0-9]+)+\b", re.IGNORECASE)

#: Exit codes. ``0`` success; ``1`` the fleet could not do it (offline, nothing fits, declined,
#: launch failed); ``2`` is argparse's own usage error and is never returned by a handler.
EXIT_OK: int = 0
EXIT_FAILED: int = 1
EXIT_USAGE: int = 2

#: How long ``serve`` sleeps between liveness checks while holding the server up. Long enough to be
#: free, short enough that Ctrl-C feels immediate.
_SERVE_POLL_S: float = 0.5

#: Decode tokens for the short post-launch measurement ``serve`` runs unless ``--no-bench``. Small
#: on purpose: the goal is to replace an ESTIMATED speed with a measured one, not to characterise
#: the configuration — that is what ``optimize`` is for.
_SERVE_BENCH_TOKENS: int = 32

#: Wall-clock ceiling for that same measurement.
_SERVE_BENCH_BUDGET_S: float = 20.0

#: Default autotune budget for ``optimize``, in seconds. Roughly two model loads plus a handful of
#: measurements on a mid-range card — long enough to disagree with the analytic ranking, short
#: enough that a user will actually wait for it. A PRIOR about human patience, nothing more.
DEFAULT_OPTIMIZE_BUDGET_S: float = 120.0

# ---------------------------------------------------------------------------------------------
# Batch 14: keys, exposure and connection recipes
# ---------------------------------------------------------------------------------------------
#: Seconds in a day. ``key new --expires N`` is spelled in days because that is the unit a human
#: reaches for; :meth:`forgeloop.fleet.keys.KeyStore.create` takes seconds because that is the unit
#: arithmetic is done in. This constant is the whole conversion and it lives here so the CLI's unit
#: choice is visible rather than buried in a multiplication.
SECONDS_PER_DAY: float = 86_400.0

#: Ceiling on ``key new --expires``, in days — a century. **Not a security property and not a
#: recommendation**: it is the point past which the arithmetic stops being representable. ``--expires
#: 1e308`` parses as a perfectly good float, and the timestamp it produces overflows
#: :func:`time.gmtime` deep inside the keystore with an ``OverflowError`` — which is not a
#: :class:`~forgeloop.fleet.types.FleetError`, so it would reach the user as a traceback instead of
#: a sentence. A hundred years is longer than any credential on a personal machine should live, so
#: the bound costs nothing real and buys a comprehensible refusal.
MAX_KEY_LIFETIME_DAYS: float = 36_525.0

#: The address a LAN-bind probe *pretends* to talk to in order to learn which local interface the
#: OS would route through. TEST-NET-1 (RFC 5737), which is reserved for documentation and is
#: guaranteed never to be a real host — and the socket is a **UDP** socket, so ``connect()`` only
#: fills in a routing decision locally and **no packet is ever sent**. This is the standard trick
#: for "what is my LAN address"; ``socket.gethostbyname(gethostname())`` is the alternative and it
#: is wrong often enough to be useless (it answers ``127.0.1.1`` on Debian and picks an arbitrary
#: adapter on a machine with a VPN or WSL installed).
LAN_PROBE_TARGET: Tuple[str, int] = ("192.0.2.1", 9)

#: How long :meth:`Deps.reachable` waits for a TCP connect before calling an endpoint dead. Short
#: on purpose: the only endpoints it is ever pointed at are on this machine or on the LAN, where a
#: connect either completes in microseconds or is refused instantly. A PRIOR about what "the server
#: is gone" feels like, not a measurement.
PROBE_TIMEOUT_S: float = 0.5

#: Where ``serve`` records the endpoint it is currently serving, under the fleet cache root, so that
#: ``forgeloop fleet connect`` in a SECOND terminal can print recipes with the real port in them.
#:
#: **It is a hint, never a source of truth, and it holds no secret.** It carries the host, the port,
#: the model id and the public key ids — never a key, because a key on disk in a world-readable
#: cache file is a key that leaks. ``serve`` removes it when it stops, and every reader probes the
#: port before believing it, because a process killed with SIGKILL leaves the file behind.
ENDPOINT_FILENAME: str = "endpoint.json"

#: Bumped when the shape of that file changes incompatibly. A reader that does not recognise the
#: version ignores the file rather than guessing at it.
ENDPOINT_SCHEMA_VERSION: int = 1

#: The label put on a key ``serve`` mints for itself when the keystore is empty. Named so that
#: ``forgeloop fleet key list`` shows where it came from and the user can revoke it without having
#: to remember which terminal it was issued in.
SERVE_KEY_NAME: str = "forgeloop fleet serve"

#: Recipe ids :func:`connection_recipes` can produce, in the order they are printed. ``env`` leads
#: because it is the one that works for software ForgeLoop has never heard of.
RECIPE_TOOLS: Tuple[str, ...] = ("env", "env-powershell", "openai", "anthropic", "curl")

#: Tools ForgeLoop can say something TRUE and SPECIFIC about, mapped to the quirk. Deliberately
#: short. The rule for adding a row is that the note must be checkable against that tool's own
#: documentation or source — an invented config-file schema that nearly works costs the reader more
#: than no config file at all, because they will believe it and debug the wrong thing. Everything
#: not on this list gets the environment-variable form and an honest sentence saying so.
TOOL_NOTES: Dict[str, str] = {
    "openai": "the OpenAI SDK requires a NON-EMPTY api_key even when the server does not check "
              "one, and its base_url must already end in /v1 (it appends /chat/completions).",
    "anthropic": "the Anthropic SDK's base_url is the ROOT, not /v1 — it appends /v1/messages "
                 "itself — and it authenticates with an x-api-key header rather than a bearer "
                 "token. The ForgeLoop gateway accepts both. A reasoning model answers with a "
                 "`thinking` block BEFORE the text one, so message.content[0] is usually not the "
                 "reply — loop over the blocks, and leave max_tokens room for the reasoning as "
                 "well as the answer or the whole budget goes to the thinking.",
    "curl": "the two shapes want different headers: Authorization: Bearer for /v1/chat/completions, "
            "x-api-key plus anthropic-version for /v1/messages.",
    "env": "OPENAI_BASE_URL is read by openai-python 1.x and by most things built on it; "
           "OPENAI_API_BASE is the older spelling that openai-python 0.x, LiteLLM and a lot of "
           "editor plugins still read. Setting BOTH is why this recipe works in more places than "
           "either one alone.",
}

#: The placeholder written where a key belongs when ForgeLoop does not have the plaintext. It is
#: deliberately NOT key-shaped: a recipe that looks copy-pasteable and is not costs more than one
#: that obviously has a hole in it.
KEY_PLACEHOLDER: str = "PASTE_YOUR_KEY_HERE"

#: What an unauthenticated endpoint's recipes put in the api_key field. Not a credential and not
#: checked by anything — it is there because the OpenAI SDK refuses to construct a client with an
#: empty key, so a recipe that left it out would fail before it reached the server.
NO_AUTH_KEY: str = "not-needed"

#: ``max_tokens`` in the Anthropic-shaped recipes. Not decoration and not a taste: the Messages API
#: requires the field, and a reasoning model — which is what this fleet recommends and launches by
#: default — spends its budget on the ``thinking`` block first.
#:
#: **Measured, against a live ``fleet serve`` of Qwen3-4B-Q4_K_M asking the recipe's own question**
#: ("Say hello in five words."): at 256 every reply came back ``content=['thinking']`` with
#: ``stop_reason='max_tokens'`` and no answer at all; at 1024 two runs in four still ended at
#: ``max_tokens``; the runs that DID finish used 549 and 579 output tokens. So the answer needs
#: roughly 600 and the reasoning is long-tailed. 2048 is ~3.4x the observed completion cost, which
#: clears the tail without making a first request feel slow.
#:
#: It is a budget, not a guarantee — a model can ruminate past any number — which is exactly why
#: :func:`_recipe_anthropic` prints ``stop_reason`` when no text block arrives instead of printing
#: nothing. A recipe whose failure mode is an empty terminal teaches the user that their endpoint is
#: broken when it is working.
ANTHROPIC_RECIPE_MAX_TOKENS: int = 2048


#: Characters that make a whitespace-delimited token a PATH or a REPOSITORY rather than a word.
#: The backslash is here for Windows paths (``D:\models\Qwen3-8B-Q4_K_M.gguf``).
_REFERENCE_SEPARATORS: str = "/\\"

_BANNED_LOWER = frozenset(t.lower() for t in PLAIN_BANNED_TERMS)


def is_model_reference(token: str) -> bool:
    """Is this whitespace-delimited token a model reference rather than a word of English?

    True for ``owner/repo``, ``owner/repo:Q4_K_M``, a ``https://huggingface.co/...`` URL, a bare
    ``model-Q4_K_M.gguf`` filename, and any filesystem path. False for ordinary prose — including
    ``tok/s``, which contains a slash and is jargon anyway: the banned list is consulted FIRST, so
    no term on it can buy itself an exemption by looking path-shaped.

    Deliberately a whole-token test rather than a sub-token pattern. A regex allowed to start
    matching in the middle of a word will happily exempt ``ok/s`` out of ``tok/s`` and leave a
    stray ``t`` behind — the sort of quietly-wrong filter that makes the entire plain-view rule
    untrustworthy, which is worse than not having the rule."""
    tok = str(token or "").strip().strip("`'\"(),;:")
    if not tok:
        return False
    if tok.lower() in _BANNED_LOWER:
        return False
    if any(sep in tok for sep in _REFERENCE_SEPARATORS):
        return True
    return tok.lower().endswith(".gguf")


def plain_jargon(text: str) -> List[str]:
    """Every banned term (and quantization tag) appearing in ``text``, lowercased and sorted.

    An empty list means the text is safe for the default view. This is the checker the test suite
    points at the real output of every default rendering — see :data:`PLAIN_BANNED_TERMS` for why
    the rule is enforced mechanically rather than by review.

    **Model references are exempt, and that exemption is a stated line, not a loophole.** The rule
    here is "ForgeLoop does not speak jargon at a beginner", not "the letters G-G-U-F never
    appear". ``Qwen/Qwen3-4B-GGUF`` is the name of a repository, and
    ``forgeloop fleet serve Qwen/Qwen3-4B-GGUF`` is a command the reader has to type character for
    character; mangling either to satisfy a word filter hands them something that does not run,
    which is worse than the word. So tokens for which :func:`is_model_reference` holds are dropped
    before matching. A bare ``Q4_K_M`` in prose carries no separator and no ``.gguf``, so it is
    still caught — and that is the case the rule actually exists for."""
    kept = " ".join(t for t in str(text or "").split() if not is_model_reference(t))
    found = {m.group(1).lower() for m in _JARGON_RE.finditer(kept)}
    found |= {m.group(0).lower() for m in _QUANT_TAG_RE.finditer(kept)}
    return sorted(found)


# =============================================================================================
# Injection seam
# =============================================================================================
def resolve_reference(reference: str) -> str:
    """Expand a CATALOG ID (``qwen3-4b``) into a repository the hub stage can resolve.

    Two namespaces meet at this line and they do not overlap. ``fleet recommend`` speaks catalog
    ids — short, lowercase, jargon-free, and exactly what its output puts in front of the user.
    ``fleet plan`` / ``serve`` speak hub references — ``owner/repo``, a URL, or a path. Handing a
    catalog id straight to the hub produced ``HTTP 401 ... set HF_TOKEN`` against a repository that
    does not exist, which is both a dead end and a misleading one: the user's next move is to go
    hunting for a token they do not need.

    Anything that already looks like a reference — it has a separator, or it is a file on disk — is
    passed through untouched, so this can never come between a user and the exact thing they typed.
    A miss (no catalog, no such row, no GGUF repo on the row) also passes through untouched: the
    hub's own "no such model" is a better error than one invented here."""
    raw = str(reference or "").strip()
    if not raw or "/" in raw or chr(92) in raw or Path(raw).exists():
        return raw
    try:
        from forgeloop.fleet.catalog import load as load_catalog

        entry = load_catalog().get(raw.lower())
    except Exception:  # noqa: BLE001 - an unreadable catalog is a miss, never a failure
        return raw
    for repo in entry.gguf_repos:
        if str(repo or "").strip():
            return str(repo).strip()
    return raw


def _flush(stream: Any) -> None:
    """Best-effort flush. A stream that cannot be flushed (a test double, a closed pipe) is fine."""
    try:
        stream.flush()
    except Exception:  # noqa: BLE001 - flushing is an ordering nicety, never a failure
        pass


def _default_confirm(question: str) -> bool:
    """Ask on a real terminal; answer "no" anywhere else.

    A non-interactive stdin (a pipe, a CI job, a subprocess) must not block waiting for a key that
    will never arrive, and it must not be read as agreement either — the whole point of the prompt
    is that somebody chose. So it declines, and the caller prints the ``--yes`` hint.

    **The prompt is written to stderr, not through ``input``'s own prompt argument.** ``input``
    writes its prompt to stdout unconditionally, and stdout under ``--json`` is the strict
    machine-readable channel that :meth:`Out.json_obj` promises is one parseable document. A
    ``Go ahead? [y/N] `` printed in front of it silently turned every ``--json`` run that reached a
    confirmation into unparseable output. Prompting on stderr is also what ``ssh`` and ``sudo`` do,
    and on a terminal — where both streams are the same device — it is indistinguishable."""
    stdin = getattr(sys, "stdin", None)
    try:
        interactive = bool(stdin is not None and stdin.isatty())
    except Exception:  # noqa: BLE001 - a closed/odd stdin is simply not interactive
        interactive = False
    if not interactive:
        return False
    try:
        # Flush stdout first. The question and the paragraph explaining it are written to different
        # streams, and stdout is block-buffered whenever it is not a terminal — so without this the
        # prompt overtakes the cost it is asking about, and `forgeloop fleet serve … | tee log`
        # shows a bare "Go ahead?" with nothing above it.
        _flush(sys.stdout)
        print(f"{question} [y/N] ", end="", file=sys.stderr, flush=True)
        answer = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("", file=sys.stderr)
        return False
    return answer in ("y", "yes")


def _default_wait(session: Any) -> None:
    """Hold a served session up until Ctrl-C or the server dies. Never raises."""
    try:
        while True:
            time.sleep(_SERVE_POLL_S)
            if not getattr(session, "handle", None) or not session.handle.alive:
                return
    except KeyboardInterrupt:
        return


@dataclass
class Deps:
    """Every external effect this module can have, as a replaceable callable.

    All fields default to ``None`` and are resolved LAZILY by the accessor methods below, which is
    what keeps ``forgeloop fleet cache --path`` from importing the hardware detector. Tests fill in
    fakes; nothing here reaches the network, a GPU or a subprocess until an accessor is called."""

    #: ``detect(quick: bool) -> HardwareProfile``
    detect: Optional[Callable[..., HardwareProfile]] = None
    #: ``plan(reference, **kwargs) -> forgeloop.fleet.plan.Plan``
    plan: Optional[Callable[..., Any]] = None
    #: ``start(plan_or_reference, **kwargs) -> forgeloop.fleet.session.Session``
    start: Optional[Callable[..., Any]] = None
    #: ``() -> HubClient``-shaped object (needs ``search_models``)
    hub: Optional[Callable[[], Any]] = None
    #: ``recommend(hardware, pref, top_k=N) -> list[Recommendation]``
    recommend: Optional[Callable[..., List[Any]]] = None
    #: ``get_adapter(name) -> RuntimeAdapter``
    adapter: Optional[Callable[[str], Any]] = None
    #: ``run_benchmark(handle, **kwargs) -> BenchmarkResult``
    benchmark: Optional[Callable[..., BenchmarkResult]] = None
    #: ``ensure_model(config, plan, **kwargs) -> InferenceConfig`` — the config with its
    #: ``model_path`` pointing at a file that exists here. Defaults to
    #: :func:`forgeloop.fleet.session.ensure_model`, the one owner of "where does this model live".
    #: ``serve`` and ``optimize`` get this for free by going through ``session.start``; ``bench``
    #: launches an adapter directly from a cached configuration and so has to ask for it.
    locate_model: Optional[Callable[..., InferenceConfig]] = None
    #: ``() -> ConfigStore``
    config_store: Optional[Callable[[], Any]] = None
    #: ``() -> BenchStore``
    bench_store: Optional[Callable[[], Any]] = None
    #: ``() -> bool`` — is the network forbidden right now?
    is_offline: Optional[Callable[[], bool]] = None
    #: ``(question) -> bool`` — the consent gate for downloads and launches.
    confirm: Optional[Callable[[str], bool]] = None
    #: ``(session) -> None`` — block while a served session runs.
    wait: Optional[Callable[[Any], None]] = None
    #: ``() -> Path`` — the fleet cache root.
    cache_root: Optional[Callable[[], Path]] = None

    # -- Batch 13: the runtime installer ------------------------------------------------------
    #: ``resolve_install(hardware=..., backend=..., version=...) -> InstallPlan``. Reads one small
    #: JSON document from the releases API and writes NOTHING, which is what makes it safe to call
    #: in order to fill in a consent prompt.
    resolve_install: Optional[Callable[..., Any]] = None
    #: ``install(hardware=..., confirm=..., backend=..., version=...) -> InstallResult``. Defaults
    #: to :func:`forgeloop.fleet.install.install_with_fallback`, which walks the backend ladder when
    #: a build installs but will not run. ``confirm=True`` is passed by exactly one line in this
    #: module, and only after a human answered.
    install: Optional[Callable[..., Any]] = None
    #: ``manual_instructions(backend, platform_tag) -> str`` — the never-a-dead-end fallback text.
    manual_instructions: Optional[Callable[..., str]] = None

    # -- Batch 13: the setup conversation -----------------------------------------------------
    #: ``select_backend(prefer, env, deps) -> AssistantBackend`` — which brain drives ``setup``.
    assistant_backend: Optional[Callable[..., Any]] = None
    #: ``() -> forgeloop.fleet.assistant.tools.Deps`` — the closed action set the conversation gets.
    assistant_tools: Optional[Callable[[], Any]] = None
    #: ``(backend, tools, **kwargs) -> Conversation``.
    conversation: Optional[Callable[..., Any]] = None
    #: ``(prompt) -> str`` — one line typed by the person. Raising ``EOFError`` ends the session.
    #: Injected by the test suite so a whole scripted setup runs with no terminal at all.
    read_line: Optional[Callable[[str], str]] = None
    #: ``() -> bool`` — is a human at a terminal right now? ``setup`` refuses rather than blocks
    #: when this is false, which is why it is a seam and not an inline ``isatty``.
    interactive: Optional[Callable[[], bool]] = None
    #: ``() -> object with record()/start()`` — the redacted local log of one setup. Defaults to
    #: :meth:`forgeloop.fleet.assistant.transcript.Transcript.open`. A seam so a test can inject a
    #: temp path, and so a host that must not write one can pass a callable returning ``None``.
    transcript: Optional[Callable[[], Any]] = None

    # -- Batch 14: keys, exposure, connection ---------------------------------------------------
    #: ``() -> KeyStore`` — the persisted set of issued API keys. Defaults to
    #: :class:`forgeloop.fleet.keys.KeyStore` rooted at :meth:`root`, so an injected ``cache_root``
    #: moves the keystore with it and a test never touches the user's real keys.
    keystore: Optional[Callable[[], Any]] = None
    #: ``() -> str`` — this machine's routable IPv4 address, or ``""`` when it cannot be determined.
    #: A seam because the default opens a UDP socket (see :data:`LAN_PROBE_TARGET`), and a command
    #: surface that could not be tested without one would be a command surface whose LAN gate was
    #: never tested.
    lan_address: Optional[Callable[[], str]] = None
    #: ``(host, port) -> bool`` — is something listening there? Used to tell a live endpoint from a
    #: stale :data:`ENDPOINT_FILENAME` record. Defaults to a short TCP connect.
    probe: Optional[Callable[[str, int], bool]] = None

    # -- accessors ----------------------------------------------------------------------------
    def detect_hardware(self, *, bench: bool = False) -> HardwareProfile:
        fn = self.detect
        if fn is None:
            from forgeloop.fleet import hardware as hardware_mod

            fn = hardware_mod.detect
        return fn(quick=not bench)

    def make_plan(self, reference: str, **kwargs: Any) -> Any:
        fn = self.plan
        if fn is None:
            from forgeloop.fleet import plan as plan_mod

            fn = plan_mod.plan
        return fn(resolve_reference(reference), **kwargs)

    def start_session(self, plan_or_reference: Any, **kwargs: Any) -> Any:
        fn = self.start
        if fn is None:
            from forgeloop.fleet import session as session_mod

            fn = session_mod.start
        return fn(plan_or_reference, **kwargs)

    def hub_client(self) -> Any:
        fn = self.hub
        if fn is None:
            from forgeloop.fleet.hub import HubClient

            fn = HubClient
        return fn()

    def recommend_models(self, hardware: HardwareProfile, pref: UserPreference,
                         top_k: int) -> List[Any]:
        fn = self.recommend
        if fn is None:
            from forgeloop.fleet import recommend as recommend_mod

            fn = recommend_mod.recommend
        return list(fn(hardware, pref, top_k=top_k))

    def get_adapter(self, name: str = DEFAULT_RUNTIME) -> Any:
        fn = self.adapter
        if fn is None:
            from forgeloop.fleet.runtimes import base as runtimes_base

            fn = runtimes_base.get_adapter
        return fn(name)

    def run_benchmark(self, handle: Any, **kwargs: Any) -> BenchmarkResult:
        fn = self.benchmark
        if fn is None:
            from forgeloop.fleet import bench as bench_mod

            fn = bench_mod.run_benchmark
        return fn(handle, **kwargs)

    def locate(self, config: InferenceConfig, the_plan: Any, **kwargs: Any) -> InferenceConfig:
        """``config`` with its model file resolved to a real path on this machine.

        Raises :class:`~forgeloop.fleet.types.FleetError` when the file is not here, which is the
        right outcome for the one caller: ``bench`` promises the user it will download nothing, so
        "the weights are gone" must be a refusal with a next step and not a launch that dies thirty
        seconds later inside llama-server."""
        fn = self.locate_model
        if fn is None:
            from forgeloop.fleet import session as session_mod

            fn = session_mod.ensure_model
        return fn(config, the_plan, **kwargs)

    def configs(self) -> Any:
        fn = self.config_store
        if fn is None:
            from forgeloop.fleet.cache import ConfigStore

            fn = ConfigStore
        return fn()

    def benches(self) -> Any:
        fn = self.bench_store
        if fn is None:
            from forgeloop.fleet.cache import BenchStore

            fn = BenchStore
        return fn()

    def offline(self) -> bool:
        fn = self.is_offline
        if fn is None:
            from forgeloop.fleet import hub as hub_mod

            fn = hub_mod.is_offline
        return bool(fn())

    def ask(self, question: str) -> bool:
        return bool((self.confirm or _default_confirm)(question))

    def hold(self, session: Any) -> None:
        (self.wait or _default_wait)(session)

    def root(self) -> Path:
        fn = self.cache_root
        if fn is None:
            from forgeloop.fleet import cache as cache_mod

            fn = cache_mod.cache_root
        return Path(fn())

    def key_store(self) -> Any:
        """The keystore. Rooted at :meth:`root` so ``cache_root`` moves it, not just the models.

        The default is constructed with ``root=`` rather than left to find the cache itself: a test
        that injected ``cache_root`` and then watched the CLI write to the developer's real
        ``~/.forgeloop/fleet/keys.json`` would be a test that damaged the machine it ran on.

        Named ``key_store`` and not ``keys`` on purpose, despite the sibling accessors being
        ``configs``/``benches``/``root``: an object with a ``keys()`` method looks like a mapping to
        anything that unpacks with ``**``, and :class:`Deps` gets passed around."""
        fn = self.keystore
        if fn is None:
            from forgeloop.fleet.keys import KeyStore

            return KeyStore(root=self.root())
        return fn()

    def lan_ip(self) -> str:
        """This machine's routable IPv4 address, or ``""`` when it cannot be determined.

        Opens a **UDP** socket toward :data:`LAN_PROBE_TARGET` and reads back the local address the
        OS picked. ``connect`` on a datagram socket only records a default destination — no packet
        leaves the machine, nothing is resolved, and there is nothing to time out — which is what
        makes this safe to call in a command that has promised not to touch the network.

        ``""`` on any failure, and every caller treats that as "do not bind anywhere routable".
        Refusing beats guessing here: the alternative is binding ``0.0.0.0`` — every interface,
        including the ones the user did not think about — because we could not name one."""
        fn = self.lan_address
        if fn is not None:
            return str(fn() or "").strip()
        import socket

        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(PROBE_TIMEOUT_S)
            sock.connect(LAN_PROBE_TARGET)
            return str(sock.getsockname()[0] or "").strip()
        except Exception:  # noqa: BLE001 - no route, no IPv4, a sandbox with no sockets
            return ""
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:  # noqa: BLE001
                    pass

    def reachable(self, host: str, port: int) -> bool:
        """Is something listening on ``host:port``? One TCP connect, :data:`PROBE_TIMEOUT_S` long.

        A connect and nothing more — no request is sent and no response is read, because the only
        question being asked is "is the endpoint recorded in :data:`ENDPOINT_FILENAME` still alive",
        and sending an HTTP request would mean deciding what to do about a 401 from a server that is
        very much alive. A refused connection answers instantly; there is no network here to wait on.

        ``False`` on any failure, including a malformed address, because every caller uses this to
        decide whether to say "and it is answering", and saying that wrongly is the bad direction."""
        fn = self.probe
        if fn is not None:
            try:
                return bool(fn(str(host), int(port)))
            except Exception:  # noqa: BLE001 - an injected probe must not crash a status line
                return False
        import socket

        try:
            with socket.create_connection((str(host), int(port)), timeout=PROBE_TIMEOUT_S):
                return True
        except Exception:  # noqa: BLE001 - refused, filtered, unroutable, or not a port at all
            return False

    def runtime_profile(self) -> RuntimeProfile:
        """Probe the default runtime, best effort. Never raises — an unprobeable runtime is a
        fact about the machine, not an error, and every caller here can render it."""
        try:
            return self.get_adapter(DEFAULT_RUNTIME).detect()
        except Exception as exc:  # noqa: BLE001 - a broken adapter must not take down `scan`
            return RuntimeProfile(name=DEFAULT_RUNTIME, available=False,
                                  notes=f"could not probe the local server ({exc})")

    # -- Batch 13 accessors --------------------------------------------------------------------
    def plan_install(self, **kwargs: Any) -> Any:
        """What an install WOULD do. One small HTTP GET; nothing is written."""
        fn = self.resolve_install
        if fn is None:
            from forgeloop.fleet import install as install_mod

            fn = install_mod.resolve_install
        return fn(**kwargs)

    def do_install(self, **kwargs: Any) -> Any:
        """Perform the install. The caller passes ``confirm=`` and owns that decision."""
        fn = self.install
        if fn is None:
            from forgeloop.fleet import install as install_mod

            fn = install_mod.install_with_fallback
        return fn(**kwargs)

    def manual(self, hardware: Optional[HardwareProfile] = None, backend: Any = None,
               platform_tag: str = "") -> str:
        """The by-hand instructions for this machine. Never raises and never returns empty.

        ``backend`` may be given directly; otherwise it is the build
        :func:`forgeloop.fleet.install.select_backend` would have chosen for ``hardware``, so the
        instructions name the asset the user actually wants rather than a generic one. Getting that
        wrong is not cosmetic — telling an NVIDIA owner to download the CPU bundle costs them a
        30x slowdown they have no way to notice.

        A CLI that could not print the way out because *the way out itself* failed to render would
        be the exact dead end :func:`forgeloop.fleet.install.manual_instructions` exists to prevent,
        so every step here degrades rather than escaping."""
        fn = self.manual_instructions
        spec: Any = backend
        tag = str(platform_tag or "")
        try:
            from forgeloop.fleet import install as install_mod

            if fn is None:
                fn = install_mod.manual_instructions
            if spec is None:
                spec = (install_mod.select_backend(hardware).spec if hardware is not None
                        else "cpu")
            if not tag and hardware is not None:
                tag = install_mod.platform_tag(hardware)
        except Exception:  # noqa: BLE001 - a machine we cannot classify still gets instructions
            spec = spec if spec is not None else "cpu"
        try:
            text = str(fn(spec, tag) or "") if fn is not None else ""
        except Exception:  # noqa: BLE001 - see the docstring: this is the fallback's fallback
            text = ""
        return text or (
            "Install the local model server by hand from "
            "https://github.com/ggml-org/llama.cpp/releases and point FORGELOOP_LLAMA_SERVER at it."
        )

    def pick_assistant(self, prefer: Optional[str] = None) -> Any:
        fn = self.assistant_backend
        if fn is None:
            from forgeloop.fleet.assistant import backends as backends_mod

            fn = backends_mod.select_backend
        return fn(prefer)

    def tool_surface(self) -> Any:
        fn = self.assistant_tools
        if fn is None:
            from forgeloop.fleet.assistant import tools as tools_mod

            fn = tools_mod.Deps
        return fn()

    def make_conversation(self, backend: Any, tools: Any, **kwargs: Any) -> Any:
        fn = self.conversation
        if fn is None:
            from forgeloop.fleet.assistant.loop import Conversation

            fn = Conversation
        return fn(backend, tools, **kwargs)

    def make_transcript(self, *, resume: bool = False) -> Any:
        """The setup log, or ``None`` if one cannot be opened.

        **One file per run.** The default name is
        :meth:`~forgeloop.fleet.assistant.transcript.Transcript.open`'s UTC stamp, not a fixed
        ``setup``. It used to be fixed, and a fixed name on an APPEND-ONLY log means every
        ``forgeloop setup`` this machine ever runs writes into the same file: it grows without
        bound, two unrelated sessions are indistinguishable inside it, and — the part that actually
        breaks something — replaying it rebuilds a :class:`~forgeloop.fleet.assistant.loop.Goal`
        from every run that ever happened, so a resumed setup would believe a server that started
        three weeks ago is still running.

        ``resume=True`` reopens the most recent log instead of starting a new one, which is what
        makes the appended records continue the same session rather than begin a second one. When
        there is nothing to reopen it falls back to a fresh log, because "there was no earlier
        setup" is a reason to start one, not to refuse. An INJECTED :attr:`transcript` is called
        as-is and ``resume`` does not reach it: a caller that supplied the log object has already
        chosen which file it is, and second-guessing that would make the seam untrustworthy.

        **Never raises.** A transcript is a diagnostic aid; a read-only cache directory, a full
        disk or a locked file is a reason to run the setup without a log, never a reason to refuse
        to set the machine up. The conversation loop applies the same rule to a transcript that
        breaks mid-run, so the two halves of "logging is best-effort" agree."""
        fn = self.transcript
        if fn is not None:
            try:
                return fn()
            except Exception:  # noqa: BLE001 - see the docstring
                return None
        try:
            from forgeloop.fleet.assistant.transcript import Transcript

            if resume:
                found = Transcript.resume_latest()
                if found is not None:
                    return found
            return Transcript.open()
        except Exception:  # noqa: BLE001 - see the docstring; a log is never worth a failed setup
            return None

    def ask_text(self, prompt: str) -> str:
        """One line from the person. ``EOFError`` / ``KeyboardInterrupt`` propagate; the REPL ends."""
        fn = self.read_line
        if fn is None:
            fn = input
        return str(fn(prompt))

    def is_interactive(self) -> bool:
        """Is there somebody at a terminal? An injected :attr:`read_line` counts as yes.

        The second half of that rule is what makes ``setup`` testable: a caller that supplied a way
        to answer questions has, by supplying it, said that answers will arrive."""
        fn = self.interactive
        if fn is not None:
            return bool(fn())
        if self.read_line is not None:
            return True
        try:
            return bool(sys.stdin is not None and sys.stdin.isatty())
        except Exception:  # noqa: BLE001 - a closed/odd stdin is simply not interactive
            return False


# =============================================================================================
# Output
# =============================================================================================
#: Typographic characters this module (and the records it prints) uses, mapped to ASCII that means
#: the same thing. Applied ONLY when the destination console cannot encode the original — a Windows
#: console still defaulting to cp1252 would otherwise render every em dash as ``?``, which looks
#: like a bug in ForgeLoop rather than a limit of the terminal. Same problem :mod:`forgeloop.ui`
#: solves with ``_supports_unicode``; solved here at the output boundary instead of at every call
#: site, so text produced elsewhere (``Plan.summary()``, a recovery narration) is covered too.
_ASCII_FALLBACKS: Dict[int, str] = {
    ord("—"): "-",    # em dash
    ord("–"): "-",    # en dash
    ord("·"): "-",    # middle dot
    ord("→"): "->",
    ord("←"): "<-",
    ord("‘"): "'", ord("’"): "'",
    ord("“"): '"', ord("”"): '"',
    ord("…"): "...",
    ord("×"): "x",
    ord("█"): "#", ord("░"): ".",
}


def _stream_is_utf8(stream: Any) -> bool:
    """Can this stream encode the whole of Unicode? Evaluated live, per write, never cached.

    Mirrors :func:`forgeloop.ui._supports_unicode` — the stream at import time is not necessarily
    the stream being written to (a captured ``StringIO`` reports no encoding, a redirected pipe may
    be cp1252, a real terminal is usually utf-8)."""
    return "utf" in (getattr(stream, "encoding", None) or "").lower()


def _encodable(text: str, stream: Any) -> str:
    """``text``, downgraded to ASCII typography unless the destination is utf-8.

    The rule is :mod:`forgeloop.ui`'s, and the reason it is "not utf-8" rather than "cannot encode
    this character" is a Windows-specific trap: cp1252 encodes U+2014 EM DASH perfectly well as
    byte 0x97, and the console then renders that byte as ``?`` because its active code page is 437.
    An encode check therefore passes while the user still sees a question mark. Assuming ASCII
    unless we positively know the sink is utf-8 is the only rule that is right in both cases."""
    if _stream_is_utf8(stream):
        return text
    downgraded = text.translate(_ASCII_FALLBACKS)
    encoding = getattr(stream, "encoding", None)
    if not encoding:
        return downgraded
    try:
        downgraded.encode(encoding)
        return downgraded
    except (UnicodeEncodeError, LookupError):
        # Something exotic survived (a CJK model name on a cp1252 console). Replacement characters
        # are the honest outcome here: the console genuinely cannot show it.
        return downgraded.encode(encoding, errors="replace").decode(encoding, errors="replace")


class Out:
    """The one place that decides where a line goes and whether it may use rich.

    Two channels, and the split is the whole reason this class exists: ``line()`` is the RESULT
    (stdout in human mode, stderr in JSON mode so it cannot corrupt the document) and ``note()`` is
    CHATTER (always stderr). ``json_obj()`` writes the single JSON document to stdout and is a
    no-op outside JSON mode, so a handler can call it unconditionally.

    Every write funnels through :meth:`_write`, which downgrades characters the destination console
    cannot encode (see :func:`_encodable`)."""

    def __init__(self, *, json_mode: bool = False, plain: bool = False, advanced: bool = False,
                 stdout: Optional[TextIO] = None, stderr: Optional[TextIO] = None) -> None:
        self.json_mode = bool(json_mode)
        # JSON mode implies plain: box-drawing characters in a chatter stream are noise, and the
        # result stream must stay a single parseable document.
        self.plain = bool(plain) or self.json_mode
        self.advanced = bool(advanced)
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.stderr: TextIO = stderr if stderr is not None else sys.stderr

    # -- channels -----------------------------------------------------------------------------
    @property
    def human(self) -> TextIO:
        """Where human-readable result text goes."""
        return self.stderr if self.json_mode else self.stdout

    def _write(self, text: str, stream: TextIO) -> None:
        """Write one line and **flush it**.

        The flush is not a nicety. Python block-buffers a stream that is not a terminal, so every
        line written here sits in an 8 KB userspace buffer until the buffer fills or the process
        exits — and ``forgeloop fleet serve`` does not exit: it prints the endpoint and then blocks
        in :meth:`Deps.hold` holding the model up, potentially for hours. Piped anywhere at all
        (``| tee session.log``, a supervisor capturing output, a parent process reading the port to
        configure a client) the output therefore never arrives. Measured: a child printing a JSON
        document and sleeping delivers zero bytes for the whole sleep.

        Every write goes through this method, so flushing here fixes the human path, the chatter
        path and — via :meth:`json_obj` — the machine-readable one, in one place. It costs a
        syscall per line on a command surface that prints tens of lines."""
        print(_encodable(text, stream), file=stream)
        _flush(stream)

    def line(self, text: str = "") -> None:
        self._write(text, self.human)

    def block(self, text: str) -> None:
        if text:
            self._write(text, self.human)

    def note(self, text: str) -> None:
        """Progress/context chatter. Always stderr, in every mode."""
        self._write(text, self.stderr)

    def error(self, text: str) -> None:
        self._write(f"error: {text}", self.stderr)

    def raw(self, text: str) -> None:
        """One undecorated line on stdout regardless of mode — for values meant to be piped."""
        self._write(text, self.stdout)

    def json_obj(self, payload: Dict[str, Any]) -> None:
        """Write the single machine-readable document. No-op unless ``--json``.

        ``ensure_ascii`` is turned ON when stdout cannot encode utf-8, because a ``\\uXXXX`` escape
        is LOSSLESS while the transliteration :func:`_encodable` applies to human text is not — and
        the machine-readable channel must never quietly alter a model id."""
        if not self.json_mode:
            return
        text = json.dumps(payload, indent=2, sort_keys=False,
                          ensure_ascii=not _stream_is_utf8(self.stdout))
        print(text, file=self.stdout)
        # Flushed for the reason given in _write, and it matters most HERE: `fleet serve --json`
        # prints this document and then blocks holding the model up, so a caller that started it to
        # read the endpoint back — the entire point of a machine-readable serve — waits forever on
        # a buffer instead of parsing a document that was written seconds ago.
        _flush(self.stdout)

    # -- tables -------------------------------------------------------------------------------
    def table(self, headers: Sequence[str], rows: Sequence[Sequence[Any]],
              title: str = "", ratios: Sequence[int] = ()) -> None:
        """Render a table through rich when it is available, else as aligned plain text.

        Cell TEXT is identical either way, which is what lets the test suite assert on content
        while running in ``--plain``. Any rich failure falls through to the plain path rather than
        propagating: a table is presentation, and presentation must never take down a command.

        ``ratios`` gives a column more than its even share of the terminal. It exists for one real
        problem: rich divides the width evenly and then FOLDS, so a column holding the string the
        user is meant to copy — a repo id under a header that literally says "copy this" — gets
        broken across two lines. Folding is lossless, so this is a readability fix rather than a
        correctness one, and it stays folding rather than becoming ``no_wrap`` deliberately:
        ``no_wrap`` makes rich CROP with an ellipsis, which would turn an awkward id into a wrong
        one. Ignored by the plain path, which never wraps at all."""
        # Downgrade here rather than at each print: rich writes to the stream itself, so a cell
        # handed to it raw would bypass _encodable and reach a cp1252 console as "?".
        rows = [[_encodable("" if c is None else str(c), self.human) for c in row] for row in rows]
        headers = [_encodable(str(h), self.human) for h in headers]
        title = _encodable(title, self.human)
        # A label/value table has no meaningful column names; drawing an empty header row and a
        # rule under it would be pure noise.
        headed = any(str(h).strip() for h in headers)
        if not self.plain:
            try:
                from rich.console import Console
                from rich.table import Table

                console = Console(file=self.human)
                tbl = Table(title=title or None, title_justify="left", show_edge=False,
                            show_header=headed, header_style="bold", pad_edge=False)
                # Ratios are applied only on a terminal with room to honour them. A ratio divides
                # the available width by proportion and ignores what is in the cell, so on a narrow
                # console it takes space from a column holding a NUMBER and folds it in half
                # ("6,320,5 / 42") — a reader can misread that, and trading a folded identifier for
                # a folded quantity is not an improvement. Below the threshold the table is laid out
                # exactly as it was before ratios existed.
                try:
                    wide = int(console.width) >= _TABLE_RATIO_MIN_WIDTH
                except Exception:  # noqa: BLE001 - a console that will not report a width
                    wide = False
                shares = [int(r) for r in ratios] if wide else []
                for index, head in enumerate(headers):
                    share = shares[index] if index < len(shares) else 0
                    extra: Dict[str, Any] = {"ratio": share} if share > 0 else {}
                    tbl.add_column(str(head), overflow="fold", **extra)
                if any(s > 0 for s in shares):
                    tbl.expand = True  # ratios are only honoured on an expanding table
                for row in rows:
                    tbl.add_row(*row)
                console.print(tbl)
                return
            except Exception:  # noqa: BLE001 - rich absent or unhappy -> plain text
                pass
        if title:
            self.line(title)
        self.line(_plain_table(headers, rows, headed=headed))


#: Narrowest console on which :meth:`Out.table` will honour ``ratios``. Below it every column is
#: already fighting for characters and a proportional split makes the loser unreadable rather than
#: merely folded, so the even division is the better of two bad layouts.
_TABLE_RATIO_MIN_WIDTH: int = 96


def _plain_table(headers: Sequence[str], rows: Sequence[Sequence[Any]],
                 headed: bool = True) -> str:
    """Column-aligned plain text. Deterministic, dependency-free, and safe on any console."""
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    width = max(len(r) for r in cells)
    for row in cells:
        row.extend([""] * (width - len(row)))
    widths = [max(len(row[i]) for row in cells) for i in range(width)]

    def fmt(row: Sequence[str]) -> str:
        return "  ".join(row[i].ljust(widths[i]) for i in range(width)).rstrip()

    out = []
    if headed:
        out += ["  " + fmt(cells[0]), "  " + "  ".join("-" * w for w in widths)]
    out += ["  " + fmt(row) for row in cells[1:]]
    return "\n".join(out)


# =============================================================================================
# Plain-language helpers
#
# These exist so the default view can describe a decision without naming the machinery. They are
# cosmetic and lossy by construction; the advanced view prints the underlying values verbatim.
# =============================================================================================
def friendly_name(text: str) -> str:
    """A model name safe for the default view: no extension, no shard suffix, no format tag.

    ``bartowski/Qwen_Qwen3-8B-GGUF`` -> ``Qwen3-8B``; ``Qwen3-8B-Q4_K_M-00001-of-00002.gguf`` ->
    ``Qwen3-8B``. Lossy on purpose — the exact repo id and filename are what ``--advanced`` and
    ``--json`` are for."""
    from forgeloop.fleet.quant import parse_quant, strip_shard_suffix

    raw = str(text or "").strip().replace("\\", "/")
    if not raw:
        return ""
    stem = strip_shard_suffix(raw)
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    stem = stem.rsplit("/", 1)[-1]
    tag = parse_quant(raw)
    if tag:
        stem = re.sub(r"[-._]?" + re.escape(tag) + r"[-._]?", "-", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[-._]?gguf$", "", stem, flags=re.IGNORECASE)
    # Repos are commonly named ``Owner_Model-...``; the duplicated owner adds nothing here.
    stem = stem.replace("_", "-")
    stem = re.sub(r"-{2,}", "-", stem).strip("-. ")
    return stem or raw


#: Quality bands for the default view, highest first. The boundaries are read off the quant
#: registry's ``quality_prior``, which is itself a PRIOR (see
#: :class:`~forgeloop.fleet.types.QuantProfile`) — so these labels describe a BELIEF about relative
#: quality, not a measured evaluation, and the default view says so once per table.
_QUALITY_BANDS: Tuple[Tuple[float, str], ...] = (
    (0.995, "practically the original"),
    (0.98, "very high quality"),
    (0.95, "high quality"),
    (0.90, "balanced"),
    (0.80, "smaller, some quality lost"),
    (0.0, "smallest, noticeably rougher"),
)


def _quality_label(quant_name: str) -> str:
    """A jargon-free quality band for a format name, or ``"unknown quality"``."""
    try:
        from forgeloop.fleet.quant import get as quant_get

        prior = float(quant_get(quant_name).quality_prior)
    except Exception:  # noqa: BLE001 - an unknown tag is a legitimate, common state
        return "unknown quality"
    for floor, label in _QUALITY_BANDS:
        if prior >= floor:
            return label
    return "unknown quality"


def _speed_phrase(tps: Optional[float]) -> str:
    """A decode rate as a sentence fragment, without the ``tok/s`` abbreviation.

    Mirrors :func:`forgeloop.fleet.plan._speed_words` deliberately — the two views must not
    describe the same number differently — including the sub-1/s inversion, because "0.4 tokens a
    second" reads as a rounding artifact while "2.5 seconds per token" reads as the warning it is."""
    try:
        rate = float(tps)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "at an unknown speed"
    if not (rate > 0) or rate != rate:
        return "at a speed ForgeLoop could not estimate"
    if rate < 1.0:
        return f"about {1.0 / rate:.1f} seconds for each token it writes"
    return f"about {rate:.0f} tokens a second"


def _gpu_words(hardware: HardwareProfile) -> str:
    """The graphics situation in one clause, without naming the acronym for its memory."""
    gpu = hardware.primary_gpu
    if gpu is None or int(gpu.vram_total_bytes) <= 0:
        return "none ForgeLoop can use — models will run on the processor"
    where = "shared with the system" if gpu.unified_memory else "of its own memory"
    extra = ""
    if len(hardware.gpus) > 1:
        extra = f" (+{len(hardware.gpus) - 1} more)"
    return f"{gpu.name or 'a graphics card'} — {fmt_bytes(gpu.vram_total_bytes)} {where}{extra}"


#: Plain-language descriptions of each llama.cpp build target, written as an answer to "why THIS
#: download?". They name the hardware the build is for and the software layer it drives, and they
#: deliberately do not rank the backends: a user reading "through Vulkan" should not come away
#: believing ForgeLoop settled for something. See
#: :func:`forgeloop.fleet.install.select_backend` — Vulkan on an AMD card is the RIGHT answer, not a
#: consolation prize, and the wording here has to agree with that or the CLI is arguing with the
#: library in front of the user.
#:
#: ``{gpu}`` is filled with the primary graphics card's name, or a generic phrase when it has none.
_BACKEND_WORDS: Dict[str, str] = {
    "cuda": "{gpu}, using its CUDA support — the fastest option on this machine",
    "hip": "{gpu}, using AMD's ROCm support",
    "sycl": "{gpu}, using Intel's oneAPI support",
    "vulkan": "{gpu}, through Vulkan — it needs only the display driver you already have",
    "metal": "this Mac's built-in graphics, through Metal (there is no other macOS build)",
    "cpu": "this machine's processor — ForgeLoop found no graphics card it can drive",
}


def backend_words(spec: Any, hardware: Optional[HardwareProfile] = None) -> str:
    """One clause naming what a llama.cpp build is FOR, in words a beginner can check.

    Takes anything with a ``backend`` attribute (a
    :class:`~forgeloop.fleet.install.BackendSpec`, a :class:`~forgeloop.fleet.install.BackendChoice`)
    or a bare backend name, so a caller does not have to reach inside the installer's records.

    This is presentation over :func:`forgeloop.fleet.install.select_backend`'s decision, never a
    second decision: an unrecognised backend name is echoed rather than being mapped to a guess,
    because inventing a friendly sentence for a build ForgeLoop does not understand is how a CLI
    ends up describing a CUDA download as a CPU one."""
    name = str(getattr(spec, "backend", "") or spec or "").strip().lower()
    gpu = None if hardware is None else hardware.primary_gpu
    gpu_name = (getattr(gpu, "name", "") or "").strip() if gpu is not None else ""
    if not gpu_name:
        gpu_name = "the graphics card in this machine"
    else:
        gpu_name = f"your {gpu_name}"
    template = _BACKEND_WORDS.get(name)
    if template is None:
        return f"the {name or 'default'} build for this machine"
    return template.format(gpu=gpu_name)


def _usable_words(hardware: HardwareProfile) -> str:
    """How much memory a local model may actually spend here, in plain words."""
    from forgeloop.fleet import feasibility as feas

    card = feas.usable_vram_bytes(hardware)
    ram = feas.usable_ram_bytes(hardware)
    parts = []
    if card > 0:
        parts.append(f"{fmt_bytes(card)} on the graphics card")
    if ram > 0:
        parts.append(f"{fmt_bytes(ram)} of system memory")
    return ", ".join(parts) or "ForgeLoop could not work out how much memory it may use"


# =============================================================================================
# Shared argument handling
# =============================================================================================
def _preference(args: argparse.Namespace) -> UserPreference:
    """Turn the shared flags into a :class:`~forgeloop.fleet.types.UserPreference`.

    ``--make-it-run`` is not merely a profile: it also unlocks the extreme execution modes, because
    a user who typed it has said, in words, that they would rather have a slow endpoint than none.
    Nothing else in the CLI sets ``allow_extreme``."""
    make_it_run = bool(getattr(args, "make_it_run", False))
    name = "make_it_run" if make_it_run else str(getattr(args, "profile", "balanced") or "balanced")
    try:
        profile = Profile(name)
    except ValueError:
        profile = Profile.BALANCED
    context = getattr(args, "context", None)
    use_cases = _use_cases(getattr(args, "use_case", None))
    return UserPreference(
        profile=profile,
        use_cases=use_cases,
        context_target=int(context) if context else None,
        allow_download=not bool(getattr(args, "offline", False)),
        allow_extreme=make_it_run,
    )


def _use_cases(raw: Optional[str]) -> Dict[str, float]:
    """``"code,tools"`` -> ``{"code": 1.0, "tools": 1.0}``; empty input -> ``{}``.

    Equal weights, because a comma-separated list carries no ranking. A user who wants weighting
    can call :func:`forgeloop.fleet.recommend.recommend` directly; inventing a decay over list
    position would be a decision the user did not make."""
    if not raw:
        return {}
    return {part.strip(): 1.0 for part in str(raw).split(",") if part.strip()}


def _fail_payload(command: str, message: str, **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"command": command, "ok": False, "error": message}
    payload.update(extra)
    return payload


def _refuse_offline(out: Out, command: str, what: str) -> int:
    """The polite offline refusal. One message, one exit code, one place."""
    message = (
        f"ForgeLoop is offline, so it cannot {what}. Unset FORGELOOP_OFFLINE (and HF_HUB_OFFLINE) "
        f"to let it reach the network, or work with a model you already have on this machine."
    )
    out.json_obj(_fail_payload(command, message, offline=True))
    out.error(message)
    return EXIT_FAILED


def _declined(out: Out, command: str, **extra: Any) -> int:
    """The user said no (or could not be asked). Nothing was downloaded and nothing was started."""
    message = "nothing was downloaded and nothing was started"
    out.json_obj(_fail_payload(command, message, declined=True, **extra))
    out.note(f"  {message} — re-run with --yes to skip this question.")
    return EXIT_FAILED


# =============================================================================================
# Keys, endpoints and connection recipes
#
# Batch 14's deliverable is not "the fleet can authenticate" — that is :mod:`forgeloop.fleet.keys`
# and :mod:`forgeloop.fleet.gateway`, and both were finished before this file was touched. The
# deliverable is that a user with a model running can point SOMETHING ELSE at it in under a minute,
# and the thing standing between them and that is not cryptography, it is four lines of
# configuration they have to get exactly right. So this section builds those four lines from the
# session that is actually running: the real host, the real port, the real model id and, where
# ForgeLoop legitimately has it, the real key.
#
# The rule everything here obeys: **a recipe the user must edit is a recipe that fails.** A base URL
# with a placeholder port gets pasted with the placeholder still in it. So a value is either real or
# it is conspicuously not (:data:`KEY_PLACEHOLDER`), and when it is not, the text says why in the
# same breath.
#
# The second rule, which is the reason this is careful rather than merely useful: **the key appears
# in exactly one place, at the user's request, and nowhere else.** Not in ``--json`` for any command
# but ``key new``, not in the endpoint record on disk, not in a log line, not in an exception, not
# on a command line. Every function below that can see a plaintext says what it does with it.
# =============================================================================================
@dataclass(frozen=True, repr=False)
class Endpoint:
    """Everything a connection recipe needs to be pasteable, resolved from a real running server.

    Built by :func:`_serve_endpoint` from a live :class:`forgeloop.fleet.session.Session`, or by
    :func:`_endpoint_from_record` from the small JSON note ``serve`` leaves behind for a second
    terminal. Both routes fill in the same fields, which is what lets ``serve`` and ``connect``
    print the same recipes — the only difference being the key, which only the live path can hold.

    **:attr:`api_key` is the one field that is a secret, and it is handled as one.** It holds a
    plaintext only when THIS process minted the key moments ago; the keystore cannot produce one
    (it stores a SHA-256 digest), so a returning user's endpoint carries ``""`` here and the recipes
    print :data:`KEY_PLACEHOLDER` with an explanation instead of pretending. The field is excluded
    from :meth:`to_dict` by construction — that method lists its keys one by one rather than walking
    the dataclass — and ``repr`` is overridden, because a frozen dataclass's generated ``repr`` is
    exactly the thing that puts a credential into a pytest assertion diff, a logging call and a
    traceback frame."""

    openai_base_url: str = ""
    anthropic_base_url: str = ""
    #: The id a client must send as ``"model"``. Derived from the GGUF file's stem by
    #: :func:`forgeloop.fleet.gateway.server.normalize_model_id`, which is the same value the
    #: gateway's own ``GET /v1/models`` reports — so a client that lists models and then names one
    #: is naming the thing this recipe told it to name.
    model: str = ""
    host: str = "127.0.0.1"
    port: int = 0
    auth_required: bool = True
    #: Public key ids that work right now. An id is a hash of a hash and authenticates nothing.
    key_ids: Tuple[str, ...] = ()
    #: The plaintext, IF this process minted it in this run. Never persisted, never in ``--json``.
    api_key: str = ""
    #: Why :attr:`api_key` is empty, in words, for the recipe to print. Empty when it is not.
    key_hint: str = ""
    #: ``exposure_notice()`` from the gateway, or ``""``. Plain words about who can reach this.
    exposure: str = ""

    def __repr__(self) -> str:
        """Never renders :attr:`api_key`. See the class docstring: a generated ``repr`` is a leak."""
        held = "held" if self.api_key else "not held"
        return (f"Endpoint({self.openai_base_url or '?'}, model={self.model or '?'}, "
                f"auth={'yes' if self.auth_required else 'no'}, key={held})")

    @property
    def has_key(self) -> bool:
        """Is there a real, pasteable key in this recipe?"""
        return bool(self.api_key)

    def key_text(self) -> str:
        """What goes in the ``api_key`` slot of a recipe — a real key, a placeholder, or a filler.

        Three cases and they are genuinely different:

        * **No authentication.** :data:`NO_AUTH_KEY`. Not a credential; it is there because the
          OpenAI SDK refuses to construct a client with an empty ``api_key`` and a recipe that
          omitted it would fail before it ever reached the server.
        * **Authentication, key in hand.** The key. This is the only place it is rendered.
        * **Authentication, key not in hand.** :data:`KEY_PLACEHOLDER`, which is deliberately not
          key-shaped so it cannot be mistaken for one that merely stopped working."""
        if not self.auth_required:
            return NO_AUTH_KEY
        return self.api_key or KEY_PLACEHOLDER

    def to_dict(self) -> Dict[str, Any]:
        """The ``--json`` shape. **Written field by field, and :attr:`api_key` is not one of them.**

        The same discipline :meth:`forgeloop.fleet.keys.ApiKey.to_dict` uses and for the same
        reason: an automatic encoder persists whatever attributes exist, so the day somebody adds a
        field it appears in the output without anyone deciding it should. Here a new field reaches
        ``--json`` only when a line is written in this method, which is the moment the question
        "is this safe to pipe into a file?" gets asked."""
        return {
            "openai_base_url": self.openai_base_url,
            "anthropic_base_url": self.anthropic_base_url,
            "model": self.model,
            "host": self.host,
            "port": int(self.port),
            "auth_required": bool(self.auth_required),
            "key_ids": list(self.key_ids),
            "exposure": self.exposure,
        }


@dataclass(frozen=True)
class Recipe:
    """One copy-pasteable block: what it is, the text to paste, and any quirk worth knowing.

    ``body`` is meant to survive a copy: the shell recipes parse under :mod:`shlex` and the Python
    recipes parse under :mod:`ast`, and the test suite asserts exactly that rather than eyeballing
    them. A recipe that does not parse is worse than no recipe, because the user assumes they broke
    it."""

    tool: str
    title: str
    body: str
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "title": self.title, "body": self.body, "note": self.note}


#: Spellings of a tool name that mean one of :data:`RECIPE_TOOLS`. Accepted because a user typing
#: ``--tool openai-python`` has said something unambiguous and should not be told it is unknown.
_TOOL_ALIASES: Dict[str, str] = {
    "openai-python": "openai", "openai-sdk": "openai", "openai_python": "openai", "oai": "openai",
    "anthropic-python": "anthropic", "anthropic-sdk": "anthropic", "claude": "anthropic",
    "claude-sdk": "anthropic", "messages": "anthropic",
    "sh": "env", "bash": "env", "zsh": "env", "shell": "env", "environment": "env",
    "env-vars": "env", "envvars": "env", "dotenv": "env",
    "powershell": "env-powershell", "pwsh": "env-powershell", "windows": "env-powershell",
    "ps": "env-powershell",
}


def _canonical_tool(name: str) -> str:
    """A ``--tool`` value reduced to one of :data:`RECIPE_TOOLS`, or ``""`` if it is not one."""
    key = str(name or "").strip().lower()
    if not key:
        return ""
    key = _TOOL_ALIASES.get(key, key)
    return key if key in RECIPE_TOOLS else ""


def unknown_tool_note(name: str) -> str:
    """What to say about a tool ForgeLoop does not know. **It does not invent a config format.**

    This sentence is the whole policy of this section made explicit. ForgeLoop knows the OpenAI SDK,
    the Anthropic SDK and ``curl`` because it can check what they do; it does not know the schema of
    every editor plugin's settings file, and a plausible-looking one that is subtly wrong costs the
    reader an afternoon and costs ForgeLoop their trust. The environment-variable form is the honest
    answer because it is the one thing nearly every client honours — most of them are built on one
    of the two SDKs, and both SDKs read these variables themselves."""
    label = str(name or "").strip() or "that tool"
    return (f"ForgeLoop does not know {label}'s configuration format and will not guess at one — a "
            f"config file that nearly works is worse than none. The environment variables below are "
            f"what almost everything honours, because almost everything is built on one of the two "
            f"SDKs and both read them. If {label} has its own 'base URL' or 'custom endpoint' box, "
            f"paste the same values into it.")


def connection_recipes(endpoint: Endpoint, *, tool: Optional[str] = None,
                       windows: Optional[bool] = None) -> List[Recipe]:
    """The copy-pasteable setup for one running endpoint. Pure — reads nothing, touches nothing.

    Every value in every body comes from ``endpoint``: the real host, the real port, the real model
    id, and the real key when :attr:`Endpoint.has_key`. Nothing is templated with a placeholder that
    the user is expected to notice and replace, except the key, which is marked as
    :data:`KEY_PLACEHOLDER` precisely so it cannot be missed.

    ``tool`` selects one recipe. An unrecognised name is not an error: it returns the
    environment-variable recipes carrying :func:`unknown_tool_note`, because "I do not know your
    editor plugin, here is the thing it almost certainly reads" is a useful answer and "unknown
    tool" is not.

    ``windows`` decides which environment-variable form leads. It defaults to what this machine is,
    and is a parameter so the ordering is testable on either OS."""
    on_windows = (os.name == "nt") if windows is None else bool(windows)
    wanted = _canonical_tool(tool) if tool else ""
    note = "" if (wanted or not tool) else unknown_tool_note(tool)

    builders: Dict[str, Callable[[Endpoint], Recipe]] = {
        "env": _recipe_env_posix,
        "env-powershell": _recipe_env_powershell,
        "openai": _recipe_openai,
        "anthropic": _recipe_anthropic,
        "curl": _recipe_curl,
    }
    if wanted:
        order = [wanted]
    elif note:
        # An unknown tool gets ONLY the environment form. Printing the SDK snippets underneath would
        # bury the one thing that answers their question in four things that do not.
        order = ["env-powershell", "env"] if on_windows else ["env", "env-powershell"]
    else:
        order = ["env-powershell", "env"] if on_windows else ["env", "env-powershell"]
        order += ["openai", "anthropic", "curl"]

    out: List[Recipe] = []
    for name in order:
        recipe = builders[name](endpoint)
        if note:
            recipe = replace(recipe, note=note)
        out.append(recipe)
    return out


def _recipe_env_posix(ep: Endpoint) -> Recipe:
    """The environment-variable form for ``bash``/``zsh``. The one that works for unknown tools.

    Both OpenAI spellings are set on purpose — see :data:`TOOL_NOTES` — and the Anthropic base URL
    is the ROOT while the OpenAI one ends in ``/v1``, which is the SDKs' asymmetry and not ours.

    The key is written unquoted, which is safe rather than lucky: a ForgeLoop key is
    :data:`~forgeloop.fleet.keys.KEY_PREFIX` plus ``[A-Za-z0-9_-]`` characters only, enforced at
    generation time precisely so it survives being written into a line-oriented file. Nothing in
    that set means anything to a shell."""
    key = ep.key_text()
    lines = [
        "# OpenAI-shaped tools (OpenCode, editor plugins, most agent frameworks)",
        f"export OPENAI_BASE_URL={ep.openai_base_url}",
        f"export OPENAI_API_BASE={ep.openai_base_url}",
        f"export OPENAI_API_KEY={key}",
        "",
        "# Anthropic-shaped tools (anything built on the Claude SDK)",
        f"export ANTHROPIC_BASE_URL={ep.anthropic_base_url or ep.openai_base_url}",
        f"export ANTHROPIC_API_KEY={key}",
        "",
        f"# ask for this model by name: {ep.model or '(the server reports none)'}",
    ]
    return Recipe("env", "Environment variables (bash / zsh)", "\n".join(lines),
                  TOOL_NOTES["env"])


def _recipe_env_powershell(ep: Endpoint) -> Recipe:
    """The same variables for PowerShell, because Windows is where this was developed and run.

    ``$env:NAME = "value"`` sets it for the current session only. Saying so matters: a user who
    closes the terminal and finds their editor plugin broken will otherwise blame the endpoint."""
    key = ep.key_text()
    lines = [
        "# OpenAI-shaped tools (OpenCode, editor plugins, most agent frameworks)",
        f'$env:OPENAI_BASE_URL = "{ep.openai_base_url}"',
        f'$env:OPENAI_API_BASE = "{ep.openai_base_url}"',
        f'$env:OPENAI_API_KEY  = "{key}"',
        "",
        "# Anthropic-shaped tools (anything built on the Claude SDK)",
        f'$env:ANTHROPIC_BASE_URL = "{ep.anthropic_base_url or ep.openai_base_url}"',
        f'$env:ANTHROPIC_API_KEY  = "{key}"',
        "",
        f"# ask for this model by name: {ep.model or '(the server reports none)'}",
    ]
    return Recipe("env-powershell", "Environment variables (PowerShell)", "\n".join(lines),
                  "these last for this terminal only; use [Environment]::SetEnvironmentVariable "
                  "to make them stick.")


def _recipe_openai(ep: Endpoint) -> Recipe:
    """The OpenAI Python SDK. ``base_url`` already ends in ``/v1`` because the SDK appends the rest."""
    body = "\n".join([
        "from openai import OpenAI",
        "",
        "client = OpenAI(",
        f'    base_url="{ep.openai_base_url}",',
        f'    api_key="{ep.key_text()}",',
        ")",
        "",
        "reply = client.chat.completions.create(",
        f'    model="{ep.model}",',
        '    messages=[{"role": "user", "content": "Say hello in five words."}],',
        ")",
        "print(reply.choices[0].message.content)",
    ])
    return Recipe("openai", "Python — OpenAI SDK", body, TOOL_NOTES["openai"])


def _recipe_anthropic(ep: Endpoint) -> Recipe:
    """The Anthropic Python SDK, pointed at the gateway's Anthropic-shaped route.

    This is the recipe that justifies the gateway existing: a tool written against the Claude SDK
    talks to a local Qwen with no change beyond these two arguments. ``max_tokens`` is required by
    the Messages API, so it is in the snippet — leaving it out produces a 400 that reads like the
    endpoint is broken.

    **Why this selects a block by type instead of printing ``content[0].text``.** The obvious
    snippet is the one every Anthropic tutorial opens with, and run verbatim against the model
    ForgeLoop itself recommends and launches it raises ``AttributeError: 'ThinkingBlock' object has
    no attribute 'text'``. Measured against a live ``fleet serve`` of Qwen3-4B-Q4_K_M: the reply's
    blocks were ``['thinking']`` and nothing else. Three causes, all of which this snippet has to
    survive, because a recipe that fails is worse than no recipe:

    * A reasoning model emits ``reasoning_content``, which
      :func:`forgeloop.fleet.gateway.anthropic.openai_to_messages` maps to a ``thinking`` block and
      places FIRST — so ``content[0]`` is routinely not the answer.
    * ``max_tokens=256`` is not enough room for a reasoning model to finish thinking *and* answer,
      so the whole budget goes to the thinking block. :data:`ANTHROPIC_RECIPE_MAX_TOKENS` carries
      the measurement behind the number this uses instead.
    * **No budget is enough every time.** At 1024, two runs in four still ended at ``max_tokens``.
      So the snippet must also handle "there is no text block" — and handle it by SAYING SO. The
      version that simply looped and printed matching blocks was correct and still wrong: on those
      runs it printed nothing, and an empty terminal is how a user concludes their endpoint is
      broken when it is working perfectly.

    Selecting by type is also what a real client has to write anyway, so the snippet teaches the
    right shape rather than the shape that happens to work on a non-reasoning model."""
    root = ep.anthropic_base_url
    if not root:
        body = ("# This endpoint has no Anthropic-shaped route.\n"
                "# Start it with `forgeloop fleet serve <model> --api-key`: the ForgeLoop gateway\n"
                "# is what translates /v1/messages, and llama-server has no such route on its own.")
        return Recipe("anthropic", "Python — Anthropic SDK", body,
                      "unavailable without the ForgeLoop gateway in front of the model.")
    body = "\n".join([
        "from anthropic import Anthropic",
        "",
        "client = Anthropic(",
        f'    base_url="{root}",  # the ROOT: the SDK appends /v1/messages itself',
        f'    api_key="{ep.key_text()}",',
        ")",
        "",
        "message = client.messages.create(",
        f'    model="{ep.model}",',
        f"    max_tokens={ANTHROPIC_RECIPE_MAX_TOKENS},",
        '    messages=[{"role": "user", "content": "Say hello in five words."}],',
        ")",
        "",
        "# Select by type rather than indexing: a reasoning model puts a `thinking` block first,",
        "# and it can spend the whole budget there, in which case there is no text block at all.",
        'answer = "".join(b.text for b in message.content if b.type == "text")',
        'print(answer or f"(no answer; stop_reason={message.stop_reason})")',
    ])
    return Recipe("anthropic", "Python — Anthropic SDK", body, TOOL_NOTES["anthropic"])


def _recipe_curl(ep: Endpoint) -> Recipe:
    """Both shapes, as ``curl``. The fastest way to find out whether the problem is the endpoint.

    Single quotes around the JSON, which is why the payloads contain no single quote of their own.
    The Windows note is not padding: in PowerShell ``curl`` is an alias for ``Invoke-WebRequest``,
    which does not understand ``-H`` or ``-d`` and fails with an error about a parameter name."""
    key = ep.key_text()
    root = ep.anthropic_base_url or ""
    chat = "\n".join([
        f"curl {ep.openai_base_url}/chat/completions \\",
        f'  -H "Authorization: Bearer {key}" \\',
        '  -H "Content-Type: application/json" \\',
        f"  -d '{json.dumps({'model': ep.model, 'messages': [{'role': 'user', 'content': 'Say hello in five words.'}]}, separators=(',', ':'))}'",
    ])
    if not root:
        return Recipe("curl", "curl", chat,
                      "on Windows PowerShell call curl.exe explicitly — plain `curl` is an alias "
                      "for Invoke-WebRequest and does not take -H or -d.")
    messages = "\n".join([
        f"curl {root}/v1/messages \\",
        f'  -H "x-api-key: {key}" \\',
        '  -H "anthropic-version: 2023-06-01" \\',
        '  -H "Content-Type: application/json" \\',
        f"  -d '{json.dumps({'model': ep.model, 'max_tokens': ANTHROPIC_RECIPE_MAX_TOKENS, 'messages': [{'role': 'user', 'content': 'Say hello in five words.'}]}, separators=(',', ':'))}'",
    ])
    body = f"{chat}\n\n{messages}"
    return Recipe("curl", "curl", body, TOOL_NOTES["curl"])


def format_recipes(endpoint: Endpoint, recipes: Sequence[Recipe], *,
                   heading: str = "How to point other software at it") -> str:
    """The human rendering: the endpoint, the model id, then each recipe indented under its title.

    **This block is deliberately outside the plain-vocabulary guarantee** that
    :func:`plain_jargon` enforces on the default views, and the exemption is the same one
    :func:`is_model_reference` already grants a repository id: the model id here is
    ``Qwen3-4B-Q4_K_M``, the reader has to paste it into their client character for character, and a
    word filter that mangled it would hand them something that does not run. Jargon-avoidance may
    not delete information. Everything ForgeLoop says *around* the values is still plain."""
    lines = [heading, ""]
    lines.append(f"  Endpoint (OpenAI)     {endpoint.openai_base_url}")
    if endpoint.anthropic_base_url:
        lines.append(f"  Endpoint (Anthropic)  {endpoint.anthropic_base_url}")
    lines.append(f"  Model id to ask for   {endpoint.model or '(the server reports none)'}")
    if endpoint.auth_required:
        ids = ", ".join(endpoint.key_ids) or "none active"
        lines.append(f"  Key needed            yes — active key ids: {ids}")
    else:
        lines.append("  Key needed            no — this endpoint is open to everything on this "
                     "machine")
    if endpoint.exposure:
        lines.append(f"  Who can reach it      {endpoint.exposure}")
    if endpoint.auth_required and not endpoint.has_key and endpoint.key_hint:
        lines += ["", f"  {endpoint.key_hint}"]
    for recipe in recipes:
        lines += ["", f"  {recipe.title}"]
        lines += [f"      {line}" if line else "" for line in recipe.body.splitlines()]
        if recipe.note:
            lines += [f"      note: {recipe.note}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Selecting which issued keys a gateway will accept
# ---------------------------------------------------------------------------------------------
#: Stood in for a real key id on :meth:`_SelectedKeys.verify`'s "no such key" path, so the set
#: lookup happens either way. Deliberately not hex and not the right length:
#: :func:`forgeloop.fleet.keys.key_id_for` emits 12 hex characters, so this string cannot collide
#: with a genuine id no matter what is in the store.
_DECOY_KEY_ID: str = "--no-such-id--"


class _SelectedKeys:
    """A keystore narrowed to a named set of key ids, for ``serve --api-key <id> --api-key <id>``.

    ``--api-key`` with no value means "every key I have issued", which is the real
    :class:`forgeloop.fleet.keys.KeyStore` passed straight through. Naming ids means "only these",
    and that cannot be expressed by building a second store: the keystore holds SHA-256 digests and
    cannot produce the plaintexts a fresh store would need. So this wraps the real one and drops any
    record whose id is not on the list.

    **The narrowing happens after verification, never instead of it.** ``verify`` calls the real
    store first — which does the ``hmac.compare_digest`` over every record, with no early exit — and
    only then checks membership. A presented key that is real but not selected and a presented key
    that is pure noise both come back ``None``, and they do the *same work* getting there: the
    membership test runs on both paths, against :data:`_DECOY_KEY_ID` when there was no record, so
    an excluded-but-valid key is not distinguishable from noise by how long the answer took. The id
    set itself holds no secret — an id is a hash of a hash — and this is a cheap belt over
    :meth:`forgeloop.fleet.keys.KeyStore.verify`'s own equal-work argument, which is the mechanism.

    Every other method is a pass-through with the same filter, including ``active_count`` — which is
    what :meth:`forgeloop.fleet.gateway.Gateway.keystore_key_count` consults before it will bind a
    routable address. Getting that wrong in the permissive direction would let ``--lan`` open a port
    on the strength of keys the user had just excluded."""

    def __init__(self, store: Any, ids: Sequence[str]) -> None:
        self._store = store
        self._ids = frozenset(str(i).strip() for i in ids if str(i).strip())
        if not self._ids:
            raise FleetError("no key ids were selected; pass --api-key with no value to accept "
                             "every key you have issued")

    def __repr__(self) -> str:
        return f"_SelectedKeys({len(self._ids)} of the keystore's keys)"

    @property
    def selected_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._ids))

    def verify(self, presented: Any) -> Any:
        record = self._store.verify(presented)
        # The membership test runs whether or not there was a record, so the denial path does the
        # same work either way. `&` and not `and`: a bitwise operation on two bools does not
        # short-circuit, so the lookup above is not skipped when the record is already None. The
        # same shape, and the same reason, as KeyStore.verify's own loop.
        identifier = str(getattr(record, "id", "") or "") if record is not None else _DECOY_KEY_ID
        selected = identifier in self._ids
        return record if (selected & (record is not None)) else None

    def list(self, *, include_revoked: bool = True) -> List[Any]:
        try:
            records = self._store.list(include_revoked=include_revoked)
        except TypeError:  # a store whose lister takes no keyword
            records = self._store.list()
        return [r for r in records if str(getattr(r, "id", "")) in self._ids]

    def active_count(self) -> int:
        """Usable AND selected. The number the remote-bind gate is allowed to see."""
        count = 0
        for record in self.list(include_revoked=False):
            usable = getattr(record, "is_usable", None)
            if callable(usable) and not usable():
                continue
            count += 1
        return count

    def key_ids(self) -> List[str]:
        return [str(r.id) for r in self.list(include_revoked=False)]

    def record_usage(self, key_id: str, **kwargs: Any) -> Any:
        """Forwarded so per-key accounting still lands in the real store. Absent method = no-op."""
        fn = getattr(self._store, "record_usage", None)
        if not callable(fn):
            return None
        return fn(key_id, **kwargs)


def _usable_keys(store: Any, *, now: Optional[float] = None) -> List[Any]:
    """The records that authenticate right now — not revoked, not expired. ``[]`` on any failure.

    Written defensively because ``keystore`` is an injection seam and because a keystore that cannot
    be read must produce "no usable keys" rather than an exception: every caller uses this to decide
    whether to refuse something, and refusing on an unreadable store is the safe direction."""
    try:
        records = store.list(include_revoked=False)
    except Exception:  # noqa: BLE001
        return []
    out: List[Any] = []
    for record in records:
        checker = getattr(record, "is_usable", None)
        try:
            if callable(checker) and not checker(now=now):
                continue
        except TypeError:
            try:
                if not checker():
                    continue
            except Exception:  # noqa: BLE001
                continue
        except Exception:  # noqa: BLE001
            continue
        out.append(record)
    return out


def _key_status(record: Any) -> str:
    """``active`` / ``revoked <date>`` / ``expired <date>``, for the listing's status column.

    Three words, no colour, no symbol — the column has to survive a pipe into ``grep``."""
    revoked_at = getattr(record, "revoked_at", None)
    if revoked_at:
        return f"revoked {str(revoked_at)[:10]}"
    try:
        if record.is_expired():
            return f"expired {str(getattr(record, 'expires_at', '') or '')[:10]}".strip()
    except Exception:  # noqa: BLE001 - a record that will not answer is reported as-is
        pass
    return "active"


# ---------------------------------------------------------------------------------------------
# The endpoint record: how `connect` in a second terminal knows the port
# ---------------------------------------------------------------------------------------------
def _endpoint_record_path(deps: Deps) -> Path:
    return deps.root() / ENDPOINT_FILENAME


def _write_endpoint_record(deps: Deps, endpoint: Endpoint, *, pid: int) -> Optional[Path]:
    """Note what is being served, so ``forgeloop fleet connect`` elsewhere can print real values.

    **No key is written.** The record carries the host, the port, the model id and the public key
    ids, all of which are already printed on the terminal and none of which authenticate anything.
    A plaintext here would be a credential sitting in a cache directory long after the server that
    needed it was gone, which is exactly the failure ``keys.json`` holding only digests exists to
    prevent; writing one here would undo that decision from a different file.

    Failure is silent and returns ``None``. This is a convenience for a second terminal; a read-only
    cache directory must not take down a serve that is otherwise working perfectly."""
    payload = dict(endpoint.to_dict())
    payload.update({
        "schema_version": ENDPOINT_SCHEMA_VERSION,
        "pid": int(pid),
        "recorded_at": time.time(),
    })
    try:
        from forgeloop.fleet.util import write_json

        return write_json(_endpoint_record_path(deps), payload)
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def _read_endpoint_record(deps: Deps) -> Optional[Dict[str, Any]]:
    """The recorded endpoint, or ``None`` when there is none, it is unreadable, or it is a version
    this build does not understand. Never raises, never repairs, never guesses."""
    try:
        raw = _endpoint_record_path(deps).read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:  # noqa: BLE001 - missing, unreadable, or not JSON
        return None
    if not isinstance(data, dict):
        return None
    if int(data.get("schema_version") or 0) != ENDPOINT_SCHEMA_VERSION:
        return None
    return data


def _remove_endpoint_record(deps: Deps) -> None:
    """Delete the record. Called from ``serve``'s ``finally``, so a clean stop leaves nothing stale."""
    try:
        _endpoint_record_path(deps).unlink()
    except Exception:  # noqa: BLE001 - already gone, or never written
        pass


def _endpoint_from_record(data: Mapping[str, Any]) -> Endpoint:
    """Rebuild an :class:`Endpoint` from the recorded note. **Never carries a key** — there is none
    in the file to carry, and :attr:`Endpoint.key_hint` says why in the printed output."""
    auth = bool(data.get("auth_required"))
    return Endpoint(
        openai_base_url=str(data.get("openai_base_url") or ""),
        anthropic_base_url=str(data.get("anthropic_base_url") or ""),
        model=str(data.get("model") or ""),
        host=str(data.get("host") or "127.0.0.1"),
        port=int(data.get("port") or 0),
        auth_required=auth,
        key_ids=tuple(str(k) for k in (data.get("key_ids") or [])),
        api_key="",
        key_hint=(_LOST_KEY_HINT if auth else ""),
        exposure=str(data.get("exposure") or ""),
    )


#: Printed wherever a recipe needs a key ForgeLoop does not have. The first sentence is the
#: mechanism, the second is the fix — both are needed, because "ForgeLoop cannot show you your key"
#: reads like a bug until you know the keystore holds only a hash.
_LOST_KEY_HINT: str = (
    "ForgeLoop cannot fill the key in for you: the keystore holds only a hash of it, on purpose, so "
    "that a stolen keystore yields nothing. Paste the key you saved when you created it — or mint a "
    "fresh one with `forgeloop fleet key new` and revoke the old one."
)


# =============================================================================================
# scan
# =============================================================================================
def _cmd_scan(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet scan`` — what this machine is, and what it could run.

    JSON keys: ``command``, ``ok``, ``fingerprint``, ``measured``, ``hardware``, ``runtime``,
    ``cache_root``. ``measured`` is false unless ``--bench`` ran, and when it is false the
    bandwidth fields inside ``hardware`` are ``null`` rather than a spec-sheet estimate."""
    if args.bench:
        out.note("measuring memory bandwidth (about a second)...")
    hardware = deps.detect_hardware(bench=bool(args.bench))
    runtime = deps.runtime_profile()
    root = deps.root()

    if out.json_mode:
        out.json_obj({
            "command": "scan",
            "ok": True,
            "fingerprint": hardware.fingerprint(),
            "measured": bool(args.bench),
            "hardware": hardware.to_dict(),
            "runtime": dc_to_dict(runtime),
            "cache_root": str(root),
        })
        return EXIT_OK

    if out.advanced:
        out.block(_scan_advanced(hardware, runtime, root, measured=bool(args.bench)))
        return EXIT_OK

    cpu = hardware.cpu
    cores = f"{cpu.physical_cores} cores" if cpu.physical_cores else "an unknown number of cores"
    threads = f" ({cpu.logical_cores} threads)" if cpu.logical_cores else ""
    free = (f", {fmt_bytes(hardware.memory.available_bytes)} free right now"
            if hardware.memory.available_bytes else "")
    disk = hardware.primary_storage
    server = (
        f"ready — {runtime.name} {runtime.version or ''}".rstrip()
        if runtime.available else
        "not installed yet — run `forgeloop fleet install` and ForgeLoop will fetch it"
    )
    rows = [
        ("Processor", f"{cpu.model or 'unknown'} — {cores}{threads}"),
        ("Memory", f"{fmt_bytes(hardware.memory.total_bytes)} total{free}"),
        ("Graphics", _gpu_words(hardware)),
        ("Free disk", f"{fmt_bytes(disk.free_bytes)} on {disk.path}" if disk else "unknown"),
        ("Usable for a model", _usable_words(hardware)),
        ("Local server", server),
        ("Models are kept in", str(root)),
    ]
    if args.bench:
        speed = hardware.memory.effective_bandwidth_gbps
        rows.append(("Memory speed",
                     f"{speed:.1f} GB/s (measured just now)" if speed is not None
                     else "could not be measured on this machine"))
    out.line("This machine")
    out.table(("", ""), rows)
    out.line()
    if not runtime.available:
        out.line("  Next: `forgeloop fleet install` fetches the program that runs models,")
        out.line("        or `forgeloop setup` walks you through the whole thing.")
    else:
        out.line("  Next: `forgeloop fleet recommend` suggests models that fit here.")
    return EXIT_OK


def _scan_advanced(hardware: HardwareProfile, runtime: RuntimeProfile, root: Path, *,
                   measured: bool) -> str:
    """Every detected field, in the fleet's own vocabulary. The debugging surface for ``scan``."""
    from forgeloop.fleet import feasibility as feas

    cpu, mem = hardware.cpu, hardware.memory
    lines = [
        f"fingerprint      {hardware.fingerprint()}",
        f"os               {hardware.os_name} {hardware.os_version}",
        f"detected_at      {hardware.detected_at or '-'}",
        f"cpu              {cpu.vendor or '?'} {cpu.model or '?'} arch={cpu.arch or '?'}",
        f"cpu cores        physical={cpu.physical_cores} logical={cpu.logical_cores} "
        f"numa={cpu.numa_nodes} isa_tier={cpu.isa_tier}",
        f"cpu cache        l2={fmt_bytes(cpu.l2_bytes)} l3={fmt_bytes(cpu.l3_bytes)}",
        f"ram              total={fmt_bytes(mem.total_bytes)} "
        f"available={fmt_bytes(mem.available_bytes)} kind={mem.kind} "
        f"speed_mhz={mem.speed_mhz or '?'} channels={mem.channels or '?'}",
        "ram bandwidth    " + (
            f"read={mem.measured_read_gbps} GB/s copy={mem.measured_copy_gbps} GB/s (MEASURED)"
            if mem.effective_bandwidth_gbps is not None else
            "UNMEASURED — run `forgeloop fleet scan --bench` (no spec-sheet fallback is used)"
        ),
        f"usable VRAM      {fmt_bytes(feas.usable_vram_bytes(hardware))} "
        f"(raw total {fmt_bytes(hardware.total_vram_bytes)}, "
        f"free snapshot {fmt_bytes(hardware.available_vram_bytes)})",
        f"usable RAM       {fmt_bytes(feas.usable_ram_bytes(hardware))}",
        f"usable disk      {fmt_bytes(feas.usable_disk_bytes(hardware))}",
    ]
    if mem.notes:
        lines.append(f"ram notes        {mem.notes}")
    for gpu in hardware.gpus:
        lines.append(
            f"gpu[{gpu.index}]           {gpu.vendor} {gpu.name} backend={gpu.backend} "
            f"vram_total={fmt_bytes(gpu.vram_total_bytes)} "
            f"vram_free={fmt_bytes(gpu.vram_available_bytes)} "
            f"unified={gpu.unified_memory} cc={gpu.compute_capability or '-'} "
            f"driver={gpu.driver_version or '-'} "
            f"pcie=gen{gpu.pcie_gen or '?'}x{gpu.pcie_width or '?'}"
        )
        if gpu.notes:
            lines.append(f"                 note: {gpu.notes}")
    if not hardware.gpus:
        lines.append("gpu              none detected")
    for store in hardware.storage:
        lines.append(
            f"storage          {store.path} kind={store.kind} fs={store.filesystem or '-'} "
            f"free={fmt_bytes(store.free_bytes)} total={fmt_bytes(store.total_bytes)} "
            f"seq_read={store.measured_seq_read_gbps} rand_read={store.measured_rand_read_gbps}"
        )
    ic = hardware.interconnect
    lines.append(f"interconnect     h2d={ic.h2d_gbps} d2h={ic.d2h_gbps} p2p={ic.p2p_gbps}")
    lines.append(
        f"runtime          {runtime.name} {runtime.version or '-'} available={runtime.available} "
        f"binary={runtime.binary or '-'}"
    )
    lines.append(f"runtime backends {', '.join(runtime.backends) or '-'}")
    lines.append(f"runtime features {', '.join(sorted(runtime.features)) or '-'}")
    if runtime.notes:
        lines.append(f"runtime notes    {runtime.notes}")
    lines.append(f"cache root       {root}")
    lines.append(f"bandwidth basis  {'measured this run' if measured else 'not measured'}")
    return "\n".join(lines)


# =============================================================================================
# search
# =============================================================================================
def _cmd_search(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet search <query>`` — Hub hits, trust-ranked, with a GUESSED fit verdict.

    JSON keys: ``command``, ``ok``, ``query``, ``count``, ``results`` (each with ``repo_id``,
    ``tier``, ``score``, ``downloads``, ``likes``, ``gated``, ``reasons``, ``fit``). Every ``fit``
    carries ``basis: "estimated-from-name"`` — the size is inferred from the parameter count in the
    repo NAME, at one assumed format, and is not a file listing. ``forgeloop fleet model <ref>``
    is the command that reads real sizes."""
    if deps.offline():
        return _refuse_offline(out, "search", "search the model hub")

    from forgeloop.fleet import hub as hub_mod

    try:
        client = deps.hub_client()
        hits = client.search_models(args.query, limit=max(1, int(args.limit)))
    except FleetError as exc:
        out.json_obj(_fail_payload("search", str(exc), query=args.query))
        out.error(str(exc))
        return EXIT_FAILED

    # The fit guess and the publisher phrases both belong to the assistant's tool surface, which is
    # the one place they are defined. This view used to own private copies of both; see
    # `rough_fit`'s docstring for what they had already drifted into.
    from forgeloop.fleet.assistant.tools import rough_fit, tier_words

    hardware = deps.detect_hardware()
    ranked = hub_mod.rank_repos(hits, args.query)
    results = []
    for hit in ranked:
        score = hub_mod.score_repo(hit, args.query)
        repo_id = score.repo_id
        results.append({
            "repo_id": repo_id,
            "tier": score.tier,
            "score": round(float(score.score), 3),
            "downloads": int(hit.get("downloads") or 0) if isinstance(hit, dict) else 0,
            "likes": int(hit.get("likes") or 0) if isinstance(hit, dict) else 0,
            "gated": bool(hit.get("gated")) if isinstance(hit, dict) else False,
            "reasons": list(score.reasons),
            "fit": rough_fit(repo_id, hardware),
        })

    if out.json_mode:
        out.json_obj({"command": "search", "ok": True, "query": args.query,
                      "count": len(results), "results": results})
        return EXIT_OK

    if not results:
        out.line(f"Nothing on the model hub matched {args.query!r}.")
        return EXIT_FAILED

    if out.advanced:
        out.table(
            ("repo_id", "tier", "score", "downloads", "likes", "gated", "est. weights", "verdict"),
            [(r["repo_id"], r["tier"], f"{r['score']:.1f}", f"{r['downloads']:,}",
              f"{r['likes']:,}", "yes" if r["gated"] else "no",
              fmt_bytes(r["fit"]["estimated_bytes"]) if r["fit"]["estimated_bytes"] else "?",
              r["fit"]["verdict"]) for r in results],
            title=f"search {args.query!r} — {len(results)} repositories",
        )
        out.line()
        out.line("  fit is estimated from the parameter count in the repository name at "
                 "Q4_K_M, not from a file listing.")
        return EXIT_OK

    # The repository id is the FIRST column and it is printed verbatim, because it is the only
    # actionable thing on the line: `forgeloop fleet model <id>` is the next command and the id has
    # to survive a copy-paste. This used to print friendly_name(repo_id) and a trust phrase, which
    # meant the user could see that ForgeLoop trusted somebody but not WHO, could not check the
    # ranking, and could not run anything afterwards. Jargon-avoidance does not extend to deleting
    # names — see the module docstring, and `is_model_reference`, which has always exempted them.
    out.line(f"Models matching {args.query!r}, most trustworthy first")
    out.table(
        ("Model (copy this)", "Published by", "Downloads", "Would it run here?"),
        [(r["repo_id"], tier_words(r["tier"]), f"{r['downloads']:,}", r["fit"]["words"])
         for r in results],
        # The id column gets twice the share of the others. It is the only cell on the line the
        # user has to reproduce exactly, and an evenly-divided table folds a long repo id across
        # two rows under a header that says "copy this".
        ratios=(7, 3, 2, 3),
    )
    out.line()
    out.line("  These verdicts are a rough guess from the model's name — ForgeLoop has not looked")
    out.line(f"  inside the files yet. Run `forgeloop fleet model {results[0]['repo_id']}` for a "
             f"real answer.")
    return EXIT_OK


# =============================================================================================
# model
# =============================================================================================
def _cmd_model(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet model <ref>`` — what this reference actually ships, and what fits.

    JSON keys: ``command``, ``ok``, ``reference``, ``display_name``, ``source``, ``model``,
    ``options`` (each with ``version``, ``quant``, ``label``, ``size_bytes``, ``size_measured``,
    ``files``, ``evaluated``, ``fits``, ``reason``, ``why_not``, ``margin_bytes``, ``chosen``), plus
    ``error`` / ``next_step`` when the reference could not be resolved.

    The fit verdicts are the PLANNER's, not a fresh calculation — see :func:`model_options`, which
    builds every row and is also what ``--version`` resolves a label against, so the table a user
    reads and the table the flag is parsed against are literally the same list."""
    the_plan = deps.make_plan(args.reference, pref=_preference(args),
                             offline=bool(getattr(args, "offline", False)))
    options = model_options(the_plan)

    if out.json_mode:
        payload: Dict[str, Any] = {
            "command": "model",
            "ok": bool(the_plan.ok),
            "reference": the_plan.reference,
            "display_name": the_plan.display_name,
            "source": the_plan.model.source,
            "model": the_plan.model.to_dict(),
            "options": options,
            "notes": list(the_plan.notes),
        }
        if not the_plan.ok:
            payload["error"] = the_plan.error
            payload["next_step"] = the_plan.next_step
        out.json_obj(payload)
        return EXIT_OK if the_plan.ok else EXIT_FAILED

    if not options:
        out.block(the_plan.summary())
        for line in _shortfall_lines(the_plan):
            out.line(line)
        return EXIT_FAILED

    if out.advanced:
        out.line(f"reference        {the_plan.reference}")
        out.line(f"model source     {the_plan.model.source} "
                 f"(gguf = read from the file; heuristic = guessed from the name)")
        out.line(f"params_total     {the_plan.model.params_total:,}   "
                 f"params_active {the_plan.model.params_active:,}")
        out.line(f"architecture     {the_plan.model.architecture or '?'} "
                 f"layers={the_plan.model.n_layers} n_embd={the_plan.model.n_embd} "
                 f"kv_heads={the_plan.model.n_kv_heads} context_native="
                 f"{the_plan.model.context_native}")
        out.line()
        out.table(
            ("label", "quant", "bits basis", "size", "files", "fits", "margin", "reason"),
            [(o["version"], o["quant"],
              "listing" if o["size_measured"] else "estimated (params x bpw)",
              fmt_bytes(o["size_bytes"]) if o["size_bytes"] else "?", str(o["files"]),
              "-" if o["fits"] is None else ("yes" if o["fits"] else "no"),
              fmt_bytes(o["margin_bytes"]) if o["evaluated"] else "-",
              o["reason"] or o["why_not"] or ("not evaluated" if not o["evaluated"] else ""))
             for o in options],
            title=f"{the_plan.reference} — quantizations",
        )
        return EXIT_OK if the_plan.ok else EXIT_FAILED

    # Four columns, and each one earns its place: a NAME the reader can type back, the quality band
    # (a belief, labelled as one), the size, and the verdict. Before Batch 13 this table printed the
    # band and the size only, which on a repo shipping six near-identical builds produced six rows
    # reading "high quality | 10.8 GB" — indistinguishable from each other and impossible to name to
    # the next command. See `version_label` for why the name is positional rather than the format
    # tag, and `--advanced` for the tag itself.
    out.line(f"{the_plan.display_name or friendly_name(the_plan.reference)} — the versions you "
             f"could run")
    out.table(
        ("Name", "Quality", "Download size", "Will it run here?", ""),
        [(o["version"], o["label"],
          fmt_bytes(o["size_bytes"]) if o["size_bytes"] else "unknown",
          _fit_words(o), "<- ForgeLoop would pick this" if o["chosen"] else "")
         for o in options],
    )
    out.line()
    out.line("  Quality labels are ForgeLoop's belief about each version, not a measured score.")
    if not the_plan.ok and the_plan.error:
        out.line(f"  None of them can run here: {the_plan.error}")
        for line in _shortfall_lines(the_plan):
            out.line(line)
    picked = next((o for o in options if o["chosen"]), options[0])
    out.line(f"  Pick one by name:  forgeloop fleet plan {the_plan.reference} "
             f"--version {picked['version']}")
    out.line("  Add --advanced to see each version's exact format name.")
    return EXIT_OK if the_plan.ok else EXIT_FAILED


def model_options(the_plan: Any) -> List[Dict[str, Any]]:
    """Every published version of a model, ordered, named, and carrying the planner's own verdict.

    One record per quantization the reference ships, sorted **largest download first** and labelled
    ``v1``, ``v2``, ... in that order. Both halves of that sentence are load-bearing:

    * The ORDER is by size descending, tie-broken by format name, so it is a total order that does
      not depend on the order the hub happened to list the files in. Two runs against the same
      listing therefore produce the same labels — which is the minimum a label has to promise if a
      user is going to type it into the next command.
    * The LABEL is positional, not the format tag, and that is a compromise with a stated cost. A
      positional label shifts if the publisher adds a version between two existing ones, whereas
      ``Q4_K_M`` never shifts. The default view cannot print ``Q4_K_M`` (that is the whole point of
      the default view), so it prints the label and ``--version`` accepts *both* — the label for the
      beginner it was invented for, the exact tag for anyone who wants the stable spelling. The tag
      is one ``--advanced`` away and is in the JSON unconditionally.

    The fit verdicts are the PLANNER's, never a fresh calculation: the plan is run once and each
    format's verdict is read off the candidate the feasibility gate produced for it. A format the
    planner generated no candidate for is reported ``evaluated: false`` — and, since Batch 13,
    carries a ``why_not`` sentence, because "ForgeLoop did not try this one" told the reader that
    something had been skipped without telling them whether that was because it could never fit or
    because a better option had already won. See :func:`_why_not_evaluated` for exactly how much
    that sentence knows, which is less than it might appear."""
    from forgeloop.fleet.candidates import weights_bytes_for_quant
    from forgeloop.fleet.quant import parse_quant

    verdicts: Dict[str, Any] = {}
    chosen_quant = ""
    for cand in ([the_plan.chosen] if the_plan.chosen else []) + list(the_plan.alternatives) \
            + list(the_plan.rejected):
        tag = (parse_quant(cand.config.model_path) or "").upper()
        if not tag:
            continue
        if the_plan.chosen is cand:
            chosen_quant = tag
        # First writer wins: chosen, then alternatives (ranked), then rejected (closest first) —
        # so a format that has both a feasible and an infeasible candidate reports the feasible one.
        verdicts.setdefault(tag, cand.feasibility)

    available: List[str] = []
    for mf in the_plan.model_files:
        tag = ((mf.quant or "") or (parse_quant(mf.filename) or "")).upper()
        if tag and tag not in available:
            available.append(tag)
    for tag in verdicts:
        if tag not in available:
            available.append(tag)

    options: List[Dict[str, Any]] = []
    for tag in available:
        size, measured = weights_bytes_for_quant(the_plan.model_files, the_plan.model, tag)
        verdict = verdicts.get(tag)
        files = sum(1 for mf in the_plan.model_files
                    if ((mf.quant or "") or (parse_quant(mf.filename) or "")).upper() == tag)
        options.append({
            "quant": tag,
            "label": _quality_label(tag),
            "size_bytes": int(size),
            "size_measured": bool(measured),
            "files": files,
            "evaluated": verdict is not None,
            "fits": bool(verdict.feasible) if verdict is not None else None,
            "reason": verdict.reason if verdict is not None else "",
            "margin_bytes": int(verdict.margin_bytes) if verdict is not None else 0,
            "chosen": tag == chosen_quant,
        })

    options.sort(key=lambda o: (-int(o["size_bytes"]), str(o["quant"])))
    for index, option in enumerate(options, start=1):
        option["version"] = version_label(index)
    for option in options:
        option["why_not"] = _why_not_evaluated(option, options, the_plan)
    return options


def version_label(index: int) -> str:
    """``1 -> "v1"``. One function so the renderer, the parser and the tests cannot disagree."""
    return f"v{int(index)}"


def _why_not_evaluated(option: Dict[str, Any], options: Sequence[Dict[str, Any]],
                       the_plan: Any) -> str:
    """A few words on why the planner produced no candidate for this version. ``""`` when it did.

    **This is an inference made at the presentation layer and it is weaker than the verdicts beside
    it.** Every other cell in the table is the feasibility gate's own answer about a configuration
    that was actually built and screened. This one is about a configuration that does not exist, so
    there is nothing to read a reason off; the best that can be done honestly is to compare the
    version's download size against the largest pool this machine could hold a model in and say
    which of the two possible stories it is:

    * bigger than anything that could hold it -> "too big for this machine", which is a size
      comparison and is as reliable as the size (it is the file listing's own number when
      ``size_measured``, and params x bits-per-weight when not);
    * otherwise -> the planner stopped after it had better options, which is what
      :data:`forgeloop.fleet.candidates.MAX_CANDIDATES` and the spine rule actually do.

    It deliberately does NOT say "it would fit": that would be a feasibility claim about a
    configuration nobody screened, and the memory a version needs is its weights **plus** a
    conversation cache this function has no estimate for. The wording stays on the side of the
    claim it can support."""
    if option["evaluated"]:
        return ""
    size = int(option["size_bytes"])
    if size <= 0:
        return "ForgeLoop could not size this one"
    try:
        from forgeloop.fleet import feasibility as feas

        ceiling = max(feas.usable_vram_bytes(the_plan.hardware),
                      feas.usable_ram_bytes(the_plan.hardware))
    except Exception:  # noqa: BLE001 - an unprofiled machine simply gets the weaker sentence
        ceiling = 0
    if ceiling > 0 and size > ceiling:
        return "too big for this machine"
    better = any(o["evaluated"] and o["fits"] and int(o["size_bytes"]) >= size for o in options)
    if better:
        return "a better one already fit, so ForgeLoop stopped here"
    return "ForgeLoop stopped before reaching this one"


def _fit_words(option: Dict[str, Any]) -> str:
    """One clause for the default view's fit column — no acronym, no margin arithmetic."""
    if not option["evaluated"]:
        why = option.get("why_not") or ""
        return f"not tried — {why}" if why else "ForgeLoop did not try this one"
    if option["fits"]:
        spare = int(option["margin_bytes"])
        return f"yes, with {fmt_bytes(spare)} to spare" if spare > 0 else "yes"
    short = max(0, -int(option["margin_bytes"]))
    return f"no — {fmt_bytes(short)} too big" if short else "no"


# =============================================================================================
# Naming a version back at the CLI
# =============================================================================================
def _tag_from_version(label: str) -> str:
    """``"Q4_K_M"`` -> ``"Q4_K_M"``; ``"v3"`` / ``"3"`` -> ``""``.

    The one-line question this answers is "can this be resolved without a file listing?". A format
    tag can — it goes straight into a ``repo:TAG`` reference and the planner does the rest — while a
    positional label cannot, and costs a planning pass to look up. Splitting them here is what keeps
    the common case (an expert typing the tag they already know) down to one pass."""
    text = str(label or "").strip()
    return text.upper() if text and _QUANT_TAG_RE.fullmatch(text) else ""


def _option_for_version(options: Sequence[Dict[str, Any]], label: str) -> Optional[Dict[str, Any]]:
    """Find the version a user named. Accepts ``v3``, ``3``, ``#3`` or an exact format tag."""
    text = str(label or "").strip()
    if not text:
        return None
    tag = _tag_from_version(text)
    if tag:
        return next((o for o in options if str(o["quant"]).upper() == tag), None)
    digits = text.lstrip("vV#").strip()
    if digits.isdigit():
        index = int(digits)
        if 1 <= index <= len(options):
            return options[index - 1]
    return None


def _with_version(reference: str, tag: str) -> str:
    """``("org/repo", "Q6_K") -> "org/repo:Q6_K"``. The reference syntax the hub already parses."""
    return f"{str(reference).rstrip(':')}:{tag}"


def _version_selectable(reference: str) -> bool:
    """Can ``--version`` be applied to this reference at all?

    Only a plain ``owner/repo`` — a URL carries a scheme colon, a Windows path carries a drive
    colon, and a reference that already names a format has been decided by the user already. Each of
    those would turn an appended ``:TAG`` into a string the hub parser reads as something else, so
    the flag is refused with a sentence instead of producing a confusing resolution failure."""
    text = str(reference or "").strip()
    if not text or "://" in text or chr(92) in text:
        return False
    if Path(text).exists():
        return False
    tail = text.rsplit("/", 1)[-1]
    return "/" in text and ":" not in tail


def _apply_version(args: argparse.Namespace, out: Out, deps: Deps,
                   command: str) -> Tuple[Optional[Any], Optional[int]]:
    """Plan ``args.reference``, honouring ``--version``. Returns ``(plan, exit_code_or_None)``.

    Three paths, and the cost of each is the reason they are separate. No ``--version`` plans once.
    A ``--version`` naming a format tag rewrites the reference and still plans once. A ``--version``
    naming a positional label has to *see the listing* before it can know which format ``v3`` is, so
    it plans once unconstrained, resolves the label, and plans again with the constraint — a second
    pass whose hub listing is already cached, and which is skipped entirely when the label happens
    to name the version the planner would have chosen anyway."""
    pref = _preference(args)
    offline = bool(getattr(args, "offline", False))
    wanted = str(getattr(args, "version", "") or "").strip()
    reference = args.reference
    if not wanted:
        return deps.make_plan(reference, pref=pref, offline=offline), None

    if not _version_selectable(reference):
        message = (f"--version names one of the versions `forgeloop fleet model {reference}` lists, "
                   f"and that only applies to a published model. {reference} already points at one "
                   f"exact file.")
        out.json_obj(_fail_payload(command, message, reference=reference, version=wanted))
        out.error(message)
        return None, EXIT_FAILED

    tag = _tag_from_version(wanted)
    if tag:
        return deps.make_plan(_with_version(reference, tag), pref=pref, offline=offline), None

    first = deps.make_plan(reference, pref=pref, offline=offline)
    options = model_options(first)
    picked = _option_for_version(options, wanted)
    if picked is None:
        names = ", ".join(o["version"] for o in options) or "(none were published)"
        message = (f"{reference} has no version called {wanted!r}. The ones it publishes are: "
                   f"{names}. Run `forgeloop fleet model {reference}` to see them with their sizes.")
        out.json_obj(_fail_payload(command, message, reference=reference, version=wanted))
        out.error(message)
        return None, EXIT_FAILED
    if picked["chosen"]:
        return first, None
    return deps.make_plan(_with_version(reference, str(picked["quant"])),
                          pref=pref, offline=offline), None


# =============================================================================================
# Saying no with a number attached
# =============================================================================================
def _shortfall_lines(the_plan: Any) -> List[str]:
    """"You need X, this machine has Y" for a plan that could not produce anything. Never raises.

    A refusal that does not quantify the gap is a refusal the user cannot act on.
    ``forgeloop fleet plan unsloth/Kimi-K2-Instruct-GGUF`` used to say only *"too large for this
    machine — none of the 24 versions published fit"*, which leaves the one question that matters
    unanswered: is this a model that a bigger disk would fix, or one that no consumer machine will
    ever run? The two answers are ~245 GB and ~59 GB free, and they are both already known here.

    Two sources, in order of strength:

    * the closest REJECTED candidate, when the planner got far enough to build one — that carries
      the feasibility gate's own shortfall in bytes and is the strongest thing this module can say;
    * failing that, the SMALLEST published version's download size against this machine's free disk
      and its usable memory. That is a lower bound on what the model would cost (weights only, with
      no conversation cache), and it is labelled as the smallest rather than as "what it needs".

    "Smallest version" means what :func:`model_options` means by a version — every file of one
    format, summed — and not the smallest single FILE. Those are the same number for a repo that
    ships one file per format and wildly different for a sharded one, where the smallest file is one
    shard of eight. Quoting a shard as the download would have understated the cost of the cheapest
    option by most of it, in the one sentence a user reads to decide whether a bigger disk would
    fix this. The file-listing minimum is kept only as the fallback for a plan too broken to produce
    options at all.

    Every number is formatted, never recomputed: the sizes come from the file listing when the
    listing carried them and from the planner's own bits-per-weight arithmetic when it did not."""
    lines: List[str] = []
    try:
        from forgeloop.fleet import feasibility as feas

        hardware = getattr(the_plan, "hardware", None)
        files = list(getattr(the_plan, "model_files", []) or [])
        try:
            versions = [int(o["size_bytes"]) for o in model_options(the_plan)
                        if int(o.get("size_bytes") or 0) > 0]
        except Exception:  # noqa: BLE001 - a plan that cannot enumerate options still gets a number
            versions = []
        smallest = (min(versions) if versions else
                    min((int(f.size_bytes) for f in files if int(f.size_bytes) > 0), default=0))
        disk = getattr(hardware, "primary_storage", None) if hardware is not None else None
        free_disk = int(getattr(disk, "free_bytes", 0) or 0)
        card = feas.usable_vram_bytes(hardware) if hardware is not None else 0
        ram = feas.usable_ram_bytes(hardware) if hardware is not None else 0

        if smallest > 0:
            have = []
            if free_disk > 0:
                have.append(f"{fmt_bytes(free_disk)} free on {getattr(disk, 'path', 'this disk')}")
            if card > 0:
                have.append(f"{fmt_bytes(card)} of graphics-card memory it may use")
            if ram > 0:
                have.append(f"{fmt_bytes(ram)} of system memory it may use")
            lines.append(f"  The smallest version published is {fmt_bytes(smallest)} to download; "
                         f"this machine has " + (", ".join(have) or "no room ForgeLoop could size")
                         + ".")
            lines.append("  That is weights only — running it also needs room for the conversation "
                         "it keeps in view.")

        rejected = list(getattr(the_plan, "rejected", []) or [])
        if rejected:
            best = rejected[0]
            short = max(0, -int(best.feasibility.margin_bytes))
            if short > 0:
                lines.append(f"  The closest ForgeLoop got was still {fmt_bytes(short)} over what "
                             f"this machine has.")
    except Exception:  # noqa: BLE001 - a refusal must never become a traceback
        return lines
    return lines


# =============================================================================================
# plan
# =============================================================================================
# =============================================================================================
# Batch 15 — the five levers, on the command line
#
# The five decisions (expert offload, --no-mmap, --no-kv-offload, speculative decoding, the prompt
# cache) are owned by forgeloop.fleet.{placement,residency,speculative,promptcache} and chained by
# forgeloop.fleet.candidates.levers. NOTHING here re-decides any of them. This section does three
# jobs and no others:
#
#   1. turn `--workload` / `--draft` / `--no-draft` into the two inputs that chain takes;
#   2. render the result twice — jargon-free by default, flags-and-numbers under `--advanced`;
#   3. hand BOTH `plan` and `serve` the levered configuration, so the flags reach the command
#      line and the configuration a user reads is the configuration that launches.
#
# The rendering split is a contract, not a preference. PLAIN_BANNED_TERMS already forbids "mmap",
# "vram", "kv" and "ngl" in the default view, and every lever carries its own `plain` sentence
# written for a reader who does not know any of them: "keeping the expert layers in system memory so
# the graphics card can hold the rest", never "--n-cpu-moe 30". The default view prints only the
# levers that APPLY, so on a machine where none of them does — a dense model on a card big enough
# for it — this section adds not one character to the output.
# =============================================================================================

#: What ``--workload`` accepts. Spelled out rather than read from
#: :class:`forgeloop.fleet.promptcache.Workload` because :func:`build_parser` must stay import-free —
#: ``forgeloop fleet cache --path`` builds the whole subparser tree and has no business loading the
#: memory estimator to do it. The duplication is guarded instead of avoided:
#: ``tests/test_fleet_batch15_wiring.py`` asserts this tuple equals the enum's values, so a workload
#: added there and not here fails a test rather than being silently unreachable.
WORKLOAD_CHOICES: Tuple[str, ...] = ("chat", "agent", "batch")


def _levers_args(parser: argparse.ArgumentParser) -> None:
    """``--workload`` / ``--draft`` / ``--no-draft`` — the two Batch-15 inputs a user can supply.

    Everything else about the five levers is decided from the machine and the model. These two are
    here because neither is derivable: what the endpoint is going to be ASKED to do is a fact about
    the user's intent, and which second model may be used as a draft is a fact about what the user
    is willing to load. Guessing either would be inventing an intention."""
    parser.add_argument(
        "--workload", default=None, choices=list(WORKLOAD_CHOICES), metavar="KIND",
        help="what this endpoint is for: chat (one conversation), agent (a long fixed prompt "
             "resent every turn — tools, instructions, project context), or batch (many "
             "independent prompts). Changes how the start of each request is remembered")
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument(
        "--draft", default=None, metavar="MODEL",
        help="use this second, much smaller model to guess the next few words for the big one. "
             "A hub repo you have already downloaded, or a path to a file")
    draft.add_argument(
        "--no-draft", action="store_true",
        help="never use a second model to guess ahead, even if a suitable one is present")


@dataclass(frozen=True)
class _Levers:
    """The rendered-and-launchable result of one Batch-15 lever chain.

    ``records`` is every lever :func:`forgeloop.fleet.candidates.levers` evaluated, applicable or
    not — the refusals are the point, because "why is ForgeLoop not using a draft model" is a
    question ``--advanced`` has to be able to answer and it cannot answer it from a filtered list.

    ``config`` is the fully levered configuration (the last applying lever's cumulative config), or
    ``None`` when nothing applied. BOTH commands adopt it through
    :func:`forgeloop.fleet.plan.adopt` — ``serve`` launches it and ``plan`` describes it — and they
    must, because for a while only ``serve`` did: ``plan`` printed the pre-lever configuration with
    the lever block underneath saying flags that configuration did not carry, and the memory table a
    user read was not the one that would run.

    ``notes`` are the CLI's OWN notes — a ``--draft`` that could not be resolved, a build whose
    ``--help`` could not be read — as distinct from the notes the owning modules produced, which
    travel on the individual records."""

    records: Tuple[Any, ...] = ()
    config: Optional[InferenceConfig] = None
    notes: Tuple[str, ...] = ()

    @property
    def applied(self) -> List[Any]:
        return [r for r in self.records if getattr(r, "applies", False)]


def _runtime_flags(the_plan: Any, deps: Deps) -> Optional[Any]:
    """The literal flag vocabulary of the build that will actually run, or ``None``.

    ``None`` means "we could not read this build's ``--help``", which every consumer treats as a
    different answer from "the build has no flags": :mod:`forgeloop.fleet.placement` assumes the
    expert-offload flags exist and says so in a note, :mod:`forgeloop.fleet.speculative` refuses to
    gamble and emits no tuning knobs, and
    :func:`forgeloop.fleet.runtimes.llamacpp.build_argv` gates every flag against the real help text
    at launch regardless. So the worst case of a miss here is a reported drop, never a failed launch.

    Every failure is a miss: an adapter that is a test double with no ``capabilities``, a binary that
    is not installed yet, a probe that timed out."""
    try:
        adapter = deps.get_adapter(str(getattr(getattr(the_plan, "runtime", None), "name", "")
                                       or DEFAULT_RUNTIME))
        caps = adapter.capabilities()
    except Exception:  # noqa: BLE001 - a build we cannot interrogate is a miss, never a failure
        return None
    flags = getattr(caps, "flags", None)
    if not flags:
        return None
    return caps


def _forced_draft(target: Any, name: str) -> Tuple[Optional[Any], str]:
    """Build a :class:`~forgeloop.fleet.speculative.DraftCandidate` for the model ``--draft`` named.

    ``name`` is either a path to a GGUF on this disk or a hub repo id that has already been
    downloaded. **Nothing here reaches the network**: verifying a draft's tokenizer means reading its
    header, and a planning command that silently makes HTTP requests is one that hangs offline.

    The tokenizer check is NOT skipped just because the user asked for this draft by name, and that
    is the one place ``--draft`` is not a force. A mismatched pairing does not fail loudly — it
    produces wrong tokens, which is the hardest failure in this whole feature to attribute — so an
    unverifiable draft comes back with ``compatible=False`` and :func:`forgeloop.fleet.speculative.
    size_draft` refuses it. What ``--draft`` does override is the POLICY gates (already fast enough,
    the acceptance prior is low, the arithmetic does not clear the bar); those are ForgeLoop's
    opinions and the user is entitled to a different one."""
    from forgeloop.fleet import speculative as spec_mod

    raw = str(name or "").strip()
    if not raw:
        return None, "no draft model was named"
    path = raw if Path(raw).is_file() else (spec_mod.default_local_lookup(raw) or "")
    if not path:
        return None, (
            f"ForgeLoop could not find {raw} on this machine. A draft model has to be present "
            f"before it can be verified — its tokenizer is read from the file itself — so download "
            f"it first, or pass the path to a file you already have"
        )
    facts = spec_mod.ModelFacts.from_gguf_path(path, repo_id=raw)
    if facts is None:
        return None, f"ForgeLoop could not read {path} as a model file, so it cannot be used"
    ok, reason = spec_mod.compatible(target, facts.profile, draft_tokenizer=facts.tokenizer)
    profile = facts.profile
    try:
        size = Path(path).stat().st_size
    except OSError:  # pragma: no cover - the file was readable one line ago
        size = 0
    candidate = spec_mod.DraftCandidate(
        repo_id=raw,
        filename=Path(path).name,
        local_path=path,
        params_total=int(getattr(profile, "params_total", 0) or 0),
        params_active=int(getattr(profile, "params_active", 0) or 0),
        weights_bytes=int(size),
        publisher=spec_mod.publisher_of(raw),
        family=spec_mod.family_key(raw),
        lineage=spec_mod.lineage_key(raw),
        role=spec_mod.role_of(raw),
        variant=spec_mod.variant_of(raw),
        tokenizer=facts.tokenizer,
        compatible=bool(ok),
        reason=str(reason),
        source="requested",
        profile=profile,
    )
    return candidate, str(reason)


def _spec_for(args: argparse.Namespace, the_plan: Any, caps: Any,
              placement: Any) -> Tuple[Any, List[str]]:
    """The :class:`~forgeloop.fleet.speculative.SpecConfig` the lever chain should be given.

    Three paths, and the difference between them is who decided:

    * ``--no-draft`` — a disabled config whose ``reason`` names the flag. Returned rather than
      ``None`` so the ``--advanced`` view can say "off because you asked", which is a different
      sentence from "off because nothing suitable was found".
    * ``--draft MODEL`` — that model, verified (:func:`_forced_draft`) and sized
      (:func:`forgeloop.fleet.speculative.size_draft`). ForgeLoop's own policy verdict is still
      computed and still reported, but it does not veto: the user named the draft.
    * neither — a LOCAL-ONLY search (:func:`forgeloop.fleet.speculative.find_draft`), then
      :func:`forgeloop.fleet.speculative.should_speculate`, which says no by default and names which
      of its six documented losing cases applied. No hub search: planning must not network.

    The acceptance rate behind every one of these is a PRIOR — see
    :class:`forgeloop.fleet.speculative.AcceptancePrior`. Nothing on this path has been measured on
    this machine, the modules say so in their own notes, and those notes are rendered verbatim."""
    from forgeloop.fleet import speculative as spec_mod

    notes: List[str] = []
    if bool(getattr(args, "no_draft", False)):
        return spec_mod.SpecConfig(enabled=False, reason=(
            "you passed --no-draft, so ForgeLoop is not using a second model to guess ahead")), notes

    target = the_plan.model
    config = the_plan.config
    hardware = the_plan.hardware
    context = int(getattr(config, "context", 0) or 4096)
    requested = str(getattr(args, "draft", "") or "").strip()

    if requested:
        draft, reason = _forced_draft(target, requested)
        if draft is None:
            return spec_mod.SpecConfig(enabled=False, reason=reason), notes
    else:
        try:
            from forgeloop.fleet.catalog import load as load_catalog

            catalog: Any = load_catalog()
        except Exception:  # noqa: BLE001 - an unreadable catalog costs candidates, not the plan
            catalog = None
        try:
            found = spec_mod.find_draft(target, catalog=catalog, local_only=True)
        except Exception:  # noqa: BLE001
            found = []
        if not found:
            # Two different things reach here and the difference is what the user can DO about it.
            # `find_draft` proposes siblings from the catalog and then keeps the ones already
            # downloaded, so an empty result means either "nothing suitable is downloaded" or
            # "ForgeLoop's catalog lists no model small enough to draft for this one" — and for
            # every Qwen3 model at or below 4B it is the second, because the shipped catalog's
            # smallest Qwen3 entry IS the 4B. Saying "no draft is on this machine" in that case is
            # wrong in the way that wastes a user's afternoon: they go and download one, ForgeLoop
            # still does not see it, and nothing explains why.
            try:
                surveyed = spec_mod.survey_drafts(target, catalog=catalog, local_only=True)
            except Exception:  # noqa: BLE001
                surveyed = []
            if not surveyed:
                reason = (
                    "ForgeLoop knows of no model small enough to draft for this one. A draft has "
                    "to be a smaller model of the same lineage, and candidates come from "
                    "ForgeLoop's catalog — which lists none below this size for this family, so "
                    "there is nothing to look for on disk. Name one yourself with --draft MODEL")
            else:
                # The candidates are mostly the same handful of models republished by several
                # people, and they are refused for the same reason each time. Naming all 23 and
                # repeating the sentence is how a helpful explanation becomes an unreadable one:
                # name a few, give the reason once, keep it to a line a person will actually read.
                unique = list(dict.fromkeys(
                    str(getattr(c, "repo_id", "?")) for c in surveyed))
                shown = ", ".join(unique[:3])
                more = f" and {len(unique) - 3} more" if len(unique) > 3 else ""
                first = next((str(getattr(c, "reason", "")) for c in surveyed
                              if getattr(c, "reason", "")), "none was usable as a draft")
                # The owning module's reason ends in a paragraph of caveat; the first sentence is
                # the finding and the rest is background that belongs in `--advanced` prose, not
                # in a one-line refusal.
                headline = first.split(". ")[0].rstrip(".")
                reason = (
                    f"ForgeLoop considered {len(unique)} candidate draft model(s) "
                    f"({shown}{more}) and could not use any of them — {headline}. "
                    "Name one yourself with --draft MODEL")
            return spec_mod.SpecConfig(enabled=False, reason=reason), notes
        draft = found[0]

    spec = spec_mod.size_draft(target, draft, hardware, placement, context=context)
    try:
        ok, reason = spec_mod.should_speculate(
            target, draft, hardware, placement, spec=spec, context=context,
            parallel=int(str(getattr(config, "extra", {}).get("parallel", "") or 1) or 1),
            caps=caps if caps is not None else None,
        )
    except Exception:  # noqa: BLE001 - a gate that cannot run is not a licence to speculate
        ok, reason = False, "ForgeLoop could not evaluate this draft pairing"

    if requested:
        if not spec.enabled:
            return spec, notes
        if not ok:
            notes.append(
                "you named a draft model explicitly, so ForgeLoop is using it even though its own "
                f"reading was against it: {reason}"
            )
        return spec, notes
    if not ok:
        return spec_mod.SpecConfig(enabled=False, reason=reason,
                                   draft_repo=getattr(draft, "repo_id", ""),
                                   draft_path=getattr(draft, "local_path", "")), notes
    return spec, notes


def _levers_for(the_plan: Any, args: argparse.Namespace, deps: Deps) -> _Levers:
    """Run the Batch-15 lever chain for a successful plan. Never raises, never networks.

    Two passes over :func:`forgeloop.fleet.candidates.levers`, and the reason is a real dependency
    rather than an oversight: sizing a draft model requires knowing what the TARGET already occupies
    on the device, and that is the expert placement the first lever solves. Solving a second
    placement here to feed the draft would risk two answers to one question. So pass one runs with
    no draft and is read only for :attr:`forgeloop.fleet.candidates.Lever.data`; pass two runs with
    the draft that placement produced. Both passes are pure arithmetic over three profiles — no
    clock, no filesystem, no randomness — so running the chain twice costs nothing observable.

    A failed plan, a plan with no configuration, or any exception at all yields an empty result: the
    levers are an enhancement to a plan, and a plan the user can read is worth more than a traceback
    about a lever they never asked for."""
    if not getattr(the_plan, "ok", False) or the_plan.config is None:
        return _Levers()
    try:
        from forgeloop.fleet import candidates as candidates_mod
        from forgeloop.fleet import plan as plan_mod
    except Exception:  # noqa: BLE001 - pragma: no cover
        return _Levers()

    caps = _runtime_flags(the_plan, deps)
    flags = getattr(caps, "flags", None)
    available = sorted(str(f) for f in flags) if flags else None
    notes: List[str] = []
    if available is None:
        notes.append(
            "ForgeLoop could not read this server build's own list of accepted settings, so the "
            "decisions below assume the usual ones are available. Anything the build turns out not "
            "to accept is dropped at launch with a message, never passed blindly")

    weights = int(getattr(the_plan.estimate, "weights_bytes", 0) or 0)
    base = the_plan.config
    workload = getattr(args, "workload", None)
    # `chosen_model`, never `model`: the repo-level profile carries the format of whichever file's
    # header was read (the sharded BF16 on the 30B repo), and every lever that re-estimates memory
    # would then size a 61 GB model for an 18.6 GB configuration. `chosen_header` is the same fix
    # one rung better — the tensor table of the exact file about to be launched, when it is already
    # on disk, which turns the expert/non-expert split from an estimate into a measurement.
    model = getattr(the_plan, "chosen_model", None) or the_plan.model
    try:
        header = plan_mod.chosen_header(the_plan)
    except Exception:  # noqa: BLE001 - a header is an optimisation; its absence is a lower rung
        header = None

    def _chain(spec: Any) -> List[Any]:
        return candidates_mod.levers(
            model, the_plan.hardware, the_plan.pref, base, weights,
            workload=workload, spec=spec, available_flags=available, header=header,
        )

    try:
        first = _chain(None)
    except FleetError as exc:
        return _Levers(notes=(str(exc),))
    except Exception:  # noqa: BLE001
        return _Levers()

    placement = next((r.data for r in first if r.name == "expert_offload"), None)
    if placement is not None and not getattr(placement, "applicable", False):
        # A dense model, or a MoE whose experts all fit: there is no MoE placement to size a draft
        # against. `None` is what speculative.size_draft documents as "the target's device usage is
        # unknown", which keeps the draft off the GPU — the conservative direction.
        placement = None

    try:
        spec, spec_notes = _spec_for(args, the_plan, caps, placement)
        notes.extend(spec_notes)
    except FleetError as exc:
        spec = None
        notes.append(str(exc))
    except Exception:  # noqa: BLE001
        spec = None

    try:
        records = _chain(spec)
    except FleetError as exc:
        return _Levers(records=tuple(first), notes=tuple(notes) + (str(exc),))
    except Exception:  # noqa: BLE001
        records = first

    levered = None
    for record in records:
        if record.applies and record.config is not None:
            levered = record.config
    return _Levers(records=tuple(records), config=levered, notes=tuple(notes))


def _levers_block(result: _Levers, *, advanced: bool) -> str:
    """The lever chain rendered for a human. Empty string when there is nothing to say.

    **Default view.** Only the levers that APPLY, each as its own ``plain`` sentence — no flag
    names, no ``VRAM``, no ``KV``, nothing on :data:`PLAIN_BANNED_TERMS`. When none applies the
    result is the empty string and the command prints exactly what it printed before this feature
    existed, which is the regression the test suite pins.

    **``--advanced``.** Every lever, applicable or not, with the literal flags, the arithmetic, the
    owning module's reason and every note it produced. The refusals are the valuable half: a user
    asking why their 30B model is not using a draft model needs the reason, and the reason is what
    tells them whether they can change it."""
    if not result.records and not result.notes:
        return ""
    lines: List[str] = []
    if advanced:
        lines.append("Machine-specific settings (Batch 15 levers), in the order they are applied:")
        for record in result.records:
            verdict = "APPLIED" if record.applies else "not applied"
            lines.append(f"  {record.name:<16} {verdict}")
            if record.detail:
                lines.append(f"      flags   {record.detail}")
            lines.append(f"      why     {record.reason}")
            for note in record.notes:
                if str(note).strip():
                    lines.append(f"      note    {note}")
        for note in result.notes:
            lines.append(f"  note  {note}")
        return "\n".join(lines)

    applied = result.applied
    if not applied:
        return ""
    lines.append("  Fitting it to this machine:")
    for record in applied:
        text = str(record.plain or "").strip()
        if not text:
            continue
        lines.append(textwrap.fill(text, width=78, initial_indent="    - ",
                                   subsequent_indent="      "))
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def _levers_payload(result: _Levers) -> List[Dict[str, Any]]:
    """The lever chain as plain JSON data. Every field, applicable or not, refusals included."""
    return [
        {
            "name": record.name,
            "applies": bool(record.applies),
            "reason": record.reason,
            "plain": record.plain,
            "detail": record.detail,
            "notes": list(record.notes),
            "config": record.config.to_dict() if record.config is not None else None,
        }
        for record in result.records
    ]


def _cmd_plan(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet plan <ref>`` — the decision, before anything is downloaded or started.

    JSON is :meth:`forgeloop.fleet.plan.Plan.to_dict` under a ``command`` key, so the documented
    keys are that method's: ``ok``, ``stage``, ``error``, ``next_step``, ``offline``,
    ``display_name``, ``model``, ``runtime``, ``config``, ``estimate``, ``prediction``,
    ``download_bytes``, ``alternatives``, ``rejected``, ``notes``.

    This command never downloads and never launches, which is exactly why it exists: it is the
    thing you read before agreeing to either.

    ``--version`` names one of the rows ``fleet model`` printed (``v2``, or the exact format tag).

    Batch 15 adds a ``levers`` key to the JSON (one entry per decision, refusals included) and,
    when any of them applies, a short jargon-free paragraph to the human view saying what ForgeLoop
    is doing about this machine's limits. ``--advanced`` prints all five with their flags and their
    reasons. On a machine where none applies the output is unchanged, to the character.

    **The configuration printed here is the one ``serve`` will launch.** The lever chain runs first
    and :func:`forgeloop.fleet.plan.adopt` installs its result — re-sized, re-gated and
    re-predicted — before anything is rendered, so ``config``, the memory table and the prediction
    all describe the same server. They did not always: ``serve`` adopted the chain and ``plan`` did
    not, and the two commands disagreed about which flags would be passed."""
    the_plan, refusal = _apply_version(args, out, deps, "plan")
    if refusal is not None:
        return refusal
    levers = _levers_for(the_plan, args, deps)
    # Adopt before rendering, for the reason `plan.adopt` documents at length: `fleet serve` runs
    # the same chain and launches its configuration, so a `fleet plan` that printed the pre-lever
    # one was describing something that would never run. Everything below — the memory table, the
    # prediction, the JSON `config` — now comes from the configuration `serve` will launch.
    adopt_notes: List[str] = []
    if levers.config is not None:
        from forgeloop.fleet import plan as plan_mod

        adopt_notes = plan_mod.adopt(the_plan, levers.config)
    if out.json_mode:
        payload = {"command": "plan", **the_plan.to_dict(),
                   "levers": _levers_payload(levers)}
        if adopt_notes:
            payload["notes"] = list(payload.get("notes") or []) + adopt_notes
        out.json_obj(payload)
        return EXIT_OK if the_plan.ok else EXIT_FAILED

    if out.advanced:
        out.block(the_plan.advanced())
        block = _levers_block(levers, advanced=True)
        if block:
            out.line()
            out.block(block)
        for note in adopt_notes:
            out.line(f"  {note}")
        return EXIT_OK if the_plan.ok else EXIT_FAILED

    out.block(_condense_runtime_note(the_plan.summary(), the_plan))
    block = _levers_block(levers, advanced=False)
    if block:
        out.line()
        out.block(block)
    for note in adopt_notes:
        out.line(f"  {note}")
    if the_plan.ok:
        out.line()
        out.line(f"  Start it with:  forgeloop fleet serve {the_plan.reference}")
    else:
        for line in _shortfall_lines(the_plan):
            out.line(line)
    return EXIT_OK if the_plan.ok else EXIT_FAILED


def _condense_runtime_note(text: str, the_plan: Any) -> str:
    """Replace the runtime probe's search-path dump with one actionable line. Default view only.

    :func:`forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter.detect` records every location it
    looked in — a dozen paths, an environment variable spelling and a PATH entry per binary name —
    and :mod:`forgeloop.fleet.plan` appends that verbatim to its "the server was not found" note.
    That list is exactly right for ``--advanced``, where somebody is debugging why a binary they
    installed is not being seen. In the DEFAULT view it is twelve lines of paths in the middle of a
    six-line summary, and it buries the only thing a beginner can do about it.

    The replacement is keyed on data rather than on a pattern: the exact substring being removed is
    built from ``plan.runtime.notes``, which this function is handed. If :mod:`forgeloop.fleet.plan`
    ever changes how it composes that sentence the replacement simply does not fire and the output
    is what it is today — a no-op, never a mangled line. That is why this is a ``str.replace`` on a
    known-exact needle and not a regex over prose owned by another module."""
    runtime = getattr(the_plan, "runtime", None)
    if runtime is None or getattr(runtime, "available", True):
        return text
    detail = str(getattr(runtime, "notes", "") or "").strip()
    if not detail or f"({detail})" not in text:
        return text
    return text.replace(
        f" ({detail})",
        ". Run `forgeloop fleet install` and ForgeLoop will fetch the right build for this "
        "machine (`--advanced` lists everywhere it looked)",
    )


# =============================================================================================
# key
# =============================================================================================
def _cmd_key(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet key <new|list|revoke|show>`` — the credentials for the local endpoint.

    One handler for four verbs, because they share a keystore and a set of refusals and splitting
    them into four functions would mean four places to keep the "never print a key" rule.

    JSON keys, all commands: ``command`` (``"key"``), ``ok``, ``action``. Then:

    * ``new`` — ``key_id``, ``name``, ``created_at``, ``expires_at``, and **``key``, the plaintext**.
    * ``list`` — ``keys``: a list of :meth:`forgeloop.fleet.keys.ApiKey.public_dict`.
    * ``show`` — ``key``: one ``public_dict``. (The field is named ``key`` in both, and in ``show``
      it is a metadata object, never a credential. See the asymmetry note below.)
    * ``revoke`` — ``key_id``, ``revoked_at``.

    **The asymmetry, stated once here and again in the parser's help.** ``key new --json`` puts the
    plaintext in the document, because a caller who asked for machine-readable output asked for the
    thing they just created and has nowhere else to get it — that is the whole point of a
    programmatic mint. ``list`` and ``show`` never can: the store holds a SHA-256 digest and there is
    no code path from a digest back to a key. So the asymmetry is not a policy that could be
    relaxed, it is arithmetic."""
    action = str(getattr(args, "key_action", "") or "")
    store = deps.key_store()
    if action == "new":
        return _key_new(args, out, store)
    if action == "list":
        return _key_list(args, out, store)
    if action == "revoke":
        return _key_revoke(args, out, store)
    if action == "show":
        return _key_show(args, out, store)
    out.error("say what to do with keys: new, list, revoke or show")
    return EXIT_USAGE


def _key_new(args: argparse.Namespace, out: Out, store: Any) -> int:
    """Mint one key and show it **once**, marked as the only time it will ever be shown.

    The "once" is not a UI convention this function chooses to honour — it is the only thing that is
    possible. :func:`forgeloop.fleet.keys.generate` returns the plaintext as a value beside the
    record, the record is a ``slots=True`` frozen dataclass with nowhere to put it, and what is
    persisted is a digest. When this function returns, the string is gone from ForgeLoop. Saying so
    in the output is therefore a warning about an irreversible fact rather than a scary label."""
    days = getattr(args, "expires", None)
    expires_in_s: Optional[float] = None
    if days is not None:
        try:
            span = float(days)
        except (TypeError, ValueError):
            out.error("--expires takes a number of days")
            return EXIT_USAGE
        # `not (span > 0)` rather than `span <= 0` because NaN fails every comparison and would
        # otherwise sail through into the keystore's own arithmetic.
        if not (span > 0):
            out.error("--expires must be a positive number of days; leave it out for a key that "
                      "does not expire")
            return EXIT_USAGE
        if not math.isfinite(span) or span > MAX_KEY_LIFETIME_DAYS:
            out.error(f"--expires must be at most {MAX_KEY_LIFETIME_DAYS:,.0f} days (a century); "
                      f"leave it out for a key that does not expire at all")
            return EXIT_USAGE
        expires_in_s = span * SECONDS_PER_DAY

    name = str(getattr(args, "name", "") or "").strip() or "unnamed"
    try:
        record, plaintext = store.create(name, expires_in_s=expires_in_s)
    except FleetError as exc:
        out.json_obj(_fail_payload("key", str(exc), action="new"))
        out.error(str(exc))
        return EXIT_FAILED

    if out.json_mode:
        # The one document in this whole command surface that carries a credential. See _cmd_key.
        out.json_obj({
            "command": "key", "ok": True, "action": "new",
            "key_id": record.id, "name": record.name,
            "created_at": record.created_at, "expires_at": record.expires_at,
            "key": plaintext,
            "warning": "this is the only time this key can be read; ForgeLoop stores only a hash "
                       "of it",
        })
        out.note(f"  minted key {record.id} ({record.name}); the plaintext is in the JSON on "
                 f"stdout and nowhere else.")
        return EXIT_OK

    expiry = (f"expires {record.expires_at}" if record.expires_at else "does not expire")
    out.line(f"New API key for the local endpoint — {record.name} ({expiry}).")
    out.line()
    out.line("  THIS IS THE ONLY TIME THIS KEY WILL BE SHOWN. ForgeLoop stores a one-way hash of")
    out.line("  it, so it cannot print it again, and there is no recovery — if you lose it, revoke")
    out.line("  it and make another. Copy it somewhere safe now.")
    out.line()
    out.line(f"      {plaintext}")
    out.line()
    out.line(f"  Its public id is {record.id}. That id is safe to paste anywhere; it is what")
    out.line("  `forgeloop fleet key revoke` takes, and it authenticates nothing.")
    out.line()
    out.line("  Use it:")
    out.line("      forgeloop fleet serve <model> --api-key      # every key you have issued")
    out.line(f"      forgeloop fleet serve <model> --api-key {record.id}   # only this one")
    out.line("      forgeloop fleet connect                     # the setup for other software")
    return EXIT_OK


def _key_list(args: argparse.Namespace, out: Out, store: Any) -> int:
    """Every issued key, as metadata. **The key itself is not here and cannot be.**

    Revoked keys are listed rather than hidden, which is
    :meth:`forgeloop.fleet.keys.KeyStore.list`'s own default and the right one: somebody running
    this after an incident wants to see that the key was revoked, and a listing that quietly omitted
    it would look like nothing had ever happened."""
    records = store.list(include_revoked=True)
    if out.json_mode:
        out.json_obj({
            "command": "key", "ok": True, "action": "list",
            "keys": [r.public_dict() for r in records],
            "note": "metadata only — the keys themselves are stored as hashes and cannot be listed",
        })
        return EXIT_OK

    if not records:
        out.line("No API keys have been issued for this machine's local endpoint.")
        out.line()
        out.line("  `forgeloop fleet key new` mints one. You need one to serve the model to other")
        out.line("  software, and you need one before ForgeLoop will put it on your network.")
        return EXIT_OK

    rows = [[r.id, r.name or "-", str(r.created_at)[:10],
             str(r.last_used_at or "never")[:10], _key_status(r)] for r in records]
    out.table(["id", "name", "created", "last used", "status"], rows,
              title=f"{len(records)} API key(s) for the local endpoint")
    out.line()
    out.line("  The keys themselves are not shown, here or anywhere else: ForgeLoop stores a")
    out.line("  one-way hash of each one, so a stolen keystore is worth nothing.")
    return EXIT_OK


def _key_revoke(args: argparse.Namespace, out: Out, store: Any) -> int:
    """Stop one key working. Effective on the next request — no restart, no reconnect.

    That immediacy is the reason the ForgeLoop gateway exists at all: llama-server reads its
    ``--api-key-file`` once, at startup, so revoking a key there means restarting the model. The
    gateway re-reads the keystore on every request."""
    key_id = str(getattr(args, "key_id", "") or "").strip()
    record = store.revoke(key_id)
    if record is None:
        message = f"no key with id {key_id!r} — `forgeloop fleet key list` shows the ids"
        out.json_obj(_fail_payload("key", message, action="revoke", key_id=key_id))
        out.error(message)
        return EXIT_FAILED
    if out.json_mode:
        out.json_obj({"command": "key", "ok": True, "action": "revoke",
                      "key_id": record.id, "revoked_at": record.revoked_at})
        return EXIT_OK
    out.line(f"Revoked {record.id} ({record.name or 'unnamed'}).")
    out.line()
    out.line("  It stops working on the very next request — nothing needs restarting, because the")
    out.line("  endpoint checks the keystore each time. The record is kept so you can still see")
    out.line("  that the key existed and when it was withdrawn.")
    return EXIT_OK


def _key_show(args: argparse.Namespace, out: Out, store: Any) -> int:
    """One key's metadata. Named ``show`` and showing no key, which is the entire point.

    Worth being explicit about, because "show" is the verb somebody reaches for when they have lost
    a key: this prints when it was made, when it was last used and whether it still works, and it
    prints those things precisely because the one thing it cannot print is the key."""
    key_id = str(getattr(args, "key_id", "") or "").strip()
    record = store.get(key_id)
    if record is None:
        message = f"no key with id {key_id!r} — `forgeloop fleet key list` shows the ids"
        out.json_obj(_fail_payload("key", message, action="show", key_id=key_id))
        out.error(message)
        return EXIT_FAILED
    if out.json_mode:
        out.json_obj({"command": "key", "ok": True, "action": "show",
                      "key": record.public_dict(),
                      "note": "metadata only — the key itself is stored as a hash and cannot be "
                              "shown"})
        return EXIT_OK
    usage = getattr(record, "usage", None)
    rows = [
        ["id", record.id],
        ["name", record.name or "-"],
        ["created", record.created_at or "?"],
        ["last used", record.last_used_at or "never"],
        ["expires", record.expires_at or "never"],
        ["status", _key_status(record)],
        ["requests", f"{int(getattr(usage, 'requests', 0) or 0):,}"],
    ]
    out.table(["", ""], rows, title=f"key {record.id}")
    out.line()
    out.line("  The key itself is not shown: ForgeLoop stores a one-way hash of it and cannot")
    out.line("  recover it. If it is lost, revoke this one and mint another.")
    return EXIT_OK


# =============================================================================================
# connect
# =============================================================================================
def _cmd_connect(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet connect`` — the setup for whatever the user actually wants to run.

    Reads the note ``serve`` left at :data:`ENDPOINT_FILENAME`, checks whether anything is still
    listening there, and prints the same recipes ``serve`` printed — with the same real host, port
    and model id. It exists because the moment a user needs these is usually not the moment they
    started the server: they are in a second terminal, in their editor, with the serve output four
    screens up.

    **It cannot print the key, and it says so rather than printing a fake one.** The record on disk
    holds no credential and the keystore holds only hashes, so the key slot carries
    :data:`KEY_PLACEHOLDER` and :data:`_LOST_KEY_HINT`. That is the honest cost of storing hashes
    and it is worth paying.

    JSON keys: ``command``, ``ok``, ``endpoint`` (never a key), ``recipes``, ``reachable``,
    ``recorded_at``.

    **A recorded endpoint that is no longer answering is still a success.** It exits 0, says so in
    a paragraph, and reports ``"reachable": false`` — because the recipes are correct either way and
    "the server is not running" is an observation about the world rather than a failure of this
    command. A caller that cares reads the field; a person that cares reads the paragraph. Only a
    missing record is a failure, and that one means there is nothing to print at all."""
    record = _read_endpoint_record(deps)
    if record is None:
        # Worded precisely. A plain `fleet serve` may well be running: it is not recorded here
        # because it has no key and no Anthropic route, so there is nothing for this command to
        # hand to other software. Saying "nothing is being served" would be false in that case, and
        # a user staring at a live server being told it does not exist stops trusting the tool.
        message = ("no endpoint for other software is being served right now — `forgeloop fleet "
                   "serve` records one only when it is started with --api-key or --no-auth")
        out.json_obj(_fail_payload("connect", message))
        out.line("There is no endpoint here for other software to use.")
        out.line()
        out.line("  A plain `forgeloop fleet serve` starts a model for ForgeLoop only: no API key,")
        out.line("  and no Anthropic-shaped route, so there is nothing to hand to an editor plugin")
        out.line("  or an agent framework. Start it with a front door instead:")
        out.line("      forgeloop fleet serve <model> --api-key")
        out.line("  and this command will print the setup for whatever you want to point at it.")
        return EXIT_FAILED

    endpoint = _endpoint_from_record(record)
    alive = deps.reachable(endpoint.host, endpoint.port)
    recipes = connection_recipes(endpoint, tool=getattr(args, "tool", None))

    if out.json_mode:
        out.json_obj({
            "command": "connect", "ok": True,
            "endpoint": endpoint.to_dict(),
            "recipes": [r.to_dict() for r in recipes],
            "reachable": bool(alive),
            "recorded_at": record.get("recorded_at"),
        })
        return EXIT_OK

    if not alive:
        out.line("The endpoint below was recorded by `forgeloop fleet serve`, but nothing is")
        out.line("answering there now — the server that wrote it has stopped. Start it again and")
        out.line("these values will be correct.")
        out.line()
    out.block(format_recipes(endpoint, recipes))
    return EXIT_OK


# =============================================================================================
# serve
# =============================================================================================
def _cmd_serve(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet serve <ref>`` — plan it, ask, launch it, hold it up.

    The order is fixed and is the point of the command: the user sees the plan and the download
    size BEFORE anything is fetched or started, and ``--yes`` is the only way to skip the question.
    A decline exits without touching the network or the GPU.

    JSON keys: ``command``, ``ok``, ``model``, ``base_url``, ``openai_base_url``, ``pid``,
    ``config``, ``attempts``, ``measured`` (a benchmark result, or ``null`` when ``--no-bench``),
    ``recovery``, ``notes``. Batch 14 adds ``anthropic_base_url``, ``model_id``, ``auth_required``,
    ``key_ids`` and ``connect`` (the endpoint plus the connection recipes). **None of them ever
    carries a key** — see :func:`_serve_endpoint`.

    ``--port`` names **the port the user will connect to**, and that is one sentence with two
    implementations because there are two things listening. With no front door it rewrites the
    chosen configuration's port before launch, exactly as it did in Batch 12 (it is not a tuning
    knob — see :meth:`forgeloop.fleet.types.InferenceConfig.key`, which excludes host and port — so
    it invalidates nothing cached). With a front door (``--api-key`` / ``--no-auth``) it is the
    GATEWAY's port, because the gateway is the address a client is given and the runtime behind it
    is an implementation detail on loopback. Either way the flag means the same thing to the person
    typing it.

    When the local server is missing this command now OFFERS to install it rather than only
    reporting its absence — see :func:`_require_runtime`. A successful install re-plans, because the
    configuration the planner produced was computed against a runtime that did not exist and the
    real one may report different capabilities.

    **Batch 14: the front door is opt-in, and the default is untouched.** With none of
    ``--api-key``/``--no-auth``/``--lan`` passed, not one line below behaves differently than it did
    before this batch: one model server on ``127.0.0.1``, no listener, no key, no keystore read.
    That is a deliberate property and the regression test asserts it on the arguments handed to
    ``start_session``, not merely on the exit code."""
    auth, refusal = _resolve_serve_auth(args, out, deps)
    if refusal is not None:
        return refusal

    #: The Batch-15 lever chain for whichever plan `_prepare` last produced. A cell rather than a
    #: return value because `_prepare` runs twice (a runtime install re-plans) and only the second
    #: run's chain describes the configuration that will actually launch.
    chain_box: List[_Levers] = [_Levers()]

    def _prepare() -> Tuple[Optional[Any], Optional[int]]:
        """Plan, honour ``--version``, apply ``--port``, and show it. Used twice: once normally, and
        again after an install, because a plan made against a runtime that did not exist has to be
        re-made against the one that now does."""
        made, stop = _apply_version(args, out, deps, "serve")
        if stop is not None:
            return None, stop
        made, stop = _plan_or_fail(made, out, "serve")
        if stop is not None:
            return None, stop
        # With a gateway, --port belongs to the gateway (see the docstring) and the runtime keeps
        # the port the planner picked, on loopback, behind it.
        if args.port and not auth.gateway and made.chosen is not None:
            made.chosen.config = replace(made.chosen.config, port=int(args.port))
        # The lever chain is computed AFTER --version and --port have settled, because both change
        # the configuration it is solved against, and BEFORE the plan is printed, because what is
        # printed has to be what launches. Adopting it first and rendering second is the whole fix
        # for a real divergence: the chain's configuration went onto `made.chosen` *after*
        # `advanced()` had already printed the pre-lever one, so the memory table, the prediction
        # and the flag list a user read and consented to described a configuration the launcher
        # then replaced. `adopt` also re-sizes and re-gates, so those three agree with the flags.
        chain = _levers_for(made, args, deps)
        chain_box[0] = chain
        adopt_notes: List[str] = []
        if chain.config is not None and made.chosen is not None:
            # This is what puts --cpu-moe / --no-mmap / --no-kv-offload / -md / --cache-reuse on the
            # actual command line: `build_argv` reads them off the config's `extra` (and its `mmap`
            # and `draft_model` fields), gates each against this build's own --help, and drops with
            # a reason anything the build does not accept.
            # Imported here, in this scope, like every other `plan_mod` use in this module: the two
            # sibling call sites each carry their own local import and this one was written without
            # it, so `fleet serve` raised NameError at the moment it went to launch — after the plan
            # had been computed and printed, which is the most expensive place to fail.
            from forgeloop.fleet import plan as plan_mod

            adopt_notes = plan_mod.adopt(made, chain.config)
        out.block(made.advanced() if out.advanced
                  else _condense_runtime_note(made.summary(), made))
        block = _levers_block(chain, advanced=out.advanced)
        if block:
            out.line()
            out.block(block)
        for note in adopt_notes:
            out.line(f"  {note}")
        out.line()
        return made, None

    the_plan, refusal = _prepare()
    if refusal is not None:
        return refusal

    refusal, installed = _require_runtime(the_plan, args, out, deps, "serve")
    if refusal is not None:
        return refusal
    if installed:
        the_plan, refusal = _prepare()
        if refusal is not None:
            return refusal

    download = int(the_plan.download_bytes)
    if download > 0 and deps.offline():
        return _refuse_offline(out, "serve",
                               f"download the {fmt_bytes(download)} it needs")

    question = _serve_question(the_plan, download, auth)
    if not args.yes:
        out.line(question)
        if not deps.ask("Go ahead?"):
            return _declined(out, "serve", reference=the_plan.reference)
    else:
        out.note(question)

    # Last, so that a key is never created for a serve that turned out to be impossible; and before
    # the exposure notice, so that notice can name the key that will actually work.
    auth = _mint_pending_key(auth, out, deps)

    # The exposure gate is SEPARATE from the launch gate above and comes after it, deliberately.
    # They are two different costs — one is bandwidth and a GPU, the other is publishing a model to
    # a network — and folding them into one question would let a "yes" about a download authorize
    # something nobody read.
    refusal = _confirm_exposure(args, out, deps, auth)
    if refusal is not None:
        return refusal

    start_kwargs: Dict[str, Any] = {
        "offline": bool(getattr(args, "offline", False)),
        "allow_download": not deps.offline(),
    }
    if auth.gateway:
        # Only when asked. Passing gateway=False explicitly would be harmless today and would make
        # the regression ("nothing new reaches start_session") impossible to assert honestly.
        start_kwargs.update({
            "gateway": True,
            "api_keys": auth.store,
            "host": auth.host or None,
            "gateway_port": int(getattr(args, "port", 0) or 0),
            "allow_remote": bool(auth.lan),
        })
    try:
        session = deps.start_session(the_plan, **start_kwargs)
    except FleetError as exc:
        out.json_obj(_fail_payload("serve", str(exc), reference=the_plan.reference))
        out.error(str(exc))
        return EXIT_FAILED

    # Everything from here on happens with a live child process, so it all lives inside the
    # try/finally: a Ctrl-C during the measurement must still stop the server it started.
    measured: Optional[BenchmarkResult] = None
    endpoint = _serve_endpoint(session, auth)
    recipes = connection_recipes(endpoint) if auth.gateway else []
    try:
        if auth.gateway:
            _write_endpoint_record(deps, endpoint, pid=int(getattr(session, "pid", 0) or 0))
        if not args.no_bench:
            measured = _measure_running(session, out, deps)
        if out.json_mode:
            # `redacted` and not `endpoint`: the plaintext is stripped BEFORE the recipes are
            # rendered for a machine-readable document, so that even a future change to when a key
            # can be held cannot put one into a file somebody pipes into a repository. The only
            # command that writes a key into --json is `key new`, whose entire purpose is to hand
            # a caller the thing they just created.
            redacted = replace(endpoint, api_key="", key_hint=_LOST_KEY_HINT
                               if endpoint.auth_required else "")
            out.json_obj({
                "command": "serve",
                "ok": True,
                "model": session.model_name,
                "base_url": session.base_url,
                "openai_base_url": session.openai_base_url,
                "anthropic_base_url": endpoint.anthropic_base_url,
                "model_id": endpoint.model,
                "auth_required": bool(endpoint.auth_required),
                "key_ids": list(endpoint.key_ids),
                "pid": session.pid,
                "config": session.config.to_dict(),
                "attempts": int(getattr(session, "attempts", 1)),
                "measured": dc_to_dict(measured) if measured is not None else None,
                "recovery": list(getattr(session, "recovery_log", [])),
                "notes": list(getattr(session, "notes", [])),
                "levers": _levers_payload(chain_box[0]),
                "connect": {
                    "endpoint": redacted.to_dict(),
                    "recipes": [r.to_dict()
                                for r in connection_recipes(redacted)] if auth.gateway else [],
                },
            })
        elif out.advanced:
            # Session.describe() is the full operator view: the status block, the recovery
            # narration and the wiring snippet. It speaks the fleet's vocabulary (VRAM, KV), which
            # is why it belongs here and not in the default view.
            out.block(session.describe())
            out.line()
            _print_connection(out, auth, endpoint, recipes)
            out.line("  Leave this running. Press Ctrl-C to stop it.")
        else:
            out.block(_serve_block(session, measured, the_plan, gateway=auth.gateway))
            out.line()
            _print_connection(out, auth, endpoint, recipes)
            out.line("  Leave this running. Press Ctrl-C to stop it.")
        deps.hold(session)
    finally:
        if auth.gateway:
            # Before stop(), so a Ctrl-C that races the shutdown still removes the note rather than
            # leaving a second terminal pointed at a port nothing answers on.
            _remove_endpoint_record(deps)
        session.stop()
    return EXIT_OK


def _print_connection(out: Out, auth: "_ServeAuth", endpoint: Endpoint,
                      recipes: Sequence[Recipe]) -> None:
    """The last thing ``serve`` prints, because it is the thing the user is there for.

    With a front door: the endpoint, the model id, and the recipes — with the key inlined when
    ForgeLoop legitimately holds one, which is exactly when it minted it moments ago (announced by
    :func:`_mint_pending_key` before the launch, so it survives a launch that fails). Without one: a
    single line naming ``--api-key``, because the endpoint the user has is ForgeLoop-only — it
    speaks no Anthropic shape and it checks no key — and printing four SDK snippets for it would be
    selling something that half works.

    Nothing here reaches ``--json``: that path builds its recipes from an endpoint whose key has
    been stripped first, and refuses to mint at all."""
    if not auth.gateway:
        out.line("  Other software (an editor plugin, an agent framework, anything with a base")
        out.line("  URL and an API key) needs a key and the Anthropic shape as well:")
        out.line("      forgeloop fleet serve <model> --api-key      # restart it with a front door")
        out.line()
        return
    out.block(format_recipes(endpoint, recipes))
    out.line()


def _plan_or_fail(the_plan: Any, out: Out, command: str) -> Tuple[Optional[Any], Optional[int]]:
    """``(plan, None)`` when the plan is launchable; ``(None, exit_code)`` when it is not.

    The refusal rendering that ``serve`` and ``optimize`` share, including the shortfall arithmetic
    added in Batch 13 — a plan that produced nothing must say what it needed and what the machine
    has, or the user cannot tell whether a bigger disk would fix it."""
    if the_plan is not None and the_plan.ok and the_plan.config is not None:
        return the_plan, None
    error = getattr(the_plan, "error", "") or "no configuration was produced"
    if out.json_mode:
        out.json_obj(_fail_payload(command, error,
                                   reference=getattr(the_plan, "reference", ""),
                                   next_step=getattr(the_plan, "next_step", "")))
    else:
        out.block(_condense_runtime_note(the_plan.summary(), the_plan))
        for line in _shortfall_lines(the_plan):
            out.line(line)
    return None, EXIT_FAILED


def _require_runtime(the_plan: Any, args: argparse.Namespace, out: Out, deps: Deps,
                     command: str) -> Tuple[Optional[int], bool]:
    """Make sure a launch has something to launch. Returns ``(exit_code_or_None, installed)``.

    A command that ends in a running server (``serve``, ``optimize``) needs the local model server
    binary, and the plan already knows whether it is here — ``plan`` prints "the llama.cpp server
    was not found on this machine" in its own notes. Acting on that BEFORE the download is the whole
    point: ``forgeloop fleet serve <ref> --yes`` on a machine with no llama-server used to fetch the
    whole model first and discover the missing binary afterwards, which spends gigabytes of somebody
    else's bandwidth on an outcome that was knowable for free.

    **Batch 13 turns the refusal into an offer.** Reporting "you do not have llama-server" and
    stopping was the correct thing to do while there was nothing ForgeLoop could do about it. There
    is now: :mod:`forgeloop.fleet.install` picks the build for this machine and fetches it. So the
    default view asks — one question, with the size and the reason in it — and ``--yes``, which
    already means "do not stop to ask me about spending my bandwidth", carries the install too.

    **Everything about the install is wrapped, including exceptions that are not ours.** The
    installer's central promise is that a failure is a handover and never a dead end
    (:func:`forgeloop.fleet.install.manual_instructions`), and that promise has to survive an
    installer that fails in a way this module did not anticipate — a proxy returning HTML, a
    filesystem that refuses a rename, a bug. A traceback out of ``serve`` would break the promise
    and lose the model download the user was actually asking for, so any exception becomes the same
    thing an anticipated one becomes: the manual instructions, the "nothing was downloaded and
    nothing was started" guarantee, and a non-zero exit.

    Written defensively (``getattr``) because ``deps.plan`` is an injection seam and a fake need not
    carry a full :class:`~forgeloop.fleet.types.RuntimeProfile`; an absent field means "we cannot
    tell", and the honest response to that is to proceed rather than to block on a guess."""
    runtime = getattr(the_plan, "runtime", None)
    if runtime is None or getattr(runtime, "available", True):
        return None, False
    name = getattr(runtime, "name", "") or DEFAULT_RUNTIME
    detail = getattr(runtime, "notes", "") or ""
    reference = getattr(the_plan, "reference", "")

    out.line(f"The program that runs models ({name}) is not installed on this machine yet.")
    if out.advanced and detail:
        out.line(f"  {detail}")

    if deps.offline():
        message = (f"the {name} server is not installed and ForgeLoop is offline, so it cannot "
                   f"fetch it — nothing was downloaded and nothing was started")
        out.json_obj(_fail_payload(command, message, reference=reference, runtime=name,
                                   runtime_notes=detail, offline=True))
        out.line("  ForgeLoop is offline, so it cannot fetch it either.")
        out.line("  Unset FORGELOOP_OFFLINE, or point FORGELOOP_LLAMA_SERVER at a server you "
                 "already have.")
        out.line(f"  {message}.")
        return EXIT_FAILED, False

    out.line("  ForgeLoop can install it — it picks the right build for this machine."
             if not args.yes else
             "  ForgeLoop will install it now (--yes), picking the right build for this machine.")
    if not args.yes and not deps.ask("Install it now?"):
        message = ("the local model server is still not installed — nothing was downloaded and "
                   "nothing was started")
        out.json_obj(_fail_payload(command, message, reference=reference, runtime=name,
                                   runtime_notes=detail, declined=True))
        out.line(f"  {message}.")
        out.line("  Run `forgeloop fleet install` when you are ready, or point "
                 "FORGELOOP_LLAMA_SERVER at a server you already have.")
        return EXIT_FAILED, False

    out.note("  installing the local model server...")
    try:
        result = deps.do_install(hardware=the_plan.hardware, confirm=True)
    except Exception as exc:  # noqa: BLE001 - see the docstring: a handover, never a traceback
        manual = str(getattr(exc, "manual", "") or "")
        message = ("the local model server could not be installed automatically — nothing was "
                   "downloaded and nothing was started")
        out.json_obj(_fail_payload(command, message, reference=reference, runtime=name,
                                   install_error=str(exc), manual=manual))
        out.line(f"  {message}.")
        out.line(f"  What went wrong: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
        out.line()
        out.block(manual or deps.manual(getattr(the_plan, "hardware", None)))
        return EXIT_FAILED, False

    out.line(f"  Installed: {getattr(result, 'binary', '')}")
    return None, True


@dataclass(frozen=True, repr=False)
class _ServeAuth:
    """What front door ``serve`` will put in front of the model, decided before anything is planned.

    Frozen and built in exactly one place (:func:`_resolve_serve_auth`) so that every refusal in
    this area happens at one moment — before a download, before a model load, before a port is
    opened — and nothing downstream re-derives, for example, whether a LAN bind was authorized.
    That mirrors :class:`forgeloop.fleet.session._GatewayOptions`, which enforces the same rules one
    layer down; the duplication is deliberate, because a security gate that exists in one place is a
    security gate that moves the day somebody refactors the other.

    :attr:`minted_key` holds a plaintext for the few seconds between minting and printing. ``repr``
    is overridden for the reason :class:`Endpoint` overrides it: a dataclass's generated ``repr`` is
    how a credential ends up in a pytest diff or a logging call nobody wrote on purpose."""

    #: Start a :class:`forgeloop.fleet.gateway.Gateway` at all. False = Batch-12 behaviour exactly.
    gateway: bool = False
    #: What the gateway verifies against: the real keystore, a :class:`_SelectedKeys` view of it, or
    #: ``None`` for ``--no-auth``.
    store: Optional[Any] = None
    #: A plaintext minted in THIS run, to be printed once. ``""`` otherwise.
    minted_key: str = ""
    minted_id: str = ""
    #: The user asked for authentication and holds no usable key, so one must be minted. Carried as
    #: an intention rather than performed during resolution: see :func:`_mint_pending_key`.
    needs_mint: bool = False
    #: Public ids that will work. Safe to print, to log, to put in ``--json``.
    key_ids: Tuple[str, ...] = ()
    #: The bind address, or ``None`` for the session's loopback default.
    host: Optional[str] = None
    lan: bool = False

    def __repr__(self) -> str:
        return (f"_ServeAuth(gateway={self.gateway}, auth={self.store is not None}, "
                f"host={self.host or '127.0.0.1'}, keys={len(self.key_ids)}, "
                f"minted={'yes' if self.minted_key else 'no'})")


def _serve_refusal(out: Out, message: str, *lines: str, **extra: Any) -> int:
    """One refusal shape for this command: the JSON envelope, the error, then the explanation.

    A separate function because the exposure refusals below are the ones a user is most likely to
    meet while in a hurry, and they have to read as an explanation rather than as an obstruction —
    which means the paragraph under them is not optional and should not be easy to forget."""
    out.json_obj(_fail_payload("serve", message, **extra))
    out.error(message)
    for line in lines:
        out.line(f"  {line}")
    return EXIT_FAILED


def _resolve_serve_auth(args: argparse.Namespace, out: Out,
                        deps: Deps) -> Tuple[_ServeAuth, Optional[int]]:
    """Turn ``--api-key`` / ``--no-auth`` / ``--lan`` into a decision, or into a refusal.

    Runs **first**, before the planner, because every refusal here is knowable for free and the
    alternative is telling somebody their flags do not make sense after a two-minute model load.

    The four outcomes:

    * **Nothing passed.** No gateway. Byte-for-byte the pre-Batch-14 command.
    * **``--no-auth``.** A gateway with no authentication, on loopback only. This is a real request
      — it adds the Anthropic shape to an endpoint that was already open to every process on the
      machine — and it is opt-in precisely because it is indistinguishable, from the outside, from
      forgetting to pass ``--api-key``.
    * **``--api-key`` with no value.** Every key the user has issued. If they have none, one is
      minted — not here, but by :func:`_mint_pending_key` after every other refusal has been
      cleared, because a credential created for a serve that never happened is one nobody ever saw
      the plaintext of. This function only records the intention.
    * **``--api-key <id>`` (repeatable).** Only those keys, through :class:`_SelectedKeys`.

    ``--lan`` is layered on top and refuses without authentication. That refusal is the most
    important line in this function and it is not negotiable: an unauthenticated model server on a
    network is a machine that will answer strangers' questions with the user's GPU."""
    raw = getattr(args, "api_key", None)
    no_auth = bool(getattr(args, "no_auth", False))
    lan = bool(getattr(args, "lan", False))
    # A bare ``--api-key`` appends the parser's ``const`` — an empty string, see build_parser — so
    # the flag's PRESENCE is ``raw is not None`` and the named ids are the non-empty entries. The
    # two are different questions: ``--api-key`` alone means "authenticate, against everything".
    ids = [str(v).strip() for v in (raw or []) if str(v or "").strip()]
    wants_auth = raw is not None

    if lan and not wants_auth:
        return _ServeAuth(), _serve_refusal(
            out,
            "--lan needs an API key, and there is none in this command",
            "--lan makes this model reachable from every machine that can route to yours. Without",
            "a key, anyone on that network could use your graphics card and read whatever the",
            "model is asked — so ForgeLoop will not do it, and there is no flag that makes it.",
            "",
            "What to do: `forgeloop fleet key new`, then re-run this with --api-key.",
            lan=True, authenticated=False)

    if not wants_auth:
        if no_auth:
            return _ServeAuth(gateway=True), None
        return _ServeAuth(), None

    store = deps.key_store()

    if ids:
        selected, refusal = _select_keys(ids, store, out)
        if refusal is not None:
            return _ServeAuth(), refusal
        active = selected.key_ids()
        auth = _ServeAuth(gateway=True, store=selected, key_ids=tuple(active), lan=lan)
    else:
        usable = _usable_keys(store)
        if not usable and out.json_mode:
            # Minting prints a plaintext, and the one machine-readable document that may carry a
            # key is `key new`'s. Refusing keeps that rule absolute instead of nearly true.
            return _ServeAuth(), _serve_refusal(
                out,
                "no API keys have been issued, and --json will not mint one",
                "A new key can only be read once, and this command's JSON document is not the",
                "place ForgeLoop will put a credential. Run `forgeloop fleet key new --json`,",
                "which exists to hand a caller exactly that, then serve with --api-key.",
                authenticated=True, keys=0)
        auth = _ServeAuth(gateway=True, store=store, needs_mint=not usable,
                          key_ids=tuple(r.id for r in usable), lan=lan)

    if lan:
        address = deps.lan_ip()
        if not address:
            return _ServeAuth(), _serve_refusal(
                out,
                "ForgeLoop could not work out this machine's address on the network",
                "--lan binds ONE named address so that what is published is exactly what was",
                "printed. Without a name for it, the only alternative is binding every interface",
                "on the machine — including ones you did not think about — which ForgeLoop will",
                "not do on a guess. Check that you are on a network, or leave --lan off.",
                lan=True)
        auth = replace(auth, host=address)
    return auth, None


def _mint_pending_key(auth: _ServeAuth, out: Out, deps: Deps) -> _ServeAuth:
    """Create the key ``--api-key`` implied, and print it, at the last possible moment.

    **Why this is not done during resolution, where it would read more naturally.** A key can be
    read once. If it were minted while the flags were being validated, every path that fails
    afterwards — an unresolvable model, a refused download, a declined exposure prompt, a launch
    that dies — would leave behind a real credential in the keystore whose plaintext nobody ever
    saw. That is not a leak, it is worse in a quiet way: an entry in ``fleet key list`` that can
    never be used and that the user has no reason to trust is theirs.

    So minting happens here, after every refusal that can be reached without side effects, and the
    announcement is printed **immediately** rather than saved for the connection block at the end.
    That ordering is what makes the key survive a launch failure: by the time anything else can go
    wrong, the user already has it on screen and in the keystore.

    Returns the auth unchanged when nothing needed minting."""
    if not auth.needs_mint:
        return auth
    record, plaintext = deps.key_store().create(SERVE_KEY_NAME)
    out.line(f"There were no API keys on this machine, so ForgeLoop made one ({record.id}).")
    out.line("THIS IS THE ONLY TIME IT WILL BE SHOWN — only a one-way hash of it is stored, so it")
    out.line("cannot be printed again. Copy it now; it also appears in the setup below.")
    out.line()
    out.line(f"    {plaintext}")
    out.line()
    return replace(auth, minted_key=plaintext, minted_id=record.id, needs_mint=False,
                   key_ids=tuple(sorted(set(auth.key_ids) | {record.id})))


def _select_keys(ids: Sequence[str], store: Any, out: Out) -> Tuple[Any, Optional[int]]:
    """Validate ``--api-key <id>`` values and wrap the store. ``(view, None)`` or ``(None, code)``.

    Three refusals, each of which is a mistake somebody will actually make:

    * **A plaintext key instead of an id.** Refused, and refused *loudly*, because the value has
      already been typed into a shell and is therefore already in the shell history and visible to
      every other process on the machine for the life of the command (``/proc/<pid>/cmdline`` on
      Linux, one WMI call on Windows). ForgeLoop cannot un-leak it; what it can do is not compound
      the mistake by accepting it, and tell the user to revoke it. The check is
      :func:`forgeloop.fleet.keys.looks_like_api_key`, the same pattern the log scrubber uses, so
      the two cannot drift apart.
    * **A model reference.** ``serve --api-key Qwen/Qwen3-8B`` is the argument order trap:
      ``--api-key`` takes an optional value, so a reference typed after it is swallowed as one. It
      gets its own message instead of "no key with that id".
    * **An id that is unknown, revoked or expired.** Named individually, because "one of your four
      keys is revoked" is not something the user can act on."""
    from forgeloop.fleet.keys import looks_like_api_key

    known = {}
    try:
        for record in store.list(include_revoked=True):
            known[str(record.id)] = record
    except Exception as exc:  # noqa: BLE001 - an unreadable keystore refuses, never proceeds
        return None, _serve_refusal(out, f"the keystore could not be read ({exc})")

    for value in ids:
        if looks_like_api_key(value):
            return None, _serve_refusal(
                out,
                "--api-key takes a key ID, not the key itself",
                "You have just put a working credential on a command line, where every other",
                "process on this machine can read it and where your shell has already written it",
                "to its history file. ForgeLoop will not accept it there.",
                "",
                "Revoke that key (`forgeloop fleet key revoke <id>`), mint another, and pass the",
                "short id that `forgeloop fleet key list` shows.")
        if is_model_reference(value):
            return None, _serve_refusal(
                out,
                f"--api-key takes a key id; {value!r} looks like a model",
                "--api-key's value is optional, so a model reference written after it is read as",
                "the key id. Put the model first: `forgeloop fleet serve <model> --api-key`.")
        if value not in known:
            return None, _serve_refusal(
                out, f"no key with id {value!r}",
                "`forgeloop fleet key list` shows the ids you have issued.")
        record = known[value]
        try:
            if not record.is_usable():
                return None, _serve_refusal(
                    out, f"key {value} is {_key_status(record)} and would authenticate nothing",
                    "Pick a key that is still active, or mint one with `forgeloop fleet key new`.")
        except Exception:  # noqa: BLE001 - a record that will not answer is not trusted
            return None, _serve_refusal(out, f"key {value} could not be checked")
    return _SelectedKeys(store, ids), None


def _confirm_exposure(args: argparse.Namespace, out: Out, deps: Deps,
                      auth: _ServeAuth) -> Optional[int]:
    """Say exactly what a routable bind publishes, then ask. ``None`` to proceed, an exit code not to.

    Loopback needs no ceremony and gets none — this returns immediately. Anything routable gets the
    whole paragraph BEFORE the socket exists, because a warning printed after the fact is a record.

    ``--yes`` skips the question and not the paragraph: the text still goes to the chatter stream,
    so a scripted run leaves the same evidence an interactive one does. That is the same rule the
    download consent follows, and it is what makes "I didn't know it was on the network" not a
    thing that can happen quietly."""
    if not auth.lan or not auth.host:
        return None
    port = int(getattr(args, "port", 0) or 0)
    where = f"{auth.host}:{port}" if port else f"{auth.host} on a port chosen by the system"
    ids = ", ".join(auth.key_ids) or "none"
    notice = "\n".join([
        "ForgeLoop is about to publish this model on your network.",
        f"  It will listen on            {where}",
        "  Who can reach it             every machine that can route to that address — other",
        "                               computers, phones, and anything else on the same network,",
        "                               including a guest network if this machine is on one",
        "  What they can do with it     use your graphics card, and read whatever anyone asks it",
        f"  What they need               one of these API keys: {ids}",
        "  How it travels               plain HTTP. There is no encryption here, so the key and",
        "                               every prompt and answer cross the network in the clear and",
        "                               anyone able to watch that network can read and reuse them",
        "",
        "  Only do this on a network you control, and revoke the key when you are done:",
        "      forgeloop fleet key revoke <id>",
    ])
    if getattr(args, "yes", False):
        out.note(notice)
        return None
    out.line(notice)
    if not deps.ask("Publish it on the network?"):
        return _declined(out, "serve", lan=True, host=auth.host)
    return None


def _serve_endpoint(session: Any, auth: _ServeAuth) -> Endpoint:
    """Everything a recipe needs, read off the live session. The single source for both renderings.

    The model id comes from :func:`forgeloop.fleet.gateway.server.normalize_model_id` applied to the
    config's model path, which is *the same function the gateway's own* ``GET /v1/models`` *uses* —
    so the name this recipe tells a client to send is the name that endpoint will list. Falling back
    to the session's display name keeps that true for a runtime whose model path is not a file, and
    an import failure falls back too rather than taking down a working serve.

    ``key_ids`` is read from the session (which re-reads the keystore, so a key revoked from another
    terminal is already gone) and falls back to what ``serve`` selected."""
    try:
        from forgeloop.fleet.gateway.server import normalize_model_id

        model_id = normalize_model_id(str(getattr(session.config, "model_path", "") or ""))
    except Exception:  # noqa: BLE001 - an optional import must not break a running server's report
        model_id = ""
    if not model_id:
        model_id = str(getattr(session, "model_name", "") or "")

    live_ids: Tuple[str, ...] = ()
    getter = getattr(session, "key_ids", None)
    if callable(getter):
        try:
            live_ids = tuple(str(i) for i in getter())
        except Exception:  # noqa: BLE001
            live_ids = ()

    openai_url = str(getattr(session, "openai_base_url", "") or "")
    host, port = _split_authority(openai_url)
    auth_required = bool(getattr(session, "auth_required", auth.store is not None))
    exposure = ""
    gateway = getattr(session, "gateway", None)
    notice = getattr(gateway, "exposure_notice", None)
    if callable(notice):
        try:
            exposure = str(notice())
        except Exception:  # noqa: BLE001
            exposure = ""
    return Endpoint(
        openai_base_url=openai_url,
        anthropic_base_url=str(getattr(session, "anthropic_base_url", "") or ""),
        model=model_id,
        host=host,
        port=port,
        auth_required=auth_required,
        key_ids=live_ids or auth.key_ids,
        api_key=auth.minted_key,
        key_hint="" if auth.minted_key or not auth_required else _LOST_KEY_HINT,
        exposure=exposure,
    )


def _split_authority(url: str) -> Tuple[str, int]:
    """``http://127.0.0.1:53411/v1`` -> ``("127.0.0.1", 53411)``. ``("", 0)`` when it will not parse.

    Used only to fill in the endpoint record so a second terminal can probe the port. A URL that
    does not parse yields a host nothing will probe, which reads as "not reachable" — the safe
    direction for a line that otherwise claims a dead endpoint is alive."""
    import urllib.parse

    try:
        parsed = urllib.parse.urlsplit(str(url or ""))
        return str(parsed.hostname or ""), int(parsed.port or 0)
    except (ValueError, TypeError):
        return "", 0


def _serve_question(the_plan: Any, download: int, auth: Optional[_ServeAuth] = None) -> str:
    """The consent text: what will be spent, in bytes and in words, before it is spent.

    The address line changes when there is a front door, because the plan's host and port are then
    the model server's *loopback* address behind the gateway rather than the address a client will
    use — and the gateway's own port is not known until it has bound one. Naming the wrong address
    in a consent prompt is a small lie that costs somebody a debugging session, so it says what is
    true at this moment instead."""
    name = the_plan.display_name or "this model"
    parts = [f"ForgeLoop is about to start {name} on this machine."]
    if download > 0:
        parts.append(f"  It will first download {fmt_bytes(download)}, once.")
    else:
        parts.append("  Nothing needs downloading — the files are already here.")
    if auth is not None and auth.gateway:
        where = auth.host or "this machine only"
        guard = "behind an API key" if auth.store is not None or auth.needs_mint else "with NO key"
        parts.append(f"  It will be reachable on {where}, {guard}; the exact address is printed "
                     f"once it is up.")
    elif the_plan.config is not None:
        parts.append(f"  It will listen on http://{the_plan.config.host}:{the_plan.config.port}")
    return "\n".join(parts)


def _serve_block(session: Any, measured: Optional[BenchmarkResult], the_plan: Any, *,
                 gateway: bool = False) -> str:
    """The running-server report for the DEFAULT view: the endpoint, the speed, how to use it.

    Written here rather than delegated to :meth:`forgeloop.fleet.session.Session.describe`, which
    is the operator view and names VRAM, the KV cache and the recovery ladder's own vocabulary.
    Both exist; ``--advanced`` prints that one.

    The speed line carries its provenance either way — "measured" when something timed it in this
    session, "estimated" when the number is still the planner's arithmetic — because a served
    endpoint that reports an estimate as a fact is exactly the lie this repo refuses to tell.

    ``gateway`` only changes one word: with a front door the endpoint named here is the gateway's,
    which is not only for ForgeLoop, so the label stops saying it is. The connection recipes are NOT
    built here — :func:`_print_connection` writes them after this block, so that the last thing on
    the screen is the thing the user came for. This function no longer ends with the "leave this
    running" line for the same reason; ``_cmd_serve`` prints it last, once, in every view."""
    if measured is not None and measured.decode_tps > 0:
        speed = f"{_speed_phrase(measured.decode_tps)} (measured just now)"
    else:
        predicted = float(getattr(the_plan.prediction, "decode_tps", 0.0) or 0.0)
        speed = (f"{_speed_phrase(predicted)} (estimated, not yet measured)" if predicted > 0
                 else "not measured, and ForgeLoop could not estimate it")
    url = session.openai_base_url
    lines = [
        f"{session.model_name} is running on this machine.",
        "",
        (f"  Endpoint             {url}" if gateway else f"  Point ForgeLoop at   {url}"),
        f"  Speed                {speed}",
        f"  Keeps in view        {int(session.config.context):,} tokens at a time",
    ]
    attempts = int(getattr(session, "attempts", 1) or 1)
    if attempts > 1:
        lines.append(
            f"  Getting it started   took {attempts} tries; ForgeLoop had to adjust the settings "
            f"(run again with --advanced to see exactly what changed)"
        )
    for note in list(getattr(session, "notes", []))[:3]:
        lines.append(f"  Worth knowing        {note}")
    lines += [
        "",
        "  To use it from an agent role, in configs/models.fleet.yaml:",
        "      provider: fleet",
        f"      base_url: {url}",
    ]
    return "\n".join(lines)


def _measure_running(session: Any, out: Out, deps: Deps) -> Optional[BenchmarkResult]:
    """One short measurement of the live server, so ``speed`` stops being an estimate.

    Failure here is not failure of the command: the server is up and usable either way, and a
    benchmark that could not run leaves the status line saying "estimated", which is true."""
    out.note("  measuring the real speed (a few seconds; --no-bench skips this)...")
    try:
        result = deps.run_benchmark(session.handle, decode_tokens=_SERVE_BENCH_TOKENS,
                                    prefill_sizes=(512,), sanity=False,
                                    budget_s=_SERVE_BENCH_BUDGET_S)
    except Exception as exc:  # noqa: BLE001 - a failed measurement must not kill a live server
        out.note(f"  could not measure it ({exc}); the speed shown is ForgeLoop's estimate")
        return None
    try:
        session.benchmarks.append(result)
    except Exception:  # noqa: BLE001 - a fake session may not carry the list
        pass
    return result


# =============================================================================================
# recommend
# =============================================================================================
def _cmd_recommend(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet recommend`` — what this machine should run, for the work named.

    JSON keys: ``command``, ``ok``, ``profile``, ``use_cases``, ``count``, ``recommendations``
    (each is a :class:`~forgeloop.fleet.types.Recommendation` encoded field-for-field, so
    ``model_id``, ``display_name``, ``reference``, ``quant``, ``score``, ``capability``,
    ``expected``, ``estimate``, ``why``, ``caveats``). ``reference`` is the repository to hand to
    ``fleet plan`` / ``fleet serve``; ``model_id`` is the catalog's own id and the Hub has never
    heard of it.

    An empty list is a real answer and exits non-zero: nothing in the catalog fits here at the
    requested profile. ``--make-it-run`` is the escape hatch."""
    pref = _preference(args)
    hardware = deps.detect_hardware()
    recs = deps.recommend_models(hardware, pref, top_k=max(1, int(args.top)))

    if out.json_mode:
        out.json_obj({
            "command": "recommend",
            "ok": bool(recs),
            "profile": pref.profile.value,
            "use_cases": pref.normalized_use_cases(),
            "count": len(recs),
            "recommendations": [dc_to_dict(r) for r in recs],
        })
        return EXIT_OK if recs else EXIT_FAILED

    if not recs:
        out.line("ForgeLoop could not find a model that fits this machine at the quality you asked")
        out.line("for. Try `forgeloop fleet recommend --make-it-run`, which accepts a slower")
        out.line("option, or `forgeloop fleet scan` to see what this machine has to work with.")
        return EXIT_FAILED

    if out.advanced:
        out.table(
            ("model_id", "reference", "quant", "score", "decode (basis)", "vram", "ram", "caveats"),
            [(r.model_id, r.reference or "-", r.quant, f"{r.score:.3f}",
              f"{r.expected.decode_tps:.1f} ({r.expected.basis})",
              fmt_bytes(r.estimate.vram_bytes), fmt_bytes(r.estimate.ram_bytes),
              "; ".join(r.caveats) or "-") for r in recs],
            title=f"recommendations — profile={pref.profile.value}",
        )
        return EXIT_OK

    out.line("Models ForgeLoop would run on this machine")
    out.line()
    for i, rec in enumerate(recs, start=1):
        out.line(f"  {i}. {rec.display_name or friendly_name(rec.model_id)}")
        out.line(f"       speed      {_speed_phrase(rec.expected.decode_tps)} "
                 f"(estimated, not yet measured)")
        out.line(f"       memory     {_memory_phrase(rec.estimate)}")
        for why in [_plainify(w) for w in rec.why][:_RECOMMEND_WHY_LINES]:
            out.line(f"       why        {why}")
        # Every caveat, not the first two. The provenance disclaimers ("assumed a conservative
        # 200 GB/s PRIOR", "capability numbers are hand-set priors") sort AFTER the practical ones,
        # so a fixed truncation was silently deleting exactly the sentences that keep the rest of
        # this block honest.
        for caveat in [_plainify(c) for c in rec.caveats][:_RECOMMEND_CAVEAT_LINES]:
            out.line(f"       watch out  {caveat}")
        target = rec.reference or rec.model_id
        out.line(f"       try it     forgeloop fleet plan {target}")
        out.line()
    return EXIT_OK


#: How many of the narrator's ``why`` lines the default view shows. The first two are the capability
#: claim and the speed claim, which are the two the reader has to be able to argue with.
_RECOMMEND_WHY_LINES: int = 2

#: How many ``caveats`` the default view shows. Generous rather than tidy: a caveat that says a
#: number is a prior is the reason the number above it may be printed at all, and a limit that can
#: cut it is a limit that will.
_RECOMMEND_CAVEAT_LINES: int = 6

#: Phrase-level rewrites applied to narration written for the ADVANCED/JSON surfaces before it is
#: shown in the default view. Ordered: longer phrases first, so "KV cache" is rewritten before a
#: bare "KV" could be.
#:
#: This exists because the two surfaces have genuinely different jobs. ``Recommendation.why`` and
#: ``.caveats`` are part of the JSON contract and must stay precise — a reader diffing them against
#: llama.cpp's own vocabulary needs "VRAM" and "Q4_K_M". The default view is for somebody who has
#: never typed either. Rewriting at the boundary keeps one narrator instead of two that will drift.
_PLAIN_REWRITES: Tuple[Tuple[str, str], ...] = (
    ("KV cache", "conversation cache"),
    ("KV", "conversation-cache"),
    ("tok/s", "tokens a second"),
    ("VRAM", "graphics-card memory"),
    ("bits-per-weight", "the format's size per weight"),
)


def _plainify(text: str) -> str:
    """Rewrite one narration line for the default view: no format tags, no acronyms.

    Quantization tags become the quality band they mean (``Q4_K_M`` -> ``high quality``), because
    the band is the thing a non-expert can act on and the tag is a lookup they cannot perform. The
    exact tag is still one ``--advanced`` or ``--json`` away, which is the whole point of having
    two surfaces.

    Lossy and unapologetic about it. The invariant it exists to hold is mechanical:
    ``plain_jargon(_plainify(x))`` must be empty for every line the narrator produces, and the test
    suite asserts that against the REAL narrator rather than against a fixture."""
    out = str(text or "")
    for term, replacement in _PLAIN_REWRITES:
        # Word-bounded, so "KV" cannot be rewritten out of the middle of a longer word.
        out = re.sub(r"\b" + re.escape(term) + r"\b", replacement, out,
                     flags=re.IGNORECASE)
    return _QUANT_TAG_RE.sub(lambda m: _quality_phrase(m.group(0)), out)


def _quality_phrase(quant_name: str) -> str:
    """:func:`_quality_label`, worded so it reads in place of a format tag mid-sentence.

    The bands are written as adjectives ("balanced"), and "Qwen3-4B at balanced" is not English.
    Appending the noun only where the band does not already carry one keeps "very high quality" and
    "practically the original" intact while fixing the bare adjectives."""
    label = _quality_label(quant_name)
    if "quality" in label or "original" in label:
        return label
    return f"{label} quality"


def _memory_phrase(estimate: Any) -> str:
    """Memory demand in words, naming pools rather than acronyms."""
    parts = []
    if int(getattr(estimate, "vram_bytes", 0)) > 0:
        parts.append(f"{fmt_bytes(estimate.vram_bytes)} on the graphics card")
    if int(getattr(estimate, "ram_bytes", 0)) > 0:
        parts.append(f"{fmt_bytes(estimate.ram_bytes)} of system memory")
    return ", ".join(parts) or "unknown"


# =============================================================================================
# optimize
# =============================================================================================
def _cmd_optimize(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet optimize <ref>`` — measure the neighbourhood, keep the winner.

    This is the command that converts the fleet's arithmetic into measurements. It launches the
    planned configuration, benchmarks it and its neighbours within ``--budget`` seconds, and
    persists the winner so the next ``serve`` of the same model on this machine starts from a
    measured configuration instead of an estimated one. Persistence is
    :class:`~forgeloop.fleet.autotune.TuningStores`' job, not this module's.

    **Three things this view must never conflate**, all of which it used to:

    * A configuration that was TIMED but failed its sanity check versus one that never ran. Both
      leave ``improvement`` at ``None``; only the second justifies "ForgeLoop could not time the
      starting point". :attr:`~forgeloop.fleet.autotune.TuningReport.improvement_reason` says which.
    * A measured decode rate versus a predicted one. The rate printed here comes from a stopwatch,
      and when the only rates available belong to results that failed the sanity check it is
      printed WITH that caveat rather than withheld — the measurement is real even when the verdict
      on the output is not.
    * "Saved" versus "nothing was written". The old text claimed a save unconditionally, so a run in
      which every candidate failed its sanity check told the user their settings were stored and the
      very next ``fleet bench`` told them nothing had ever been measured. Now the claim is read back
      off :attr:`~forgeloop.fleet.autotune.TuningReport.saved_entry`, which is the store's own
      receipt.

    JSON keys: ``command``, ``ok``, ``reference``, ``budget_s``, ``winner``, ``improvement``,
    ``improvement_reason``, ``stopped_because``, ``elapsed_s``, ``trials`` (config key, source,
    round, decode rate, ok, sane, verdict), ``measured`` (the winning benchmark, or ``null``),
    ``timed`` (the best benchmark that ran, sane or not), ``saved`` (bool) and ``saved_key`` /
    ``not_saved_because``.

    It launches, so it asks first unless ``--yes``. Like ``serve``, a missing local server is an
    OFFER to install one rather than a dead end."""
    the_plan = deps.make_plan(args.reference, pref=_preference(args),
                              offline=bool(getattr(args, "offline", False)))
    the_plan, stop = _plan_or_fail(the_plan, out, "optimize")
    if stop is not None:
        return stop

    refusal, installed = _require_runtime(the_plan, args, out, deps, "optimize")
    if refusal is not None:
        return refusal
    if installed:
        the_plan = deps.make_plan(args.reference, pref=_preference(args),
                                  offline=bool(getattr(args, "offline", False)))
        the_plan, stop = _plan_or_fail(the_plan, out, "optimize")
        if stop is not None:
            return stop

    budget = float(args.budget if args.budget is not None else DEFAULT_OPTIMIZE_BUDGET_S)
    download = int(the_plan.download_bytes)
    if download > 0 and deps.offline():
        return _refuse_offline(out, "optimize", f"download the {fmt_bytes(download)} it needs")

    out.block(the_plan.advanced() if out.advanced
              else _condense_runtime_note(the_plan.summary(), the_plan))
    out.line()
    question = (
        f"ForgeLoop will start this model several times over about "
        f"{human_duration(budget)} to find out which settings are actually fastest here."
        + (f"\n  It will first download {fmt_bytes(download)}, once." if download else "")
    )
    if not args.yes:
        out.line(question)
        if not deps.ask("Go ahead?"):
            return _declined(out, "optimize", reference=the_plan.reference)
    else:
        out.note(question)

    from forgeloop.fleet.autotune import TuningStores

    stores = TuningStores(bench=deps.benches(), config=deps.configs())
    try:
        session = deps.start_session(
            the_plan,
            offline=bool(getattr(args, "offline", False)),
            allow_download=not deps.offline(),
            autotune_budget_s=budget,
            benchmarker=lambda handle: deps.run_benchmark(handle),
            store=stores,
        )
    except FleetError as exc:
        out.json_obj(_fail_payload("optimize", str(exc), reference=the_plan.reference))
        out.error(str(exc))
        return EXIT_FAILED

    try:
        report = getattr(session, "tuning", None)
        measured = session.measured
        timed = _best_timed(report)
        if out.json_mode:
            out.json_obj({
                "command": "optimize",
                "ok": True,
                "reference": the_plan.reference,
                "budget_s": budget,
                "winner": session.config.to_dict(),
                "improvement": (report.improvement if report is not None else None),
                "improvement_reason": (report.improvement_reason if report is not None else ""),
                "stopped_because": (report.stopped_because if report is not None else ""),
                "elapsed_s": (report.elapsed_s if report is not None else 0.0),
                "trials": [
                    {"config_key": t.config.key(), "source": t.source, "round": t.round,
                     "decode_tps": t.result.decode_tps, "ok": t.result.ok, "sane": t.result.sane,
                     "verdict": t.verdict}
                    for t in (report.trials if report is not None else [])
                ],
                "measured": dc_to_dict(measured) if measured is not None else None,
                "timed": dc_to_dict(timed) if timed is not None else None,
                "saved": bool(report is not None and report.saved_entry is not None),
                "saved_key": (report.saved_entry.key
                              if report is not None and report.saved_entry is not None else None),
                "not_saved_because": (report.not_saved_because if report is not None else ""),
            })
        elif out.advanced:
            from forgeloop.fleet.autotune import format_report

            out.block(format_report(report) if report is not None else "(no tuning report)")
        else:
            out.line(f"ForgeLoop tried several settings for "
                     f"{session.model_name} and kept the fastest one.")
            if measured is not None:
                out.line(f"  Measured speed   {_speed_phrase(measured.decode_tps)} "
                         f"(measured, not estimated)")
            elif timed is not None:
                # The stopwatch DID run. Saying "not measurable" here — which is what this used to
                # do — throws away a real number and misdescribes what went wrong.
                out.line(f"  Measured speed   {_speed_phrase(timed.decode_tps)} (measured, but "
                         f"ForgeLoop is not keeping this setting — see below)")
            gain = report.improvement if report is not None else None
            if gain is not None:
                out.line(f"  Improvement      {pct(gain)} faster than ForgeLoop's first guess")
            elif report is not None:
                out.line(f"  Improvement      not comparable — {report.improvement_reason}")
            if report is not None and report.saved_entry is not None:
                out.line("  Saved            the next start of this model uses these settings")
            elif report is not None and report.not_saved_because:
                out.line(f"  Not saved        {report.not_saved_because}")
                out.line("                   the next start of this model uses ForgeLoop's "
                         "estimate, as before")
            _sanity_advice(out, report)
    finally:
        session.stop()
    return EXIT_OK


def _best_timed(report: Any) -> Optional[BenchmarkResult]:
    """The fastest trial whose STOPWATCH ran, sanity verdict aside, or ``None``.

    Separate from :attr:`forgeloop.fleet.session.Session.measured` (which requires ``sane``) so the
    view can print "we timed this at 26 tokens a second and are not keeping it" instead of implying
    nothing was timed. Deliberately not used to choose or store anything — it exists only so the
    report can be truthful about what happened."""
    trials = list(getattr(report, "trials", None) or ())
    ran = [t.result for t in trials if getattr(t, "timed", False)]
    if not ran:
        return None
    return max(ran, key=lambda r: float(r.decode_tps))


def _sanity_advice(out: Out, report: Any) -> None:
    """Explain a run in which everything was timed and nothing was trusted.

    This is the shape a user hits when a configuration is fast and its output is broken — and it is
    also the shape a harness bug produces, so the text names the evidence (the benchmark's own
    ``error``) rather than asserting a diagnosis the CLI cannot support."""
    if report is None or report.saved_entry is not None:
        return
    _, insane, _ = report.counts()
    if not insane:
        return
    detail = ""
    for trial in report.trials:
        if trial.verdict == "unsane" and trial.result.error:
            detail = str(trial.result.error).replace("\n", " ")
            break
    out.line()
    out.line("  Why: the settings ran and were timed, but their answers did not pass ForgeLoop's "
             "check that the model still makes sense.")
    if detail:
        out.note(f"  {detail}")


# =============================================================================================
# bench
# =============================================================================================
def _cmd_bench(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet bench <ref>`` — re-measure the configuration the cache says won.

    Deliberately does NOT tune: it launches exactly the stored winner and measures it. That is what
    makes it the right command for "did the driver update change anything?" — a tuning run would
    move the configuration and confound the comparison.

    JSON keys: ``command``, ``ok``, ``reference``, ``config``, ``stale``, ``result`` (a
    :class:`~forgeloop.fleet.types.BenchmarkResult`), ``recorded`` (was it appended to the log).

    With nothing in the cache for this machine there is nothing to measure, and the command says so
    and exits non-zero rather than tuning behind the user's back.

    **The lookup key and ``optimize``'s save must agree.** The entry is fetched with
    ``the_plan.config.model_path``, which for a hub reference is a bare filename; the writer
    (:func:`forgeloop.fleet.autotune._persist_winner`) uses the same plan-derived identity for
    exactly this reason. The stored CONFIG, by contrast, carries the resolved on-disk path, so it is
    launchable as written — and it is still run through :meth:`Deps.locate` first, because an entry
    saved before the weights moved (a cleared Hugging Face cache, a different drive) must produce a
    refusal naming the missing file rather than a llama-server that exits with "model file does not
    exist"."""
    the_plan = deps.make_plan(args.reference, pref=_preference(args),
                              offline=bool(getattr(args, "offline", False)))
    the_plan, stop = _plan_or_fail(the_plan, out, "bench")
    if stop is not None:
        return stop

    hardware = the_plan.hardware
    runtime = the_plan.runtime
    entry = deps.configs().get(hardware, the_plan.config.model_path, runtime.name or
                               DEFAULT_RUNTIME, runtime.version or "")
    if entry is None:
        message = (
            "ForgeLoop has not measured this model on this machine yet, so there is no saved "
            "configuration to re-check. Run `forgeloop fleet optimize " + args.reference +
            "` first."
        )
        out.json_obj(_fail_payload("bench", message, reference=the_plan.reference))
        if not out.json_mode:
            out.line(message)
        return EXIT_FAILED

    config: InferenceConfig = entry.config
    if not args.yes:
        out.line(f"ForgeLoop will start {the_plan.display_name or args.reference} once and time "
                 f"it. Nothing will be downloaded.")
        if not deps.ask("Go ahead?"):
            return _declined(out, "bench", reference=the_plan.reference)

    adapter = deps.get_adapter(runtime.name or DEFAULT_RUNTIME)
    handle = None
    try:
        # `bench` promised "nothing will be downloaded" one screen ago, so this resolves against
        # what is already on the disk and refuses otherwise. It is the same function `serve` and
        # `optimize` reach through `session.start`, so all three agree on where a model lives.
        config = deps.locate(config, the_plan, offline=True, allow_download=False)
        handle = adapter.launch(config)
        result = deps.run_benchmark(handle)
    except FleetError as exc:
        out.json_obj(_fail_payload("bench", str(exc), reference=the_plan.reference))
        out.error(str(exc))
        return EXIT_FAILED
    finally:
        if handle is not None:
            try:
                adapter.stop(handle)
            except Exception:  # noqa: BLE001 - stop runs in a finally; it must not throw
                pass

    recorded = False
    try:
        deps.benches().append(hardware, config.model_path, result,
                              runtime_name=runtime.name or DEFAULT_RUNTIME,
                              runtime_version=runtime.version or "", config=config)
        recorded = True
    except Exception as exc:  # noqa: BLE001 - an unwritable log must not discard the measurement
        out.note(f"  could not append to the benchmark log ({exc})")

    if out.json_mode:
        out.json_obj({
            "command": "bench",
            "ok": bool(result.ok),
            "reference": the_plan.reference,
            "config": config.to_dict(),
            "stale": entry.stale,
            "result": dc_to_dict(result),
            "recorded": recorded,
        })
        return EXIT_OK if result.ok else EXIT_FAILED

    if out.advanced:
        from forgeloop.fleet.bench import format_table

        out.block(format_table([result]))
        if entry.stale:
            out.line(f"  note: {entry.stale}")
        return EXIT_OK if result.ok else EXIT_FAILED

    if not result.ok:
        out.line(f"The saved settings did not run: {result.error or 'unknown failure'}")
        return EXIT_FAILED
    out.line(f"{the_plan.display_name or friendly_name(args.reference)} — measured just now")
    out.table(("", ""), [
        ("Speed", f"{_speed_phrase(result.decode_tps)} (measured)"),
        ("Time to start answering", human_duration(result.ttft_s)),
        ("Time to load", human_duration(result.load_time_s)),
        ("Sensible answers", "yes" if result.sane else "NO — this configuration is not usable"),
        ("Samples", str(result.samples)),
    ])
    if entry.stale:
        out.line()
        out.line(f"  Worth knowing: {entry.stale}")
    return EXIT_OK if result.sane else EXIT_FAILED


# =============================================================================================
# cache
# =============================================================================================
def _cmd_cache(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet cache`` — what the fleet has put on this disk.

    JSON keys: ``command``, ``ok``, ``root``, ``writable``, ``models`` (name, path, bytes),
    ``total_bytes``, ``configs`` (key, model_key, runtime_name, runtime_version, saved_at,
    decode_tps), ``benchmarks`` (a count).

    ``--path`` prints ONLY the root, with no decoration, because its job is to be interpolated into
    another command."""
    root = deps.root()
    if args.path and not out.json_mode:
        out.raw(str(root))
        return EXIT_OK

    models = _cached_models(root)
    total = sum(int(m["bytes"]) for m in models)
    try:
        entries = deps.configs().entries()
    except Exception:  # noqa: BLE001 - an unreadable store is a fact to report, not a crash
        entries = []
    try:
        n_bench = len(deps.benches().records())
    except Exception:  # noqa: BLE001
        n_bench = 0

    if out.json_mode:
        out.json_obj({
            "command": "cache",
            "ok": True,
            "root": str(root),
            "writable": _writable(root),
            "models": models,
            "total_bytes": total,
            "configs": [
                {"key": e.key, "model_key": e.model_key, "runtime_name": e.runtime_name,
                 "runtime_version": e.runtime_version, "saved_at": e.saved_at,
                 "decode_tps": e.benchmark.decode_tps}
                for e in entries
            ],
            "benchmarks": n_bench,
        })
        return EXIT_OK

    if out.advanced:
        out.line(f"root             {root}")
        out.line(f"writable         {_writable(root)}")
        out.line(f"models           {len(models)} file(s), {fmt_bytes(total)}")
        for m in models:
            out.line(f"  {fmt_bytes(m['bytes']):>10}  {m['path']}")
        out.line(f"configs          {len(entries)}")
        for e in entries:
            out.line(f"  {e.key}  {e.model_key}  {e.runtime_name} {e.runtime_version}  "
                     f"decode={e.benchmark.decode_tps:.1f}  saved={e.saved_at}")
        out.line(f"benchmark log    {n_bench} record(s)")
        return EXIT_OK

    out.line(f"ForgeLoop keeps downloaded models in  {root}")
    out.line()
    if models:
        out.table(("Model", "Size"),
                  [(friendly_name(m["name"]), fmt_bytes(m["bytes"])) for m in models])
        out.line()
        out.line(f"  {len(models)} file(s), {fmt_bytes(total)} in total.")
    else:
        out.line("  No models downloaded yet.")
    out.line(f"  Saved settings: {len(entries)}   measurements recorded: {n_bench}")
    if not _writable(root):
        out.line("  Warning: ForgeLoop cannot write here, so it cannot download anything.")
    return EXIT_OK


def _cached_models(root: Path) -> List[Dict[str, Any]]:
    """Every ``.gguf`` under the fleet's own models directory, name-sorted. Never raises."""
    out: List[Dict[str, Any]] = []
    models = Path(root) / "models"
    try:
        if not models.is_dir():
            return out
        for path in sorted(models.rglob("*.gguf")):
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            out.append({"name": path.name, "path": str(path), "bytes": int(size)})
    except OSError:
        return out
    return out


def _writable(root: Path) -> bool:
    """Can the fleet actually write here? Probed by writing, because permissions lie.

    ``os.access`` consults the mode bits, which on Windows say almost nothing and on a read-only
    mount say the wrong thing. The only honest test is a write, and it is cheap: one tiny file in a
    directory we are about to use anyway, removed immediately."""
    path = Path(root)
    probe = path / ".forgeloop-write-probe"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        return True
    except (OSError, ValueError):
        return False
    finally:
        try:
            probe.unlink()
        except OSError:
            pass


# =============================================================================================
# install
# =============================================================================================
def _cmd_install(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop fleet install`` — fetch the program that actually runs models.

    Every other command in this file ends at the same wall on a fresh machine: a beautiful plan and
    "the llama.cpp server was not found". The user is then sent away to choose between CUDA 12,
    CUDA 11, Vulkan, HIP/ROCm, SYCL, Metal and several CPU builds — exactly the expertise this
    subsystem exists to remove. :mod:`forgeloop.fleet.install` makes that choice; this renders it.

    The sequence is the design and it is the same one ``serve`` uses for a model download: find out
    EXACTLY what would be fetched (:func:`forgeloop.fleet.install.resolve_install` — one small
    metadata request, no writes), show the file, its size and where it goes, ask, and only then
    spend anything. ``--yes`` is the only way to skip the question, and the question is skipped by
    passing consent as an argument rather than by any environment variable the installer honours —
    :func:`forgeloop.fleet.install.install` has no such variable, on purpose.

    **No dead ends.** Every failure path here ends in
    :func:`forgeloop.fleet.install.manual_instructions`: the release page, the asset name pattern,
    the exact directory to unzip into, and the ``FORGELOOP_LLAMA_SERVER`` escape hatch. That
    includes failures this module did not anticipate, which is why the install call is wrapped
    broadly — a traceback is not a handover.

    **A build can be more than one file.** On Windows a CUDA install is the server bundle plus the
    CUDA runtime archive it will not start without (``install.COMPANION_RULES``), and everything a
    person sees here counts the whole of it: the table lists every file, ``Total download`` and the
    consent question quote :attr:`~forgeloop.fleet.install.InstallPlan.download_bytes`, and an
    install that exists but is missing its companion is reported as *incomplete* rather than as
    "already installed". A prompt that said 238.9 MB for a 630 MB install is consent obtained for
    something else.

    **"It can drive" reports a measurement, not a claim.** It renders
    :attr:`~forgeloop.fleet.install.InstallResult.devices` — what the installed binary answered when
    asked to enumerate its hardware — and never ``runtime.backends``, which is scraped from the
    version banner and describes what the build was COMPILED with. Those differ in exactly the case
    that matters: a CUDA build with no CUDA runtime beside it prints ``cuda`` in its banner, sees no
    devices, and used to be reported here as *"It can drive | cpu"* under a heading a reader can
    only take as a capability.

    JSON keys: ``command``, ``ok``, ``backend``, ``backend_words``, ``why``, ``platform``,
    ``asset`` (``name``, ``size_bytes``, ``sha256`` presence, ``release_tag``), ``assets`` (the same
    fields per file, plus ``companion_for``), ``total_bytes``, ``install_dir``, ``bin_dir``,
    ``already_installed``, ``repair``, ``download_bytes``, ``manual``; on success also ``binary``,
    ``version``, ``runtime_backends``, ``devices``, ``reused``, ``repaired``, ``fallbacks``,
    ``notes``; on failure ``error`` and, when a human declined, ``declined``. ``--json`` without
    ``--yes`` describes and stops, adding ``installed: false`` and ``consent_required: true`` — see
    the gate below."""
    hardware = deps.detect_hardware()
    backend = str(getattr(args, "backend", "") or "").strip() or None
    version = str(getattr(args, "version", "") or "").strip() or "latest"

    if deps.offline():
        message = ("ForgeLoop is offline, so it cannot fetch the program that runs models. Unset "
                   "FORGELOOP_OFFLINE to let it reach the network, or follow the steps below to "
                   "install it by hand.")
        manual = deps.manual(hardware, backend)
        out.json_obj(_fail_payload("install", message, offline=True, manual=manual))
        out.error(message)
        out.block(manual)
        return EXIT_FAILED

    try:
        plan = deps.plan_install(hardware=hardware, backend=backend, version=version)
    except Exception as exc:  # noqa: BLE001 - a handover, never a traceback. See the docstring.
        manual = str(getattr(exc, "manual", "") or "") or deps.manual(hardware, backend)
        out.json_obj(_fail_payload("install", str(exc), manual=manual))
        out.error(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
        out.block(manual)
        return EXIT_FAILED

    spec = plan.spec
    words = backend_words(spec, hardware)
    payload: Dict[str, Any] = {
        "command": "install",
        "ok": True,
        "backend": spec.label,
        "backend_words": words,
        "why": plan.choice.why,
        "platform": plan.platform_tag,
        "asset": {
            "name": plan.asset.name,
            "size_bytes": int(plan.asset.size_bytes),
            "release_tag": plan.asset.release_tag,
            "checksum_published": bool(plan.asset.sha256),
        },
        # Plural, and separate from `asset`. A Windows CUDA build is TWO archives — the binaries and
        # the CUDA runtime they will not start without — and a machine-readable payload that named
        # only the first would understate the transfer by 62%. `asset` is kept as-is for the callers
        # that already read it; `assets` and `total_bytes` are what describe the install.
        "assets": [{
            "name": a.name,
            "size_bytes": int(a.size_bytes),
            "checksum_published": bool(a.sha256),
            "companion_for": a.companion_for,
        } for a in plan.assets],
        "total_bytes": int(plan.total_bytes),
        "install_dir": str(plan.install_dir),
        "bin_dir": str(plan.bin_dir),
        "already_installed": bool(plan.already_installed),
        "repair": bool(plan.repair),
        "download_bytes": int(plan.download_bytes),
        "manual": plan.manual,
    }

    if out.advanced:
        out.line(f"backend          {spec.label}   platform={plan.platform_tag}")
        out.line(f"why              {plan.choice.why}")
        out.line(f"fallback ladder  {', '.join(r.label for r in plan.choice.fallbacks) or '-'}")
        for i, a in enumerate(plan.assets):
            kind = "asset" if not a.companion_for else f"+{a.companion_for}"
            out.line(f"{kind:<16} {a.name}  {fmt_bytes(a.size_bytes)}  "
                     f"tag={a.release_tag}  "
                     f"sha256={'published' if a.sha256 else 'ABSENT (size-checked only)'}")
        out.line(f"total            {fmt_bytes(plan.total_bytes)}  "
                 f"(to transfer: {fmt_bytes(plan.download_bytes)})")
        out.line(f"runner-up        {plan.asset.runner_up or '-'}")
        out.line(f"install_dir      {plan.install_dir}")
        out.line(f"bin_dir          {plan.bin_dir}")
        out.line(f"already          {plan.already_installed}"
                 + ("  (incomplete: needs its companion)" if plan.repair else ""))
    else:
        out.line("ForgeLoop can install the program that runs models on this machine.")
        # One row per file, so the user sees that a CUDA install is a server bundle AND a runtime
        # bundle before they agree to it. The "Total" row is the number they are actually agreeing
        # to and it is the number the disk check uses; showing the primary alone was how a 630 MB
        # install got described as 238.9 MB.
        rows = [("What it installs", f"llama.cpp, release {plan.asset.release_tag}"),
                ("Why this build", words)]
        for a in plan.assets:
            label = "File" if not a.companion_for else "Also needed"
            note = "" if not a.companion_for else "  — the runtime libraries it will not start without"
            rows.append((label, f"{a.name}  ({fmt_bytes(a.size_bytes)}){note}"))
        if len(plan.assets) > 1:
            if plan.download_bytes == plan.total_bytes:
                total_row = fmt_bytes(plan.total_bytes)
            elif plan.download_bytes == 0:
                total_row = f"nothing — all {fmt_bytes(plan.total_bytes)} is already here"
            else:
                total_row = (f"{fmt_bytes(plan.download_bytes)} "
                             f"(of {fmt_bytes(plan.total_bytes)} — the rest is already here)")
            rows.append(("Total download", total_row))
        rows.append(("Where it goes", str(plan.install_dir)))
        unchecked = [a.name for a in plan.assets if not a.sha256]
        rows.append(("How it is checked", "against the checksum the publisher published"
                     if not unchecked else
                     f"by size for {', '.join(unchecked)} — this release publishes no checksum for "
                     f"{'those' if len(unchecked) > 1 else 'that'}, so the secure connection to "
                     f"github.com is what vouches for the bytes"))
        out.table(("", ""), rows)
        for note in plan.choice.notes:
            out.line(f"  Worth knowing: {note}")

    if plan.repair:
        # An install that is present but incomplete is not "already installed" and must not be
        # reported as such — that reading is exactly how the broken CUDA install on this machine
        # kept being confirmed as fine. Fall through to the consent gate and the install call: the
        # download is only the missing companion.
        out.line()
        out.line("  It is already installed here, but the part that talks to the graphics card is")
        out.line("  missing, so it would run on the CPU. ForgeLoop can finish it in place —")
        out.line(f"  only {fmt_bytes(plan.download_bytes)} is needed, not the whole thing again.")
    elif plan.already_installed:
        # Deliberately does NOT re-run the installer to "re-activate and verify" it. That path is
        # idempotent and would download nothing, but it still rewrites which install the launcher
        # points at, and a command the user ran to find out what would happen must not change
        # anything on the way to answering.
        payload["reused"] = True
        out.json_obj(payload)
        out.line()
        out.line("  It is already installed here — nothing needs downloading.")
        out.line("  `forgeloop fleet scan` confirms ForgeLoop can see it.")
        return EXIT_OK

    if out.json_mode and not args.yes:
        # `--json` is the machine-readable channel, and there is no human on the other end of it to
        # answer a y/N. Describing is therefore the WHOLE job here: emit the plan, spend nothing,
        # and say plainly that consent has not been given. Falling through to the prompt instead
        # would mean `fleet install --json` could download 240 MB whenever it happened to be run
        # from a terminal — a command asked what would happen, answering by doing it.
        payload["installed"] = False
        payload["consent_required"] = True
        out.json_obj(payload)
        out.note("  nothing was downloaded — this described the install only. Add --yes to "
                 "perform it.")
        return EXIT_OK

    if not args.yes:
        out.line()
        # The number in the question must be the number the user pays for: every file, not the
        # first one. `plan.download_bytes` already subtracts anything a repair does not need.
        out.line(f"Nothing has been downloaded yet. This will fetch "
                 f"{fmt_bytes(plan.download_bytes)}"
                 + (f" across {len(plan.pending_assets)} files" if len(plan.pending_assets) > 1
                    else "")
                 + ", once.")
        if not deps.ask("Install it?"):
            message = "nothing was downloaded and nothing was installed"
            out.json_obj(_fail_payload("install", message, declined=True, manual=plan.manual,
                                       asset=payload["asset"], backend=spec.label))
            out.note(f"  {message} — re-run with --yes to skip this question.")
            return EXIT_FAILED

    pending = plan.pending_assets
    if len(pending) == 1:
        out.note(f"  downloading {pending[0].name} ({fmt_bytes(pending[0].size_bytes)})...")
    else:
        out.note(f"  downloading {len(pending)} files, {fmt_bytes(plan.download_bytes)} in total: "
                 f"{', '.join(a.name for a in pending)}...")
    try:
        result = deps.do_install(hardware=hardware, confirm=True, backend=backend,
                                 version=version, progress=_install_progress(out))
    except Exception as exc:  # noqa: BLE001 - a handover, never a traceback. See the docstring.
        manual = str(getattr(exc, "manual", "") or "") or plan.manual
        out.json_obj(_fail_payload("install", str(exc), manual=manual, backend=spec.label,
                                   asset=payload["asset"]))
        out.error(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
        out.line()
        out.block(manual)
        return EXIT_FAILED

    # Everything below is read off the RESULT rather than the plan, because
    # `install_with_fallback` may have walked down to a different backend after the first build
    # installed and would not run. Reporting the plan's asset here would tell the user they have a
    # CUDA build when what actually landed is the Vulkan one, which is the sort of quiet
    # disagreement between two records that makes a support thread unanswerable.
    runtime = getattr(result, "runtime", None)
    landed = getattr(result, "asset", None) or plan.asset
    payload.update({
        "asset": {
            "name": str(getattr(landed, "name", "")),
            "size_bytes": int(getattr(landed, "size_bytes", 0) or 0),
            "release_tag": str(getattr(landed, "release_tag", "")),
            "checksum_published": bool(getattr(landed, "sha256", None)),
        },
        "assets": [{
            "name": str(getattr(a, "name", "")),
            "size_bytes": int(getattr(a, "size_bytes", 0) or 0),
            "checksum_published": bool(getattr(a, "sha256", None)),
            "companion_for": str(getattr(a, "companion_for", "")),
        } for a in (getattr(result, "assets", ()) or (landed,))],
        "binary": str(getattr(result, "binary", "")),
        "version": str(getattr(result, "version", "")),
        "backend": str(getattr(result, "backend", spec.label)),
        "runtime_backends": list(getattr(runtime, "backends", []) or []),
        # What the installed binary said when asked to enumerate its devices. A MEASUREMENT, and a
        # different claim from `runtime_backends`: that one is what the build was compiled with,
        # this one is what it can reach on this machine. An empty list means the build does not
        # answer `--list-devices`, never "no GPU" — an install that enumerated zero accelerators
        # does not get here, it fails and the ladder descends.
        "devices": list(getattr(result, "devices", ()) or ()),
        "reused": bool(getattr(result, "reused", False)),
        "repaired": bool(getattr(result, "repaired", False)),
        "fallbacks": list(getattr(result, "fallbacks", ()) or ()),
        "notes": list(getattr(result, "notes", []) or []),
        "download_bytes": int(getattr(result, "downloaded_bytes", 0) or 0),
    })
    out.json_obj(payload)

    if out.advanced:
        out.line()
        out.line(result.summary())
        return EXIT_OK

    out.line()
    out.line("Installed and checked — ForgeLoop started it once and asked what hardware it can see."
             if not getattr(result, "repaired", False) else
             "Repaired and checked — ForgeLoop added the missing part and asked what hardware it "
             "can see now.")
    rows = [("The program", str(getattr(result, "binary", ""))),
            ("It says it is", str(getattr(runtime, "version", "") or "an unknown build"))]
    # "It can drive" used to print `runtime.backends`, which is read off the version banner and says
    # what the build was COMPILED with. On this machine that printed "cpu" for a CUDA build whose
    # CUDA runtime was missing, under a heading that reads as a capability — a true sentence about
    # the wrong question, in a place where it was certain to be read as the answer to the right one.
    # `result.devices` is what the binary itself enumerated, here, just now.
    devices = list(getattr(result, "devices", ()) or ())
    if devices:
        rows.append(("It can drive", "; ".join(devices)))
    else:
        rows.append(("It can drive", "not reported — this build does not answer --list-devices, "
                                     "so ForgeLoop could not confirm what hardware it reaches"))
        reported = ", ".join(getattr(runtime, "backends", []) or [])
        if reported:
            rows.append(("It was built with", reported))
    out.table(("", ""), rows)
    for note in list(getattr(result, "notes", []) or [])[:3]:
        out.line(f"  Worth knowing: {note}")
    out.line()
    out.line("  Next: `forgeloop fleet recommend` suggests models that fit here,")
    out.line("        or `forgeloop setup` walks you through choosing and starting one.")
    return EXIT_OK


#: How much of a download has to arrive before another progress line is printed. One line per tenth
#: is enough to show that something is happening and few enough that a piped log stays readable —
#: this module has no cursor control and will not pretend to (a repainting bar written with ``\\r``
#: turns into a wall of garbage the moment the output is redirected, which is where CLI logs live).
_INSTALL_PROGRESS_STEP: float = 0.10


def _install_progress(out: Out) -> Callable[[int, Optional[int], float], None]:
    """A :data:`forgeloop.fleet.download.ProgressFn` that narrates on stderr, at most ten times.

    Progress is CHATTER, so it goes to ``note`` and therefore to stderr in every mode — a ``--json``
    install must still write exactly one document to stdout while it is talking."""
    state = {"next": _INSTALL_PROGRESS_STEP}

    def progress(done: int, total: Optional[int], rate: float) -> None:
        if not total or total <= 0:
            return
        fraction = float(done) / float(total)
        if fraction < state["next"]:
            return
        while state["next"] <= fraction:
            state["next"] += _INSTALL_PROGRESS_STEP
        speed = f" at {fmt_bytes(rate)}/s" if rate and rate > 0 else ""
        out.note(f"    {pct(fraction)} of {fmt_bytes(total)}{speed}")

    return progress


# =============================================================================================
# setup — the conversation
# =============================================================================================
#: The first thing said to the assistant, on the user's behalf, so the conversation opens with the
#: assistant's greeting rather than an empty prompt. It is a message from the SURFACE, not from the
#: person: the loop needs a user turn to respond to, and starting with a blank one produces a
#: greeting from a model that has been told nothing about why it is here.
SETUP_OPENING: str = "I want to run an AI model on this computer. Please help me set it up."

#: Tool name -> what to print while it runs, in words that describe the EFFECT rather than the
#: mechanism. A person watching a setup should be able to tell what is happening to their machine
#: without knowing what a runtime or a quantization is; a name they cannot decode is indistinguishable
#: from something going wrong.
#:
#: A tool that is not in this table prints its own name — deliberately, rather than a generic
#: "working...", because an unfamiliar name is at least searchable and a lie is not. The registry is
#: closed (:data:`forgeloop.fleet.assistant.tools.TOOLS`) so the fallback should never fire, and if
#: it does, that is a new tool nobody wrote a sentence for and the user should be able to see it.
TOOL_SENTENCES: Dict[str, str] = {
    "scan_machine": "checking what your computer has...",
    "search_models": "searching for models...",
    "inspect_model": "looking at what that model actually ships...",
    "plan_model": "working out how that model would run here...",
    "recommend_models": "looking for models that fit this machine...",
    "check_runtime": "checking whether the program that runs models is installed...",
    "install_runtime": "installing the program that runs models...",
    "download_model": "downloading the model's files...",
    "start_model": "starting the model on this machine...",
    "stop_model": "stopping the model...",
    "write_config": "writing ForgeLoop's settings so its own agents use this model...",
}

#: What a user types to leave the conversation. Matched on the whole line, lowercased.
_SETUP_QUIT: Tuple[str, ...] = ("quit", "exit", "bye", "q", ":q", "stop")

#: How many user turns one ``setup`` session may run for. Not a safety property — the conversation
#: loop has its own per-turn bounds — but a REPL with no ceiling at all is a REPL that can be left
#: spinning by a broken injected reader, and a number here is cheaper than discovering that.
_SETUP_MAX_TURNS: int = 60


def _cmd_setup(args: argparse.Namespace, out: Out, deps: Deps) -> int:
    """``forgeloop setup`` — talk to ForgeLoop and be walked to a running local model.

    This is the answer to the second thing that stops a beginner: every capability in this package
    is a subcommand you have to already know exists. Here they do not have to. The conversation
    drives :class:`forgeloop.fleet.assistant.loop.Conversation`, which drives the closed tool set in
    :mod:`forgeloop.fleet.assistant.tools`, and this function owns only the terminal: printing text,
    printing one plain sentence per tool call, asking the confirmation questions, and drawing the
    checklist.

    **What it says first, and why that is not decoration.** A language model may be involved, it may
    cost money, and the prompts may leave the machine. So the very first thing printed is
    :meth:`forgeloop.fleet.assistant.backends.AssistantBackend.describe` — which brain is driving,
    what it costs in the second person, and what happens to what the user types — followed by the
    options that cost nothing. Somebody who does not know what an API key is should be able to tell
    from that paragraph whether they are about to be charged.

    **Consent is a keystroke, never an inference.** The loop raises through to ``confirm`` for
    anything consequential and this surface renders it as an explicit ``y/N`` prompt carrying the
    concrete cost the tool computed. There is no path from the model's own output to a yes: it may
    ask, and a person answers.

    **Progress is the loop's, not the model's.** The checklist is
    :meth:`forgeloop.fleet.assistant.loop.Goal.summary`, which only counts what tools actually did.
    An assistant that says "your model is running" without having started one moves no box.

    **A terminal is required and its absence is detected, not discovered.** With no TTY and no
    injected reader this prints how to run it interactively and exits non-zero rather than blocking
    on a stdin that will never produce a line.

    **The session is logged, locally and redacted, and the user is told so.** The log is
    :class:`forgeloop.fleet.assistant.transcript.Transcript` — append-only, flushed per record, and
    passed through :func:`~forgeloop.fleet.assistant.transcript.redact` on the way to disk, which is
    what makes it safe to keep at all. It is opened here rather than inside the loop because opening
    it is a decision about the user's disk, and it is opened only once a terminal has been
    confirmed. Failing to open one never stops a setup — see :meth:`Deps.make_transcript`.

    **``--resume`` picks the last log back up**, and what it restores is deliberately lopsided: the
    conversation and the PROVEN progress come back (the goal is rebuilt by replaying the recorded
    tool results through the same ``Goal.observe`` the live loop ran), and consent does not. A
    recorded yes is not a standing permission. See :func:`_setup_resume`.

    ``--no-llm`` pins the scripted wizard, which needs no key, no model and no network. ``--model``
    names a rung or a key from ``configs/models.yaml``. ``--yes`` is accepted (every subcommand
    takes it) and does nothing here; the surface says so rather than letting a user believe it
    silenced a prompt.

    JSON keys: ``command``, ``ok``, ``backend`` (the description, field for field), ``turns``,
    ``goal`` (:meth:`forgeloop.fleet.assistant.loop.Goal.to_dict`), ``complete``, ``limit``,
    ``stopped_because``, ``transcript`` (the log's path, or ``""`` when none could be opened),
    ``resumed`` (``requested``, ``path``, ``tool_calls``, ``user_turns``); and
    ``error`` when a backend could not be built at all."""
    prefer = "scripted" if getattr(args, "no_llm", False) else (getattr(args, "model", None) or None)
    try:
        backend = deps.pick_assistant(prefer)
    except FleetError as exc:
        out.json_obj(_fail_payload("setup", str(exc)))
        out.error(str(exc))
        out.note("  `forgeloop setup --no-llm` always works: it needs no key, no model and no "
                 "network.")
        return EXIT_FAILED

    description = backend.describe()
    out.block(_setup_intro(description))

    if getattr(args, "yes", False):
        # `--yes` is on every subcommand because it comes from `_common_parser`, and on THIS one it
        # does nothing at all. Saying so is not pedantry: it is spelled "skip the confirmation
        # before a download or a launch", and a user who typed it and then watched a prompt appear
        # would reasonably conclude ForgeLoop had ignored their answer somewhere. It cannot work
        # here — the whole design is that a person answers each consequential action, and there is
        # no code path from a flag to that answer.
        out.note("  (--yes does nothing during `setup`: every download and launch is asked about "
                 "one at a time, and only a person can answer. Use `forgeloop fleet install --yes` "
                 "or `forgeloop fleet serve <model> --yes` for the unattended path.)")

    if not deps.is_interactive():
        return _setup_no_terminal(out, description)

    # Opened AFTER the terminal check, so a run that never had a counterparty writes nothing. That
    # covers the check ITSELF being right; it does not cover the platforms where it is not. Windows
    # reports a NUL/`/dev/null` stdin as a terminal, so `forgeloop setup </dev/null` gets past this
    # line and is caught by the end-of-input guard further down — after a transcript holding the
    # opening exchange has already been written. That file is a truthful record of an attempted
    # setup, so it is left alone rather than deleted: guessing that a log is worthless and removing
    # it is the more dangerous of the two mistakes.
    surface = deps.tool_surface()
    resuming = bool(getattr(args, "resume", False))
    log = deps.make_transcript(resume=resuming)
    convo = deps.make_conversation(
        backend, surface,
        on_message=lambda text: out.block(_indent(text)),
        on_tool=lambda event: _setup_tool_line(event, out),
        confirm=lambda request: _setup_confirm(request, out, deps),
        transcript=log,
    )
    # Resume READS the log; the opening record WRITES to it. So resume runs first — otherwise the
    # header this run just appended is itself a record, an empty log reads back as one line of
    # history, and a fresh machine is told "picking up an earlier setup (0 messages, 0 actions)".
    resumed = _setup_resume(convo, out) if resuming else None
    if log is not None:
        _setup_open_transcript(log, description, convo, out)

    shown = ""
    turns = 0
    stopped = ""
    try:
        convo.send(SETUP_OPENING)
        shown = _setup_checklist(convo, out, shown)
        while True:
            if convo.progress().complete or bool(getattr(backend, "done", False)):
                stopped = "the assistant finished"
                break
            if turns >= _SETUP_MAX_TURNS:
                stopped = "this session ran long"
                out.line()
                out.line(f"  This setup has run for {_SETUP_MAX_TURNS} exchanges, so ForgeLoop "
                         f"stopped it. Nothing is lost — run `forgeloop setup` again.")
                break
            try:
                text = deps.ask_text("\nyou > ").strip()
            except (EOFError, KeyboardInterrupt):
                stopped = "input ended"
                out.line()
                break
            if not text:
                continue
            if text.lower() in _SETUP_QUIT:
                stopped = "you asked to stop"
                break
            turns += 1
            convo.send(text)
            shown = _setup_checklist(convo, out, shown)
    except FleetError as exc:
        out.json_obj(_fail_payload("setup", str(exc), backend=description.to_dict()))
        out.error(str(exc))
        return EXIT_FAILED
    finally:
        _setup_release(convo, out)

    # A reader that hit end-of-input before the person answered anything is the non-TTY case
    # arriving late: some platforms report a redirected stdin as a terminal (MSYS does), so the
    # isatty check above cannot be the only guard. The outcome has to be the same either way —
    # guidance and a non-zero exit — or `forgeloop setup </dev/null` in a script would exit 0
    # having done nothing, which reads as success.
    if turns == 0 and stopped == "input ended":
        return _setup_no_terminal(out, description)

    goal = convo.progress()
    out.json_obj({
        "command": "setup",
        "ok": True,
        "backend": description.to_dict(),
        "turns": turns,
        "goal": goal.to_dict(),
        "complete": bool(goal.complete),
        "limit": str(getattr(convo, "limit", "") or ""),
        "stopped_because": stopped,
        # Empty when no log could be opened. A script that drives a setup and then wants to see
        # what happened should not have to guess the filename this run chose.
        "transcript": str(getattr(log, "path", "") or ""),
        # What `--resume` actually recovered, or nulls when it was not asked for. Reported as
        # counts rather than as a boolean: "resumed" that turns out to mean "found an empty log"
        # is exactly the kind of quiet nothing this whole file exists to refuse.
        "resumed": {
            "requested": resuming,
            "path": str(getattr(resumed, "path", "") or "") if resumed is not None else "",
            "tool_calls": int(getattr(resumed, "tool_calls", 0) or 0) if resumed else 0,
            "user_turns": int(getattr(resumed, "user_turns", 0) or 0) if resumed else 0,
        },
    })
    out.line()
    out.line("Where the setup got to:")
    out.block(goal.summary())
    out.line()
    # The stage name comes from the loop rather than being spelled here: a literal would keep
    # compiling after a rename and quietly stop matching, and the whole value of the checklist is
    # that it agrees with the state machine.
    from forgeloop.fleet.assistant.loop import STAGE_SERVER_RUNNING

    if goal.done(STAGE_SERVER_RUNNING):
        out.line("  The model is running. `forgeloop fleet cache` shows what is on this disk.")
    else:
        out.line("  Nothing is lost — run `forgeloop setup --resume` to pick up from here.")
    return EXIT_OK


def _setup_resume(convo: Any, out: Out) -> Optional[Any]:
    """Pick up the previous setup: reload its conversation and its PROVEN progress. Never raises.

    The point is that a 20 GB download is not something to restart. The recovery is deliberately
    lopsided, and the asymmetry is the safety argument:

    * the conversation and the goal ARE restored, because both are records of things that already
      happened and :class:`~forgeloop.fleet.assistant.loop.Goal` is rebuilt by replaying the logged
      tool RESULTS through the same ``observe`` the live loop used — so a resumed setup and the one
      it resumes cannot disagree about what was achieved;
    * consent is NOT restored. A recorded "yes" says a person agreed to one download at one moment.
      Re-granting it from a file would turn a log into an authorization token, so
      :meth:`~forgeloop.fleet.assistant.transcript.Transcript.resume` drops confirmation records and
      the resumed conversation asks again if it still needs to — which it usually does not, because
      the thing that was agreed to has already happened and the state machine knows it.

    Returns the :class:`~forgeloop.fleet.assistant.transcript.Resumed` record, or ``None`` when
    there was nothing to pick up. A missing, empty or half-written log is a reason to start fresh,
    never a reason to fail — the loop's own ``resume`` swallows an unreadable file for the same
    reason, and this adds only the printing."""
    resumer = getattr(convo, "resume", None)
    if not callable(resumer):
        return None
    try:
        resumed = resumer()
    except Exception:  # noqa: BLE001 - an unreadable log must not block a fresh start
        resumed = None
    if resumed is None or bool(getattr(resumed, "empty", True)):
        out.line()
        out.line("  There is no earlier setup on this machine to pick up from, so this is a fresh "
                 "start.")
        return None
    out.line()
    try:
        out.block(_indent(str(resumed.summary())))
    except Exception:  # noqa: BLE001 - the summary is a view, not the resume
        return resumed
    out.note("  ForgeLoop did not carry over any permission you gave last time; anything that "
             "costs disk or bandwidth will be asked again.")
    return resumed


def _setup_no_terminal(out: Out, description: Any) -> int:
    """There is nobody to answer. Say how to run it properly, and name the commands it drives.

    Never blocks and never returns success. A conversation with no counterparty has not done what
    it was asked to do, so the exit code says so — and the list of underlying commands is here
    because a scripted context (CI, a wrapper, an agent) has a perfectly good non-conversational
    path to the same result and should be pointed at it rather than told "no"."""
    message = ("`forgeloop setup` is a conversation, so it needs a terminal it can read your "
               "answers from. This one has no keyboard attached, so ForgeLoop stopped rather than "
               "waiting for an answer that cannot arrive.")
    out.json_obj(_fail_payload("setup", message, backend=description.to_dict(), interactive=False))
    out.line()
    out.line(message)
    out.line()
    out.line("  Run it directly in a terminal:   forgeloop setup")
    out.line("  Or use the commands it drives:   forgeloop fleet install")
    out.line("                                   forgeloop fleet recommend")
    out.line("                                   forgeloop fleet plan <model>")
    out.line("                                   forgeloop fleet serve <model> --yes")
    return EXIT_FAILED


def _setup_open_transcript(log: Any, description: Any, convo: Any, out: Out) -> None:
    """Write the transcript's opening record and TELL THE USER the log exists.

    The telling is not decoration. :mod:`forgeloop.fleet.assistant.transcript` keeps a file of the
    conversation on this machine, and a program that starts logging somebody without saying so has
    made a decision on their behalf that it had no standing to make — which is why
    :data:`~forgeloop.fleet.assistant.transcript.PRIVACY_NOTE` is a constant in that module and is
    quoted here rather than re-worded: the promise the file makes and the promise the user is read
    have to be the same sentence.

    Every failure is swallowed for the reason :meth:`Deps.make_transcript` gives — and if the
    opening record cannot be written, the note is not printed either, because promising a log that
    does not exist is worse than keeping none."""
    names: Sequence[str] = ()
    surface = getattr(convo, "surface", None)
    getter = getattr(surface, "names", None)
    if callable(getter):
        try:
            names = list(getter())
        except Exception:  # noqa: BLE001 - a tool surface that cannot list itself still works
            names = ()
    try:
        log.start(backend=description.to_dict(), tools=names)
    except Exception:  # noqa: BLE001 - see the docstring
        return

    from forgeloop.fleet.assistant.transcript import PRIVACY_NOTE

    out.line()
    for line in textwrap.wrap(PRIVACY_NOTE, 88):
        out.line(f"  {line}")
    path = getattr(log, "path", "")
    if path:
        out.line(f"  The log is at: {path}")


def _setup_intro(description: Any) -> str:
    """The opening paragraph: which brain, what it costs, and what the free options are.

    The free-options list is printed even when the current backend IS free, and that is deliberate.
    A user on a paid rung is the one who most needs to know that a free one exists, and a user on a
    free rung reading the same list learns what the others are — which is the information that makes
    the first sentence checkable rather than something to take on trust."""
    lines = [
        "ForgeLoop setup — I can walk you through running an AI model on this computer.",
        "",
        "Who is answering you:",
    ]
    lines += [f"  {line}" for line in description.format().splitlines()]
    lines += [
        "",
        "  Options that cost nothing, if you would rather not use the one above:",
        "    forgeloop setup --no-llm       a fixed list of questions. No key, no network, free.",
        "    MISTRAL_API_KEY=...            Mistral's free tier drives the conversation.",
        "    a small model already here     found automatically; nothing leaves this machine.",
        "",
        "  Type `quit` at any time. Nothing is downloaded or started without you saying yes.",
    ]
    return "\n".join(lines)


def _indent(text: str) -> str:
    """Assistant-visible text, indented so it reads as somebody speaking rather than as output."""
    body = str(text or "").rstrip()
    if not body:
        return ""
    return "\n".join(("  " + line) if line.strip() else "" for line in body.splitlines())


def _setup_tool_line(event: Any, out: Out) -> None:
    """One plain sentence per tool call, and one when a call fails. Never raises.

    Only two kinds reach the terminal. A CALL prints what is about to happen, because the pause that
    follows is otherwise unexplained — a scan takes seconds and a download takes minutes. A failed
    RESULT prints that it failed, because the assistant may well decide to try something else and a
    user who never saw the failure cannot follow why. A SUCCESSFUL result prints nothing: the
    assistant is about to say what it found, and printing the envelope as well would double
    everything."""
    try:
        kind = str(getattr(event, "kind", ""))
        name = str(getattr(event, "tool", ""))
        if kind == "tool_call":
            out.note(f"  ... {TOOL_SENTENCES.get(name, f'running {name}...')}")
        elif kind == "tool_result" and getattr(event, "ok", None) is False:
            result = getattr(event, "result", None) or {}
            error = (result.get("error") or {}) if isinstance(result, dict) else {}
            detail = str(error.get("message") or "").strip()
            out.note(f"  ... that did not work{': ' + detail if detail else ''}")
    except Exception:  # noqa: BLE001 - a printer must never end a setup
        return


def _setup_confirm(request: Any, out: Out, deps: Deps) -> bool:
    """Put a consequential action to the person as an explicit y/N carrying its concrete cost.

    ``request.description`` is written by the TOOL's own previewer, in the second person, naming the
    byte count, the path or the port — so what the user is agreeing to and what then happens are
    computed from one object. This function does not summarize it, shorten it or add to it, because
    every one of those is a way for the question and the action to drift apart.

    Returns a real ``bool``. The loop treats anything else as "no", and so does an exception here."""
    try:
        out.line()
        out.line("  ForgeLoop needs your permission:")
        out.block(_indent(str(getattr(request, "description", "") or "")))
        answer = bool(deps.ask("  Go ahead?"))
    except Exception:  # noqa: BLE001 - an unanswerable question is a "no", never a crash
        return False
    out.line("  " + ("ok, doing it." if answer else "ok, skipping that."))
    return answer


def _setup_checklist(convo: Any, out: Out, shown: str) -> str:
    """Redraw the checklist when — and only when — something actually moved.

    Returns the text drawn, which the caller feeds back in next time. Redrawing every turn would
    push the conversation off the screen with six unchanged lines; never redrawing would hide the
    only objective account of what has been achieved."""
    try:
        summary = convo.progress().summary()
    except Exception:  # noqa: BLE001 - the checklist is a view, not the setup
        return shown
    if summary == shown:
        return shown
    out.line()
    out.line("  Progress")
    out.block(summary)
    return summary


def _setup_release(convo: Any, out: Out) -> None:
    """Leave nothing running that the person did not ask to keep. Never raises.

    A setup that ends — cleanly, by Ctrl-C, or by an error — may have started a server on the way
    through. That server is the thing the user came for, so it is deliberately NOT stopped here;
    what is released is the assistant's own local-model backend if it started one to do the talking,
    since holding the graphics card to run a chat after the chat is over is pure waste."""
    for owner in (getattr(convo, "backend", None),):
        closer = getattr(owner, "stop", None) or getattr(owner, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001 - best effort teardown
                out.note("  (could not stop the assistant's own model; it may still be running)")


# =============================================================================================
# doctor / status support for the main CLI
# =============================================================================================
@dataclass
class Check:
    """One line of ``forgeloop doctor``'s fleet section.

    ``state`` is ``"pass"`` / ``"warn"`` / ``"fail"`` — the same three-way vocabulary the rest of
    doctor uses. ``warn`` means "this works but something is missing that you will want", which is
    the honest verdict for a machine with no GPU or no server installed: the fleet still runs, just
    slowly or not yet."""

    state: str
    label: str


def doctor_checks(*, deps: Optional[Deps] = None) -> List[Check]:
    """The fleet's diagnostics: server, GPU, usable memory, writable cache, keys, live endpoint.

    Kept here rather than in :mod:`forgeloop.ui` so the facts live next to the code that knows
    them, and so ``forgeloop doctor`` pays for a hardware detection only in the one place that
    asked for one. Never raises: every probe is individually wrapped and a probe that fails
    produces a ``warn`` line naming the failure, which is more useful than a traceback.

    **Batch 14 adds two lines and no new vocabulary.** "You have issued no API keys" is a ``warn``,
    because the fleet works without one and the user will want one the moment they try to point
    anything else at it. "Nothing is being served right now" is a ``pass``, because it is a
    statement about what the user has chosen to run and not a fault — doctor's job is to find what
    is broken, and a server nobody started is not broken. A *stale* endpoint record IS a ``warn``:
    something wrote it and then died, and a second terminal is being told to dial a dead port."""
    d = deps if deps is not None else Deps()
    checks: List[Check] = []

    try:
        runtime = d.runtime_profile()
    except Exception as exc:  # noqa: BLE001
        runtime = RuntimeProfile(name=DEFAULT_RUNTIME, available=False, notes=str(exc))
    if runtime.available:
        checks.append(Check("pass", f"local model server: {runtime.name} "
                                    f"{runtime.version or '(version unknown)'} at "
                                    f"{runtime.binary or 'an unknown path'}"))
    else:
        # A diagnostic that only reports absence makes the reader go and find the fix. This one IS
        # the fix: `forgeloop fleet install` picks the build for this machine and fetches it, which
        # is the whole reason Batch 13 exists. The manual escape hatch is still named, because a
        # locked-down machine may not be allowed to fetch anything.
        checks.append(Check("warn", "local model server: not installed - run `forgeloop fleet "
                                    "install` and ForgeLoop will fetch the right build for this "
                                    "machine (or set FORGELOOP_LLAMA_SERVER to one you have)"))

    try:
        hardware = d.detect_hardware()
    except Exception as exc:  # noqa: BLE001 - detection is best-effort by contract
        checks.append(Check("warn", f"hardware: could not profile this machine ({exc})"))
        hardware = HardwareProfile()

    gpu = hardware.primary_gpu
    if gpu is not None and int(gpu.vram_total_bytes) > 0:
        checks.append(Check("pass", f"GPU visible: {gpu.name or gpu.vendor or 'unnamed'} "
                                    f"({fmt_bytes(gpu.vram_total_bytes)} VRAM, "
                                    f"backend {gpu.backend})"))
    else:
        checks.append(Check("warn", "GPU: none ForgeLoop can use - local models will run on the "
                                    "CPU (slower, but supported)"))

    try:
        from forgeloop.fleet import feasibility as feas

        vram = feas.usable_vram_bytes(hardware)
        ram = feas.usable_ram_bytes(hardware)
    except Exception as exc:  # noqa: BLE001
        vram, ram = 0, 0
        checks.append(Check("warn", f"usable memory: could not be computed ({exc})"))
    else:
        if vram > 0 or ram > 0:
            checks.append(Check("pass", f"usable for a local model: {fmt_bytes(vram)} VRAM + "
                                        f"{fmt_bytes(ram)} RAM (after ForgeLoop's safety margin)"))
        else:
            checks.append(Check("fail", "usable memory: ForgeLoop detected no VRAM and no RAM it "
                                        "may spend - the fleet cannot plan on this machine"))

    try:
        root = d.root()
        ok = _writable(root)
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("fail", f"fleet cache: unusable ({exc})"))
    else:
        checks.append(Check("pass", f"fleet cache writable: {root}") if ok else
                      Check("fail", f"fleet cache NOT writable: {root} - nothing can be "
                                    f"downloaded there"))

    checks.append(_doctor_keys(d))
    checks.append(_doctor_endpoint(d))
    residue = _doctor_abandoned_key_files(d)
    if residue is not None:
        checks.append(residue)
    return checks


def _doctor_abandoned_key_files(d: Deps) -> Optional[Check]:
    """Are there plaintext keys on disk for model servers that are no longer running?

    ``Session.stop()`` removes the ``--api-key-file`` on every orderly end. A disorderly one —
    ``taskkill /F``, a power cut, an OOM kill — leaves it, and until Batch 14's sweep nothing ever
    removed it: the run directory sits outside the cache subdirs ``fleet cache clear`` owns.

    The sweep runs on the next ``fleet serve``, which is the right place for the cleanup but the
    wrong place for the *report*: a user whose machine crashed may not serve again for weeks, and
    ``doctor`` is the command they run when something feels wrong. Reported rather than deleted
    here, because ``doctor`` is a diagnostic and a diagnostic that silently changes the thing it is
    diagnosing is a diagnostic nobody can trust — the fix names the command that does it.

    Returns ``None`` when there is nothing to say, so the clean case adds no line to a report whose
    value is that every line in it matters."""
    try:
        from forgeloop.fleet.runtimes.llamacpp import (
            API_KEY_DIR,
            API_KEY_FILE_PREFIX,
            API_KEY_FILE_SUFFIX,
        )

        directory = d.root() / API_KEY_DIR
        stale = sorted(directory.glob(f"{API_KEY_FILE_PREFIX}*{API_KEY_FILE_SUFFIX}"))
    except Exception:  # noqa: BLE001 - a diagnostic never raises, and never blocks the report
        return None
    if not stale:
        return None
    return Check("warn", f"leftover credentials: {len(stale)} plaintext key file(s) in {directory} "
                         f"from a model server that did not shut down cleanly. They are only useful "
                         f"to something that can already read your files, but they should not be "
                         f"there - the next `forgeloop fleet serve` removes any older than a day, "
                         f"or delete them by hand")


def _doctor_keys(d: Deps) -> Check:
    """Does this machine hold a usable API key for its local endpoint?

    Counts only keys that authenticate *right now*: a revoked or expired record is evidence, not a
    credential, and reporting three keys when all three are revoked would send somebody looking for
    a network problem."""
    try:
        store = d.key_store()
        usable = _usable_keys(store)
        total = len(store.list(include_revoked=True))
    except Exception as exc:  # noqa: BLE001 - a diagnostic never raises
        return Check("warn", f"endpoint keys: the keystore could not be read ({exc})")
    if usable:
        extra = f" ({total - len(usable)} revoked or expired)" if total > len(usable) else ""
        return Check("pass", f"endpoint keys: {len(usable)} usable API key(s) issued{extra}")
    if total:
        return Check("warn", f"endpoint keys: {total} issued, none still usable - "
                             "`forgeloop fleet key new` mints a working one")
    return Check("warn", "endpoint keys: none issued - `forgeloop fleet key new` mints one, and "
                         "you need one before other software (or another machine) can use a local "
                         "model")


def _doctor_endpoint(d: Deps) -> Check:
    """Is a local endpoint being served, and is it actually answering?

    Reads the note ``serve`` leaves behind and then **probes the port**, because the note is a hint:
    a process killed outright never gets to remove it. The three outcomes are "nothing recorded"
    (pass, and normal), "recorded and answering" (pass), and "recorded and dead" (warn, because
    ``forgeloop fleet connect`` is currently handing somebody a port that will refuse them)."""
    try:
        record = _read_endpoint_record(d)
    except Exception as exc:  # noqa: BLE001
        return Check("warn", f"local endpoint: the record could not be read ({exc})")
    if record is None:
        return Check("pass", "local endpoint: none being served right now - "
                             "`forgeloop fleet serve <model> --api-key` starts one that other "
                             "software can use")
    host = str(record.get("host") or "")
    port = int(record.get("port") or 0)
    url = str(record.get("openai_base_url") or f"http://{host}:{port}")
    guard = "with an API key" if record.get("auth_required") else "with NO API key"
    if d.reachable(host, port):
        return Check("pass", f"local endpoint: serving at {url} ({guard})")
    return Check("warn", f"local endpoint: {url} is recorded but nothing answers there - the "
                         f"server that wrote it has stopped, and `forgeloop fleet connect` is "
                         f"still printing that address")


def status_summary(*, deps: Optional[Deps] = None) -> str:
    """One line for ``forgeloop status``: what is cached, whether it was tuned HERE, and key count.

    Cheap by construction, and deliberately so: it walks the models directory (a handful of
    ``stat`` calls) and reads two small JSON files. It profiles the hardware ONLY when the config
    store already has entries — the fingerprint is the only way to answer "for this machine", and a
    user who has never used the fleet should not pay a hardware detection for a status line that
    would say "none" either way. The key count added in Batch 14 keeps that promise: it is one read
    of ``keys.json``, it counts only keys that still authenticate, and it never names one."""
    d = deps if deps is not None else Deps()
    try:
        root = d.root()
    except Exception:  # noqa: BLE001
        return "fleet: cache location unknown"
    models = _cached_models(root)
    total = sum(int(m["bytes"]) for m in models)
    cached = (f"{len(models)} model file(s), {fmt_bytes(total)}" if models
              else "no models downloaded")

    try:
        entries = d.configs().entries()
    except Exception:  # noqa: BLE001
        entries = []
    if not entries:
        tuned = "no tuned configuration yet"
    else:
        try:
            fingerprint = d.detect_hardware().fingerprint()
            mine = sum(1 for e in entries if e.hardware_fingerprint == fingerprint)
            tuned = (f"{mine} tuned configuration(s) for this machine" if mine
                     else f"{len(entries)} tuned configuration(s), none for this machine")
        except Exception:  # noqa: BLE001
            tuned = f"{len(entries)} tuned configuration(s) (machine not identified)"

    try:
        active = len(_usable_keys(d.key_store()))
    except Exception:  # noqa: BLE001 - a status line never fails over an optional fact
        keys_phrase = "API keys unknown"
    else:
        keys_phrase = (f"{active} active API key(s)" if active else "no API keys issued")
    return f"fleet: {cached}; {tuned}; {keys_phrase}"


# =============================================================================================
# Parser
# =============================================================================================
def _common_parser() -> argparse.ArgumentParser:
    """The flags every subcommand shares. Attached via ``parents=`` so they may follow the
    subcommand name, which is where a user will type them."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", dest="json_out",
                        help="emit one strict JSON object on stdout; all chatter goes to stderr")
    common.add_argument("--advanced", action="store_true",
                        help="show every knob, in the fleet's own vocabulary")
    common.add_argument("--plain", action="store_true",
                        help="disable colours / rich formatting")
    common.add_argument("--offline", action="store_true",
                        help="refuse to touch the network (same as FORGELOOP_OFFLINE=1)")
    common.add_argument("--yes", "-y", action="store_true",
                        help="skip the confirmation before a download or a launch")
    return common


def _profile_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", default="balanced",
                        choices=[p.value for p in Profile],
                        help="what to optimize for (default: balanced)")


def _version_arg(parser: argparse.ArgumentParser) -> None:
    """``--version``: name one of the rows ``fleet model`` printed.

    Accepts the positional label from the default table (``v2``) or the exact format tag from
    ``--advanced`` (``Q4_K_M``). Both spellings exist because both readers exist — see
    :func:`model_options` for why the default view cannot print the tag."""
    parser.add_argument("--version", default=None, metavar="NAME",
                        help="which published version to use, as named by `forgeloop fleet model` "
                             "(e.g. v2)")


def build_parser() -> argparse.ArgumentParser:
    """The ``forgeloop fleet`` subparser tree. Pure — building it touches nothing."""
    common = _common_parser()
    p = argparse.ArgumentParser(
        prog="forgeloop fleet",
        description="Run models locally: profile this machine, pick a model, launch it.",
    )
    sub = p.add_subparsers(dest="fleet_command")

    scan = sub.add_parser("scan", parents=[common],
                          help="profile this machine (processor, memory, graphics, server)")
    scan.add_argument("--bench", action="store_true",
                      help="also MEASURE memory bandwidth (about a second) instead of leaving it "
                           "unknown")
    scan.set_defaults(func=_cmd_scan)

    search = sub.add_parser("search", parents=[common],
                            help="search the model hub, with a rough fit verdict per hit")
    search.add_argument("query", help="what to search for, e.g. \"qwen3 coder\"")
    search.add_argument("--limit", type=int, default=20, help="how many hits to show (default 20)")
    search.set_defaults(func=_cmd_search)

    model = sub.add_parser("model", parents=[common],
                           help="inspect one model: which versions exist and which fit here")
    model.add_argument("reference", help="a hub repo, a repo:FORMAT, a URL, or a local path")
    _profile_arg(model)
    model.set_defaults(func=_cmd_model)

    plan = sub.add_parser("plan", parents=[common],
                          help="show exactly how ForgeLoop would run a model here")
    plan.add_argument("reference", help="a hub repo, a repo:FORMAT, a URL, or a local path")
    _profile_arg(plan)
    _version_arg(plan)
    plan.add_argument("--context", type=int, default=None,
                      help="how many tokens it should keep in view")
    _levers_args(plan)
    plan.set_defaults(func=_cmd_plan)

    serve = sub.add_parser("serve", parents=[common],
                           help="download if needed, launch it, and hold the endpoint open")
    serve.add_argument("reference", help="a hub repo, a repo:FORMAT, a URL, or a local path")
    _profile_arg(serve)
    _version_arg(serve)
    serve.add_argument("--context", type=int, default=None,
                       help="how many tokens it should keep in view")
    _levers_args(serve)
    serve.add_argument("--make-it-run", action="store_true",
                       help="feasibility over everything — accept a slow option rather than none")
    serve.add_argument("--no-bench", action="store_true",
                       help="skip the short measurement after launch (speed stays an estimate)")
    serve.add_argument("--port", type=int, default=None,
                       help="listen on this port (the port clients connect to; with --api-key that "
                            "is the front door's port and the model stays behind it on loopback)")
    # Mutually exclusive so argparse itself rejects `--api-key --no-auth`, which is a contradiction
    # rather than a precedence question: there is no defensible answer to "require a key and do not".
    door = serve.add_mutually_exclusive_group()
    # `const=""` and not the default `const=None` for a reason that is invisible and load-bearing:
    # argparse decides an option was "seen" by `value is not action.default`, so a bare `--api-key`
    # appending None (the default) would NOT register, and `--api-key --no-auth` would sail past the
    # mutually-exclusive check into a serve that requires a key and does not. An empty string reads
    # as "no id named", which is exactly what a bare flag means, and it registers.
    door.add_argument("--api-key", nargs="?", action="append", default=None, const="", metavar="ID",
                      help="require an API key. Repeat with key IDs (from `forgeloop fleet key "
                           "list`) to accept only those; pass it bare to accept every key you have "
                           "issued. Never pass the key itself — a command line is readable by every "
                           "process on this machine")
    door.add_argument("--no-auth", action="store_true",
                      help="serve the OpenAI AND Anthropic shapes with NO key. Loopback only, and "
                           "every process on this machine can then use the model")
    serve.add_argument("--lan", action="store_true",
                       help="make it reachable from other machines on your network. Requires "
                            "--api-key, prints exactly what is being published, and asks first")
    serve.set_defaults(func=_cmd_serve)

    # `keys` is accepted as an alias because sibling modules' docstrings and error messages spell it
    # both ways, and a user who reads "run `forgeloop fleet keys create`" in a refusal should not
    # then be told there is no such command. `create` aliases `new` for the same reason.
    # NOTE: `common` is attached to the four ACTION parsers below and not to this one. Attaching it
    # to both would let `fleet key --json list` parse and then silently lose the flag: argparse
    # copies a subparser's defaults over the parent namespace, so the inner parser's `json_out=False`
    # would overwrite the outer parser's True. One level, one place, no surprise.
    key = sub.add_parser(
        "key", aliases=["keys"],
        help="issue, list, revoke and inspect the API keys for the local endpoint",
        description="API keys for this machine's local model endpoint. ForgeLoop stores a SHA-256 "
                    "hash of each key and never the key itself, so `new` is the only command that "
                    "can ever print one — `list` and `show` are metadata only, in --json as well "
                    "as on screen. That asymmetry is arithmetic, not policy: there is no path from "
                    "a hash back to a key.")
    # `fleet_command` is normalized here so the `keys` alias reports itself as `key` in --json and
    # in error payloads; `func`/`key_action` cover `fleet key` with no verb, which prints usage.
    key.set_defaults(func=_cmd_key, fleet_command="key", key_action="")
    key_sub = key.add_subparsers(dest="key_action")

    key_new = key_sub.add_parser(
        "new", parents=[common], aliases=["create"], help="mint a key (shown once, then never again)",
        description="Mints a key, prints it ONCE, and stores only its hash. With --json the "
                    "plaintext IS in the document, because a caller asking for machine-readable "
                    "output has nowhere else to get the thing they just created; no other command "
                    "in ForgeLoop puts a key in --json.")
    key_new.add_argument("--name", default="", metavar="N",
                         help="what this key is for, e.g. \"opencode on the laptop\"")
    key_new.add_argument("--expires", type=float, default=None, metavar="DAYS",
                         help="stop accepting it after this many days (default: it does not expire)")
    key_new.set_defaults(func=_cmd_key, key_action="new")

    key_list = key_sub.add_parser(
        "list", parents=[common], help="every key you have issued: id, name, dates, status",
        description="Metadata only. The keys themselves are stored as hashes and cannot be listed, "
                    "here or in --json. Revoked keys are shown so an incident leaves a trail.")
    key_list.set_defaults(func=_cmd_key, key_action="list")

    key_revoke = key_sub.add_parser(
        "revoke", parents=[common], help="stop a key working (effective on the next request)",
        description="Takes the short public id, not the key. Effective immediately — the endpoint "
                    "re-reads the keystore on every request, so nothing needs restarting.")
    key_revoke.add_argument("key_id", help="the id from `forgeloop fleet key list`")
    key_revoke.set_defaults(func=_cmd_key, key_action="revoke")

    key_show = key_sub.add_parser(
        "show", parents=[common], help="one key's dates, status and usage (never the key)",
        description="Metadata only, in --json as well. If you have lost the key, this cannot give "
                    "it back — revoke it and mint another.")
    key_show.add_argument("key_id", help="the id from `forgeloop fleet key list`")
    key_show.set_defaults(func=_cmd_key, key_action="show")

    connect = sub.add_parser(
        "connect", parents=[common],
        help="copy-pasteable setup for whatever you want to point at the running model",
        description="Prints the base URL, the model id and working snippets for the OpenAI SDK, "
                    "the Anthropic SDK, curl and the environment variables nearly everything else "
                    "reads — with the real host and port of whatever `forgeloop fleet serve` is "
                    "running. It cannot fill in your key: ForgeLoop stores only a hash of it.")
    connect.add_argument("--tool", default=None, metavar="NAME",
                         help="just one recipe: " + ", ".join(RECIPE_TOOLS) + ". Any other name "
                              "prints the environment-variable form, because ForgeLoop will not "
                              "invent a config format it cannot check")
    connect.set_defaults(func=_cmd_connect)

    rec = sub.add_parser("recommend", parents=[common],
                         help="which models this machine can actually run well")
    rec.add_argument("--use-case", default=None,
                     help="comma-separated: code,chat,reasoning,tools,general")
    _profile_arg(rec)
    rec.add_argument("--make-it-run", action="store_true",
                     help="include options that run slowly rather than not at all")
    rec.add_argument("--top", type=int, default=3, help="how many to show (default 3)")
    rec.set_defaults(func=_cmd_recommend)

    opt = sub.add_parser("optimize", parents=[common],
                         help="measure several settings and keep the fastest for this machine")
    opt.add_argument("reference", help="a hub repo, a repo:FORMAT, a URL, or a local path")
    _profile_arg(opt)
    opt.add_argument("--budget", type=float, default=None,
                     help=f"seconds to spend measuring (default {DEFAULT_OPTIMIZE_BUDGET_S:.0f})")
    opt.set_defaults(func=_cmd_optimize)

    bench = sub.add_parser("bench", parents=[common],
                           help="re-measure the settings ForgeLoop already saved for this machine")
    bench.add_argument("reference", help="a hub repo, a repo:FORMAT, a URL, or a local path")
    _profile_arg(bench)
    bench.set_defaults(func=_cmd_bench)

    cache = sub.add_parser("cache", parents=[common],
                           help="what the fleet has stored on this disk")
    cache.add_argument("--list", action="store_true", dest="list_all",
                       help="list everything (this is also the default)")
    cache.add_argument("--path", action="store_true",
                       help="print only the cache directory, for scripting")
    cache.set_defaults(func=_cmd_cache)

    inst = sub.add_parser("install", parents=[common],
                          help="install the program that runs models (ForgeLoop picks the build)")
    inst.add_argument("--backend", default=None,
                      help="force a build instead of letting ForgeLoop choose: cuda12, cuda11, "
                           "vulkan, rocm, sycl, metal, cpu (or a CPU tier like avx2)")
    inst.add_argument("--version", default="latest", metavar="TAG",
                      help="a llama.cpp release tag to pin (default: the newest release)")
    inst.set_defaults(func=_cmd_install)

    setup = sub.add_parser("setup", parents=[common],
                           help="talk to ForgeLoop and be walked to a running local model")
    _setup_args(setup)
    setup.set_defaults(func=_cmd_setup)
    return p


def _setup_args(parser: argparse.ArgumentParser) -> None:
    """``setup``'s own flags. Shared so ``forgeloop setup`` and ``forgeloop fleet setup``
    cannot drift into having different options."""
    parser.add_argument("--no-llm", action="store_true",
                        help="use the fixed-question wizard: no key, no network, no model")
    parser.add_argument("--model", default=None, metavar="KEY",
                        help="which brain drives the conversation: a key from configs/models.yaml, "
                             "or one of mistral / anthropic / local / scripted")
    parser.add_argument("--resume", action="store_true",
                        help="pick up the last setup on this machine instead of starting over "
                             "(what it downloaded is remembered; what you agreed to is not)")


# =============================================================================================
# Entry point
# =============================================================================================
def main(argv: Optional[Sequence[str]] = None, *, deps: Optional[Deps] = None,
         stdout: Optional[TextIO] = None, stderr: Optional[TextIO] = None) -> int:
    """Run one ``forgeloop fleet`` subcommand and return its exit code.

    ``deps`` replaces every external effect (see :class:`Deps`) and ``stdout``/``stderr`` replace
    the streams, which together make the whole command surface testable without a process, a socket
    or a GPU. Called by :mod:`forgeloop.cli` with the argv left over after ``fleet``.

    Never lets a :class:`~forgeloop.fleet.types.FleetError` escape — the fleet's own errors are
    written for humans, and a traceback is not one. Unexpected exceptions DO propagate, because
    they are bugs and hiding them would make them unfixable."""
    args_list = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = parser.parse_args(args_list)
    if getattr(args, "fleet_command", None) is None:
        parser.print_help(file=stderr if stderr is not None else sys.stderr)
        return EXIT_USAGE

    out = Out(json_mode=bool(getattr(args, "json_out", False)),
              plain=bool(getattr(args, "plain", False)),
              advanced=bool(getattr(args, "advanced", False)),
              stdout=stdout, stderr=stderr)
    d = deps if deps is not None else Deps()
    # ``--offline`` is threaded through the dependency object rather than exported into the
    # environment. Mutating ``os.environ`` from a CLI would leak the flag into anything this
    # process later imports (and into a test suite's other tests); every consumer that needs the
    # answer already asks ``deps.offline()`` or is handed ``offline=`` explicitly.
    if getattr(args, "offline", False):
        d = replace(d, is_offline=lambda: True)
    try:
        return int(args.func(args, out, d))
    except FleetError as exc:
        out.json_obj(_fail_payload(str(args.fleet_command), str(exc)))
        out.error(str(exc))
        return EXIT_FAILED
    except KeyboardInterrupt:
        out.note("")
        out.note("stopped.")
        return 130


if __name__ == "__main__":  # pragma: no cover - module entry, exercised via `forgeloop fleet`
    raise SystemExit(main())
