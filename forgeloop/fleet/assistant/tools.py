"""The assistant tool surface — a language model proposes, this module disposes.

Batch 13 gives ForgeLoop a guide: a person who wants a local model should be able to say so in
words and be walked to a running server, instead of having to already know that
``forgeloop fleet plan`` exists. The mechanism is a language model driving the fleet through tool
calls. That is a genuinely useful capability and a genuinely new attack surface, because the thing
choosing the arguments is a text predictor that will happily be talked into anything by a model
card, a repository README, a filename, or a user who is being helpful in the wrong direction.

So this module is written to be usable with **zero trust in the model's output**. Not "we sanitize
the obvious cases" — zero trust, in the specific sense that no string the model emits reaches a
fleet function unvalidated, and no sequence of tool calls it can emit spends the user's disk,
bandwidth or hardware without a human having said yes in between.

**The precedent this follows.** :mod:`forgeloop.fleet.security` already treats a model repository as
untrusted input: a downloaded repo is a stranger's files, some of those file formats are literally
"run this code", and the module's job is to answer *does this contain anything that runs?* before
anything is loaded. This module is the same discipline pointed the other way. There it is the
model's WEIGHTS that are untrusted; here it is the model's OUTPUT. The shape of the answer is the
same in both places: enumerate what is allowed, refuse everything else, and be explicit about the
limits of the guarantee.

=================================================================================================
What is deliberately absent
=================================================================================================

There is **no shell tool. No file-read tool. No file-write tool that accepts an arbitrary path. No
"run this Python" tool. No HTTP tool.** The model cannot run code on this machine, and it cannot
read a file it was not already going to read as part of provisioning a model.

That is a design constraint, not an omission, and it is worth stating why — because the natural
instinct when building an assistant is to hand it a shell "just for diagnostics". A shell tool
makes every other control in this file decorative: the confirmation gate, the path containment, the
argument validation and the closed tool registry are all one ``subprocess.run`` away from
irrelevance. The eleven tools below are the complete set. Adding a twelfth is a security decision,
not a feature decision, and the test suite asserts on the registry's exact contents so that adding
one is a conscious act with a failing test attached.

The cost is real and should be named: an assistant that cannot read the user's ``nvidia-smi`` output
or grep a llama.cpp log is a worse debugger than one that can. The judgement is that provisioning a
local model does not require debugging an arbitrary machine, and that the failure modes the fleet
DOES need to explain are already carried as structured data by
:class:`~forgeloop.fleet.plan.Plan`, :class:`~forgeloop.fleet.types.RuntimeProfile` and
:class:`~forgeloop.fleet.runtimes.base.LaunchError` (which already captures the log tail itself).

=================================================================================================
The confirmation gate — why a model cannot consent on the user's behalf
=================================================================================================

Every tool carries a ``consequence``, one of :data:`CONSEQUENCES`. Anything that is not
:data:`READ_ONLY` sets :attr:`Tool.requires_confirmation`, and :func:`invoke` will not run it unless
its own ``confirmed=True`` keyword — supplied by the RUNNER, in Python, out of band — is set.

The critical detail is where that flag is *not* read from. The consequential tools declare a
``confirm`` parameter in their JSON schema, because the model should be able to see that the
concept exists and understand why its call did not go through. But :func:`invoke` **discards the
model's value for it before validation** and substitutes the runner's flag. A model that emits
``{"reference": "...", "confirm": true}`` gets exactly the same
:class:`ConfirmationRequired` as one that emits ``{"reference": "..."}``; the only trace of its
attempt is :attr:`ConfirmationRequired.model_requested_confirm`, which is reported so a runner can
notice a model that keeps trying. This is the difference between a policy ("the model should ask
first") and a property ("the model cannot not ask"). Policies get argued out of by sufficiently
persuasive text in a README.

:class:`ConfirmationRequired` is an exception rather than a return value on purpose: a return value
can be ignored by a caller that forgot to check it, and the failure mode of forgetting here is a
silent 20 GB download. It carries a plain-English :attr:`~ConfirmationRequired.description` naming
the exact cost — the bytes that would cross the network, the path that would be written, the port
that would be bound — plus the same facts as machine-readable
:attr:`~ConfirmationRequired.details`, so a runner can render its own prompt. The intended flow::

    try:
        result = invoke("download_model", {"reference": ref}, deps=deps)
    except ConfirmationRequired as ask:
        if ask_the_human(ask.description):                  # a REAL human, in the real terminal
            result = invoke("download_model", {"reference": ref}, deps=deps, confirmed=True)
        else:
            result = {"ok": False, "error": {"code": "declined", ...}}

Note that the description is computed by running only read-only work (a plan, a cache lookup), so
asking "what would this cost?" is itself free of consequence.

=================================================================================================
Argument validation — structured refusals, never a coercion, never a traceback
=================================================================================================

Every parameter of every tool is declared once as a :class:`Param`, and that single declaration
produces both the JSON Schema the model is shown and the validator its arguments go through. They
cannot drift apart, which matters because a schema that promises something the validator does not
enforce is worse than no schema at all — it teaches the model a shape the code will reject.

The rules, in order of how often they save something:

* **References** go through :func:`forgeloop.fleet.hub.parse_reference`, the fleet's own front door,
  so ``owner/repo``, a Hub URL, an ``owner/repo:Q4_K_M`` pin and a local path are all accepted in
  exactly the spellings the CLI accepts and nothing else is. A reference that resolves to a LOCAL
  path is additionally required to sit inside one of :attr:`Deps.model_roots` (the project
  directory, the fleet cache, the Hugging Face cache). Without that check a reference is a
  filesystem oracle: ``inspect_model("C:/Users/x/.ssh/id_rsa")`` would tell the model whether that
  file exists. The cost is that a model sitting on some other volume must have its directory added
  to ``model_roots`` by the runner, which is the correct place for that decision.
* **Paths** are resolved (through symlinks — ``os.path.realpath``) and then required to be inside
  the project directory or the fleet cache. Resolution happens BEFORE the containment test, so
  ``../../etc/passwd``, an absolute path, a UNC path, a second drive and a symlink planted inside
  the repo that points out of it are all refused by the same rule rather than by four string checks
  that each have to be right.
* **Integers** are range-checked against the bounds in this file. A string that looks like a number
  is refused rather than coerced: silently accepting ``"10"`` teaches the model a shape the schema
  says is wrong, and silently clamping ``limit=100000`` to 50 makes the model believe it got what it
  asked for.
* **Use-case names** must resolve inside :data:`forgeloop.fleet.catalog.USE_CASES` (its documented
  aliases included). An unknown label is refused with the list of valid ones rather than being
  dropped, because a dropped label produces a confident recommendation for a request nobody made.

A refusal is a **value**, not an exception: :func:`invoke` returns
``{"tool": ..., "ok": false, "error": {"code": ..., "message": ..., "hint": ...}}``. A model that
gets one can read it and try again, which is the entire point — a traceback ends the conversation
and teaches the model nothing. The only exception :func:`invoke` ever raises is
:class:`ConfirmationRequired`, and that one is aimed at the runner, not at the model.

=================================================================================================
Injection, and why the whole surface is testable without a machine
=================================================================================================

Every fleet entry point reaches this module through :class:`Deps`, whose fields all default to
``None`` and resolve lazily to the real implementation at first use — the same pattern
:class:`forgeloop.fleet.cli.Deps` established in Batch 12, for the same reason. ``Deps()`` with
fakes in every field means the whole tool surface runs with no network, no GPU, no llama.cpp and no
subprocess, which is what makes ``tests/test_fleet_assistant_tools.py`` hermetic and fast — and,
more importantly, is what makes it possible to *prove* the confirmation gate holds by asserting that
the launcher was never called, rather than by reading the code and believing it.

:class:`Deps` also carries the small amount of conversational state the surface needs
(:class:`SurfaceState`): the hardware profile (memoized, because detection spawns processes), the
most recent plan, and the running session. ``write_config`` and ``stop_model`` read that state
instead of taking a path or a process id as an argument, which is a containment property as well as
a convenience: ``stop_model`` can only stop a server THIS surface started, and cannot be pointed at
an arbitrary process.

=================================================================================================
Honest limitations — what this module does not protect against
=================================================================================================

* **It does not make the model's advice correct.** Nothing here checks that the repository the model
  chose is the one the user wanted, or that it is not malware with a good README. The recommendation
  is the model's; the *cost* is gated. The scan in :mod:`forgeloop.fleet.security` is what looks at
  what a repo actually contains, and :func:`forgeloop.fleet.session.refuse_unsafe_files` is what
  enforces it on the download path — this module inherits both by calling through the normal fleet
  code rather than around it.
* **A confirmed action is fully confirmed.** Once a human says yes to ``download_model``, the whole
  shard set is fetched; there is no second gate per file. The description shown at the gate is
  therefore required to state the total, which is why it is computed from the plan rather than
  guessed.
* **The download size can be wrong.** :attr:`forgeloop.fleet.plan.Plan.download_bytes` is the sum of
  the sizes the Hub listing reported for the files not already on disk. If the listing is partial,
  the total is a lower bound, and the confirmation prompt says "about". Nothing here can tell the
  difference between a partial listing and a small model.
* **Path containment is a boundary against mistakes and against the model, not against the user.**
  The user's own ``Deps`` can widen ``model_roots`` to anything, and the process runs with the
  user's own permissions throughout. Exactly as in :mod:`forgeloop.fleet.security`, this is defense
  in depth and not containment: a real boundary is a container.
* **Memoized hardware goes stale.** :meth:`Deps.hardware` detects once per :class:`SurfaceState` and
  reuses the answer, because detection spawns PowerShell on Windows and that is not something to do
  once per tool call. If the user closes a game between two tool calls, the free-VRAM figure the
  assistant is reasoning about is the older one. Available memory is a snapshot in the fleet
  everywhere (see :class:`~forgeloop.fleet.types.GpuInfo`); this makes the snapshot a little older.
* **The runtime installer is a sibling phase.** ``install_runtime`` calls
  ``forgeloop.fleet.install`` through :meth:`Deps.installer`, resolved lazily by name. On a build
  where that module is absent the tool returns a structured ``runtime_unavailable`` refusal instead
  of failing to import, so this module is useful (and testable) either way.

PURE STDLIB. Importing this module runs no detection, opens no socket and spawns no process.
"""
from __future__ import annotations

import inspect as _stdlib_inspect
import math
import os
from collections.abc import Mapping as _ABCMapping
from dataclasses import dataclass, field, fields as _dc_fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.types import (
    FleetError,
    HardwareProfile,
    Profile,
    UserPreference,
    dc_to_dict,
)
from forgeloop.fleet.util import fmt_bytes

__all__ = [
    "CHANGES_SYSTEM",
    "CONFIRM_ARG",
    "CONSEQUENCES",
    "DEFAULT_RUNTIME",
    "DEFAULT_SEARCH_LIMIT",
    "DEFAULT_TOP",
    "DIALECTS",
    "MAX_CONTEXT",
    "MAX_QUERY_CHARS",
    "MAX_REFERENCE_CHARS",
    "MAX_SEARCH_LIMIT",
    "MAX_TOP",
    "MIN_CONTEXT",
    "READ_ONLY",
    "SEARCH_FIT_QUANT",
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


# =============================================================================================
# Consequence taxonomy
# =============================================================================================
#: Observes only. Nothing the user would have to undo: no file created, no process started, no
#: weights fetched. A tool at this level MAY make a small metadata request to the model hub (a
#: search or a file listing — kilobytes, no user-visible change) and MAY read the machine's own
#: hardware. Everything at this level is safe to call in a loop while the model figures out what it
#: is doing, which is the property that makes the assistant usable at all.
READ_ONLY: str = "read_only"

#: Creates or overwrites a file the user would have to delete. Currently only ``write_config``.
SPENDS_DISK: str = "spends_disk"

#: Transfers model weights: gigabytes across the user's connection AND onto their disk. This is the
#: level the whole confirmation mechanism exists for — it is the one action whose cost is measured
#: in the user's monthly data allowance.
SPENDS_NETWORK: str = "spends_network"

#: Installs a binary, or starts a long-lived process that holds the machine's hardware until it is
#: stopped. Reversible, but not by accident.
CHANGES_SYSTEM: str = "changes_system"

#: The closed set, in increasing order of what it costs the user. ``consequence`` on every
#: :class:`Tool` is one of these and the registry check asserts it.
CONSEQUENCES: Tuple[str, ...] = (READ_ONLY, SPENDS_DISK, SPENDS_NETWORK, CHANGES_SYSTEM)

#: The schema dialects :func:`render_schemas` can emit. ``mistral`` is an alias for ``openai``
#: because the two use byte-identical ``tools`` arrays; naming it separately is documentation, so a
#: caller wiring up a Mistral endpoint does not have to guess whether it is supported.
DIALECTS: Tuple[str, ...] = ("openai", "mistral", "anthropic")

#: The argument name the consequential tools declare and :func:`invoke` refuses to read from the
#: model. See the module docstring for why it is declared at all.
CONFIRM_ARG: str = "confirm"


# =============================================================================================
# Bounds — every integer the model can send is checked against one of these
# =============================================================================================
#: ``search_models(limit=...)``. The Hub will happily return hundreds; the assistant is going to
#: read them out loud, and a model handed 200 near-identical repository names picks worse, not
#: better. 50 is an upper bound on "a list a person could still skim", not a Hub limit.
MAX_SEARCH_LIMIT: int = 50
DEFAULT_SEARCH_LIMIT: int = 10

#: ``recommend_models(top=...)``. Ranking is cheap; the ceiling is about what a conversation can
#: carry, and :func:`forgeloop.fleet.recommend.recommend` past ten entries is a list nobody reads.
MAX_TOP: int = 10
DEFAULT_TOP: int = 3

#: ``plan_model(context=...)``, in tokens. The floor is below any usable window and exists only to
#: reject 0 and negatives; the ceiling is a sanity bound well above any context a local GGUF
#: currently advertises. Neither is a claim about what will fit — that is the planner's job, and it
#: will shrink the window itself when it does not.
MIN_CONTEXT: int = 512
MAX_CONTEXT: int = 1_048_576

#: Length caps on free text. A model that emits a 40 KB "query" is malfunctioning or is being
#: driven by something that is, and either way the right response is a refusal it can read.
MAX_QUERY_CHARS: int = 200
MAX_REFERENCE_CHARS: int = 512
MAX_PATH_CHARS: int = 4096

#: The runtime this surface plans for and installs. Duplicated from
#: :data:`forgeloop.fleet.plan.DEFAULT_RUNTIME` rather than imported, because importing ``plan``
#: pulls in the whole pipeline and this constant is needed by ``check_runtime``, which must stay
#: cheap on a machine that has never used the fleet.
DEFAULT_RUNTIME: str = "llama.cpp"

#: The format the search-time fit guess assumes. Q4_K_M is the middle of the ladder and the format
#: most repositories actually ship. The guess is labelled with it in the payload so the assumption
#: travels with the number. Mirrors the CLI's ``search`` view deliberately — see :func:`rough_fit`.
SEARCH_FIT_QUANT: str = "Q4_K_M"

#: Module names tried, in order, when resolving the runtime installer. See :meth:`Deps.installer`.
_INSTALL_MODULES: Tuple[str, ...] = ("forgeloop.fleet.install",)

#: "Do the install". ``install_with_fallback`` is preferred over the plain ``install`` because it
#: walks :attr:`~forgeloop.fleet.install.BackendChoice.fallbacks` when a build installs but will not
#: run on this machine — which is precisely the failure an assistant cannot diagnose for the user
#: and precisely the one a different build fixes. One human "yes" covers the whole walk, by that
#: function's own documented contract.
_INSTALL_NAMES: Tuple[str, ...] = ("install_with_fallback", "install", "install_runtime")
#: "Which build would be chosen" — pure, no network. Used only to name the backend.
_INSTALL_PLAN_NAMES: Tuple[str, ...] = ("select_backend", "plan_install", "choose_build")
#: "What would the install do" — makes ONE metadata request and downloads nothing, so it is safe to
#: call inside a previewer. It is what turns "install a runtime" into "download 187 MB into <path>".
_INSTALL_RESOLVE_NAMES: Tuple[str, ...] = ("resolve_install",)


# =============================================================================================
# Errors
# =============================================================================================
class ToolError(FleetError):
    """A refusal with a machine-readable ``code`` — the shape :func:`invoke` turns into a value.

    Handlers and validators raise this; :func:`invoke` catches it and returns
    ``{"ok": false, "error": {...}}``. It is a :class:`~forgeloop.fleet.types.FleetError` so a
    caller that reaches past :func:`invoke` into a handler still only has to catch one thing, but
    the normal path never lets one escape: an exception ends a conversation, and a conversation that
    ends because the model typed ``limit=0`` is a bad conversation.

    ``hint`` is the retry instruction and is required in spirit — a refusal a model cannot act on is
    a dead end. ``extra`` carries whatever else helps it retry (the valid values of a closed set,
    the offending argument's name)."""

    def __init__(self, code: str, message: str, *, hint: str = "",
                 argument: str = "", **extra: Any) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.hint = str(hint)
        self.argument = str(argument)
        self.extra: Dict[str, Any] = dict(extra)

    def payload(self) -> Dict[str, Any]:
        """The ``error`` object as plain JSON-safe data."""
        out: Dict[str, Any] = {"code": self.code, "message": self.message}
        if self.argument:
            out["argument"] = self.argument
        if self.hint:
            out["hint"] = self.hint
        for key, value in self.extra.items():
            out[key] = value
        return out


class ConfirmationRequired(FleetError):
    """Raised by :func:`invoke` when a consequential tool is called without a human's yes.

    This is the one exception the tool surface raises on the normal path, and it is aimed at the
    RUNNER rather than at the model. It carries everything a runner needs to ask a real person a
    real question:

    * :attr:`description` — one plain-English paragraph naming the exact cost. Bytes that would
      cross the network. The path that would be written. The port that would be bound. Written for
      somebody who has not read any of this code.
    * :attr:`details` — the same facts as machine-readable values, so a runner that wants to render
      its own prompt (or log the decision) does not have to parse prose.
    * :attr:`arguments` — the VALIDATED, normalized arguments. Re-invoking with these and
      ``confirmed=True`` runs exactly what the description described; re-invoking with the model's
      raw arguments would re-run validation and could, in principle, describe something else.
    * :attr:`model_requested_confirm` — whether the model tried to set ``confirm`` itself. It has no
      effect whatsoever; it is surfaced so a runner can notice a model that keeps reaching for the
      switch.

    ``str(exc)`` is the description, so a runner that does nothing clever still prints the right
    thing."""

    def __init__(self, tool_name: str, consequence: str, description: str, *,
                 arguments: Optional[Dict[str, Any]] = None,
                 details: Optional[Dict[str, Any]] = None,
                 model_requested_confirm: bool = False) -> None:
        super().__init__(description)
        self.tool_name = str(tool_name)
        self.consequence = str(consequence)
        self.description = str(description)
        self.arguments: Dict[str, Any] = dict(arguments or {})
        self.details: Dict[str, Any] = dict(details or {})
        self.model_requested_confirm = bool(model_requested_confirm)

    def payload(self) -> Dict[str, Any]:
        """A JSON-safe record of the pending request — for logging, or for a runner that prefers to
        turn the exception back into a value at its own boundary."""
        return {
            "tool": self.tool_name,
            "ok": False,
            "pending_confirmation": True,
            "consequence": self.consequence,
            "description": self.description,
            "details": _json_safe(self.details, "details"),
            "arguments": _json_safe(self.arguments, "arguments"),
            "model_requested_confirm": self.model_requested_confirm,
        }


# =============================================================================================
# Conversational state
# =============================================================================================
@dataclass
class SurfaceState:
    """The little that the tool surface has to remember between calls.

    Three things, and each is here for a reason that is not convenience:

    * ``hardware`` is memoized because detection spawns a PowerShell process on Windows and reads a
      dozen files elsewhere. Doing that once per tool call would make the assistant feel broken.
      The staleness this buys is documented in the module docstring.
    * ``plan`` is the last successful plan, and it is what ``download_model`` and ``write_config``
      act on. Threading it through state rather than through arguments means the confirmation
      description and the action that follows it are computed from the SAME plan.
    * ``session`` is the running server, and it is the reason ``stop_model`` takes no arguments:
      this surface can only stop what it started. There is no tool that accepts a process id."""

    hardware: Optional[HardwareProfile] = None
    plan: Optional[Any] = None
    #: ``(reference, profile, context)`` of the stored plan. A plan is reused only on an exact
    #: match, so "describe what this would cost" and "now do it" run against one object and cannot
    #: describe a 2 GB download while performing a 20 GB one.
    plan_key: Tuple[str, str, Optional[int]] = ("", "", None)
    reference: str = ""
    session: Optional[Any] = None

    def reset(self) -> None:
        """Forget everything. For a runner that reuses one :class:`Deps` across conversations."""
        self.hardware = None
        self.plan = None
        self.plan_key = ("", "", None)
        self.reference = ""
        self.session = None


# =============================================================================================
# Dependency injection
# =============================================================================================
@dataclass
class Deps:
    """Every fleet entry point this module can reach, as a replaceable callable.

    All fields default to ``None`` and are resolved LAZILY by the accessors below, so constructing a
    ``Deps()`` imports nothing and touches nothing — ``render_schemas`` works on a machine that has
    never had a GPU. Tests fill in fakes; nothing here reaches the network, a GPU or a subprocess
    until an accessor is actually called.

    The signatures are the fleet's own, unchanged, so a reader can check a call against the target
    module without a translation step."""

    #: ``detect(quick: bool) -> HardwareProfile`` — :func:`forgeloop.fleet.hardware.detect`.
    detect: Optional[Callable[..., HardwareProfile]] = None
    #: ``() -> HubClient``-shaped object (needs ``search_models``).
    hub: Optional[Callable[[], Any]] = None
    #: ``plan(reference, **kwargs) -> forgeloop.fleet.plan.Plan``.
    plan: Optional[Callable[..., Any]] = None
    #: ``recommend(hardware, pref, top_k=N) -> list[Recommendation]``.
    recommend: Optional[Callable[..., List[Any]]] = None
    #: ``get_adapter(name) -> RuntimeAdapter``.
    adapter: Optional[Callable[[str], Any]] = None
    #: ``start(plan_or_reference, **kwargs) -> forgeloop.fleet.session.Session``.
    start: Optional[Callable[..., Any]] = None
    #: ``ensure_model(config, plan, **kwargs) -> InferenceConfig`` — the download path.
    ensure_model: Optional[Callable[..., Any]] = None
    #: ``install(**kwargs) -> Any`` — the sibling phase's runtime installer, or ``None``.
    install: Optional[Callable[..., Any]] = None
    #: ``select_backend(hardware) -> BackendChoice``-shaped — which build would be chosen. Pure.
    plan_install: Optional[Callable[..., Any]] = None
    #: ``resolve_install(hardware=...) -> InstallPlan``-shaped — what the install would download and
    #: where it would go, without downloading anything. Used to enrich the consent prompt.
    resolve_install: Optional[Callable[..., Any]] = None
    #: Modules searched for the installer when ``install``/``plan_install`` are not injected.
    #: Defaults to :data:`_INSTALL_MODULES`. Pass ``()`` to model a build that ships no installer —
    #: which is a state the tool surface must handle, and which a test cannot otherwise produce
    #: once the installer phase has landed.
    install_modules: Optional[Sequence[str]] = None
    #: ``() -> bool`` — is the network forbidden right now?
    is_offline: Optional[Callable[[], bool]] = None
    #: ``() -> Path`` — the fleet cache root.
    cache_root: Optional[Callable[[], Path]] = None
    #: ``(path, text) -> None`` — the only way this module writes a file.
    write_text: Optional[Callable[[Path, str], None]] = None

    #: The project directory. Relative paths resolve against it and written files must stay inside
    #: it (or the fleet cache). Defaults to the process's working directory, which is what
    #: ``configs/models.fleet.yaml`` means to a person running ``forgeloop`` in their project.
    repo_root: Optional[Path] = None
    #: Directories a LOCAL model reference is allowed to name. Defaults to the project directory,
    #: the fleet cache and the Hugging Face cache. Widen it to let the assistant see a model on
    #: another volume; that is a decision for the runner, not for the model.
    model_roots: Optional[Sequence[Path]] = None

    #: Conversational state. See :class:`SurfaceState`.
    state: SurfaceState = field(default_factory=SurfaceState)

    # -- accessors ----------------------------------------------------------------------------
    def hardware(self, *, refresh: bool = False) -> HardwareProfile:
        """The machine, detected once and remembered. ``refresh=True`` forces a re-detect."""
        if self.state.hardware is not None and not refresh:
            return self.state.hardware
        fn = self.detect
        if fn is None:
            from forgeloop.fleet import hardware as hardware_mod

            fn = hardware_mod.detect
        profile = fn(quick=True)
        self.state.hardware = profile
        return profile

    def hub_client(self) -> Any:
        fn = self.hub
        if fn is None:
            from forgeloop.fleet.hub import HubClient

            fn = HubClient
        return fn()

    def make_plan(self, reference: str, **kwargs: Any) -> Any:
        fn = self.plan
        if fn is None:
            from forgeloop.fleet import plan as plan_mod

            fn = plan_mod.plan
        return fn(reference, **kwargs)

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

    def start_session(self, plan_or_reference: Any, **kwargs: Any) -> Any:
        fn = self.start
        if fn is None:
            from forgeloop.fleet import session as session_mod

            fn = session_mod.start
        return fn(plan_or_reference, **kwargs)

    def fetch_model(self, config: Any, the_plan: Any, **kwargs: Any) -> Any:
        fn = self.ensure_model
        if fn is None:
            from forgeloop.fleet import session as session_mod

            fn = session_mod.ensure_model
        return fn(config, the_plan, **kwargs)

    def offline(self) -> bool:
        fn = self.is_offline
        if fn is None:
            from forgeloop.fleet import hub as hub_mod

            fn = hub_mod.is_offline
        return bool(fn())

    def root(self) -> Path:
        fn = self.cache_root
        if fn is None:
            from forgeloop.fleet import cache as cache_mod

            fn = cache_mod.cache_root
        return Path(fn())

    def project_root(self) -> Path:
        """The project directory, resolved. See :attr:`repo_root`."""
        raw = self.repo_root if self.repo_root is not None else Path.cwd()
        return Path(os.path.realpath(str(raw)))

    def writable_roots(self) -> Tuple[Path, ...]:
        """Where ``write_config`` is allowed to write: the project, and the fleet cache."""
        return (self.project_root(), Path(os.path.realpath(str(self.root()))))

    def readable_model_roots(self) -> Tuple[Path, ...]:
        """Where a LOCAL model reference is allowed to point.

        The default is the project directory, the fleet cache and the Hugging Face cache — the three
        places a model this machine already has could plausibly be. Everything else is refused, so
        a reference cannot be used to probe for the existence of an arbitrary file."""
        if self.model_roots is not None:
            return tuple(Path(os.path.realpath(str(p))) for p in self.model_roots)
        roots: List[Path] = [self.project_root(), Path(os.path.realpath(str(self.root())))]
        try:
            from forgeloop.fleet import cache as cache_mod

            roots.append(Path(os.path.realpath(str(cache_mod.hf_cache_dir()))))
        except Exception:  # noqa: BLE001 - an unlocatable HF cache just narrows the allowlist
            pass
        return tuple(roots)

    def save_text(self, path: Path, text: str) -> None:
        fn = self.write_text
        if fn is None:
            def fn(target: Path, body: str) -> None:  # noqa: E306 - local default
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                Path(target).write_text(body, encoding="utf-8", newline="\n")
        fn(Path(path), str(text))

    def installer(self) -> Optional[Callable[..., Any]]:
        """The runtime installer, or ``None`` when this build does not carry one.

        Resolved lazily by name from :data:`_INSTALL_MODULES`, because the installer is a sibling
        Batch-13 phase and this module must import (and its tests must run) whether or not that
        phase has landed. A build without it gets a structured ``runtime_unavailable`` refusal from
        ``install_runtime`` rather than an ``ImportError`` at module load."""
        if self.install is not None:
            return self.install
        return _resolve_hook(self._install_modules(), _INSTALL_NAMES)

    def install_planner(self) -> Optional[Callable[..., Any]]:
        """The "what would the installer do here?" probe, or ``None`` when unavailable.

        Used by ``check_runtime`` to name the backend that would be picked. When it is absent,
        ``check_runtime`` falls back to the backend the hardware detector already named for the
        primary graphics device and labels the answer ``detected-hardware`` rather than passing a
        weaker claim off as the installer's own."""
        if self.plan_install is not None:
            return self.plan_install
        return _resolve_hook(self._install_modules(), _INSTALL_PLAN_NAMES)

    def install_resolver(self) -> Optional[Callable[..., Any]]:
        """The "what exactly would be downloaded, and to where" probe, or ``None``.

        Optional by design. When it is there the confirmation prompt states the asset name, the byte
        count and the destination; when it is not, the prompt still names the backend and the
        directory, which is enough to say no to. A prompt that could not be enriched is never a
        reason to refuse the action — it is a reason for a less specific sentence."""
        if self.resolve_install is not None:
            return self.resolve_install
        return _resolve_hook(self._install_modules(), _INSTALL_RESOLVE_NAMES)

    def _install_modules(self) -> Sequence[str]:
        return _INSTALL_MODULES if self.install_modules is None else tuple(self.install_modules)


def _resolve_hook(modules: Sequence[str], names: Sequence[str]) -> Optional[Callable[..., Any]]:
    """First callable named by ``names`` in the first importable module of ``modules``.

    The same shape as :func:`forgeloop.fleet.recommend._hook`, and for the same reason: a phase that
    has not landed yet must degrade to "not available", never to an import error at module load."""
    import importlib

    for modname in modules:
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        for name in names:
            fn = getattr(mod, name, None)
            if callable(fn):
                return fn
    return None


def _call_supported(fn: Callable[..., Any], **candidates: Any) -> Any:
    """Call ``fn`` with only the keyword arguments its signature actually accepts.

    An adapter, and a deliberate one. The installer is written by a sibling phase and this module
    cannot know whether it takes ``hardware``, ``dest``, both or neither; passing an argument it does
    not accept would surface as a ``TypeError`` from deep inside a confirmed install, which reads to
    the user as "ForgeLoop crashed while installing" rather than as "these two modules disagree".
    A function with ``**kwargs`` gets everything. Honest limitation: this cannot detect a signature
    that accepts a name and means something else by it."""
    try:
        sig = _stdlib_inspect.signature(fn)
    except (TypeError, ValueError):  # a builtin or a C callable — call it bare
        return fn()
    params = sig.parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn(**candidates)
    accepted = {k: v for k, v in candidates.items()
                if k in params and params[k].kind in (params[k].POSITIONAL_OR_KEYWORD,
                                                      params[k].KEYWORD_ONLY)}
    return fn(**accepted)


# =============================================================================================
# Parameters — one declaration, two consumers (the schema and the validator)
# =============================================================================================
@dataclass(frozen=True)
class Param:
    """One tool argument, declared once.

    :meth:`schema` renders the JSON Schema property the model is shown; :meth:`validate` enforces
    it. They come from this single record so they cannot drift, which matters more than it sounds:
    a schema that promises something the validator refuses teaches the model a shape that will
    always fail, and the model has no way to discover that from the refusal alone.

    ``json_type`` is the JSON Schema primitive. ``check`` is the DOMAIN validator — the part a
    schema cannot express — and it returns the normalized value or raises :class:`ToolError`."""

    name: str
    json_type: str
    description: str
    required: bool = False
    default: Any = None
    minimum: Optional[int] = None
    maximum: Optional[int] = None
    enum: Optional[Tuple[str, ...]] = None
    item_type: Optional[str] = None
    check: Optional[Callable[[Any, "Deps"], Any]] = None

    def schema(self) -> Dict[str, Any]:
        """This parameter as a JSON Schema property object."""
        out: Dict[str, Any] = {"type": self.json_type, "description": self.description}
        if self.enum is not None:
            out["enum"] = list(self.enum)
        if self.minimum is not None:
            out["minimum"] = int(self.minimum)
        if self.maximum is not None:
            out["maximum"] = int(self.maximum)
        if self.json_type == "array":
            out["items"] = {"type": self.item_type or "string"}
            if self.enum is not None:
                out["items"]["enum"] = list(self.enum)
                out.pop("enum", None)
        if self.default is not None:
            out["default"] = self.default
        return out

    def validate(self, raw: Any, deps: "Deps") -> Any:
        """Type-check then domain-check ``raw``. Raises :class:`ToolError` naming this parameter.

        Types are checked strictly and never coerced. ``"10"`` is not 10: accepting it would teach
        the model that the schema's ``"type": "integer"`` is advisory, and the next thing it sends
        as a string will be something where the coercion is wrong rather than merely sloppy."""
        value = self._typecheck(raw)
        if self.check is not None:
            return self.check(value, deps)
        return value

    # -- internals ----------------------------------------------------------------------------
    def _typecheck(self, raw: Any) -> Any:
        if self.json_type == "string":
            if not isinstance(raw, str):
                raise self._wrong("a string", raw)
            return raw
        if self.json_type == "integer":
            # bool is a subclass of int in Python; `limit=true` is a malformed call, not limit=1.
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise self._wrong("a whole number", raw)
            return self._range(int(raw))
        if self.json_type == "boolean":
            if not isinstance(raw, bool):
                raise self._wrong("true or false", raw)
            return raw
        if self.json_type == "array":
            if not isinstance(raw, list):
                raise self._wrong("a list", raw)
            want = self.item_type or "string"
            for i, item in enumerate(raw):
                if want == "string" and not isinstance(item, str):
                    raise ToolError(
                        "invalid_argument",
                        f"{self.name}[{i}] must be a string, got "
                        f"{_type_word(item)}",
                        hint=f"send {self.name} as a list of strings",
                        argument=self.name,
                    )
            return list(raw)
        # Unreachable for the declared registry; asserted by the schema-validity test.
        raise ToolError("internal", f"{self.name}: unsupported parameter type "
                                    f"{self.json_type!r}")

    def _range(self, value: int) -> int:
        if self.minimum is not None and value < self.minimum:
            raise ToolError(
                "invalid_argument",
                f"{self.name} must be at least {self.minimum} (got {value})",
                hint=f"send {self.name} between {self.minimum} and "
                     f"{self.maximum if self.maximum is not None else 'the documented maximum'}",
                argument=self.name, minimum=self.minimum, maximum=self.maximum,
            )
        if self.maximum is not None and value > self.maximum:
            raise ToolError(
                "invalid_argument",
                f"{self.name} must be at most {self.maximum} (got {value})",
                hint=f"send {self.name} between "
                     f"{self.minimum if self.minimum is not None else 1} and {self.maximum}",
                argument=self.name, minimum=self.minimum, maximum=self.maximum,
            )
        return value

    def _wrong(self, want: str, raw: Any) -> ToolError:
        return ToolError(
            "invalid_argument",
            f"{self.name} must be {want}, got {_type_word(raw)}",
            hint=f"send {self.name} as {want}",
            argument=self.name,
        )


def _type_word(value: Any) -> str:
    """The name a model will recognize for a Python type — JSON words, not Python ones."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, str):
        return f"a string ({value[:40]!r})" if value else "an empty string"
    if isinstance(value, (int, float)):
        return f"a number ({value})"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


# =============================================================================================
# Domain validators — the part a JSON Schema cannot express
# =============================================================================================
def _v_query(value: str, deps: "Deps") -> str:
    """A search query: non-empty after stripping, and not a wall of text."""
    text = value.strip()
    if not text:
        raise ToolError("invalid_argument", "query is empty",
                        hint="send the model name or family you are looking for, e.g. 'qwen3 8b'",
                        argument="query")
    if len(text) > MAX_QUERY_CHARS:
        raise ToolError("invalid_argument",
                        f"query is {len(text)} characters; the maximum is {MAX_QUERY_CHARS}",
                        hint="send a short search phrase, not a paragraph", argument="query")
    return text


def _v_reference(value: str, deps: "Deps") -> str:
    """A model reference, normalized through the fleet's own front door.

    Two checks, in this order:

    1. :func:`forgeloop.fleet.hub.parse_reference` — the identical parser the CLI uses, so every
       spelling the CLI accepts works here and nothing else does. Its :class:`HubError` becomes a
       structured refusal carrying the original message, which already lists the accepted forms.
    2. If the reference resolved to a LOCAL path, it must sit inside :meth:`Deps.readable_model_roots`.
       Without this a reference is a filesystem oracle — the fleet would happily report whether
       ``C:/Users/x/.ssh/id_rsa`` exists, one refusal message at a time.

    Returns the reference string, unchanged apart from stripping, so what the planner sees is what
    the user could paste into the CLI. Normalizing further (to ``repo_id`` say) would throw away the
    pinned quantization and the revision."""
    from forgeloop.fleet.hub import HubError, parse_reference

    text = value.strip()
    if not text:
        raise ToolError("invalid_argument", "reference is empty",
                        hint="send a Hugging Face repository like 'Qwen/Qwen3-8B-GGUF', a hub URL, "
                             "or a path to a model file you already have",
                        argument="reference")
    if len(text) > MAX_REFERENCE_CHARS:
        raise ToolError("invalid_argument",
                        f"reference is {len(text)} characters; the maximum is "
                        f"{MAX_REFERENCE_CHARS}",
                        hint="send a repository id like 'owner/name', not a document",
                        argument="reference")
    if "\x00" in text:
        raise ToolError("invalid_argument", "reference contains a null byte",
                        hint="send a plain repository id or path", argument="reference")
    try:
        ref = parse_reference(text)
    except HubError as exc:
        raise ToolError(
            "invalid_argument", str(exc),
            hint="accepted forms are 'owner/repo', 'owner/repo:Q4_K_M', a huggingface.co URL, "
                 "or the path of a .gguf file already on this machine",
            argument="reference",
        ) from exc
    if ref.is_local:
        target = Path(ref.path or text)
        roots = deps.readable_model_roots()
        if not _within_any(target, roots):
            raise ToolError(
                "path_not_allowed",
                f"{target} is outside the directories ForgeLoop may read models from",
                hint="reference a Hugging Face repository like 'owner/name' instead, or ask the "
                     "person running ForgeLoop to add that directory to the allowed model roots",
                argument="reference",
                allowed_roots=[str(r) for r in roots],
            )
    return text


def _v_profile(value: str, deps: "Deps") -> str:
    """One of :class:`forgeloop.fleet.types.Profile`'s values, exactly."""
    text = value.strip().lower()
    valid = tuple(p.value for p in Profile)
    if text not in valid:
        raise ToolError("invalid_argument",
                        f"profile must be one of {', '.join(valid)} (got {value!r})",
                        hint="use 'balanced' unless the user asked for something specific",
                        argument="profile", valid_values=list(valid))
    return text


def _v_use_cases(value: List[str], deps: "Deps") -> List[str]:
    """Every label must resolve inside :data:`forgeloop.fleet.catalog.USE_CASES`.

    Aliases (``code`` -> ``coding``, ``tools`` -> ``tool_use``) are accepted because they are part
    of the catalog's documented vocabulary, but the canonical form is what gets returned and the
    caller reports both — an alias that resolved silently would be a coercion, and this module does
    not do those. An unknown label is refused with the full list rather than dropped: a dropped
    label produces a confident recommendation for a request nobody made."""
    from forgeloop.fleet.catalog import USE_CASE_ALIASES, USE_CASES

    if not value:
        raise ToolError("invalid_argument", "use_cases is empty",
                        hint=f"send at least one of: {', '.join(sorted(USE_CASES))}",
                        argument="use_cases", valid_values=sorted(USE_CASES))
    out: List[str] = []
    for raw in value:
        key = raw.strip().lower().replace(" ", "_").replace("-", "_")
        canonical = key if key in USE_CASES else USE_CASE_ALIASES.get(key)
        if canonical is None:
            raise ToolError(
                "invalid_argument",
                f"unknown use case {raw!r}",
                hint=f"valid use cases are: {', '.join(sorted(USE_CASES))}",
                argument="use_cases", valid_values=sorted(USE_CASES),
            )
        if canonical not in out:
            out.append(canonical)
    return out


def _v_config_path(value: str, deps: "Deps") -> str:
    """A path ``write_config`` may write to: resolved, contained, and named like a config.

    Resolution comes first and uses :func:`os.path.realpath`, so symlinks are followed BEFORE the
    containment test. That ordering is the whole check: a relative ``../../etc/hosts``, an absolute
    ``/etc/hosts``, a UNC share, a second drive letter and a symlink planted inside the project that
    points out of it are all the same refusal, rather than four separate string rules that each
    have to be right.

    The extension check is not security — a contained path is contained whatever it is called — it
    is there because this tool writes a ForgeLoop model config and writing one over the user's
    ``README.md`` because the model mistyped is a bad afternoon."""
    text = value.strip()
    if not text:
        raise ToolError("invalid_argument", "path is empty",
                        hint="use 'configs/models.fleet.yaml' unless the user named another file",
                        argument="path")
    if len(text) > MAX_PATH_CHARS or "\x00" in text:
        raise ToolError("invalid_argument", "path is not a usable filename",
                        hint="use 'configs/models.fleet.yaml'", argument="path")

    root = deps.project_root()
    # expanduser BEFORE the relative/absolute split, matching
    # :func:`forgeloop.fleet.hub.parse_reference`. Without it ``~/x.yaml`` is not "the user's home
    # directory" (which is outside the project and must be refused) but a literal directory called
    # ``~`` inside the project, which would be silently created.
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = Path(os.path.realpath(str(candidate)))

    allowed = deps.writable_roots()
    if not _within_any(resolved, allowed):
        raise ToolError(
            "path_not_allowed",
            f"{resolved} is outside the directories ForgeLoop may write to",
            hint="write inside the project directory, e.g. 'configs/models.fleet.yaml'",
            argument="path", allowed_roots=[str(p) for p in allowed],
        )
    if resolved.suffix.lower() not in (".yaml", ".yml"):
        raise ToolError(
            "invalid_argument",
            f"{resolved.name} is not a YAML file",
            hint="ForgeLoop model configs are YAML; use 'configs/models.fleet.yaml'",
            argument="path",
        )
    if resolved.is_dir():
        raise ToolError("invalid_argument", f"{resolved} is a directory",
                        hint="name the file to write, e.g. 'configs/models.fleet.yaml'",
                        argument="path")
    return str(resolved)


def _within_any(child: Path, roots: Sequence[Path]) -> bool:
    """Is ``child`` inside any of ``roots``, after resolving both through symlinks?

    Compared with :func:`os.path.normcase` applied to both sides, because Windows paths are
    case-insensitive and ``C:\\Users\\x`` and ``c:\\users\\x`` are the same directory — a
    case-sensitive comparison here would refuse a perfectly legal path on the development box. The
    separator guard on the prefix test is what stops ``/repo-backup`` from counting as inside
    ``/repo``."""
    try:
        target = os.path.normcase(os.path.realpath(str(child)))
    except (OSError, ValueError):  # pragma: no cover - platform-specific path limits
        return False
    for root in roots:
        try:
            base = os.path.normcase(os.path.realpath(str(root)))
        except (OSError, ValueError):  # pragma: no cover
            continue
        if not base:
            continue
        if target == base or target.startswith(base.rstrip(os.sep) + os.sep):
            return True
    return False


# =============================================================================================
# JSON safety — the transport is not allowed to be surprised
# =============================================================================================
def _json_safe(value: Any, where: str = "result") -> Any:
    """Validate that ``value`` is plain JSON-encodable data, returning a normalized copy.

    STRICT on purpose. A dataclass, a :class:`~pathlib.Path`, an enum, a ``set`` or a NaN is a bug
    in a handler, and the moment to find it is in the test suite rather than three turns into a
    conversation when the transport raises while serializing. Handlers therefore call
    :func:`forgeloop.fleet.types.dc_to_dict` (which already sorts sets and unwraps enums) and
    ``str()`` their paths, and this function is what makes forgetting to a test failure.

    Tuples become lists, which is the one normalization performed rather than refused — ``json``
    encodes a tuple as an array anyway, so refusing it would be pedantry without a payoff. Dict keys
    must already be strings; coercing them would silently merge ``1`` and ``"1"``."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ToolError("internal", f"{where}: {value} cannot be represented in JSON")
        return value
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolError("internal",
                                f"{where}: object keys must be strings, got {_type_word(key)}")
            out[key] = _json_safe(item, f"{where}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, f"{where}[{i}]") for i, item in enumerate(value)]
    raise ToolError("internal",
                    f"{where}: {type(value).__name__} is not JSON-encodable — a handler must "
                    f"return plain dicts, lists, strings, numbers, booleans and null")


# =============================================================================================
# The Tool record
# =============================================================================================
@dataclass(frozen=True)
class Tool:
    """One action a model may propose, with everything needed to show it, check it and gate it.

    Frozen because the registry is a security-relevant constant: a tool whose ``consequence`` or
    ``handler`` could be reassigned at runtime is a tool whose confirmation gate could be reassigned
    at runtime.

    ``handler`` is ``(validated_arguments, deps) -> plain data``. It receives arguments that have
    already been type-checked, range-checked, domain-validated and defaulted, and it never receives
    a ``confirm`` key — by the time it runs, consent is a fact, not an argument.

    ``previewer`` is ``(validated_arguments, deps) -> (description, details)`` and is REQUIRED for
    anything consequential (asserted by the registry check at import time). It must do only
    read-only work, because it runs before the human has agreed to anything."""

    name: str
    description: str
    consequence: str
    params: Tuple[Param, ...]
    handler: Callable[[Dict[str, Any], "Deps"], Any]
    previewer: Optional[Callable[[Dict[str, Any], "Deps"], Tuple[str, Dict[str, Any]]]] = None

    # -- gating -------------------------------------------------------------------------------
    @property
    def requires_confirmation(self) -> bool:
        """True for everything that is not :data:`READ_ONLY`.

        Derived from ``consequence`` rather than stored separately, so the two can never disagree.
        A new consequence level added to :data:`CONSEQUENCES` is gated by default, which is the
        correct direction for a mistake to fall."""
        return self.consequence != READ_ONLY

    # -- schema -------------------------------------------------------------------------------
    @property
    def json_schema(self) -> Dict[str, Any]:
        """The arguments object as JSON Schema — the ONE definition both dialects render from.

        ``additionalProperties: false`` is not decoration: :func:`invoke` enforces it too, and a
        model that invents an argument gets a refusal naming it. A schema that allowed extras while
        the validator refused them would be the exact drift this record exists to prevent."""
        properties = {p.name: p.schema() for p in self.params}
        required = [p.name for p in self.params if p.required]
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    def param(self, name: str) -> Optional[Param]:
        """The declared parameter of that name, or ``None``."""
        for p in self.params:
            if p.name == name:
                return p
        return None

    # -- preview ------------------------------------------------------------------------------
    def preview(self, arguments: Dict[str, Any], deps: "Deps") -> Tuple[str, Dict[str, Any]]:
        """Plain-English "here is what would happen", plus the same facts as data.

        Read-only by contract. For a read-only tool with no previewer this is a generic sentence,
        which is fine — nothing gates on it."""
        if self.previewer is None:
            return (f"Run {self.name}. This only reads; nothing on the machine changes.", {})
        return self.previewer(dict(arguments), deps)


# =============================================================================================
# Handlers
#
# Each returns plain JSON-safe data. None of them raises for a user-visible problem: a fleet
# failure becomes a ToolError, which invoke() turns into a value the model can read and retry from.
# =============================================================================================
def _h_scan_machine(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """The machine, as plain values a model can reason about without knowing the dataclasses.

    Deliberately NOT ``HardwareProfile.to_dict()``: that record carries thirty fields the assistant
    has no use for (PCIe width, NUMA nodes, the raw ISA flag set) and omits the three numbers every
    decision actually turns on — how much graphics memory, system memory and disk the fleet would
    let a model have after its safety margins. Those come from
    :mod:`forgeloop.fleet.feasibility`, which is the same code the planner uses, so the assistant
    and the planner cannot disagree about how big the machine is."""
    from forgeloop.fleet import feasibility as feas

    hw = deps.hardware(refresh=bool(args.get("refresh", False)))
    bandwidth = hw.memory.effective_bandwidth_gbps
    return {
        "os": hw.os_name or "unknown",
        "os_version": hw.os_version,
        "fingerprint": hw.fingerprint(),
        "detected_at": hw.detected_at,
        "cpu": {
            "model": hw.cpu.model,
            "vendor": hw.cpu.vendor,
            "arch": hw.cpu.arch,
            "physical_cores": int(hw.cpu.physical_cores),
            "logical_cores": int(hw.cpu.logical_cores),
            "instruction_set_tier": hw.cpu.isa_tier,
        },
        "memory": {
            "total_bytes": int(hw.memory.total_bytes),
            "available_bytes": int(hw.memory.available_bytes),
            "kind": hw.memory.kind,
            # None, never a spec-sheet figure: the fleet does not report a bandwidth it did not
            # measure. `basis` says which of the two states this is.
            "measured_bandwidth_gbps": bandwidth,
            "bandwidth_basis": "measured" if bandwidth is not None else "not_measured",
        },
        "gpus": [
            {
                "index": int(g.index),
                "name": g.name,
                "vendor": g.vendor,
                "backend": g.backend,
                "vram_total_bytes": int(g.vram_total_bytes),
                "vram_available_bytes": int(g.vram_available_bytes),
                "unified_memory": bool(g.unified_memory),
            }
            for g in hw.gpus
        ],
        "storage": [
            {"path": s.path, "kind": s.kind, "free_bytes": int(s.free_bytes),
             "total_bytes": int(s.total_bytes)}
            for s in hw.storage
        ],
        "usable_for_a_model": {
            "vram_bytes": int(feas.usable_vram_bytes(hw)),
            "ram_bytes": int(feas.usable_ram_bytes(hw)),
            "disk_bytes": int(feas.usable_disk_bytes(hw)),
            "note": "these are capacities minus ForgeLoop's safety margins, which is what the "
                    "planner actually spends — not the raw totals above",
        },
        "summary": _machine_sentence(hw),
    }


def _machine_sentence(hw: HardwareProfile) -> str:
    """One sentence a model can read back to a person who does not know what VRAM is."""
    parts: List[str] = []
    if hw.gpus:
        primary = hw.primary_gpu
        if primary is not None and primary.vram_total_bytes:
            where = "shared with the system" if primary.unified_memory else "on the graphics card"
            parts.append(f"{primary.name or 'a graphics chip'} with "
                         f"{fmt_bytes(primary.vram_total_bytes)} of memory {where}")
        elif primary is not None:
            parts.append(primary.name or "a graphics chip of unknown size")
    else:
        parts.append("no graphics card ForgeLoop could detect")
    if hw.memory.total_bytes:
        parts.append(f"{fmt_bytes(hw.memory.total_bytes)} of system memory")
    if hw.cpu.physical_cores:
        parts.append(f"{hw.cpu.physical_cores} processor cores")
    if not parts:
        return "ForgeLoop learned very little about this machine."
    return "This machine has " + ", ".join(parts) + "."


def _h_search_models(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Hub hits, trust-ranked, each with a ROUGH fit verdict. See :func:`rough_fit` for the caveat."""
    from forgeloop.fleet import hub as hub_mod
    from forgeloop.fleet.hub import HubError

    if deps.offline():
        raise ToolError(
            "offline",
            "ForgeLoop is in offline mode, so it cannot search the model hub",
            hint="ask the user to unset FORGELOOP_OFFLINE (or HF_HUB_OFFLINE), or work with a "
                 "model that is already on this machine",
        )
    query = args["query"]
    limit = int(args["limit"])
    try:
        hits = deps.hub_client().search_models(query, limit=limit)
    except HubError as exc:
        raise ToolError("hub_error", str(exc),
                        hint="try a shorter or differently-spelled query") from exc
    except FleetError as exc:
        raise ToolError("fleet_error", str(exc), hint="try a different query") from exc

    hw = deps.hardware()
    results: List[Dict[str, Any]] = []
    for hit in hub_mod.rank_repos(hits, query):
        score = hub_mod.score_repo(hit, query)
        info = hit if isinstance(hit, dict) else {}
        results.append({
            "reference": score.repo_id,
            "published_by": tier_words(score.tier),
            "tier": score.tier,
            "trust_score": round(float(score.score), 3),
            "downloads": int(info.get("downloads") or 0),
            "likes": int(info.get("likes") or 0),
            "gated": bool(info.get("gated")),
            "fit": rough_fit(score.repo_id, hw),
        })
    return {
        "query": query,
        "count": len(results),
        "results": results,
        "caveat": "the fit verdicts are guessed from the parameter count in each repository's "
                  f"NAME at {SEARCH_FIT_QUANT}, not from a file listing — call inspect_model for a "
                  "real answer",
    }


def tier_words(tier: str) -> str:
    """The trust tier :mod:`forgeloop.fleet.hub` assigns, in words a beginner can act on.

    Public because ``forgeloop fleet search`` prints the same phrases in its own table. It held its
    own byte-identical copy of this mapping until the two were unified here; a publisher phrase that
    means one thing to the assistant and another to the CLI is a support ticket, not a style
    choice."""
    return {
        "official": "the original authors",
        "known_quantizer": "a publisher ForgeLoop recognises",
        "community": "the community",
    }.get(str(tier), str(tier))


def rough_fit(reference: str, hardware: HardwareProfile) -> Dict[str, Any]:
    """A fit verdict for a repository we have only the NAME of. A guess, and it says so.

    Two layers of estimation stack here and both are labelled in the payload: the parameter count is
    parsed out of a marketing string (:func:`forgeloop.fleet.inspect.profile_from_name`), and the
    byte figure is that count times a bits-per-weight constant, which
    :func:`forgeloop.fleet.quant.bytes_for` documents as a LOWER bound. Neither is a file listing,
    so the verdict is deliberately coarse — three buckets and an "unknown" — and never claims a
    margin. ``inspect_model`` is what reads real sizes.

    This is also the guess ``forgeloop fleet search`` shows, and it is now literally the same code:
    :func:`forgeloop.fleet.cli._cmd_search` calls this function. It did not always — the CLI carried
    a private twin, ``_guess_fit``, and by the time the two were unified they had already drifted
    (the twin said "cannot tell from the name" where this says "from the name alone", and it
    reported a non-zero ``params_total`` alongside an ``unknown`` verdict where this reports zero).
    Two components estimating the same thing independently will always end up disagreeing about
    something small, and the user cannot tell which one is lying. One owner, one answer."""
    from forgeloop.fleet import feasibility as feas
    from forgeloop.fleet.inspect import profile_from_name
    from forgeloop.fleet.quant import bytes_for

    profile = profile_from_name(str(reference))
    params = int(profile.params_total)
    unknown = {
        "verdict": "unknown", "basis": "estimated-from-name", "estimated_bytes": 0,
        "params_total": params if params > 0 else 0, "assumed_format": SEARCH_FIT_QUANT,
        "words": "ForgeLoop cannot tell from the name alone",
    }
    if params <= 0:
        return unknown
    try:
        need = int(bytes_for(params, SEARCH_FIT_QUANT))
    except Exception:  # noqa: BLE001 - an unknown format tag must not break a search listing
        return unknown
    if need <= 0:
        return unknown
    card = int(feas.usable_vram_bytes(hardware))
    ram = int(feas.usable_ram_bytes(hardware))
    if card > 0 and need <= card:
        verdict, words = "fits_on_gpu", "probably, on the graphics card — the fast case"
    elif ram > 0 and need <= ram:
        verdict, words = "fits_in_ram", "probably, but on the processor — slower"
    else:
        verdict, words = "too_big", "probably not — it looks too big for this machine"
    return {"verdict": verdict, "basis": "estimated-from-name", "estimated_bytes": need,
            "params_total": params, "assumed_format": SEARCH_FIT_QUANT, "words": words}


def _h_inspect_model(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Which versions of a model exist, how big each is, and which of them fit here.

    The fit verdicts are the PLANNER's, read off the candidates it produced, not a second
    calculation — so a version the planner never generated a candidate for is reported
    ``evaluated: false`` rather than given a made-up answer. That is the same rule
    ``forgeloop fleet model`` follows, for the same reason: two components that estimate the same
    thing independently will eventually disagree, and the user cannot tell which one is lying."""
    from forgeloop.fleet.candidates import weights_bytes_for_quant
    from forgeloop.fleet.quant import parse_quant

    the_plan = _plan_for(args["reference"], deps, profile="balanced", context=None)

    verdicts: Dict[str, Any] = {}
    chosen_quant = ""
    ordered = ([the_plan.chosen] if the_plan.chosen else []) + list(the_plan.alternatives) \
        + list(the_plan.rejected)
    for cand in ordered:
        tag = (parse_quant(cand.config.model_path) or "").upper()
        if not tag:
            continue
        if the_plan.chosen is cand:
            chosen_quant = tag
        verdicts.setdefault(tag, cand.feasibility)

    available: List[str] = []
    for mf in the_plan.model_files:
        tag = ((mf.quant or "") or (parse_quant(mf.filename) or "")).upper()
        if tag and tag not in available:
            available.append(tag)
    for tag in verdicts:
        if tag not in available:
            available.append(tag)

    versions: List[Dict[str, Any]] = []
    for tag in available:
        size, from_listing = weights_bytes_for_quant(the_plan.model_files, the_plan.model, tag)
        verdict = verdicts.get(tag)
        versions.append({
            "format": tag,
            "download_bytes": int(size),
            "size_basis": "listing" if from_listing else "estimated",
            "files": sum(1 for mf in the_plan.model_files
                         if ((mf.quant or "") or (parse_quant(mf.filename) or "")).upper() == tag),
            "evaluated": verdict is not None,
            "fits": bool(verdict.feasible) if verdict is not None else None,
            "reason": verdict.reason if verdict is not None else "",
            "margin_bytes": int(verdict.margin_bytes) if verdict is not None else 0,
            "forgeloop_would_pick": tag == chosen_quant,
        })

    return {
        "reference": the_plan.reference,
        "display_name": the_plan.display_name,
        "resolved": bool(the_plan.ok),
        "model_facts_from": the_plan.model.source,
        "architecture": the_plan.model.architecture,
        "params_total": int(the_plan.model.params_total),
        "context_native": int(the_plan.model.context_native),
        "versions": versions,
        "notes": list(the_plan.notes),
        "error": the_plan.error,
        "next_step": the_plan.next_step,
    }


def _h_plan_model(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """The full plan as data, plus the plain-language rendering the CLI shows.

    Both are returned deliberately. The structured form is what the model should reason over; the
    ``summary`` is what it should read back to the person, because that text is written by
    :meth:`forgeloop.fleet.plan.Plan.summary` to contain no acronym and to label every estimated
    number as estimated — properties an assistant paraphrasing the numbers itself would lose."""
    the_plan = _plan_for(args["reference"], deps, profile=args["profile"],
                         context=args.get("context"))
    payload = dict(the_plan.to_dict())
    payload["summary"] = the_plan.summary()
    payload["profile"] = str(args["profile"])
    payload["would_download_bytes"] = int(the_plan.download_bytes)
    payload["runtime_installed"] = bool(the_plan.runtime.available)
    return payload


def _plan_for(reference: str, deps: Deps, *, profile: str,
              context: Optional[int]) -> Any:
    """Run the planner (or reuse an identical earlier run) and REMEMBER the result.

    :func:`forgeloop.fleet.plan.plan` is total by contract — a model that does not exist, a hub that
    404s and a machine too small are all Plans with ``ok=False`` — so there is nothing to catch here
    except a broken injected fake, which is a bug and is reported as one.

    **Why the plan is cached on :class:`SurfaceState`.** A consequential tool is planned twice: once
    to build the confirmation description, and once when the confirmed call re-invokes. Caching on
    the exact ``(reference, profile, context)`` triple means both halves read one object, so the
    surface cannot describe a 2 GB download and then perform a 20 GB one. Planning is deterministic
    given the same inputs, so this is a latency optimisation as much as a correctness one — but the
    correctness half is the reason it is keyed exactly rather than by reference alone.

    The one figure that deliberately does NOT come from the cached object is
    :attr:`~forgeloop.fleet.plan.Plan.download_bytes`, which is a property that re-checks the disk
    on every read. A download that completes between two calls therefore shows up immediately."""
    key = (str(reference), str(profile), int(context) if context else None)
    cached = deps.state.plan
    if cached is not None and deps.state.plan_key == key:
        return cached
    pref = UserPreference(
        profile=Profile(profile),
        context_target=int(context) if context else None,
        allow_download=not deps.offline(),
        allow_extreme=(profile == Profile.MAKE_IT_RUN.value),
    )
    try:
        the_plan = deps.make_plan(reference, pref=pref, offline=deps.offline())
    except FleetError as exc:  # an injected planner may still raise; do not lose the message
        raise ToolError("fleet_error", str(exc),
                        hint="try a different model reference") from exc
    if getattr(the_plan, "ok", False):
        deps.state.plan = the_plan
        deps.state.plan_key = key
        deps.state.reference = str(getattr(the_plan, "reference", reference))
    return the_plan


def _h_recommend_models(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Ranked recommendations for the work the user described.

    An empty list is a legitimate answer with a specific meaning — nothing in the catalog fits this
    machine at these use cases — and is returned as an empty list with a note rather than as an
    error, because it is not one. The model's correct next move is ``profile: make_it_run``, and the
    note says so."""
    use_cases: List[str] = list(args["use_cases"])
    top = int(args["top"])
    hw = deps.hardware()
    pref = UserPreference(
        profile=Profile.BALANCED,
        use_cases={name: 1.0 for name in use_cases},
        allow_download=not deps.offline(),
    )
    try:
        recs = deps.recommend_models(hw, pref, top)
    except FleetError as exc:
        raise ToolError("fleet_error", str(exc),
                        hint="try a single, simpler use case") from exc

    out: List[Dict[str, Any]] = []
    for rec in recs:
        row = dc_to_dict(rec) if is_dataclass(rec) else _json_safe(rec, "recommendation")
        if isinstance(row, dict):
            row["download_bytes"] = int(
                getattr(getattr(rec, "estimate", None), "weights_bytes", 0) or 0)
        out.append(row)
    return {
        "use_cases": use_cases,
        "count": len(out),
        "recommendations": out,
        "caveat": "capability scores are ForgeLoop's priors from its model catalog, not "
                  "measurements taken on this machine; speeds are the planner's arithmetic",
        "note": "" if out else "nothing in the catalog fits this machine at these use cases — "
                               "plan a specific model with profile 'make_it_run' to see the "
                               "smallest thing that would start",
    }


def _h_check_runtime(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Is the llama.cpp server present, and which build would ForgeLoop install if it is not?

    Two independent facts with two different provenances, and the payload keeps them apart:

    * ``installed`` comes from the adapter probing this machine — it found a binary and it reported
      a version, or it did not. Never raises for "not installed"; that is a verdict, not an error.
    * ``backend`` is what would be CHOSEN, which is a prediction. When the runtime installer phase
      is present it answers, and ``backend_basis`` says ``installer``. When it is not, the answer
      falls back to the accelerator the hardware detector already named for the primary graphics
      device, and ``backend_basis`` says ``detected-hardware`` — a weaker claim, honestly labelled,
      rather than a confident guess."""
    profile = None
    try:
        profile = deps.get_adapter(DEFAULT_RUNTIME).detect()
    except FleetError:
        profile = None
    except Exception as exc:  # noqa: BLE001 - a broken adapter is a fact to report, not a crash
        raise ToolError("fleet_error", f"could not probe the local runtime: {exc}",
                        hint="report this; ForgeLoop can still plan without a runtime installed"
                        ) from exc

    hw = deps.hardware()
    backend, basis = _backend_choice(hw, deps)
    installer = deps.installer()
    return {
        "runtime": DEFAULT_RUNTIME,
        "installed": bool(getattr(profile, "available", False)),
        "version": str(getattr(profile, "version", "") or ""),
        "binary": str(getattr(profile, "binary", "") or ""),
        "compiled_backends": list(getattr(profile, "backends", []) or []),
        "features": sorted(str(f) for f in (getattr(profile, "features", None) or set())),
        "backend_that_would_be_chosen": backend,
        "backend_basis": basis,
        "can_install": installer is not None,
        "note": "" if installer is not None else
                "this build of ForgeLoop has no runtime installer, so install_runtime will refuse "
                "— the runtime has to be installed by hand",
    }


def _backend_choice(hw: HardwareProfile, deps: Deps) -> Tuple[str, str]:
    """``(backend, basis)`` — what would be installed, and how confident that is.

    See :func:`_h_check_runtime` for the two bases. The fallback reads ``GpuInfo.backend``, which
    the hardware detector documents as "the llama.cpp/vLLM backend that would drive it", so this is
    reading an existing judgement rather than making a new one."""
    planner = deps.install_planner()
    if planner is not None:
        try:
            decision = _call_supported(planner, hardware=hw)
        except Exception:  # noqa: BLE001 - a failing probe falls back, it does not break the tool
            decision = None
        name = _attr_or_key(decision, "backend")
        if isinstance(name, str) and name.strip():
            return name.strip().lower(), "installer"
    primary = hw.primary_gpu
    if primary is not None and (primary.backend or "").strip():
        return primary.backend.strip().lower(), "detected-hardware"
    return "cpu", "detected-hardware"


def _attr_or_key(obj: Any, name: str) -> Any:
    """``obj.name`` or ``obj["name"]``, whichever exists. ``None`` otherwise.

    The installer's return type belongs to a sibling phase; this reads it without asserting whether
    it chose a dataclass or a dict."""
    if obj is None:
        return None
    if isinstance(obj, _ABCMapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _h_install_runtime(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Install the llama.cpp server. CONSEQUENTIAL — only reachable after a human confirmation."""
    installer = deps.installer()
    if installer is None:
        raise ToolError(
            "runtime_unavailable",
            "this build of ForgeLoop cannot install the inference runtime itself",
            hint="tell the user they need to install a llama.cpp server build by hand, then call "
                 "check_runtime again",
        )
    hw = deps.hardware()
    backend, basis = _backend_choice(hw, deps)
    # ``confirm=True`` is safe here and nowhere else: this line is downstream of :func:`invoke`'s
    # gate, so reaching it means a human said yes out of band. The installer keeps its own consent
    # parameter as a second belt — a caller that imports it directly still has to opt in.
    #
    # ``backend`` is passed ONLY when the installer itself chose it (``basis == "installer"``), so
    # what the human was shown is what gets installed. When the name came from this module's own
    # reading of the hardware it is withheld, because overriding the installer's judgement with a
    # weaker guess would be exactly backwards. Either way the installer still gets its fallback
    # ladder: ``install_with_fallback`` moves an override to the top rather than discarding the rest.
    extra: Dict[str, Any] = {"backend": backend} if basis == "installer" else {}
    try:
        result = _call_supported(installer, hardware=hw, confirm=True, **extra)
    except FleetError as exc:
        raise ToolError("install_failed", str(exc),
                        hint="report the message to the user; a manual install of llama.cpp is "
                             "the fallback") from exc
    except Exception as exc:  # noqa: BLE001 - an installer crash is a fact, not a traceback
        raise ToolError("install_failed", f"the runtime installer failed: {exc}",
                        hint="report the message to the user; a manual install of llama.cpp is "
                             "the fallback") from exc

    payload = _normalize_foreign(result)
    payload.setdefault("backend", backend)
    payload.setdefault("runtime", DEFAULT_RUNTIME)

    # Re-probe rather than take the installer's word for it: "installed" has to mean *the adapter
    # can now find a runnable binary*, because that is the thing every later stage depends on, and
    # an installer can succeed at unpacking a build that will not start here.
    #
    # The probe's answer is kept in its own block rather than merged over the installer's fields.
    # The two are different observations by different code at different moments, and flattening
    # them let an empty probe blank out a path the installer had actually reported — the merge
    # destroyed the more informative of the two values.
    verification: Dict[str, Any] = {"probed": False, "installed": None, "version": "", "binary": "",
                                    "note": ""}
    try:
        profile = deps.get_adapter(DEFAULT_RUNTIME).detect()
        verification.update(
            probed=True,
            installed=bool(getattr(profile, "available", False)),
            version=str(getattr(profile, "version", "") or ""),
            binary=str(getattr(profile, "binary", "") or ""),
        )
    except Exception:  # noqa: BLE001 - the install may have worked even if the probe did not
        verification["note"] = ("the installer reported success but ForgeLoop could not re-probe "
                                "the runtime afterwards")
    payload["verification"] = verification
    payload["installed"] = (verification["installed"] if verification["probed"] else True)
    return payload


def _normalize_foreign(value: Any) -> Dict[str, Any]:
    """Turn a sibling phase's return value into plain data without asserting its type.

    **The one lenient boundary in this module.** Everywhere else, a value that is not already plain
    JSON data is a bug in a handler and :func:`_json_safe` refuses it so the test suite finds it.
    Here the type belongs to :mod:`forgeloop.fleet.install`, not to this module, and refusing it
    would mean reporting a *successful* install as an internal error because
    :class:`~forgeloop.fleet.install.InstallResult` happens to carry :class:`~pathlib.Path` fields.
    Failing the user's install report over a serialization detail of somebody else's record is the
    wrong trade, so this one function coerces instead: paths and other unknown leaves become
    strings, sets become sorted lists, enums become their values.

    Honest limitation: a stringified object is information a model can read back to a person but
    cannot reason over. That is the price of not coupling this module to a type it does not own."""
    if value is None:
        return {}
    if isinstance(value, bool):
        return {"ok": value}
    coerced = _coerce_plain(value)
    if isinstance(coerced, dict):
        return coerced
    return {"result": coerced}


def _coerce_plain(value: Any) -> Any:
    """Best-effort conversion of anything into JSON-safe data. Used ONLY on foreign records."""
    from enum import Enum

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if not (math.isnan(value) or math.isinf(value)) else None
    if isinstance(value, Enum):
        return _coerce_plain(value.value)
    if isinstance(value, _ABCMapping):
        return {str(k): _coerce_plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_coerce_plain(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _coerce_plain(getattr(value, f.name)) for f in _dc_fields(value)}
    return str(value)


def _p_install_runtime(args: Dict[str, Any], deps: Deps) -> Tuple[str, Dict[str, Any]]:
    """What ``install_runtime`` would do, named concretely enough for a person to say no to.

    Refuses here rather than at the gate when there is no installer at all. Asking a human to
    approve an action that is then going to refuse is the worst of both: it spends their attention
    and teaches them that ForgeLoop's confirmations do not mean anything. :func:`invoke` turns this
    :class:`ToolError` into the same structured refusal the handler would have produced."""
    installer = deps.installer()
    if installer is None:
        raise ToolError(
            "runtime_unavailable",
            "this build of ForgeLoop cannot install the inference runtime itself",
            hint="tell the user they need to install a llama.cpp server build by hand, then call "
                 "check_runtime again",
        )
    hw = deps.hardware()
    backend, basis = _backend_choice(hw, deps)
    where = str(deps.root() / "runtime")
    details: Dict[str, Any] = {"backend": backend, "backend_basis": basis, "destination": where,
                               "installer_available": True, "download_bytes": None,
                               "size_basis": "unknown"}

    # Enrich with the installer's own pre-flight when it has one. It makes a single metadata
    # request and downloads nothing, so it is legal inside a previewer — but its failure (offline,
    # rate limit, a mirror that 500s) must never block the question, because the backend and the
    # destination are already enough for a person to say no to.
    resolver = deps.install_resolver()
    plan = None
    if resolver is not None:
        try:
            plan = _call_supported(resolver, hardware=hw)
        except Exception:  # noqa: BLE001 - a prompt that could not be enriched is still a prompt
            plan = None
    if plan is not None:
        size = _attr_or_key(plan, "download_bytes")
        if isinstance(size, int):
            details["download_bytes"] = size
            details["size_basis"] = "the release metadata GitHub publishes"
        target = _attr_or_key(plan, "install_dir")
        if target:
            details["destination"] = str(target)
        summary = getattr(plan, "summary", None)
        if callable(summary):
            try:
                return str(summary()), details
            except Exception:  # noqa: BLE001
                pass

    text = (
        f"Install the llama.cpp inference server ({backend} build) into {details['destination']}.\n"
        f"This downloads a program from the internet and puts it on this machine. It does not "
        f"change anything else: no system directories, no PATH, no drivers. "
        f"Removing {details['destination']} undoes it completely."
    )
    if isinstance(details["download_bytes"], int) and details["download_bytes"] > 0:
        text += f"\nIt would download about {fmt_bytes(details['download_bytes'])}."
    if basis != "installer":
        text += (f"\nThe {backend} build is ForgeLoop's reading of the detected hardware, not the "
                 f"installer's own choice.")
    return text, details


def _h_download_model(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Fetch the weights for a reference. CONSEQUENTIAL — gigabytes, only after a human yes.

    Delegates to :func:`forgeloop.fleet.session.ensure_model`, which is the same function the
    launcher uses. That is the point: it checks the path as given, then the Hugging Face cache, then
    the fleet's own model directory, and only then downloads — so confirming a download that turns
    out to be already present costs nothing and reports ``already_present``. Going around it with a
    direct fetch would re-download what ``huggingface-cli`` already has."""
    the_plan = _plan_for(args["reference"], deps, profile="balanced", context=None)
    if not the_plan.ok or the_plan.config is None:
        raise ToolError("plan_failed", the_plan.error or "ForgeLoop could not plan this model",
                        hint=the_plan.next_step or "try another model reference")
    if deps.offline():
        raise ToolError("offline", "ForgeLoop is in offline mode, so it cannot download anything",
                        hint="ask the user to unset FORGELOOP_OFFLINE, or pick a model already on "
                             "this machine")

    expected = int(the_plan.download_bytes)
    try:
        config = deps.fetch_model(the_plan.config, the_plan, offline=False, allow_download=True)
    except FleetError as exc:
        raise ToolError("download_failed", str(exc),
                        hint="report the message to the user; disk space and a gated repository "
                             "are the two usual causes") from exc
    path = str(getattr(config, "model_path", "") or "")
    return {
        "reference": the_plan.reference,
        "display_name": the_plan.display_name,
        "path": path,
        "already_present": expected == 0,
        "bytes_expected": expected,
        "bytes_note": "the size the hub listing reported for the files that were missing; a "
                      "partial listing makes it a lower bound",
    }


def _p_download_model(args: Dict[str, Any], deps: Deps) -> Tuple[str, Dict[str, Any]]:
    """The download's real cost, computed from a plan — the number the human is agreeing to."""
    the_plan = _plan_for(args["reference"], deps, profile="balanced", context=None)
    name = getattr(the_plan, "display_name", "") or args["reference"]
    if not getattr(the_plan, "ok", False):
        # Same rule as :func:`_p_start_model`: an action that cannot happen is not put to a person
        # as a question. See that function for why a meaningless prompt is worse than no prompt.
        raise ToolError(
            "preview_failed",
            f"ForgeLoop could not work out what to download for {args['reference']}: "
            f"{the_plan.error}",
            hint=str(getattr(the_plan, "next_step", "") or
                     "tell the user what went wrong and offer a different model"),
            reference=str(args["reference"]))
    total = int(the_plan.download_bytes)
    dest = str(deps.root() / "models")
    if total <= 0:
        text = (f"Fetch {name}. ForgeLoop believes the files are already on this machine, so this "
                f"should download nothing — but it will download whatever turns out to be missing.")
    else:
        text = (f"Download about {fmt_bytes(total)} of model files for {name} over this machine's "
                f"internet connection, into {dest}.\n"
                f"That is {fmt_bytes(total)} of the user's data allowance and "
                f"{fmt_bytes(total)} of disk space. It cannot be undone except by deleting the "
                f"files.")
    return text, {"reference": args["reference"], "display_name": name,
                  "bytes": total, "destination": dest,
                  "size_basis": "hub listing (a lower bound if the listing is partial)"}


def _h_start_model(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Launch the server. CONSEQUENTIAL — holds the machine's hardware until it is stopped.

    Refuses while a session this surface started is still alive. That is containment, not tidiness:
    a second server on one graphics card is a second full set of weights, and the usual outcome is
    that one of them fails to allocate. The model's correct move is ``stop_model`` first, and the
    refusal says so."""
    existing = deps.state.session
    if existing is not None and _session_alive(existing):
        raise ToolError(
            "already_running",
            f"a model is already running here ({getattr(existing, 'model_name', 'unknown')})",
            hint="call stop_model first — a second server would try to hold a second full copy of "
                 "the weights and would probably fail to start",
        )
    the_plan = _plan_for(args["reference"], deps, profile="balanced", context=None)
    if not the_plan.ok:
        raise ToolError("plan_failed", the_plan.error or "ForgeLoop could not plan this model",
                        hint=the_plan.next_step or "try another model reference")
    try:
        session = deps.start_session(the_plan, offline=deps.offline(), allow_download=True)
    except FleetError as exc:
        raise ToolError("launch_failed", str(exc),
                        hint="report the message to the user; check_runtime will say whether the "
                             "server program is even installed") from exc
    deps.state.session = session

    payload: Dict[str, Any] = {
        "running": True,
        "model": str(getattr(session, "model_name", "") or ""),
        "endpoint": str(getattr(session, "openai_base_url", "") or ""),
        "attempts": int(getattr(session, "attempts", 1) or 1),
        "notes": [str(n) for n in (getattr(session, "notes", None) or [])],
        "adjustments": [str(n) for n in (getattr(session, "recovery_log", None) or [])],
    }
    try:
        payload["status"] = _json_safe(session.status().to_dict(), "status")
    except Exception:  # noqa: BLE001 - a status probe must never take down a live server
        payload["status"] = None
    return payload


def _session_alive(session: Any) -> bool:
    """Is that session still running? Never raises — an unanswerable probe means "assume gone"."""
    try:
        return bool(getattr(session, "handle").alive)
    except Exception:  # noqa: BLE001
        return False


def _p_start_model(args: Dict[str, Any], deps: Deps) -> Tuple[str, Dict[str, Any]]:
    """Where it would listen, how much memory it would take, and what it would download first."""
    the_plan = _plan_for(args["reference"], deps, profile="balanced", context=None)
    name = getattr(the_plan, "display_name", "") or args["reference"]
    if not getattr(the_plan, "ok", False):
        # A failed plan means this action CANNOT happen, so nobody is asked whether it should. This
        # used to return the failure as the confirmation DESCRIPTION, which put "ForgeLoop could not
        # work out how to run X" in front of a person and then asked them to approve it — a prompt
        # that means nothing, answered yes, followed by the error anyway. Prompts that do not matter
        # are how a user learns to stop reading the ones that do. :func:`invoke` turns this into a
        # ``preview_failed`` result the assistant can act on, and no human is interrupted.
        raise ToolError(
            "preview_failed",
            f"ForgeLoop could not work out how to run {args['reference']}: {the_plan.error}",
            hint=str(getattr(the_plan, "next_step", "") or
                     "tell the user what went wrong and offer a different model"),
            reference=str(args["reference"]))
    cfg = the_plan.config
    est = the_plan.estimate
    download = int(the_plan.download_bytes)
    lines = [
        f"Start {name} as a local server on this machine.",
        f"It will listen on http://{cfg.host}:{cfg.port} and keep running until it is stopped.",
    ]
    if est.vram_bytes:
        lines.append(f"It will hold about {fmt_bytes(est.vram_bytes)} of graphics-card memory "
                     f"(estimated).")
    if est.ram_bytes:
        lines.append(f"It will hold about {fmt_bytes(est.ram_bytes)} of system memory (estimated).")
    if download > 0:
        lines.append(f"It will first download about {fmt_bytes(download)} of model files.")
    return "\n".join(lines), {
        "reference": args["reference"], "display_name": name,
        "host": cfg.host, "port": int(cfg.port),
        "vram_bytes": int(est.vram_bytes), "ram_bytes": int(est.ram_bytes),
        "download_bytes": download, "context": int(cfg.context),
        "memory_basis": "estimated",
    }


def _h_stop_model(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Stop the server THIS surface started. Takes no arguments, and that is the security property.

    Classified :data:`READ_ONLY`, which deserves the explanation. It is not read-only in the literal
    sense — it terminates a process. It is read-only in the sense the ``consequence`` field actually
    measures, which is *what does the user pay*: stopping costs no disk, no bandwidth and no new
    system state, it releases resources rather than taking them, and it is undone by calling
    ``start_model`` again. The reason that reasoning is safe here and would not be for a general
    "kill a process" tool is that this one cannot be pointed anywhere: it stops
    :attr:`SurfaceState.session` and there is no argument, no process id and no name. A model that
    wants to stop something ForgeLoop did not start has no tool for it.

    Gating it would also be actively worse: an assistant that needs a human's permission before
    releasing a GPU it just took is an assistant that cannot clean up after itself."""
    session = deps.state.session
    if session is None:
        return {"stopped": False, "reason": "ForgeLoop has not started a model in this session"}
    name = str(getattr(session, "model_name", "") or "")
    try:
        session.stop()
    except Exception as exc:  # noqa: BLE001 - Session.stop is documented never to raise; be sure
        deps.state.session = None
        return {"stopped": False, "model": name,
                "reason": f"ForgeLoop asked it to stop but the attempt failed: {exc}"}
    deps.state.session = None
    return {"stopped": True, "model": name}


def _h_write_config(args: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Write ``models.fleet.yaml`` so ForgeLoop's agent roles use the model. CONSEQUENTIAL.

    Takes no model argument on purpose. The config describes what this conversation actually
    arrived at — the running session if there is one, otherwise the last successful plan — so the
    file cannot end up naming a model the user never agreed to and never saw a plan for. If neither
    exists the tool refuses and names the two tools that would fix it."""
    path = Path(args["path"])
    settings = _config_settings(deps)
    text = render_fleet_config(**settings)
    existed = path.exists()
    try:
        deps.save_text(path, text)
    except OSError as exc:
        raise ToolError("write_failed", f"could not write {path}: {exc}",
                        hint="check that the directory exists and is writable",
                        argument="path") from exc
    return {
        "path": str(path),
        "overwrote_existing": bool(existed),
        "bytes_written": len(text.encode("utf-8")),
        "model": settings["reference"],
        "profile": settings["profile"],
        "context": settings["context"],
        "base_url": settings["base_url"] or "",
        "next_step": f"run `forgeloop run <task.yaml> --models {path.name}` to use it",
    }


def _config_settings(deps: Deps) -> Dict[str, Any]:
    """The four values the config needs, taken from the running session or the last plan.

    Refuses rather than inventing defaults. A ``models.fleet.yaml`` pointing at a model nobody chose
    is worse than no file: it looks like a decision was made."""
    session = deps.state.session
    the_plan = deps.state.plan
    if session is not None:
        the_plan = getattr(session, "plan", the_plan)
    if the_plan is None:
        raise ToolError(
            "no_model_chosen",
            "ForgeLoop has not settled on a model yet, so there is nothing to write",
            hint="call plan_model (or start_model) first, so the file describes a model the user "
                 "has actually seen",
        )
    cfg = getattr(the_plan, "config", None)
    pref = getattr(the_plan, "pref", None)
    profile = getattr(getattr(pref, "profile", None), "value", Profile.BALANCED.value)
    base_url = ""
    if session is not None and _session_alive(session):
        base_url = str(getattr(session, "openai_base_url", "") or "")
    return {
        "reference": str(getattr(the_plan, "reference", "") or deps.state.reference),
        "display_name": str(getattr(the_plan, "display_name", "") or ""),
        "profile": str(profile),
        "context": int(getattr(cfg, "context", 0) or 0),
        "base_url": base_url,
    }


def _p_write_config(args: Dict[str, Any], deps: Deps) -> Tuple[str, Dict[str, Any]]:
    """The exact path and the exact contents, so the human can say no to a specific file."""
    path = Path(args["path"])
    try:
        settings = _config_settings(deps)
    except ToolError as exc:
        return (f"ForgeLoop cannot write a config yet: {exc.message}", {"ok": False})
    verb = "Overwrite" if path.exists() else "Create"
    text = (
        f"{verb} the file {path}.\n"
        f"It will tell ForgeLoop's agent roles to use {settings['display_name'] or settings['reference']} "
        f"running on this machine"
        + (f", at {settings['base_url']}" if settings["base_url"] else "")
        + ".\nNothing else on the machine is touched."
    )
    if path.exists():
        text += "\nThe file that is there now will be replaced."
    return text, {"path": str(path), "exists": path.exists(),
                  "reference": settings["reference"], "profile": settings["profile"],
                  "context": settings["context"], "base_url": settings["base_url"]}


def render_fleet_config(*, reference: str, profile: str = "balanced", context: int = 0,
                        base_url: str = "", display_name: str = "") -> str:
    """The text of a ``models.fleet.yaml``, generated deterministically.

    Written by hand rather than by ``yaml.safe_dump`` for two reasons. The first is the repo rule:
    ``forgeloop/fleet`` is pure stdlib, and ``pyyaml`` is a dependency this package does not take.
    The second is that the value of this file is its comments — a generated mapping with no
    explanation is a file the user cannot edit with any confidence, and the point of writing it at
    all is that the user takes it over afterwards.

    Every value that comes from outside is quoted and stripped of newlines, so a reference cannot
    inject YAML structure. That matters here specifically: the reference is a string a language
    model chose, and this is the one place in this module where such a string is written into a file
    that ForgeLoop will later parse and act on."""
    ref = _yaml_scalar(reference)
    prof = _yaml_scalar(profile or "balanced")
    ctx = int(context) if context and int(context) > 0 else 0
    name = str(display_name or reference).replace("\n", " ").strip()
    roles = ("coder", "planner", "reviewer", "debugger")

    lines: List[str] = [
        "# Written by ForgeLoop's setup assistant.",
        "#",
        f"# Every agent role below runs on {name}, served locally on this machine.",
        "# `provider: fleet` means: work out how to run this model here, then serve it.",
        "#",
        "# Use it with:   forgeloop run <task.yaml> --models configs/models.fleet.yaml",
        "#",
        "# ONE SERVER, NOT FOUR. All the roles point at the same model on purpose: ForgeLoop starts",
        "# one server and shares it across every role that resolves to the same (model, profile,",
        "# context). Two large models on one graphics card means one of them fails to load.",
        "#",
        "# Edit this file freely — `forgeloop fleet plan <model>` will tell you whether a change",
        "# still fits before you run anything.",
        "",
        "models:",
        "",
        "  local_worker:",
        "    provider: fleet",
        f"    model: {ref}",
        f"    profile: {prof}",
    ]
    if ctx:
        lines.append(f"    context: {ctx}")
    lines.append("    autostart: true")
    if base_url:
        lines += [
            "",
            "    # A server was already running when this file was written. With base_url set,",
            "    # ForgeLoop connects to it instead of launching a second one. Comment it out to",
            "    # have ForgeLoop start the server itself.",
            f"    base_url: {_yaml_scalar(base_url)}",
        ]
    lines.append("")
    for role in roles:
        lines += [
            f"  {role}:",
            "    provider: fleet",
            f"    model: {ref}",
            f"    profile: {prof}",
        ]
        if ctx:
            lines.append(f"    context: {ctx}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _yaml_scalar(value: str) -> str:
    """A double-quoted YAML scalar. Newlines and quotes cannot escape it.

    The escaping is minimal and complete for the double-quoted YAML style: backslash and the double
    quote are escaped, and every kind of line break becomes a space, so a value can never terminate
    its own scalar or open a new mapping key. Control characters are dropped rather than escaped —
    they have no business in a repository id or a URL, and dropping is easier to reason about than
    ``\\x`` escapes."""
    text = str(value)
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = "".join(ch for ch in text if ch >= " " or ch == "\t")
    text = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text.strip()}"'


# =============================================================================================
# The registry
# =============================================================================================
_P_REFERENCE = Param(
    name="reference", json_type="string", required=True, check=_v_reference,
    description="The model, as a Hugging Face repository id ('Qwen/Qwen3-8B-GGUF'), a "
                "huggingface.co URL, a repository with a pinned format ('owner/repo:Q4_K_M'), or "
                "the path of a .gguf file already on this machine.",
)
_P_CONFIRM = Param(
    name="confirm", json_type="boolean", default=False,
    description="Ignored. This action needs a human to agree to it, and ForgeLoop asks them "
                "directly — the value you send here has no effect. Call the tool without it; if a "
                "confirmation is needed you will be told what the person was asked.",
)


def _tools() -> Tuple[Tool, ...]:
    """Build the registry. A function so the declarations read top-to-bottom next to their docs."""
    from forgeloop.fleet.catalog import USE_CASES  # a plain dict; importing it costs nothing

    use_case_names = tuple(sorted(USE_CASES))
    profile_names = tuple(p.value for p in Profile)

    return (
        Tool(
            name="scan_machine",
            consequence=READ_ONLY,
            description=(
                "Profile this computer: processor, memory, graphics card, disk — and how much of "
                "each ForgeLoop would actually let a model use. Call this first; every other "
                "answer depends on it. Reads only; changes nothing."
            ),
            params=(
                Param(name="refresh", json_type="boolean", default=False,
                      description="Re-detect instead of reusing the profile from earlier in this "
                                  "conversation. Only useful if the user has just changed "
                                  "hardware or closed something that was using the graphics card."),
            ),
            handler=_h_scan_machine,
        ),
        Tool(
            name="search_models",
            consequence=READ_ONLY,
            description=(
                "Search the Hugging Face hub for models, ranked by how trustworthy the publisher "
                "is (the original authors first). Each hit carries a ROUGH guess at whether it "
                "would run here, made from the repository's name — use inspect_model for a real "
                "answer. Reads only."
            ),
            params=(
                Param(name="query", json_type="string", required=True, check=_v_query,
                      description="What to search for — a model family and size works best, "
                                  "e.g. 'qwen3 8b' or 'llama 3 instruct'."),
                Param(name="limit", json_type="integer", default=DEFAULT_SEARCH_LIMIT,
                      minimum=1, maximum=MAX_SEARCH_LIMIT,
                      description=f"How many results to return (1-{MAX_SEARCH_LIMIT}). Ten is "
                                  f"plenty for a conversation."),
            ),
            handler=_h_search_models,
        ),
        Tool(
            name="inspect_model",
            consequence=READ_ONLY,
            description=(
                "Look inside one model reference: which versions (formats) it ships, how large "
                "each download is, and which of them fit on this machine. The sizes come from the "
                "real file listing and the fit verdicts come from the planner. Reads only; "
                "downloads nothing."
            ),
            params=(_P_REFERENCE,),
            handler=_h_inspect_model,
        ),
        Tool(
            name="plan_model",
            consequence=READ_ONLY,
            description=(
                "Work out exactly how one model would run here: which version, how much of it "
                "goes on the graphics card, how much memory it needs, how fast it is expected to "
                "be, and what would have to be downloaded first. Returns a plain-language summary "
                "alongside the numbers — read the summary to the user rather than paraphrasing "
                "the numbers. Downloads nothing and starts nothing."
            ),
            params=(
                _P_REFERENCE,
                Param(name="profile", json_type="string", default=Profile.BALANCED.value,
                      enum=profile_names, check=_v_profile,
                      description="What to optimize for. 'balanced' is the default; 'quality' "
                                  "prefers the best model that still runs; 'speed' prefers "
                                  "throughput; 'efficient' keeps the footprint small; "
                                  "'make_it_run' accepts a slow configuration rather than none."),
                Param(name="context", json_type="integer",
                      minimum=MIN_CONTEXT, maximum=MAX_CONTEXT,
                      description="How many tokens the model should keep in view. Omit it to let "
                                  "ForgeLoop choose; it will shrink the window rather than fail "
                                  "to start."),
            ),
            handler=_h_plan_model,
        ),
        Tool(
            name="recommend_models",
            consequence=READ_ONLY,
            description=(
                "Ask ForgeLoop what this machine should run for a given kind of work, ranked best "
                "first. Every recommendation is one that actually fits here. An empty list means "
                "nothing in the catalog fits, which is a real answer. Reads only."
            ),
            params=(
                Param(name="use_cases", json_type="array", item_type="string", required=True,
                      enum=use_case_names, check=_v_use_cases,
                      description="What the user wants the model for, one or more of the listed "
                                  "labels. Pick the ones they described; do not invent labels."),
                Param(name="top", json_type="integer", default=DEFAULT_TOP,
                      minimum=1, maximum=MAX_TOP,
                      description=f"How many recommendations to return (1-{MAX_TOP})."),
            ),
            handler=_h_recommend_models,
        ),
        Tool(
            name="check_runtime",
            consequence=READ_ONLY,
            description=(
                "Is the llama.cpp inference server installed on this machine, and if not, which "
                "build would ForgeLoop install? Nothing can be served until this says installed. "
                "Reads only."
            ),
            params=(),
            handler=_h_check_runtime,
        ),
        Tool(
            name="install_runtime",
            consequence=CHANGES_SYSTEM,
            description=(
                "Install the llama.cpp inference server for this machine's hardware, into "
                "ForgeLoop's own directory. CONSEQUENTIAL: this downloads and installs a program, "
                "so ForgeLoop will ask the user directly before it runs. Call check_runtime first "
                "and do not call this if it says the runtime is already installed."
            ),
            params=(_P_CONFIRM,),
            handler=_h_install_runtime,
            previewer=_p_install_runtime,
        ),
        Tool(
            name="download_model",
            consequence=SPENDS_NETWORK,
            description=(
                "Download a model's weight files onto this machine. CONSEQUENTIAL: this can be "
                "many gigabytes of the user's internet connection and disk, so ForgeLoop will ask "
                "them directly before it runs. Call plan_model first so the user knows the size. "
                "Files already on the machine are not fetched again."
            ),
            params=(_P_REFERENCE, _P_CONFIRM),
            handler=_h_download_model,
            previewer=_p_download_model,
        ),
        Tool(
            name="start_model",
            consequence=CHANGES_SYSTEM,
            description=(
                "Start the model as a local server and leave it running. CONSEQUENTIAL: it takes "
                "the graphics card until it is stopped, and downloads the weights first if they "
                "are not here, so ForgeLoop will ask the user directly. Only one model at a time — "
                "call stop_model before starting a different one."
            ),
            params=(_P_REFERENCE, _P_CONFIRM),
            handler=_h_start_model,
            previewer=_p_start_model,
        ),
        Tool(
            name="stop_model",
            consequence=READ_ONLY,
            description=(
                "Stop the model server ForgeLoop started in this conversation, freeing the "
                "graphics card. Safe to call at any time; if nothing is running it says so. It "
                "can only stop a server ForgeLoop itself started."
            ),
            params=(),
            handler=_h_stop_model,
        ),
        Tool(
            name="write_config",
            consequence=SPENDS_DISK,
            description=(
                "Write the ForgeLoop model config that points its agent roles at the local model "
                "chosen in this conversation. CONSEQUENTIAL: it creates or overwrites a file, so "
                "ForgeLoop will ask the user directly. Call plan_model or start_model first — "
                "this writes whatever was settled on, and refuses if nothing was."
            ),
            params=(
                Param(name="path", json_type="string", default="configs/models.fleet.yaml",
                      check=_v_config_path,
                      description="Where to write it, relative to the project directory. Use the "
                                  "default unless the user asked for another name. Paths outside "
                                  "the project are refused."),
                _P_CONFIRM,
            ),
            handler=_h_write_config,
            previewer=_p_write_config,
        ),
    )


#: The complete, closed set of actions a model may take. Adding one is a security decision — see the
#: module docstring — and ``tests/test_fleet_assistant_tools.py`` asserts on these exact names so
#: that adding one comes with a failing test attached.
TOOLS: Tuple[Tool, ...] = _tools()

_BY_NAME: Dict[str, Tool] = {t.name: t for t in TOOLS}


def _check_registry() -> None:
    """Invariants asserted at import time, because a broken registry is a broken security boundary.

    Cheap (eleven tools, a handful of comparisons) and worth paying on every import: a duplicate
    name would silently shadow a tool, a consequence outside :data:`CONSEQUENCES` would fall through
    the gate's equality test, and a consequential tool with no previewer would ask a human to
    approve a blank description."""
    seen: set[str] = set()
    for t in TOOLS:
        if t.name in seen:
            raise FleetError(f"assistant tools: duplicate tool name {t.name!r}")
        seen.add(t.name)
        if t.consequence not in CONSEQUENCES:
            raise FleetError(
                f"assistant tools: {t.name} has consequence {t.consequence!r}, which is not one of "
                f"{', '.join(CONSEQUENCES)}")
        if t.requires_confirmation and t.previewer is None:
            raise FleetError(
                f"assistant tools: {t.name} is consequential but has no previewer, so the human "
                f"would be asked to approve an empty description")
        if t.requires_confirmation and t.param(CONFIRM_ARG) is None:
            raise FleetError(
                f"assistant tools: {t.name} is consequential but does not declare {CONFIRM_ARG!r}")
        names = [p.name for p in t.params]
        if len(names) != len(set(names)):
            raise FleetError(f"assistant tools: {t.name} declares a parameter twice")


_check_registry()


def tool(name: str) -> Optional[Tool]:
    """The tool of that name, or ``None``. Exact match — no fuzzy resolution.

    Deliberately not forgiving. A model that calls ``download_models`` should be told that tool does
    not exist and shown the list, not quietly routed to ``download_model``: the whole value of a
    closed registry is that the set of things that can happen is the set of things written down."""
    return _BY_NAME.get(str(name))


def tool_names() -> List[str]:
    """Every tool name, in registry order."""
    return [t.name for t in TOOLS]


# =============================================================================================
# Schema rendering — one definition, two dialects
# =============================================================================================
def render_schemas(dialect: str = "openai") -> List[Dict[str, Any]]:
    """The tool list in a provider's own ``tools`` shape, rendered from :attr:`Tool.json_schema`.

    Two dialects, one source. The OpenAI/Mistral shape wraps each tool in
    ``{"type": "function", "function": {...}}`` with the arguments under ``parameters``; the
    Anthropic shape is flat with the arguments under ``input_schema``. Both are generated from the
    same :class:`Param` declarations, so a parameter added to a tool appears in both without anyone
    remembering to update a second list — which is the failure this function exists to make
    impossible, since a stale second list is a model being shown a tool it cannot successfully call.

    Raises :class:`~forgeloop.fleet.types.FleetError` for an unknown dialect. That is a programming
    error in the runner rather than anything a model did, so it is an exception and not a structured
    refusal."""
    key = str(dialect or "").strip().lower()
    if key in ("openai", "mistral"):
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.json_schema,
                },
            }
            for t in TOOLS
        ]
    if key == "anthropic":
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.json_schema,
            }
            for t in TOOLS
        ]
    raise FleetError(
        f"render_schemas: unknown dialect {dialect!r} (known: {', '.join(DIALECTS)})")


# =============================================================================================
# invoke — the single entry point, and the only place the gate can be crossed
# =============================================================================================
def invoke(name: str, arguments: Optional[Mapping[str, Any]] = None, *,
           deps: Optional[Deps] = None, confirmed: bool = False) -> Dict[str, Any]:
    """Run one tool call. Returns plain JSON-safe data; raises only :class:`ConfirmationRequired`.

    The order of operations is the security argument, so it is written out here rather than left to
    be inferred from the code:

    1. **Resolve the name** against the closed registry. An unknown name is a value, not an
       exception, and carries the list of real names so the model can correct itself.
    2. **Strip ``confirm`` out of the model's arguments.** Whatever it said is recorded and then
       discarded. This happens before validation, so from here on the model's opinion about consent
       does not exist as data.
    3. **Validate every argument** — unknown names refused, missing required refused, types checked
       without coercion, ranges checked, domain validators run (reference parsing, path containment,
       use-case membership). Defaults are filled in for anything absent.
    4. **Gate.** If the tool is consequential and ``confirmed`` is not True, compute the preview
       (read-only work only) and raise :class:`ConfirmationRequired` carrying it. The handler has
       not run and nothing has happened.
    5. **Run the handler** with the validated arguments and check its output is plain data.

    ``confirmed`` is a Python keyword argument on this function. There is no path from a JSON
    payload to it: the transport parses the model's arguments into the ``arguments`` mapping, and
    step 2 removes the only key in that mapping that has anything to do with consent. That is what
    makes "a model cannot download 20 GB because it decided to" a property of the code rather than a
    hope about its behaviour.

    ``deps=None`` builds a default :class:`Deps`, which is convenient for a one-shot call and wrong
    for a conversation — a fresh ``Deps`` has a fresh :class:`SurfaceState`, so the plan made by one
    call is invisible to the next. A runner should build one ``Deps`` per conversation and pass it
    every time."""
    d = deps if deps is not None else Deps()
    tool_name = str(name)
    the_tool = tool(tool_name)
    if the_tool is None:
        return {
            "tool": tool_name,
            "ok": False,
            "error": {
                "code": "unknown_tool",
                "message": f"there is no tool called {tool_name!r}",
                "hint": "use one of the tools you were given; ForgeLoop has no others",
                "available_tools": tool_names(),
            },
        }

    if arguments is not None and not isinstance(arguments, _ABCMapping):
        return _error_payload(tool_name, ToolError(
            "invalid_arguments",
            f"arguments must be an object, got {_type_word(arguments)}",
            hint="send the arguments as a JSON object"))
    raw = dict(arguments or {})

    # (2) The model's own confirm flag is recorded and then thrown away. See the module docstring.
    model_requested_confirm = bool(raw.pop(CONFIRM_ARG, False)) if CONFIRM_ARG in raw else False

    try:
        args = _validate_arguments(the_tool, raw, d)
    except ToolError as exc:
        return _error_payload(tool_name, exc)

    # (4) The gate. Nothing below this line has run yet.
    if the_tool.requires_confirmation and not bool(confirmed):
        try:
            description, details = the_tool.preview(args, d)
        except ToolError as exc:
            return _error_payload(tool_name, exc)
        except FleetError as exc:
            return _error_payload(tool_name, ToolError(
                "preview_failed", str(exc),
                hint="ForgeLoop could not work out what this action would cost, so it will not ask "
                     "the user to approve it"))
        raise ConfirmationRequired(
            tool_name, the_tool.consequence, description,
            arguments=args, details=details,
            model_requested_confirm=model_requested_confirm,
        )

    try:
        result = the_tool.handler(args, d)
        payload = _json_safe(result, f"{tool_name}.result")
    except ToolError as exc:
        return _error_payload(tool_name, exc)
    except FleetError as exc:
        return _error_payload(tool_name, ToolError(
            "fleet_error", str(exc),
            hint="tell the user what went wrong; the message is written for them"))
    except Exception as exc:  # noqa: BLE001 - a handler bug must not end the conversation
        return _error_payload(tool_name, ToolError(
            "internal", f"{tool_name} hit an unexpected {type(exc).__name__}: {exc}",
            hint="this is a bug in ForgeLoop rather than a problem with the request; tell the user "
                 "and move on"))

    return {"tool": tool_name, "ok": True, "consequence": the_tool.consequence, "result": payload}


def _validate_arguments(the_tool: Tool, raw: Dict[str, Any], deps: Deps) -> Dict[str, Any]:
    """Type-check, range-check, domain-check and default every argument. Raises :class:`ToolError`.

    Unknown arguments are refused rather than ignored, matching the ``additionalProperties: false``
    the model was shown. Ignoring them would hide a model that has confused two tools — the call
    would "work" while doing something other than what the model intended, which is the worst
    available outcome.

    One deliberate leniency: an explicit ``null`` for an OPTIONAL parameter is treated as "not
    provided" rather than as a type error. JSON has no way to spell "absent" inside an object a
    model is generating field by field, and every provider's function-calling implementation emits
    ``null`` for an omitted optional at some point. It is not a coercion — nothing is invented, the
    declared default is used — and a ``null`` for a REQUIRED parameter is still refused."""
    declared = {p.name: p for p in the_tool.params}
    unknown = [k for k in raw if k not in declared]
    if unknown:
        raise ToolError(
            "unknown_argument",
            f"{the_tool.name} does not take {', '.join(sorted(unknown))}",
            hint=f"{the_tool.name} takes: "
                 f"{', '.join(p.name for p in the_tool.params) or 'no arguments'}",
            argument=sorted(unknown)[0],
            accepted_arguments=[p.name for p in the_tool.params],
        )

    out: Dict[str, Any] = {}
    for param in the_tool.params:
        if param.name == CONFIRM_ARG:
            continue  # never reaches a handler; consent is a fact by then, not an argument
        given = param.name in raw and not (raw[param.name] is None and not param.required)
        if given:
            out[param.name] = param.validate(raw[param.name], deps)
            continue
        if param.required:
            raise ToolError(
                "missing_argument",
                f"{the_tool.name} needs {param.name}",
                hint=param.description,
                argument=param.name,
            )
        # A DEFAULT GOES THROUGH THE SAME VALIDATOR. This is not belt-and-braces; it was a real
        # hole. ``write_config``'s default is the relative string ``configs/models.fleet.yaml``,
        # and a default that skipped :func:`_v_config_path` reached the handler un-resolved, where
        # ``Path(...)`` interpreted it against the PROCESS's working directory rather than against
        # the project root the containment check is defined in terms of. The omitted argument was
        # therefore the one path that escaped. Defaults are normalized exactly like arguments now,
        # and a default that cannot pass its own validator is a bug the test suite will find.
        out[param.name] = None if param.default is None else param.validate(param.default, deps)
    return out


def _error_payload(tool_name: str, exc: ToolError) -> Dict[str, Any]:
    """The refusal envelope. Every failure the model can see has exactly this shape."""
    return {"tool": tool_name, "ok": False, "error": _json_safe(exc.payload(), "error")}
