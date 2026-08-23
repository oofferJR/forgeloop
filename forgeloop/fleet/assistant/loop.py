"""The setup conversation — the harness that walks a beginner to a running model server.

This is the piece that turns :mod:`forgeloop.fleet.assistant.backends` (something that produces
turns) and :mod:`forgeloop.fleet.assistant.tools` (a closed set of actions) into an actual guided
setup. :class:`Conversation` owns exactly one thing: the cycle *model speaks -> tools run -> results
go back -> model speaks again*, run until the assistant yields the turn back to the person.

**The model is an untrusted party and this module is written that way.** Nothing a backend emits is
executed, evaluated, imported, or used as a filesystem path. A tool name is a key looked up in the
closed registry by :func:`forgeloop.fleet.assistant.tools.invoke`, and an unknown one comes back as a
value the model can read; tool arguments are validated by that module before a handler sees them;
assistant text is scrubbed of terminal escape sequences and control characters before it reaches a
host that is probably going to print it into a terminal. There is no branch anywhere in this file
that turns model text into behaviour.

**Consent is a callback into the host, never a model decision.** When a consequential tool is
called, :func:`~forgeloop.fleet.assistant.tools.invoke` raises
:class:`~forgeloop.fleet.assistant.tools.ConfirmationRequired` carrying a plain-English description
of the exact cost. This loop hands that description to the host's ``confirm`` callback and re-invokes
with ``confirmed=True`` **only** if a real person answered yes. There is no code path from a model's
output to that keyword argument — the model's own ``confirm`` field is stripped by ``invoke`` before
validation, and this module never sets ``confirmed=True`` anywhere except immediately after a
``confirm`` callback returned the boolean ``True``. A ``confirm`` of ``None`` (no host attached)
therefore makes every consequential action structurally impossible, which is the correct default for
an unattended run.

A **declined** confirmation is not an error. It is fed back to the model as an ordinary tool result
saying the user said no, so the conversation continues gracefully — the assistant can suggest a
smaller model, or ask what the person would prefer, instead of the whole setup dying because someone
answered "not right now".

**Everything is bounded, and every bound produces a sentence rather than a hang.** Small models loop.
A 3B model asked to check the machine will call ``scan_machine`` eleven times in a row if nothing
stops it, and the thing that has to stop it is the harness, not luck. So there are four independent
bounds, all reset per user turn:

* ``max_turns`` — how many times the backend may be asked to speak inside one :meth:`Conversation.send`.
* ``max_tool_calls`` — how many tool calls may run inside one :meth:`Conversation.send`.
* ``repeat_limit`` — how many times one *identical* ``(tool, arguments)`` pair may actually execute.
  Past it the call is refused with a structured error the model can act on, and after
  :data:`MAX_REPEAT_REFUSALS` such refusals the turn stops.
* protocol-error counters — malformed JSON arguments (:data:`MAX_MALFORMED_CALLS`), names that are
  not tools (:data:`MAX_UNKNOWN_TOOLS`) and dead turns (:data:`MAX_EMPTY_REPLIES`). Each is fed back
  once as a structured error so a model *can* recover, and each is bounded so a model that cannot
  recover does not spin.

**Bounds surface as events and sentences, not as exceptions**, and that is deliberate. This module
follows the same rule :mod:`forgeloop.fleet.assistant.tools` states for refusals: an exception ends a
conversation, and a conversation that ends because a small model emitted a bad brace is a bad
conversation. Hitting a bound sets :attr:`Conversation.limit`, emits an :data:`EVENT_LIMIT` event and
pushes a plain-English message through ``on_message`` so the user is *told*. The next
:meth:`Conversation.send` still works.

**Progress is derived from tool results, never from what the model says.** :class:`Goal` is a small
state machine over the six things that actually have to be true — the machine has been looked at, the
runtime is installed, a model has been planned, its weights are on disk, a server is running, the
config is written — and every stage is reached only by observing the *envelope of a successful tool
call*. An assistant that says "your model is now running" without ever calling ``start_model``
advances nothing, and the loop appends ForgeLoop's own correction to that claim. This is the single
most important property in the file: a language model that reports success it did not achieve is the
characteristic failure of LLM-driven provisioning, and the only defence that works is refusing to
take its word for anything.

**Honest limits.**

* The success-claim detector (:func:`claims_success`) is a fixed list of English phrases matched
  against lowercased text. It will miss a model that invents new phrasing and it will occasionally
  fire on a model quoting a tool's own words. Its *consequence* is chosen to make both harmless: it
  only ever **appends** ForgeLoop's own checked statement of what is and is not true. It never
  suppresses, edits or hides the model's text, so a false positive costs one extra sentence and a
  false negative costs nothing that :meth:`Conversation.progress` does not already tell the host.
* :class:`Goal` records what the evidence shows and does not enforce ordering. ``plan_model``
  succeeding before ``scan_machine`` ran is possible (the planner detects hardware itself) and is
  recorded as such. The stage list is the order of expected progress, not a lock.
* Stages are facts about the *past*. ``server_running`` means a ``start_model`` call returned
  ``running: true``; it is revoked when ``stop_model`` reports a stop, but a server killed by the
  operating system, by a reboot or by another process is invisible here. A host that needs live
  truth should call the session's own health probe.
* The loop counts a backend turn as one call to the backend's
  :meth:`~forgeloop.fleet.assistant.backends.AssistantBackend.respond`. It does not know or care
  about tokens, streaming or latency, and it enforces no wall-clock budget:
  a backend that blocks forever inside ``respond`` blocks this loop forever. Timeouts belong to the
  transport, which is the only layer that can implement one honestly.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from forgeloop.fleet.assistant import tools as tools_mod
from forgeloop.fleet.assistant.backends import (
    AssistantBackend,
    AssistantBackendError,
    BackendReply,
    ToolCall,
)
from forgeloop.fleet.assistant.tools import ConfirmationRequired, Deps
from forgeloop.fleet.types import FleetError

__all__ = [
    "CONFIRM_CONTRACT_NOTE",
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_REPEAT_LIMIT",
    "EVENT_ASSISTANT",
    "EVENT_CONFIRMATION",
    "EVENT_GOAL",
    "EVENT_KINDS",
    "EVENT_LIMIT",
    "EVENT_NOTE",
    "EVENT_TOOL_CALL",
    "EVENT_TOOL_RESULT",
    "EVENT_USER",
    "MAX_EMPTY_REPLIES",
    "MAX_MALFORMED_CALLS",
    "MAX_REPEAT_REFUSALS",
    "MAX_TEXT_CHARS",
    "MAX_UNKNOWN_TOOLS",
    "STAGES",
    "STAGE_CONFIG_WRITTEN",
    "STAGE_LABELS",
    "STAGE_MACHINE_SCANNED",
    "STAGE_MODEL_CHOSEN",
    "STAGE_RUNTIME_PRESENT",
    "STAGE_SERVER_RUNNING",
    "STAGE_WEIGHTS_PRESENT",
    "SUCCESS_STAGE",
    "ConfirmRequest",
    "Conversation",
    "ConversationError",
    "Event",
    "Evidence",
    "Goal",
    "ToolSurface",
    "claims_success",
    "clean_model_text",
]


class ConversationError(FleetError):
    """A programming error in the *host*, not anything a model or a user did.

    Raised only for a caller that wired the loop up wrong — a ``tools`` argument that is neither a
    :class:`~forgeloop.fleet.assistant.tools.Deps` nor a tool surface, a non-positive bound. Model
    misbehaviour never raises; it produces a structured value or an :data:`EVENT_LIMIT` event."""


# =============================================================================================
# Bounds
#
# These are the harness's whole answer to "small models loop". They are module constants rather
# than magic numbers so a host can read them, print them, and know what it is agreeing to.
# =============================================================================================
#: Backend turns allowed inside one :meth:`Conversation.send`. A complete setup — scan, check the
#: runtime, install it, plan, download, start, write the config, report — is eight tool-bearing turns
#: plus the sentences between them, so 24 leaves generous room for a model that narrates, corrects
#: itself once or twice, or asks a clarifying question mid-turn. It is a ceiling on pathology, not a
#: budget anyone should be near.
DEFAULT_MAX_TURNS: int = 24

#: Tool calls allowed inside one :meth:`Conversation.send`. The same reasoning: the full journey is
#: eight calls, so twelve absorbs a retry after a refusal without absorbing a loop.
DEFAULT_MAX_TOOL_CALLS: int = 12

#: How many times one identical ``(tool, arguments)`` pair may actually EXECUTE inside one
#: :meth:`Conversation.send`. Three, not one, because repeating a call is sometimes correct — a
#: model that runs ``check_runtime``, installs, and runs ``check_runtime`` again is doing exactly the
#: right thing, and a limit of one would refuse the verification step that makes the install
#: trustworthy. Three is enough for "do it, fix it, confirm it" and short of a loop.
DEFAULT_REPEAT_LIMIT: int = 3

#: Repeat refusals tolerated inside one :meth:`Conversation.send` before the turn stops. A model that
#: has been told three times that it is asking the same question again is not going to stop on its
#: own, and continuing costs the user's patience and (on a metered backend) their money.
MAX_REPEAT_REFUSALS: int = 3

#: Tool calls with unparseable arguments tolerated inside one :meth:`Conversation.send`. Small models
#: emit broken JSON constantly — a trailing comma, a single quote, a stray prose sentence inside the
#: braces — and almost always fix it when shown the parse error, which is why the first few are fed
#: back rather than fatal.
MAX_MALFORMED_CALLS: int = 3

#: Calls naming a tool that does not exist, tolerated inside one :meth:`Conversation.send`.
#: :func:`forgeloop.fleet.assistant.tools.invoke` already answers each one with the real tool list,
#: so a model that keeps inventing names after three corrections is not reading the correction.
MAX_UNKNOWN_TOOLS: int = 3

#: Turns carrying neither text nor a tool call, tolerated inside one :meth:`Conversation.send`. A
#: dead turn is re-prompted once (see :data:`NUDGE_TEXT`) because it is usually a sampling accident.
MAX_EMPTY_REPLIES: int = 2

#: Characters of assistant text kept. A model that emits 200 KB in one turn is malfunctioning, and
#: the host is about to print this into a terminal. The cut is marked in the text so nobody debugs a
#: sentence that ForgeLoop truncated without saying so.
MAX_TEXT_CHARS: int = 8_000

#: Characters of a model's raw (unparseable) argument text echoed back to it in the error. Enough to
#: see the broken brace, short of pasting a runaway generation back into the context window.
MAX_ARGUMENT_ECHO_CHARS: int = 800

#: What the loop says to a backend that produced a dead turn. Phrased as the user, because that is
#: the only role a mid-turn nudge can honestly occupy: it is not the assistant (the assistant said
#: nothing) and it must not be ``system`` — every backend's ``prepare`` treats the presence of a
#: system message as "the caller supplied the prompt", so injecting one would silently delete the
#: assistant's entire system prompt for the rest of the conversation.
NUDGE_TEXT: str = ("That reply was empty. Please either say something to the user, or call one "
                   "tool.")

#: Printed by :class:`Conversation` when a ``confirm`` callback returns something that is not a
#: ``bool``. Exported so a surface can quote the contract back to whoever wrote the callback.
CONFIRM_CONTRACT_NOTE: str = (
    "the confirm callback must return True or False; ForgeLoop treated anything else as 'no', "
    "because guessing in the other direction spends the user's disk, bandwidth or hardware on an "
    "answer they never gave"
)


# =============================================================================================
# The goal state machine
#
# Six facts. Each becomes true only by observing a successful tool call, which is the entire point:
# an assistant cannot talk its way into a stage.
# =============================================================================================
#: ForgeLoop has profiled this computer. Everything downstream is sized against it.
STAGE_MACHINE_SCANNED: str = "machine_scanned"
#: A llama.cpp server binary exists and answered a version probe. Nothing can be served without it.
STAGE_RUNTIME_PRESENT: str = "runtime_present"
#: A model reference has been PLANNED successfully — a real configuration that fits this machine, not
#: a name somebody mentioned. Searching and recommending do not reach this stage; see :func:`observe`.
STAGE_MODEL_CHOSEN: str = "model_chosen"
#: The weight files are on this machine.
STAGE_WEIGHTS_PRESENT: str = "weights_present"
#: A local server is running and reported an endpoint. This is the thing the user came for.
STAGE_SERVER_RUNNING: str = "server_running"
#: ``models.fleet.yaml`` has been written, so ForgeLoop's own agent roles use the local model.
STAGE_CONFIG_WRITTEN: str = "config_written"

#: The stages in the order a setup is expected to pass through them. Order matters for
#: :attr:`Goal.next_stage` and :meth:`Goal.summary`; it is NOT enforced, because reality does not
#: always oblige (``plan_model`` profiles the machine itself, so a plan can succeed before anybody
#: called ``scan_machine``).
STAGES: Tuple[str, ...] = (
    STAGE_MACHINE_SCANNED,
    STAGE_RUNTIME_PRESENT,
    STAGE_MODEL_CHOSEN,
    STAGE_WEIGHTS_PRESENT,
    STAGE_SERVER_RUNNING,
    STAGE_CONFIG_WRITTEN,
)

#: One plain sentence per stage, written for somebody who does not know what a runtime is. These are
#: what a surface prints in a checklist and what the loop puts in its correction when an assistant
#: claims a finish it did not reach.
STAGE_LABELS: Dict[str, str] = {
    STAGE_MACHINE_SCANNED: "ForgeLoop has looked at this computer",
    STAGE_RUNTIME_PRESENT: "the program that runs models is installed",
    STAGE_MODEL_CHOSEN: "a model has been worked out that fits this computer",
    STAGE_WEIGHTS_PRESENT: "the model's files are on this computer",
    STAGE_SERVER_RUNNING: "the model is running as a local server",
    STAGE_CONFIG_WRITTEN: "ForgeLoop's own settings point at it",
}

#: The stage that must be reached before the assistant is allowed to tell the user the setup is
#: done. Deliberately :data:`STAGE_SERVER_RUNNING` rather than the last stage: the user asked for a
#: running local model, and writing ``models.fleet.yaml`` is a convenience on top of that. A person
#: who stops after the server starts has got what they came for.
SUCCESS_STAGE: str = STAGE_SERVER_RUNNING


@dataclass(frozen=True)
class Evidence:
    """Why one stage is considered reached — the tool that proved it and what it said.

    Kept as a record rather than a boolean because "the server is running" and "the server is
    running *because ``start_model`` returned an endpoint at turn 6*" are different amounts of help
    when a setup has gone wrong, and the second one is the one that makes a transcript worth
    keeping."""

    stage: str
    tool: str
    detail: str = ""
    turn: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, for a ``--json`` surface and for the transcript."""
        return {"stage": self.stage, "tool": self.tool, "detail": self.detail, "turn": self.turn}


@dataclass
class Goal:
    """What has actually been achieved, derived only from tool results.

    The whole class exists to be the thing that disagrees with the model. Every mutation goes
    through :meth:`observe`, which takes the exact envelope
    :func:`forgeloop.fleet.assistant.tools.invoke` returned and reads facts out of it; there is no
    method that takes a stage name and marks it done, and there is deliberately no way for
    assistant text to reach this object at all.

    :attr:`history` keeps every observation ever made, including ones that re-confirm a stage and
    ones that revoke it, because a setup that ended with no server running is debugged by seeing
    that the server started at turn 6 and was stopped at turn 9 — a snapshot of the final state
    hides exactly that."""

    #: Stage -> the evidence that reached it. Insertion-ordered, so iteration follows the order
    #: things actually happened rather than :data:`STAGES` order.
    reached: Dict[str, Evidence] = field(default_factory=dict)
    #: Every observation, in order, including revocations. Appended to and never rewritten.
    history: List[Evidence] = field(default_factory=list)

    # -- observation -------------------------------------------------------------------------
    def observe(self, tool_name: str, envelope: Optional[Mapping[str, Any]],
                *, turn: int = 0) -> List[Evidence]:
        """Read an ``invoke`` envelope and advance (or revoke) whatever it actually proves.

        Returns the evidence NEWLY recorded by this call — an empty list when the envelope proves
        nothing, which is the normal outcome for a search, a refusal, or a model daydreaming.

        The rules, and why each is the rule:

        * ``scan_machine`` ok -> :data:`STAGE_MACHINE_SCANNED`.
        * ``check_runtime`` with ``installed: true`` -> :data:`STAGE_RUNTIME_PRESENT`. That field is
          the adapter having found a binary and got a version out of it, not a guess.
        * ``install_runtime`` with ``installed: true`` -> the same stage. That handler re-probes
          after installing rather than believing the installer, so the field means the same thing in
          both places.
        * ``plan_model`` with ``ok: true`` -> :data:`STAGE_MODEL_CHOSEN`. A plan that succeeded is a
          concrete configuration that fits this machine. ``search_models``, ``inspect_model`` and
          ``recommend_models`` reach NOTHING: naming a model is not choosing one, and treating a
          search hit as a decision is how an assistant ends up "finishing" a setup for a model it
          never checked.
        * ``plan_model`` also carries two probe results, and they are read for what they are:
          ``runtime_installed`` is the same adapter probe ``check_runtime`` reports, and
          ``would_download_bytes == 0`` means the planner looked at the disk and found the files
          already there. The second one matters for a user who already has the model — without it
          they would be stuck at :data:`STAGE_WEIGHTS_PRESENT` forever, with nothing left to
          download.
        * ``download_model`` ok -> weights present, and the plan behind it succeeded, so model
          chosen too.
        * ``start_model`` with ``running: true`` -> server running, plus weights present and model
          chosen, because a server that started necessarily has both.
        * ``stop_model`` with ``stopped: true`` -> **revokes** server running. A state machine that
          could only move forwards would let the assistant stop the server and still call the setup
          finished.
        * ``write_config`` ok -> config written.

        An envelope with ``ok`` false proves nothing and is ignored, with one deliberate exception:
        nothing. Even a refusal that says "already installed" is not read as evidence, because the
        refusal path is where a fake or a bug is most likely to be, and the cost of missing a stage
        is one extra tool call while the cost of inventing one is a false success."""
        name = str(tool_name or "")
        if not isinstance(envelope, Mapping) or envelope.get("ok") is not True:
            return []
        result = envelope.get("result")
        result = result if isinstance(result, Mapping) else {}

        claims: List[Tuple[str, str]] = []
        revoke: List[Tuple[str, str]] = []

        if name == "scan_machine":
            claims.append((STAGE_MACHINE_SCANNED,
                           str(result.get("summary") or "the machine was profiled")))

        elif name == "check_runtime":
            if result.get("installed") is True:
                claims.append((STAGE_RUNTIME_PRESENT,
                               _runtime_detail(result)))

        elif name == "install_runtime":
            if result.get("installed") is True:
                claims.append((STAGE_RUNTIME_PRESENT,
                               f"installed and re-probed ({_runtime_detail(result)})"))

        elif name == "plan_model":
            if result.get("ok") is True:
                claims.append((STAGE_MODEL_CHOSEN,
                               f"a working plan for {result.get('reference') or 'the model'}"))
                if result.get("runtime_installed") is True:
                    claims.append((STAGE_RUNTIME_PRESENT,
                                   "the planner found the server program on this machine"))
                downloads = result.get("would_download_bytes")
                if isinstance(downloads, int) and not isinstance(downloads, bool) and downloads == 0:
                    claims.append((STAGE_WEIGHTS_PRESENT,
                                   "the planner found nothing left to download"))

        elif name == "download_model":
            claims.append((STAGE_MODEL_CHOSEN,
                           f"a working plan for {result.get('reference') or 'the model'}"))
            claims.append((STAGE_WEIGHTS_PRESENT,
                           str(result.get("path") or "the weight files are on this machine")))

        elif name == "start_model":
            if result.get("running") is True:
                claims.append((STAGE_MODEL_CHOSEN, "a server was launched from a working plan"))
                claims.append((STAGE_WEIGHTS_PRESENT,
                               "the server loaded the weights, so they are on this machine"))
                claims.append((STAGE_SERVER_RUNNING,
                               str(result.get("endpoint") or "a local server is listening")))

        elif name == "stop_model":
            if result.get("stopped") is True:
                revoke.append((STAGE_SERVER_RUNNING,
                               f"stopped {result.get('model') or 'the model'}"))

        elif name == "write_config":
            claims.append((STAGE_CONFIG_WRITTEN, str(result.get("path") or "the config was written")))

        added: List[Evidence] = []
        for stage, detail in claims:
            record = Evidence(stage=stage, tool=name, detail=detail, turn=int(turn))
            self.history.append(record)
            if stage not in self.reached:
                self.reached[stage] = record
                added.append(record)
        for stage, detail in revoke:
            record = Evidence(stage=f"-{stage}", tool=name, detail=detail, turn=int(turn))
            self.history.append(record)
            self.reached.pop(stage, None)
        return added

    @classmethod
    def replay(cls, records: Sequence[Tuple[str, Optional[Mapping[str, Any]]]]) -> "Goal":
        """Rebuild a goal from an ordered sequence of ``(tool_name, envelope)`` pairs.

        The resume path calls this over a transcript. It is the SAME :meth:`observe` the live loop
        uses, deliberately: a second derivation written for resume would eventually disagree with
        the first, and the user would have no way to tell which one was lying."""
        goal = cls()
        for index, (name, envelope) in enumerate(records, start=1):
            goal.observe(name, envelope, turn=index)
        return goal

    # -- queries -----------------------------------------------------------------------------
    def done(self, stage: str) -> bool:
        """Has that stage been reached (and not since revoked)?"""
        return str(stage) in self.reached

    @property
    def stage(self) -> str:
        """The furthest stage reached, in :data:`STAGES` order. ``""`` when nothing has happened."""
        furthest = ""
        for name in STAGES:
            if name in self.reached:
                furthest = name
        return furthest

    @property
    def next_stage(self) -> str:
        """The first stage in :data:`STAGES` order that has not been reached. ``""`` when all are."""
        for name in STAGES:
            if name not in self.reached:
                return name
        return ""

    @property
    def complete(self) -> bool:
        """Every stage reached, config included."""
        return all(name in self.reached for name in STAGES)

    def can_announce_success(self) -> bool:
        """May the assistant tell the user the setup worked?

        True only once :data:`SUCCESS_STAGE` is reached. This is the method the loop consults before
        letting a "you're all set" through unchallenged."""
        return self.done(SUCCESS_STAGE)

    # -- renderings --------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, for a ``--json`` surface, a status line and the transcript."""
        return {
            "stage": self.stage,
            "next_stage": self.next_stage,
            "complete": self.complete,
            "can_announce_success": self.can_announce_success(),
            "reached": {k: v.to_dict() for k, v in self.reached.items()},
            "history": [e.to_dict() for e in self.history],
        }

    def summary(self) -> str:
        """A checklist in plain language — done, not done, in the order it is expected to happen."""
        lines: List[str] = []
        for name in STAGES:
            mark = "[x]" if name in self.reached else "[ ]"
            label = STAGE_LABELS.get(name, name)
            evidence = self.reached.get(name)
            tail = f"  ({evidence.tool})" if evidence is not None else ""
            lines.append(f"  {mark} {label}{tail}")
        return "\n".join(lines)

    def unfinished_sentence(self) -> str:
        """One sentence naming what is still not true. Used in the loop's own correction."""
        missing = [STAGE_LABELS.get(n, n) for n in STAGES if n not in self.reached]
        if not missing:
            return "everything ForgeLoop checks for is done"
        if len(missing) == 1:
            return f"what is still not done: {missing[0]}"
        return "what is still not done: " + "; ".join(missing)


def _runtime_detail(result: Mapping[str, Any]) -> str:
    """A short human description of a runtime probe, for :class:`Evidence`."""
    version = str(result.get("version") or "").strip()
    binary = str(result.get("binary") or "").strip()
    parts = [p for p in (version, binary) if p]
    return " ".join(parts) if parts else "a runnable server binary was found"


# =============================================================================================
# Events — the loop's whole output
# =============================================================================================
#: The person's own message, recorded so a transcript replays as a conversation.
EVENT_USER: str = "user"
#: Assistant-visible text. Both the model's words and ForgeLoop's own — see :class:`Conversation`.
EVENT_ASSISTANT: str = "assistant"
#: A tool is about to run. Carries the validated-by-nobody-yet arguments the model asked for.
EVENT_TOOL_CALL: str = "tool_call"
#: A tool finished (or was refused). Carries the full ``invoke`` envelope.
EVENT_TOOL_RESULT: str = "tool_result"
#: A human was asked to approve something consequential, and what they said.
EVENT_CONFIRMATION: str = "confirmation"
#: A goal stage was reached. Emitted once per stage, carrying the evidence.
EVENT_GOAL: str = "goal"
#: A diagnostic about the machinery: a malformed call, a backend remark, a broken callback.
EVENT_NOTE: str = "note"
#: A bound fired and the turn stopped. Always accompanied by a sentence through ``on_message``.
EVENT_LIMIT: str = "limit"

#: Every kind, for a host that wants to switch on them exhaustively.
EVENT_KINDS: Tuple[str, ...] = (
    EVENT_USER, EVENT_ASSISTANT, EVENT_TOOL_CALL, EVENT_TOOL_RESULT,
    EVENT_CONFIRMATION, EVENT_GOAL, EVENT_NOTE, EVENT_LIMIT,
)


@dataclass(frozen=True)
class Event:
    """One thing that happened, as plain data.

    :meth:`Conversation.send` returns a list of these and the transcript writes them, so this record
    is simultaneously the loop's return value, its callback payload and its log format. One shape
    for all three is what keeps "what the user saw" and "what the transcript says" from drifting —
    the two are literally the same objects.

    Most fields are empty for most kinds. That is preferred over a union of eight record types
    because a host renders events in one ``for`` loop with one ``if`` ladder, and because
    :meth:`to_dict` then has one implementation."""

    kind: str
    #: Assistant-visible text (``assistant``, ``limit``, ``note``) or the confirmation's description.
    text: str = ""
    #: Tool name, for ``tool_call`` / ``tool_result`` / ``confirmation``.
    tool: str = ""
    #: The transport's correlation id for this call, so a result can be tied to its request.
    call_id: str = ""
    #: The arguments the model asked for. Untrusted data; recorded, never acted on outside ``invoke``.
    arguments: Dict[str, Any] = field(default_factory=dict)
    #: The full ``invoke`` envelope for ``tool_result``.
    result: Optional[Dict[str, Any]] = None
    #: Convenience mirror of ``result["ok"]``, so a host does not have to dig.
    ok: Optional[bool] = None
    #: For ``confirmation``: did a human say yes?
    granted: Optional[bool] = None
    #: For ``goal``: the stage reached.
    stage: str = ""
    #: A machine-readable reason, for ``limit`` and ``note``.
    code: str = ""
    #: Which backend turn inside the current :meth:`Conversation.send` this belongs to.
    turn: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, with empty fields omitted so a transcript line stays readable."""
        out: Dict[str, Any] = {"kind": self.kind}
        if self.turn:
            out["turn"] = self.turn
        if self.text:
            out["text"] = self.text
        if self.tool:
            out["tool"] = self.tool
        if self.call_id:
            out["call_id"] = self.call_id
        if self.arguments:
            out["arguments"] = dict(self.arguments)
        if self.result is not None:
            out["result"] = dict(self.result)
        if self.ok is not None:
            out["ok"] = bool(self.ok)
        if self.granted is not None:
            out["granted"] = bool(self.granted)
        if self.stage:
            out["stage"] = self.stage
        if self.code:
            out["code"] = self.code
        return out


# =============================================================================================
# Confirmation — the one place a human is in the loop
# =============================================================================================
@dataclass(frozen=True)
class ConfirmRequest:
    """The question put to a person before anything consequential happens.

    A record of its own rather than the raw
    :class:`~forgeloop.fleet.assistant.tools.ConfirmationRequired` exception, for two reasons. A host
    should not have to catch, or even import, an exception type to render a prompt; and passing an
    exception object into a user callback invites somebody to re-raise it, which would turn a
    declined download into a crash.

    :attr:`description` is the sentence to show. It is written by the tool's own previewer, in the
    second person, naming the concrete cost — the byte count, the path, the port. :attr:`details`
    is the same facts as values for a host that would rather render its own prompt."""

    tool: str
    consequence: str
    description: str
    details: Dict[str, Any] = field(default_factory=dict)
    #: The VALIDATED, normalized arguments. Re-invoking with exactly these is what makes the action
    #: performed identical to the action described.
    arguments: Dict[str, Any] = field(default_factory=dict)
    #: Did the model try to set ``confirm`` itself? It has no effect; it is surfaced so a host can
    #: notice a model that keeps reaching for the switch.
    model_requested_confirm: bool = False

    @classmethod
    def from_exception(cls, exc: ConfirmationRequired) -> "ConfirmRequest":
        """Build one from what :func:`forgeloop.fleet.assistant.tools.invoke` raised."""
        return cls(
            tool=str(exc.tool_name),
            consequence=str(exc.consequence),
            description=str(exc.description),
            details=dict(exc.details or {}),
            arguments=dict(exc.arguments or {}),
            model_requested_confirm=bool(exc.model_requested_confirm),
        )

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, for logging the decision."""
        return {
            "tool": self.tool,
            "consequence": self.consequence,
            "description": self.description,
            "details": dict(self.details),
            "arguments": dict(self.arguments),
            "model_requested_confirm": self.model_requested_confirm,
        }


#: ``(request) -> bool``. Anything other than a real ``bool`` is treated as "no".
ConfirmCallback = Callable[[ConfirmRequest], bool]


# =============================================================================================
# The tool surface the loop drives
# =============================================================================================
@dataclass
class ToolSurface:
    """Adapter from a :class:`~forgeloop.fleet.assistant.tools.Deps` to the three things a loop needs.

    The loop only ever asks a surface for the schemas to show the model, the names it may use, and
    "run this call". Keeping that as a tiny protocol rather than reaching into
    :mod:`forgeloop.fleet.assistant.tools` directly buys two things: a test can substitute a
    recording surface without faking a whole dependency graph, and a host can narrow the offered set
    (``allow``) without the loop growing a policy of its own.

    ``allow`` narrows the registry consistently: a tool left out is invisible in the schemas AND
    refused by :meth:`invoke` with the same ``unknown_tool`` shape a genuinely nonexistent name
    gets. Narrowing only the schemas would leave a model that guessed a name able to call a tool the
    host had switched off, which is the whole failure the argument exists to prevent."""

    deps: Deps
    #: Which provider dialect to render schemas in. See
    #: :func:`forgeloop.fleet.assistant.tools.render_schemas`.
    dialect: str = "openai"
    #: The subset of tool names to offer, or ``None`` for all of them.
    allow: Optional[Sequence[str]] = None

    def names(self) -> List[str]:
        """The tool names this surface will actually run, in registry order."""
        every = tools_mod.tool_names()
        if self.allow is None:
            return every
        allowed = {str(n) for n in self.allow}
        return [n for n in every if n in allowed]

    def schemas(self) -> List[Dict[str, Any]]:
        """The tool list to show the model, in the configured dialect."""
        offered = set(self.names())
        return [s for s in tools_mod.render_schemas(self.dialect)
                if _schema_name(s) in offered]

    def invoke(self, name: str, arguments: Optional[Mapping[str, Any]] = None,
               *, confirmed: bool = False) -> Dict[str, Any]:
        """Run one call. Returns an envelope; raises only :class:`ConfirmationRequired`."""
        if str(name) not in set(self.names()):
            return {
                "tool": str(name),
                "ok": False,
                "error": {
                    "code": "unknown_tool",
                    "message": f"there is no tool called {str(name)!r}",
                    "hint": "use one of the tools you were given; ForgeLoop has no others",
                    "available_tools": self.names(),
                },
            }
        return tools_mod.invoke(name, arguments, deps=self.deps, confirmed=confirmed)


def _schema_name(schema: Mapping[str, Any]) -> str:
    """The tool name out of either dialect's schema entry.

    Both shapes appear here because :meth:`ToolSurface.schemas` filters whatever
    :func:`forgeloop.fleet.assistant.tools.render_schemas` produced, and that is flat for Anthropic
    and nested for OpenAI/Mistral."""
    function = schema.get("function")
    if isinstance(function, Mapping):
        return str(function.get("name") or "")
    return str(schema.get("name") or "")


def _as_surface(tools: Any) -> Any:
    """Accept a :class:`Deps`, a :class:`ToolSurface`, or anything with the same three methods."""
    if isinstance(tools, Deps):
        return ToolSurface(deps=tools)
    if all(callable(getattr(tools, attr, None)) for attr in ("invoke", "schemas", "names")):
        return tools
    raise ConversationError(
        "Conversation(tools=...) wants a forgeloop.fleet.assistant.tools.Deps, a ToolSurface, or an "
        f"object with invoke/schemas/names; got {type(tools).__name__}")


def _reply_shaped(reply: Any) -> bool:
    """Can this object be read as a turn? A :class:`BackendReply` or anything with its four fields.

    Duck-typed for the same reason :class:`Conversation` accepts any object with ``respond``: the
    scripted wizard, a provider wrapper and a test double are all legitimate backends and none of
    them should have to subclass anything. What is NOT legitimate is returning something with no
    ``text`` at all, and that has to be caught here — one check in one place — rather than
    discovered as an ``AttributeError`` three lines later."""
    if isinstance(reply, BackendReply):
        return True
    return all(hasattr(reply, attr) for attr in ("text", "tool_calls", "is_empty"))


def _sanitized_calls(calls: Any) -> List[ToolCall]:
    """Every tool call in a turn, with its arguments guaranteed to be a mapping.

    Both shipped normalizers (:func:`~forgeloop.fleet.assistant.backends.normalize_openai`,
    :func:`~forgeloop.fleet.assistant.backends.normalize_anthropic`) route arguments through
    ``_parse_arguments`` and cannot produce anything but a dict, so in production this never fires.
    It exists because :class:`ToolCall` is a plain dataclass with no validation and a hand-written
    backend is a supported thing to have: without this, ``arguments="not a dict"`` raised a
    ``ValueError`` out of ``send()`` from inside ``dict(...)``, which is an unhandled exception in a
    module whose stated rule is that model misbehaviour never raises.

    A bad shape becomes a ``parse_error``, which is the path this file already has for "the model
    sent something ForgeLoop could not read": the model is told once, and :data:`MAX_MALFORMED_CALLS`
    bounds how often it may keep doing it."""
    try:
        listed = list(calls or ())
    except TypeError:  # `tool_calls` was not iterable at all
        listed = []
    out: List[ToolCall] = []
    for call in listed:
        arguments = getattr(call, "arguments", None)
        if isinstance(arguments, Mapping):
            out.append(call if isinstance(call, ToolCall) else
                       ToolCall(id=str(getattr(call, "id", "") or ""),
                                name=str(getattr(call, "name", "") or ""),
                                arguments=dict(arguments),
                                parse_error=str(getattr(call, "parse_error", "") or ""),
                                raw_arguments=str(getattr(call, "raw_arguments", "") or "")))
            continue
        out.append(ToolCall(
            id=str(getattr(call, "id", "") or ""),
            name=str(getattr(call, "name", "") or ""),
            arguments={},
            parse_error=(str(getattr(call, "parse_error", "") or "")
                         or f"arguments must be a JSON object, got {type(arguments).__name__}"),
            raw_arguments=str(getattr(call, "raw_arguments", "") or "")[:MAX_ARGUMENT_ECHO_CHARS],
        ))
    return out


# =============================================================================================
# Treating model output as data
# =============================================================================================
#: CSI sequences (colour, cursor movement) and OSC sequences (window title, hyperlinks). Stripped
#: because the host is going to print this into a terminal and a model that emits an escape sequence
#: — copied out of a log it was shown, or hallucinated outright — should not be able to move the
#: cursor, repaint the screen or set the window title of the program that is printing it.
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
#: Everything else in the C0 range except tab and newline, plus DEL. Carriage returns are converted
#: rather than deleted so Windows-style text keeps its line breaks.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_model_text(text: Any, *, limit: int = MAX_TEXT_CHARS) -> str:
    """Make model output safe to print and bounded in size. Never executes or interprets it.

    Three operations, in order: normalize line endings, remove terminal escape sequences and control
    characters, cap the length with a visible marker. Nothing here is a security boundary against a
    determined attacker — a model that wants to write a misleading *sentence* still can, and no
    amount of filtering fixes that — but it does remove the one class of model output that changes
    what a terminal *does* rather than what it says.

    Honest limit: this scrubs C0 control characters and ANSI escapes only. It does not touch
    Unicode bidirectional-override characters or homoglyphs, which can still make text read
    differently from how it is stored. Those are a display problem for the surface, not something a
    conversation loop can fix without mangling legitimate non-Latin text."""
    raw = "" if text is None else str(text)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = _ANSI_OSC_RE.sub("", raw)
    raw = _ANSI_CSI_RE.sub("", raw)
    raw = raw.replace("\x1b", "")
    raw = _CONTROL_RE.sub("", raw)
    cap = max(1, int(limit))
    if len(raw) > cap:
        raw = raw[:cap] + ("\n[ForgeLoop cut this off; the assistant produced more text than a "
                           "reply should contain]")
    return raw


#: Phrases that mean "the setup worked". Matched case-insensitively against whitespace-collapsed
#: text. Deliberately a fixed, readable list rather than anything clever: this decides whether
#: ForgeLoop adds one corrective sentence, and a rule a reader cannot check by eye is a bad rule for
#: something that speaks to a beginner. See the module docstring for what this misses.
_SUCCESS_CLAIMS: Tuple[str, ...] = (
    "all set",
    "all done",
    "is now running",
    "is up and running",
    "server is running",
    "model is running",
    "now have a local",
    "setup is complete",
    "setup is finished",
    "setup complete",
    "you're done",
    "you are done",
    "we're done",
    "we are done",
    "that's everything",
    "ready to use",
    "successfully started",
    "successfully set up",
    "up and running",
    "good to go",
)

_WHITESPACE_RE = re.compile(r"\s+")


def claims_success(text: str) -> bool:
    """Does this assistant text assert that the setup finished?

    Pure string matching on a lowercased, whitespace-collapsed copy. No regular expression the model
    can influence, no parsing, and no branch on the result other than "append one more sentence"."""
    flat = _WHITESPACE_RE.sub(" ", str(text or "").lower())
    return any(phrase in flat for phrase in _SUCCESS_CLAIMS)


def _signature(name: str, arguments: Mapping[str, Any]) -> str:
    """A stable key for "the model asked for exactly this again".

    ``sort_keys`` makes argument order irrelevant, which matters because a model regenerating the
    same call rarely emits the keys in the same order, and a repeat detector that missed that would
    catch almost nothing. ``default=str`` is a safety net; arguments arriving here have already been
    JSON-decoded by the backend normalizer, so it should never fire."""
    try:
        body = json.dumps(dict(arguments or {}), sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive; arguments came from JSON
        body = repr(arguments)
    return f"{name}\x00{body}"


def _wire_arguments(arguments: Mapping[str, Any]) -> str:
    """The arguments as the JSON string the OpenAI wire shape expects. Sorted, so it is stable."""
    try:
        return json.dumps(dict(arguments or {}), sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return "{}"


def _envelope_text(envelope: Mapping[str, Any]) -> str:
    """The tool result as the string the transport carries back to the model."""
    try:
        return json.dumps(envelope, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - invoke guarantees JSON-safe output
        return json.dumps({"ok": False, "error": {"code": "unserializable_result",
                                                  "message": "the tool result could not be encoded"}})


# =============================================================================================
# The conversation
# =============================================================================================
class Conversation:
    """Drives one setup conversation: backend turns, tool calls, confirmations, progress.

    ::

        convo = Conversation(backend, deps, on_message=print, confirm=ask_the_human)
        for event in convo.send("I want to run a model on this computer"):
            ...
        convo.progress().summary()

    :meth:`send` runs the whole model/tool cycle for one user message and returns when the assistant
    yields the turn back — that is, when a backend turn arrives with no tool calls in it — or when a
    bound fires. It never returns because "the model said it was finished"; finishing is a property
    of :class:`Goal`, and :class:`Goal` only listens to tools.

    **What this class owns and what it does not.** It owns turn sequencing, the message list, the
    bounds, the confirmation handshake and the goal state machine. It does NOT own the system prompt
    (each backend supplies its own through
    :meth:`~forgeloop.fleet.assistant.backends.AssistantBackend.prepare`, because a 1B local model
    and a frontier model need different ones and the loop has no way to know which is driving), it
    does not own argument validation (that is the tool surface's security boundary), and it does not
    print anything (that is the host's, through the callbacks)."""

    def __init__(self, backend: AssistantBackend, tools: Any, *,
                 on_message: Optional[Callable[[str], None]] = None,
                 on_tool: Optional[Callable[[Event], None]] = None,
                 confirm: Optional[ConfirmCallback] = None,
                 max_turns: int = DEFAULT_MAX_TURNS,
                 max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
                 repeat_limit: int = DEFAULT_REPEAT_LIMIT,
                 transcript: Optional[Any] = None,
                 clock: Callable[[], float] = time.time) -> None:
        """
        :param backend: anything with
            :meth:`~forgeloop.fleet.assistant.backends.AssistantBackend.respond`. The scripted
            wizard, a provider, a local server — the loop cannot tell them apart and does not try.
        :param tools: a :class:`~forgeloop.fleet.assistant.tools.Deps`, a :class:`ToolSurface`, or
            any object exposing ``invoke``/``schemas``/``names``.
        :param on_message: called with every piece of **assistant-visible text**, in order. That
            includes ForgeLoop's own sentences — a correction to an unearned success claim, the
            explanation when a bound fires — and it is one channel on purpose: a surface that got
            the model's words through one callback and ForgeLoop's through another could show the
            claim and drop the correction, which is the exact failure the correction exists for.
        :param on_tool: called with the :data:`EVENT_TOOL_CALL` event *before* a tool runs and the
            :data:`EVENT_TOOL_RESULT` event after, so a surface can show a spinner honestly.
        :param confirm: ``(ConfirmRequest) -> bool``, asked before anything consequential. ``None``
            means no human is attached, so every consequential action is declined — which is the
            only safe reading of "nobody is there to ask".
        :param max_turns: backend turns per :meth:`send`. See :data:`DEFAULT_MAX_TURNS`.
        :param max_tool_calls: tool calls per :meth:`send`. See :data:`DEFAULT_MAX_TOOL_CALLS`.
        :param repeat_limit: executions of one identical call per :meth:`send`. See
            :data:`DEFAULT_REPEAT_LIMIT`.
        :param transcript: optional object with ``record(Event)``; see
            :mod:`forgeloop.fleet.assistant.transcript`. Duck-typed rather than imported so this
            module has no dependency on the log format, and so a host can substitute its own.
        :param clock: injectable ``() -> float``, used only for the transcript's timestamps. Present
            so tests are hermetic and deterministic.
        """
        if int(max_turns) < 1 or int(max_tool_calls) < 1 or int(repeat_limit) < 1:
            raise ConversationError(
                "Conversation bounds must all be at least 1 "
                f"(max_turns={max_turns}, max_tool_calls={max_tool_calls}, "
                f"repeat_limit={repeat_limit})")

        self.backend = backend
        self.surface = _as_surface(tools)
        self.on_message = on_message
        self.on_tool = on_tool
        self.confirm = confirm
        self.max_turns = int(max_turns)
        self.max_tool_calls = int(max_tool_calls)
        self.repeat_limit = int(repeat_limit)
        self.transcript = transcript
        self.clock = clock

        #: The canonical (OpenAI-shaped) message list. No system message is inserted here — the
        #: backend adds its own inside ``respond``, and a system message planted by the loop would
        #: silently suppress it.
        self.messages: List[Dict[str, Any]] = []
        #: Every event ever emitted, across every :meth:`send`.
        self.events: List[Event] = []
        #: The objective state machine. Read it through :meth:`progress`.
        self.goal = Goal()
        #: Backend turns taken across the whole conversation.
        self.turns: int = 0
        #: User messages sent across the whole conversation.
        self.user_turns: int = 0
        #: The code of the bound that stopped the last :meth:`send`, or ``""``.
        self.limit: str = ""
        #: The sentence that went with it.
        self.limit_message: str = ""

        #: Cached once: the registry is a constant and re-rendering it per turn would be pure work.
        self._schemas: List[Dict[str, Any]] = list(self.surface.schemas())

        # Per-send counters. Reset at the top of every :meth:`send` — see the module docstring for
        # why each bound is per user turn rather than per conversation.
        self._executions: Dict[str, int] = {}
        self._tool_calls_used = 0
        self._repeat_refusals = 0
        self._malformed = 0
        self._unknown = 0
        self._empty = 0
        self._transcript_broken = False

    # -- public ------------------------------------------------------------------------------
    def progress(self) -> Goal:
        """The objective state machine.

        Returns the live object rather than a copy, because a surface that renders a status line
        every few hundred milliseconds should not be allocating a deep copy to do it. Treat it as
        read-only: there is no supported way to mark a stage reached by hand, and adding one would
        defeat the class."""
        return self.goal

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        """The tool schemas shown to the model this conversation."""
        return list(self._schemas)

    def resume(self) -> Optional[Any]:
        """Reload messages and progress from the attached transcript. Returns its ``Resumed`` record.

        The point of this is that a 20 GB download is not something to restart from scratch. A setup
        interrupted after the weights landed should come back knowing the weights landed, and it
        does — because the transcript replays its recorded tool results through the same
        :meth:`Goal.observe` the live loop used, so ``weights_present`` is still true and the
        assistant is told about a download that has already happened rather than proposing it again.

        Returns ``None`` when there is no transcript, or when the attached object does not offer a
        ``resume``. Never raises for an unreadable or half-written log: a transcript that cannot be
        replayed is a reason to start fresh, not a reason to fail."""
        resumer = getattr(self.transcript, "resume", None)
        if not callable(resumer):
            return None
        try:
            resumed = resumer()
        except Exception as exc:  # noqa: BLE001 - an unreadable log must not block a fresh start
            self._note("transcript_unreadable",
                       f"ForgeLoop could not read the earlier setup log, so it is starting fresh: "
                       f"{exc}")
            return None
        self.messages = list(getattr(resumed, "messages", []) or [])
        goal = getattr(resumed, "goal", None)
        if isinstance(goal, Goal):
            self.goal = goal
        self.user_turns = int(getattr(resumed, "user_turns", 0) or 0)
        return resumed

    def send(self, user_text: str) -> List[Event]:
        """Run the model/tool cycle for one user message. Returns the events it produced.

        The cycle: ask the backend to speak; record what it said; run whatever tools it asked for;
        put the results back; repeat. It ends when a backend turn carries no tool calls (the
        assistant has yielded the turn back to the person) or when a bound fires.

        Every event returned has already been passed to the callbacks and written to the transcript,
        so a host may either use the callbacks for streaming or the return value for batch, and
        never has to reconcile the two."""
        self._begin_turn()
        turn_events: List[Event] = []

        text = clean_model_text(user_text)
        self.user_turns += 1
        self.messages.append({"role": "user", "content": text})
        self._emit(Event(kind=EVENT_USER, text=text), turn_events)

        stopped = False
        for turn in range(1, self.max_turns + 1):
            reply = self._respond(turn, turn_events)
            if reply is None:
                stopped = True
                break
            self.turns += 1

            calls = self._record_reply(reply, turn, turn_events)

            if not calls:
                if bool(getattr(reply, "is_empty", True)):
                    self._empty += 1
                    if self._empty > MAX_EMPTY_REPLIES:
                        self._hit_limit(
                            "empty_replies",
                            "The assistant stopped producing replies, so ForgeLoop has ended this "
                            "step. Try saying what you want again, or run the setup with a "
                            "different assistant.",
                            turn, turn_events)
                        stopped = True
                        break
                    self.messages.append({"role": "user", "content": NUDGE_TEXT})
                    self._emit(Event(kind=EVENT_NOTE, code="empty_reply", turn=turn,
                                     text="the assistant produced nothing; ForgeLoop asked again"),
                               turn_events)
                    continue
                # The assistant said something and asked for nothing. The turn belongs to the user
                # again — but not before ForgeLoop checks the claim against the state machine.
                self._check_success_claim(getattr(reply, "text", ""), turn,
                                          turn_events)
                break

            for index, call in enumerate(calls, start=1):
                if self._tool_calls_used >= self.max_tool_calls:
                    self._hit_limit(
                        "too_many_tool_calls",
                        f"The assistant asked to run more than {self.max_tool_calls} actions in one "
                        f"step, so ForgeLoop stopped it. Nothing further was run. Say what you want "
                        f"to happen next and it will pick up from there.",
                        turn, turn_events)
                    stopped = True
                    break
                if self._run_call(call, turn, index, turn_events):
                    stopped = True
                    break
            if stopped:
                break
        else:
            self._hit_limit(
                "max_turns",
                f"ForgeLoop stopped this step after {self.max_turns} rounds with the assistant, so "
                f"it could not run away with your machine. Nothing further was run. Say what you "
                f"want to happen next.",
                self.max_turns, turn_events)

        return turn_events

    # -- turn machinery ----------------------------------------------------------------------
    def _begin_turn(self) -> None:
        """Reset the per-user-turn bounds. See the module docstring for why they are per turn."""
        self._executions = {}
        self._tool_calls_used = 0
        self._repeat_refusals = 0
        self._malformed = 0
        self._unknown = 0
        self._empty = 0
        self.limit = ""
        self.limit_message = ""

    def _respond(self, turn: int, turn_events: List[Event]) -> Optional[BackendReply]:
        """One backend turn, or ``None`` when the wire failed and the loop must stop.

        A backend failure is a fact to report, not a traceback to leak. ``AssistantBackendError`` is
        what the backends raise for a broken wire; ``FleetError`` covers a misconfigured one; the
        bare ``Exception`` arm exists because a provider SDK deep in somebody's site-packages can
        raise anything at all and a setup assistant that dies with a stack trace has failed the one
        person it was built for."""
        try:
            reply = self.backend.respond(self.messages, self._schemas)
        except AssistantBackendError as exc:
            self._hit_limit("backend_failed",
                            f"ForgeLoop could not reach the assistant: {exc}", turn, turn_events)
            return None
        except FleetError as exc:
            self._hit_limit("backend_failed",
                            f"ForgeLoop could not use the assistant: {exc}", turn, turn_events)
            return None
        except Exception as exc:  # noqa: BLE001 - a provider SDK may raise anything
            self._hit_limit(
                "backend_failed",
                f"The assistant failed with an unexpected {type(exc).__name__}: {exc}",
                turn, turn_events)
            return None
        if reply is None:  # a backend that returns nothing violates its own contract
            self._hit_limit("backend_failed",
                            "The assistant returned nothing at all, which ForgeLoop cannot "
                            "continue from.", turn, turn_events)
            return None
        if not _reply_shaped(reply):
            # A backend that returns the WRONG TYPE — a raw dict, an SDK response object, a string
            # — is the same class of failure as one that returns None, and it has to end the same
            # way. It did not: the loop reached straight for `reply.text` and raised an
            # AttributeError out of `send()`, past `fleet_cli.main`'s FleetError-only guard, and
            # printed a traceback at a beginner. `Conversation` accepts "anything with respond" by
            # design (see __init__), so the contract on what respond RETURNS is this module's to
            # enforce, and enforcing it as a sentence rather than an exception is the rule the whole
            # file follows.
            self._hit_limit(
                "backend_failed",
                f"The assistant returned a {type(reply).__name__} instead of a reply ForgeLoop can "
                f"read, so this step has stopped. Nothing was run. This is a fault in the assistant "
                f"backend, not in anything you typed.",
                turn, turn_events)
            return None
        return reply

    def _record_reply(self, reply: BackendReply, turn: int,
                      turn_events: List[Event]) -> List[ToolCall]:
        """Append the assistant turn to the message list, emit its text, return its tool calls.

        The assistant message is appended even when it is empty of text, because the tool-call
        entries have to hang off something and both wires require the request turn to precede its
        results."""
        text = clean_model_text(getattr(reply, "text", ""))
        calls = _sanitized_calls(getattr(reply, "tool_calls", ()))

        message: Dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [
                {
                    "id": self._call_id(call, turn, index),
                    "type": "function",
                    "function": {
                        "name": str(call.name or ""),
                        # A call whose arguments did not parse goes onto the wire as ``{}``. The
                        # model's raw text is not echoed into the history: it is by definition not
                        # valid JSON, and re-sending it would make the NEXT request malformed too.
                        # It is still shown to the model, once, in the error result below.
                        "arguments": _wire_arguments({} if call.parse_error else call.arguments),
                    },
                }
                for index, call in enumerate(calls, start=1)
            ]
        self.messages.append(message)

        if text.strip():
            self._emit(Event(kind=EVENT_ASSISTANT, text=text, turn=turn), turn_events)
            self._say(text)
        for note in (getattr(reply, "notes", ()) or ()):
            self._emit(Event(kind=EVENT_NOTE, code="backend_note", text=str(note), turn=turn),
                       turn_events)
        return calls

    @staticmethod
    def _call_id(call: ToolCall, turn: int, index: int) -> str:
        """The correlation id for a call — the model's own, or a deterministic replacement.

        Deterministic (``call_<turn>_<index>``) rather than a random token, because the whole test
        suite and every transcript comparison depends on the same conversation producing the same
        bytes twice."""
        given = str(getattr(call, "id", "") or "").strip()
        return given if given else f"call_{turn}_{index}"

    # -- one tool call -----------------------------------------------------------------------
    def _run_call(self, call: ToolCall, turn: int, index: int, turn_events: List[Event]) -> bool:
        """Validate, gate, run and record one tool call. Returns True when a bound stopped the turn.

        The order here is the safety argument, so it is written out rather than left to be inferred:

        1. **Unparseable arguments never reach the tool surface.** They cannot be validated, so they
           are answered with a parse error and counted.
        2. **The repeat detector runs before the call**, so an identical repeat costs nothing at all
           — no hub request, no hardware probe, and critically no second confirmation prompt at the
           user.
        3. **The call goes through the surface with ``confirmed=False``**, always. There is no
           branch that starts a consequential tool without the gate having been crossed first.
        4. **A gate raise becomes a question to the human.** Only their literal ``True`` re-invokes
           with ``confirmed=True``, and it re-invokes with the arguments the *previewer* described,
           not with the model's raw ones.
        5. **The result advances the goal**, and only the result.
        """
        name = str(call.name or "")
        call_id = self._call_id(call, turn, index)
        self._tool_calls_used += 1

        self._emit(Event(kind=EVENT_TOOL_CALL, tool=name, call_id=call_id,
                         arguments=dict(call.arguments or {}), turn=turn), turn_events,
                   to_tool=True)

        # (1) Malformed arguments.
        if call.parse_error:
            self._malformed += 1
            envelope = {
                "tool": name,
                "ok": False,
                "error": {
                    "code": "malformed_arguments",
                    "message": (f"ForgeLoop could not read the arguments for {name}: "
                                f"{call.parse_error}"),
                    "hint": ("send the call again with the arguments as one JSON object — "
                             "double-quoted keys and string values, no trailing comma, no comment "
                             "and no text outside the braces"),
                    "arguments_received": clean_model_text(call.raw_arguments,
                                                           limit=MAX_ARGUMENT_ECHO_CHARS),
                },
            }
            self._finish_call(name, call_id, envelope, turn, turn_events)
            if self._malformed > MAX_MALFORMED_CALLS:
                self._hit_limit(
                    "malformed_arguments",
                    "The assistant kept sending actions ForgeLoop could not read, so this step has "
                    "stopped. Nothing was run. A smaller or older model sometimes cannot format "
                    "these correctly — try again, or use a different assistant.",
                    turn, turn_events)
                return True
            return False

        # (2) The repeat detector.
        signature = _signature(name, call.arguments)
        if self._executions.get(signature, 0) >= self.repeat_limit:
            self._repeat_refusals += 1
            envelope = {
                "tool": name,
                "ok": False,
                "error": {
                    "code": "repeated_call",
                    "message": (f"{name} has already been run {self.repeat_limit} times with "
                                f"exactly these arguments in this step, so ForgeLoop did not run it "
                                f"again"),
                    "hint": ("the answer will not change; use the result you already have, call a "
                             "different tool, or ask the user a question"),
                    "arguments_repeated": dict(call.arguments or {}),
                },
            }
            self._finish_call(name, call_id, envelope, turn, turn_events)
            if self._repeat_refusals >= MAX_REPEAT_REFUSALS:
                self._hit_limit(
                    "repeated_tool_call",
                    f"The assistant kept asking ForgeLoop to run {name} with the same settings over "
                    f"and over, so this step has stopped. It ran {self.repeat_limit} times and no "
                    f"more. Tell ForgeLoop what you would like to happen next.",
                    turn, turn_events)
                return True
            return False
        self._executions[signature] = self._executions.get(signature, 0) + 1

        # (3)-(4) Run it, asking a human first if it costs anything.
        envelope = self._invoke_with_consent(name, call, turn, turn_events)
        self._finish_call(name, call_id, envelope, turn, turn_events)

        # An invented tool name is cheap (nothing ran) but not free: a model that cannot find the
        # tool list is not going to complete a setup, and it will burn the turn budget trying.
        error = envelope.get("error") if isinstance(envelope, Mapping) else None
        if isinstance(error, Mapping) and error.get("code") == "unknown_tool":
            self._unknown += 1
            if self._unknown > MAX_UNKNOWN_TOOLS:
                self._hit_limit(
                    "unknown_tool",
                    "The assistant kept asking for actions ForgeLoop does not have, so this step "
                    "has stopped. Nothing was run.",
                    turn, turn_events)
                return True
        return False

    def _invoke_with_consent(self, name: str, call: ToolCall, turn: int,
                             turn_events: List[Event]) -> Dict[str, Any]:
        """Run one call through the gate. The only place ``confirmed=True`` is ever passed."""
        try:
            return dict(self.surface.invoke(name, dict(call.arguments or {}), confirmed=False))
        except ConfirmationRequired as exc:
            request = ConfirmRequest.from_exception(exc)
        except FleetError as exc:
            # ``invoke`` is documented to return refusals rather than raise them; a FleetError here
            # means an injected dependency or a surface implementation broke its contract. Report it
            # as a value so the conversation survives somebody else's bug.
            return {"tool": name, "ok": False,
                    "error": {"code": "tool_surface_error", "message": str(exc),
                              "hint": "tell the user what went wrong and try something else"}}

        granted = self._ask_human(request, turn, turn_events)
        if not granted:
            return {
                "tool": name,
                "ok": False,
                "declined": True,
                "error": {
                    "code": "declined_by_user",
                    "message": (f"the user was asked whether ForgeLoop could {name.replace('_', ' ')}"
                                f" and said no"),
                    "hint": ("nothing was done and nothing was spent; do not ask again for the same "
                             "thing — acknowledge it, and offer a cheaper option or ask what they "
                             "would prefer"),
                    "what_was_asked": request.description,
                },
            }
        try:
            return dict(self.surface.invoke(name, dict(request.arguments), confirmed=True))
        except ConfirmationRequired:
            # A surface that asks twice for one yes is broken, and re-asking would train a user to
            # click through prompts. Refuse once, loudly, and let the conversation continue.
            return {"tool": name, "ok": False,
                    "error": {"code": "confirmation_loop",
                              "message": "ForgeLoop asked for permission, was given it, and was "
                                         "asked for it again — so it did nothing",
                              "hint": "this is a bug in ForgeLoop; tell the user and move on"}}
        except FleetError as exc:
            return {"tool": name, "ok": False,
                    "error": {"code": "tool_surface_error", "message": str(exc),
                              "hint": "tell the user what went wrong and try something else"}}

    def _ask_human(self, request: ConfirmRequest, turn: int, turn_events: List[Event]) -> bool:
        """Put the question to the host. Returns True only for a literal ``True``.

        Three ways to get a "no", all of them the safe direction:

        * there is no ``confirm`` callback, so nobody is there to say yes;
        * the callback raised, so the answer is unknown;
        * the callback returned something that is not a ``bool``, so the answer is unreadable.

        A host bug must not spend a user's bandwidth."""
        answer: Any = False
        note = ""
        if self.confirm is None:
            note = ("nothing was asked because this run has no way to reach a person; anything that "
                    "costs disk, bandwidth or hardware is refused")
        else:
            try:
                answer = self.confirm(request)
            except Exception as exc:  # noqa: BLE001 - a host callback may raise anything
                answer = False
                note = f"the confirmation prompt failed ({type(exc).__name__}: {exc}), so ForgeLoop "\
                       f"treated it as 'no'"
            else:
                if not isinstance(answer, bool):
                    note = CONFIRM_CONTRACT_NOTE
                    answer = False

        granted = answer is True
        self._emit(Event(kind=EVENT_CONFIRMATION, tool=request.tool, text=request.description,
                         arguments=dict(request.arguments), granted=granted, turn=turn,
                         code=request.consequence), turn_events)
        if note:
            self._emit(Event(kind=EVENT_NOTE, code="confirmation", text=note, turn=turn),
                       turn_events)
        return granted

    def _finish_call(self, name: str, call_id: str, envelope: Mapping[str, Any], turn: int,
                     turn_events: List[Event]) -> None:
        """Put a result on the wire, emit it, and let it (and only it) move the state machine."""
        payload = dict(envelope)
        self.messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": _envelope_text(payload),
        })
        ok = bool(payload.get("ok"))
        self._emit(Event(kind=EVENT_TOOL_RESULT, tool=name, call_id=call_id, result=payload,
                         ok=ok, turn=turn), turn_events, to_tool=True)

        for evidence in self.goal.observe(name, payload, turn=turn):
            self._emit(Event(kind=EVENT_GOAL, stage=evidence.stage, tool=evidence.tool,
                             text=STAGE_LABELS.get(evidence.stage, evidence.stage),
                             code=evidence.detail, turn=turn), turn_events)

    # -- the success gate --------------------------------------------------------------------
    def _check_success_claim(self, text: str, turn: int, turn_events: List[Event]) -> None:
        """Refuse to let a claimed finish stand when the state machine disagrees.

        Nothing is edited or hidden: the model's text has already been emitted and printed. What
        happens here is that ForgeLoop adds its own sentence, from its own evidence, through the
        same channel — so the last thing the user reads is the checked version.

        The reverse case is deliberately silent. An assistant that finished the job without saying
        so gets no announcement from the loop, because :meth:`progress` already tells the host and
        putting words in the assistant's mouth is the failure mode this method exists to prevent,
        pointed the other way."""
        if not claims_success(text) or self.goal.can_announce_success():
            return
        correction = (
            "ForgeLoop's own check does not agree that the setup is finished. It only counts what "
            "its tools actually did, not what the assistant says. "
            f"{self.goal.unfinished_sentence()}."
        )
        self._emit(Event(kind=EVENT_NOTE, code="unverified_success", text=correction, turn=turn),
                   turn_events)
        self._say(correction)

    # -- plumbing ----------------------------------------------------------------------------
    def _hit_limit(self, code: str, message: str, turn: int, turn_events: List[Event]) -> None:
        """Record a bound firing and make sure the user is told in words.

        Nothing is appended to :attr:`messages`. There is no honest role for "ForgeLoop throttled
        you" — it is not the user speaking and it must not be a system message (that would delete
        the backend's own prompt) — so the model simply gets its next turn from the person's next
        message, and the transcript keeps the record for whoever is debugging."""
        self.limit = code
        self.limit_message = message
        self._emit(Event(kind=EVENT_LIMIT, code=code, text=message, turn=turn), turn_events)
        self._say(message)

    def _note(self, code: str, text: str) -> None:
        """A diagnostic emitted outside a turn (currently only from :meth:`resume`)."""
        self._emit(Event(kind=EVENT_NOTE, code=code, text=text), None)

    def _emit(self, event: Event, turn_events: Optional[List[Event]], *,
              to_tool: bool = False) -> None:
        """Record an event everywhere it has to go: history, this turn, transcript, callback."""
        self.events.append(event)
        if turn_events is not None:
            turn_events.append(event)
        self._record(event)
        if to_tool and self.on_tool is not None:
            self._safely(self.on_tool, event, what="on_tool")

    def _say(self, text: str) -> None:
        """Push assistant-visible text at the host."""
        if self.on_message is None or not str(text).strip():
            return
        self._safely(self.on_message, text, what="on_message")

    def _record(self, event: Event) -> None:
        """Write to the transcript, at most complaining once if it is broken.

        A failing log must never end a setup. It is a debugging aid; the setup is the product."""
        recorder = getattr(self.transcript, "record", None)
        if not callable(recorder) or self._transcript_broken:
            return
        try:
            recorder(event)
        except Exception as exc:  # noqa: BLE001 - a full disk must not end a working setup
            self._transcript_broken = True
            broken = Event(kind=EVENT_NOTE, code="transcript_failed",
                           text=f"ForgeLoop stopped writing its setup log ({type(exc).__name__}: "
                                f"{exc}); the setup itself is unaffected")
            self.events.append(broken)
            self._say(broken.text)

    def _safely(self, fn: Callable[..., Any], *args: Any, what: str) -> None:
        """Call a host callback without letting it end the conversation."""
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - a host's printer is not the loop's problem
            self.events.append(Event(kind=EVENT_NOTE, code="callback_failed",
                                     text=f"the host's {what} callback raised "
                                          f"{type(exc).__name__}: {exc}"))
