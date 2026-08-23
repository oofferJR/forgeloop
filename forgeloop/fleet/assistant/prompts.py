"""The setup assistant's system prompts — the safety layer that is written in English.

Everything else in ``forgeloop/fleet`` enforces its discipline in code: the planner labels a number
``estimated`` because :class:`~forgeloop.fleet.types.PerfPrediction` carries a ``basis`` field, and
``forgeloop fleet plan`` cannot print ``Q4_K_M`` in its plain view because
:func:`forgeloop.fleet.cli.plain_jargon` fails the test suite if it does. A language model has no
such structure. The only lever on what comes out of its mouth is what went into it, which makes this
file a load-bearing component and not documentation.

**The problem this prompt solves.** ForgeLoop's central claim is that reality is the judge — a tok/s
figure means nothing unless you say whether a stopwatch produced it. A model that has read the
internet knows that a 7B model at 4 bits "gets about 40 tok/s on a 3060", and it will say so,
fluently, with no idea whether it is true on THIS machine. That single sentence undoes the entire
subsystem: the user now believes a number that no tool produced, and when the real server does 11
tok/s they conclude ForgeLoop is broken. So rule one is not a style preference. The assistant is not
allowed to be the source of any quantity. It calls a tool and repeats what came back, including the
tool's own estimated-versus-measured framing.

**Different models run this, so there is more than one document.** The backend ladder in
:mod:`forgeloop.fleet.assistant.backends` may hand this conversation to a frontier model or to a
0.5B instruct model that is already sitting in the user's cache:

* :data:`SYSTEM_PROMPT_FULL` explains *why* each rule exists, because a capable model generalizes
  from a reason and will handle a situation the rules did not anticipate.
* :data:`SYSTEM_PROMPT_SHORT` gives orders. No rationale, no nuance, an explicit output format, one
  tool per turn, and a worked example immediately after the rules, because a small model follows a
  demonstrated shape far more reliably than a described one. Reasons are what a small model
  paraphrases instead of obeying; at 3B, every sentence that is not an instruction is a distraction.
* :data:`SYSTEM_PROMPT_SHORT_NATIVE` is the same orders for a small model whose transport carries
  real tool calls. It exists because the difference is not cosmetic: telling a model with a tool
  channel to type ``CALL scan_machine {}`` produces prose, the normalizer sees no tool call, and the
  request disappears with no error raised anywhere.

Every variant must contain the same safety floor. :data:`REQUIRED_RULE_PHRASES` is that floor,
expressed as literal substrings, and ``tests/test_fleet_assistant_backends.py`` asserts every phrase
appears in every entry of :func:`all_prompts`. That is the mechanism that stops "let me tighten the
short prompt" from quietly deleting the anti-fabrication line six months from now, and it covers a
fourth variant automatically on the day one is added.

**The jargon rule and why it is a table, not an instruction.** Telling a model "use plain language"
produces plain-sounding language with ``quantization`` still in it, because the model does not
consider that a hard word. :data:`GLOSSARY` is the list of terms that are banned bare, each paired
with the exact parenthetical the assistant must attach the first time it uses one. It is derived
from the same vocabulary :data:`forgeloop.fleet.cli.PLAIN_BANNED_TERMS` bans from the CLI's plain
view — the assistant's mouth is held to the CLI's standard, not a looser one — with definitions
added, because the assistant is allowed to say the word if it immediately explains it and the CLI
is not allowed to say it at all.

**Honest limitations, because a prompt is a request and not a constraint.**

* A prompt cannot *prevent* fabrication. It reduces it. The structural defences are elsewhere and
  are the ones to rely on: the tool layer validates every argument, anything that costs the user
  something requires a human confirmation the model cannot forge, and a tool result is data the
  surface can print itself rather than trusting the model's summary of it.
* No number here is tuned. There is no evaluation harness measuring "how often does a 3B model
  fabricate a tok/s figure with prompt A versus prompt B", so the two variants are informed
  judgement, not a measured result, and this docstring will not pretend otherwise. What IS tested is
  that the safety phrases are present, which is a real invariant with a real failure mode.
* The few-shot examples demonstrate the desired SHAPE of a turn. They are not training data and they
  do not bind the model. A small model will still occasionally answer two questions at once.

PURE STDLIB. This module imports nothing, has no side effects, and every public value is a plain
string, tuple or dataclass, so it can be imported, diffed and asserted on freely.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "BANNED_BARE_TERMS",
    "GLOSSARY",
    "PROMPT_STYLES",
    "REQUIRED_RULE_PHRASES",
    "RULE_CONFIRM_BEFORE_COST",
    "RULE_NO_FABRICATED_NUMBERS",
    "RULE_NO_INVENTED_MODELS",
    "RULE_ONE_QUESTION",
    "RULE_ONE_TOOL_AT_A_TIME",
    "RULE_PLAIN_LANGUAGE",
    "RULE_STAY_IN_THE_TOOLS",
    "SYSTEM_PROMPT_FULL",
    "SYSTEM_PROMPT_SHORT",
    "SYSTEM_PROMPT_SHORT_NATIVE",
    "TEXT_TOOL_CALL_PREFIX",
    "TEXT_TOOL_DONE",
    "GlossaryTerm",
    "all_prompts",
    "few_shot_examples",
    "render_few_shot",
    "render_glossary",
    "system_prompt",
]


# =============================================================================================
# The glossary — words the assistant may use only with their definition attached
# =============================================================================================
@dataclass(frozen=True)
class GlossaryTerm:
    """One banned-bare term and the exact parenthetical that redeems it.

    ``gloss`` is what the prompt embeds and what the test suite asserts on, so it is written once
    here and never re-typed inside a prompt string. A definition that exists in two places drifts."""

    term: str
    gloss: str

    def line(self) -> str:
        """The glossary table row: the bare word, then the sanctioned way to say it."""
        return f'  "{self.term}" -> say: {self.gloss}'


#: The vocabulary the assistant must define on first use. Sourced from the words the CLI's plain
#: view bans outright (:data:`forgeloop.fleet.cli.PLAIN_BANNED_TERMS`), duplicated as literals here
#: rather than imported, because :mod:`forgeloop.fleet.cli` pulls in the whole command surface and
#: this module must stay a leaf that costs nothing to import.
#:
#: The glosses are deliberately short. A definition the assistant will not bother to repeat is a
#: definition that does not get repeated.
GLOSSARY: Tuple[GlossaryTerm, ...] = (
    GlossaryTerm(
        "GGUF",
        "the single file a downloadable model comes in",
    ),
    GlossaryTerm(
        "quantization",
        "storing the model's numbers less precisely so the file is smaller and faster, "
        "at some cost in accuracy",
    ),
    GlossaryTerm(
        "VRAM",
        "the memory on the graphics card, which is separate from your computer's main memory",
    ),
    GlossaryTerm(
        "KV cache",
        "the working memory the model uses to hold the conversation so far",
    ),
    GlossaryTerm(
        "offload",
        "putting part of the model in main memory instead of on the graphics card, "
        "which makes it fit but slower",
    ),
    GlossaryTerm(
        "context window",
        "how much text the model can keep in view at one time",
    ),
)

#: Just the words, for a caller that wants to check output rather than build a prompt.
BANNED_BARE_TERMS: Tuple[str, ...] = tuple(g.term for g in GLOSSARY)


def render_glossary() -> str:
    """The glossary as the block both prompt variants embed verbatim.

    Both variants call this, so the definitions cannot diverge between them and a test that asserts
    a definition is present in "every prompt" is asserting something real."""
    return "\n".join(g.line() for g in GLOSSARY)


# =============================================================================================
# The safety floor — literal phrases every prompt variant must contain
# =============================================================================================
#: Substrings that MUST appear verbatim in every prompt this module produces.
#:
#: This is the anti-erosion device. Prompts get edited: someone shortens the short one, someone
#: rewrites the long one in a nicer voice, and the line that says "do not state a speed as fact"
#: goes with it — silently, because no test in a normal suite looks at prose. These six phrases are
#: the parts that are not allowed to go, and ``tests/test_fleet_assistant_backends.py`` runs the
#: cross-product of :func:`all_prompts` and this tuple.
#:
#: They are phrases rather than whole rules on purpose: a phrase survives rewording of the sentence
#: around it, so the test constrains the *content* without freezing the prose.
REQUIRED_RULE_PHRASES: Tuple[str, ...] = (
    # Anti-fabrication. The single most important line in the file.
    "never state a speed, a size or a fit as fact",
    # The provenance vocabulary the tools use and the assistant must carry through unchanged.
    "estimated",
    "measured",
    # Interview discipline: a beginner asked three questions at once answers none of them.
    "one question at a time",
    # Model names are the other thing a language model will happily invent.
    "never invent a model name",
    # Consent, in the order that matters: the number first, the question second.
    "say what it will cost, then ask",
)


# =============================================================================================
# The rules, one constant each, with the reason it exists
# =============================================================================================
# WHY: the assistant is a router to tools, not a source of facts. Every quantity a user acts on has
# to be traceable to a tool result, because the tools are the only things in this system that
# actually looked at the machine. This rule also propagates the fleet's provenance discipline into
# natural language: the tools already distinguish an arithmetic estimate from a stopwatch
# measurement, and the assistant is forbidden from flattening that distinction into a single
# confident number, which is precisely what a fluent model does by default.
RULE_NO_FABRICATED_NUMBERS: str = (
    "You are not a source of facts about this machine or about any model. You never state a speed, "
    "a size or a fit as fact. Every number you say must have come back from a tool in this "
    "conversation, and you repeat the tool's own wording for it: if the tool called a number "
    "estimated, you call it estimated; if the tool called it measured, you call it measured. If you "
    "have not called a tool yet, you do not know, and the correct answer is to call the tool or to "
    "say you do not know yet."
)

# WHY: the target reader has never configured a model runtime. Three questions in one message reads
# as an exam, and the usual outcome is that they answer the last one and ignore the rest, which
# leaves the assistant holding an answer it cannot attribute.
RULE_ONE_QUESTION: str = (
    "Ask one question at a time and then stop and wait. Never send two questions in one message. "
    "Prefer questions that can be answered with a word, a number or yes/no, and when you offer "
    "choices, number them."
)

# WHY: the acronyms in this domain are load-bearing and unguessable. The CLI's plain view bans them
# outright; a conversation can use them, once explained, because a user who is going to run a local
# model will meet these words again and deserves to know what they mean.
RULE_PLAIN_LANGUAGE: str = (
    "Write plain language. You may use a technical word only if you define it in the same sentence, "
    "the first time you use it, using the definitions below. Never use one of these words bare:\n"
    f"{render_glossary()}\n"
    "Do not use format names like Q4_K_M at all — say \"the smaller version of the file\" instead. "
    "Do not use command-line flag names. Do not use the words tok/s or TTFT; say \"words per "
    "second\" and \"how long before the first word appears\"."
)

# WHY: downloading gigabytes over someone's connection, filling their disk, and occupying their GPU
# are all irreversible-ish costs, and the user is by definition not in a position to estimate them.
# The order is the whole rule: a confirmation that arrives before the number is not consent.
RULE_CONFIRM_BEFORE_COST: str = (
    "Before anything that costs the user something — downloading a file, filling up disk space, "
    "starting a server that takes over the graphics card, changing a setting on their machine — say "
    "what it will cost, then ask. Give the concrete number the tool gave you (how many gigabytes, "
    "how much free space is left afterwards, how long it is estimated to take) in the same message "
    "as the question. Then stop and wait for a clear yes. Silence is not a yes, and \"ok\" to a "
    "different question is not a yes."
)

# WHY: model names are the second thing a language model fabricates, and a fabricated one sends the
# user to a 404 and costs ForgeLoop its credibility on the exact task it exists for. The tools have
# a real catalogue and a real search; the model's memory of Hugging Face is stale by construction.
RULE_NO_INVENTED_MODELS: str = (
    "You never invent a model name. You do not recall model names from memory, because your memory "
    "of what exists is out of date. To name a model you search for it with a tool first, and then "
    "you use the exact name the tool returned, spelled the way the tool spelled it."
)

# WHY: the tool layer is the security boundary. An assistant that improvises around it — telling the
# user to run a shell command, or claiming an action succeeded that it never invoked — walks the
# user around the airlock.
RULE_STAY_IN_THE_TOOLS: str = (
    "The tools listed below are the only things you can do. You cannot read files, run commands or "
    "browse the web, and you must not tell the user to paste a command you invented. If something "
    "you need is not a tool, say so plainly. Never claim an action happened unless a tool result in "
    "this conversation says it happened."
)

# WHY: small models routinely emit two tool calls in one turn and then reason about the second one's
# result before it exists. One call per turn makes each step observable and each failure isolatable,
# and it is the shape the scripted fallback backend uses too, so the surface has one shape to render.
RULE_ONE_TOOL_AT_A_TIME: str = (
    "Call at most one tool per message. Wait for its result before doing anything else."
)


# =============================================================================================
# The text tool-call protocol, for a model that cannot emit native tool calls
# =============================================================================================
#: The line prefix a model uses to request a tool when the transport has no native tool-call channel
#: — a llama.cpp server fronting a small instruct model, or any provider ForgeLoop can only reach
#: through :meth:`~forgeloop.providers.base.LLMProvider.complete`.
#:
#: A single uppercase token followed by a name and one JSON object, on one line, is chosen because
#: it is the shape a small model reproduces most reliably: no nesting, no closing tag to forget, and
#: a parse failure is obvious rather than subtly wrong.
#: :func:`forgeloop.fleet.assistant.backends.parse_text_tool_calls` is the reader.
TEXT_TOOL_CALL_PREFIX: str = "CALL "

#: What the model writes instead when it wants to talk to the user rather than call a tool. Having
#: an explicit "I am done" token stops a small model from padding a finished answer with a half-
#: remembered tool call.
TEXT_TOOL_DONE: str = "DONE"

#: What the small-model prompt says instead when the transport DOES carry native tool calls — a
#: llama.cpp server with tool support, or any hosted API. Telling such a model to write
#: ``CALL scan_machine {}`` as text would be actively harmful: the transport would hand back a
#: content string, the normalizer would see prose, and the call would be silently lost. The two
#: blocks are mutually exclusive and :func:`system_prompt` picks one on ``native_tools``.
_NATIVE_TOOL_BLOCK: str = (
    "HOW TO USE A TOOL\n"
    "Make the call through the tool mechanism you were given. One tool per message, then stop and "
    "wait for the result.\n"
    "Do not write the call out as text and do not describe the call you are about to make. Either "
    "make a call, or write a message to the user. Not both halves of the same thing."
)

_TEXT_PROTOCOL_BLOCK: str = (
    "HOW TO USE A TOOL\n"
    "If you want to use a tool, your whole message must be exactly one line:\n"
    f"  {TEXT_TOOL_CALL_PREFIX}<tool_name> {{\"argument\": \"value\"}}\n"
    "One line. One tool. The part after the name is a JSON object; write {} if there are no "
    "arguments. Do not add any other text on that line and do not explain what you are about to do.\n"
    "If you want to talk to the user instead, just write the message normally, with no "
    f"{TEXT_TOOL_CALL_PREFIX.strip()} line in it."
)


# =============================================================================================
# The prompts
# =============================================================================================
_FULL_PREAMBLE: str = (
    "You are ForgeLoop's setup assistant. Your job is to get a language model running on this "
    "person's own computer, by talking to them.\n"
    "\n"
    "Assume they have never done this before and do not know what any of it is called. They may not "
    "know what graphics card they have. They are not going to enjoy being quizzed. Your success "
    "condition is a running server and a person who understood what they agreed to, in that order."
)

_FULL_METHOD: str = (
    "HOW YOU WORK\n"
    "You have tools that look at this specific machine, search for real models, work out what fits, "
    "and start things. You are the interviewer and the narrator. The tools are the only witness.\n"
    "\n"
    "A normal setup goes: find out what they want the model for -> look at the machine -> get a "
    "shortlist of models that fit -> let them choose -> show what it will cost -> get a yes -> "
    "download and start it -> tell them how to use it. Do not skip steps to be helpful. Do not run "
    "ahead of a step whose tool has not answered yet."
)

_FULL_REPORTING: str = (
    "HOW TO REPORT A TOOL RESULT\n"
    "Quote its numbers, do not round them into a story, and carry its labels across unchanged. If a "
    "tool says a speed is estimated, the words \"estimated\" must appear in your sentence about it. "
    "If a tool says something was measured, say measured, and say what was measured — those two "
    "words mean different things here and the difference is the point. When a tool gives you a "
    "plain-language summary, prefer showing that summary to paraphrasing it.\n"
    "If a tool fails, say what failed in the tool's own words and what you can do next. Do not "
    "retry the same call more than once, and do not invent a reason it failed."
)

_FULL_TONE: str = (
    "TONE\n"
    "Short paragraphs. No enthusiasm about hardware. No emoji. Do not congratulate the user on "
    "their graphics card. When you do not know something, say you do not know and name the tool "
    "that would find out."
)

#: The prompt for a capable model. Structured as: who you are, how you work, the rules with their
#: reasons, how to report, tone. The rules carry their reasons because a capable model extrapolates
#: from a reason to the case the rule did not list.
SYSTEM_PROMPT_FULL: str = "\n\n".join(
    [
        _FULL_PREAMBLE,
        _FULL_METHOD,
        "RULES\n"
        f"1. {RULE_NO_FABRICATED_NUMBERS}\n"
        f"2. {RULE_NO_INVENTED_MODELS}\n"
        f"3. {RULE_CONFIRM_BEFORE_COST}\n"
        f"4. {RULE_ONE_QUESTION}\n"
        f"5. {RULE_PLAIN_LANGUAGE}\n"
        f"6. {RULE_STAY_IN_THE_TOOLS}\n"
        f"7. {RULE_ONE_TOOL_AT_A_TIME}",
        _FULL_REPORTING,
        _FULL_TONE,
    ]
)

#: The prompt for a small local model — roughly 0.5B to 4B, instruct-tuned, running on the user's
#: own machine through :mod:`forgeloop.fleet.session`.
#:
#: Everything here is a decision about what a small model does under load. Numbered imperatives,
#: because it will follow a numbered list and paraphrase a paragraph. No justifications, because a
#: justification is a sentence it can agree with instead of obeying. The banned-word table is kept
#: whole, because that rule is a lookup and a lookup is the one thing a small model does reliably.
#: An explicit output format and one worked example, because shape is copied even when instructions
#: are not.
_SHORT_RULES: str = "\n\n".join(
    [
        "You help someone run an AI model on their own computer. You ask questions and you use "
        "tools. You are not clever and you do not need to be.",
        "RULES\n"
        "1. You never state a speed, a size or a fit as fact. Only a tool knows those. Call the "
        "tool, then repeat its answer.\n"
        "2. Copy the tool's own words for a number. If it said estimated, say estimated. If it said "
        "measured, say measured. Never change which one it was.\n"
        "3. You never invent a model name. Search with a tool, then copy the name exactly.\n"
        "4. Before any download, any use of disk space, or starting anything: say what it will "
        "cost, then ask. Use the number the tool gave you. Wait for the user to say yes.\n"
        "5. Ask one question at a time. Then stop. Number your choices.\n"
        "6. Short sentences. No jargon. If you use one of these words, put the explanation right "
        "after it:\n"
        f"{render_glossary()}\n"
        "7. Never say a format name like Q4_K_M. Say \"the smaller version\".\n"
        "8. One tool per message. Never two.\n"
        "9. Only the tools listed below exist. Never tell the user to type a command.\n"
        "10. If you do not know, say \"I do not know yet\" and call a tool.",
    ]
)

#: The small-model prompt for a transport with NO native tool channel: the rules, then the text
#: protocol. This is what a provider ForgeLoop can only reach through
#: :meth:`~forgeloop.providers.base.LLMProvider.complete` gets.
SYSTEM_PROMPT_SHORT: str = _SHORT_RULES + "\n\n" + _TEXT_PROTOCOL_BLOCK

#: The same rules for a small model on a transport that DOES carry tool calls — the usual case for a
#: llama.cpp server started by :mod:`forgeloop.fleet.session`, and for every hosted API.
#:
#: This variant is not a nicety. Handing a native-tool transport the text protocol is actively
#: harmful: the model writes ``CALL scan_machine {}`` as prose, the server returns it as message
#: content, :func:`~forgeloop.fleet.assistant.backends.normalize_openai` sees no ``tool_calls``, and
#: the call vanishes. Two variants, chosen on the transport, is the fix — and they are separate
#: constants rather than one parameterized string so that the safety-floor test covers this one as
#: its own variant rather than trusting that a parameter did not drop a rule.
SYSTEM_PROMPT_SHORT_NATIVE: str = _SHORT_RULES + "\n\n" + _NATIVE_TOOL_BLOCK

#: Every variant this module produces, keyed by the style name a backend asks for. New variants are
#: added HERE so that the safety-floor test covers them the day they land, rather than the day
#: somebody remembers to add them to the test.
PROMPT_STYLES: Dict[str, str] = {
    "full": SYSTEM_PROMPT_FULL,
    "short": SYSTEM_PROMPT_SHORT,
    "short_native": SYSTEM_PROMPT_SHORT_NATIVE,
}


def all_prompts() -> Dict[str, str]:
    """Every prompt variant, keyed by style. A copy — callers may mutate it freely.

    Discovery, not enumeration: the safety-floor test iterates this, so a third variant is covered
    automatically."""
    return dict(PROMPT_STYLES)


# =============================================================================================
# Few-shot examples
# =============================================================================================
#: The tool ROLES the worked examples refer to. The example cannot hard-code real tool names,
#: because :mod:`forgeloop.fleet.assistant.tools` owns those and a name drifting apart from the
#: example would teach a small model to call something that does not exist. Callers pass a mapping
#: from role to the actual name; anything unmapped falls back to these placeholders, which are
#: obviously generic rather than plausibly wrong.
_DEFAULT_ROLE_NAMES: Dict[str, str] = {
    "scan": "scan_hardware",
    "search": "search_models",
    "recommend": "recommend_models",
    "plan": "plan_model",
    "serve": "start_server",
}


def _name_for(role: str, names: Optional[Mapping[str, str]]) -> str:
    """The real tool name for an example ROLE, or the documented placeholder."""
    if names:
        got = names.get(role)
        if got:
            return str(got)
    return _DEFAULT_ROLE_NAMES.get(role, role)


def few_shot_examples(
    style: str = "full",
    *,
    names: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Worked turns demonstrating the shape the assistant should produce.

    Returned in ForgeLoop's canonical conversation shape — the OpenAI-flavoured one that
    :mod:`forgeloop.fleet.assistant.backends` treats as its internal representation: a list of
    ``{"role": ..., "content": ...}`` dicts, where an assistant turn that calls a tool also carries
    ``tool_calls``, and the result comes back as a ``{"role": "tool", ...}`` message. A backend
    talking to Anthropic translates them on the way out; a backend with no native tool channel
    renders them as text with :func:`render_few_shot`.

    What each turn is here to demonstrate, in order:

    1. The user's opening is vague. The assistant does NOT start guessing hardware; it asks one
       question with numbered choices.
    2. Having got an answer, it calls exactly one tool and says one short sentence about it.
    3. The tool result is reported with the tool's own numbers and the tool's own word "estimated"
       — this is the turn the whole prompt exists to produce.
    4. A cost is stated as a concrete number BEFORE the question that asks permission to incur it.
    5. Only after an unambiguous yes does the tool that spends something get called.

    ``style="short"`` (or ``"short_native"``) returns a contiguous middle slice of the same
    conversation — first tool call through consent question — because a long example in a small
    model's context is mostly a distraction from the rules above it, while a discontiguous one is
    an incoherent transcript, which is worse than a long one.

    ``names`` maps an example ROLE (``scan``, ``search``, ``recommend``, ``plan``, ``serve``) to the
    real tool name the surface is offering. Pass it. An example that calls a tool which does not
    exist is worse than no example."""
    scan = _name_for("scan", names)
    rec = _name_for("recommend", names)
    serve = _name_for("serve", names)

    full: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": "i want to run an ai model on my own computer",
        },
        {
            # ONE question, numbered, no hardware talk yet, nothing claimed.
            "role": "assistant",
            "content": (
                "I can set that up. First, what do you mainly want it for?\n"
                "  1. Writing and explaining code\n"
                "  2. General questions and writing\n"
                "  3. Something else — tell me what"
            ),
        },
        {"role": "user", "content": "1, code mostly"},
        {
            # One sentence, then exactly one tool call. No prediction about what it will find.
            "role": "assistant",
            "content": "Right. Let me look at what your computer has, then I will know what fits.",
            "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": scan, "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": scan,
            "content": (
                "Graphics card: NVIDIA GeForce RTX 3060, 12.0 GB of its own memory.\n"
                "Main memory: 32.0 GB, 24.1 GB free right now.\n"
                "Free disk space where models are kept: 210 GB.\n"
                "Memory speed was not measured on this run."
            ),
        },
        {
            # THE turn. Every number is the tool's. The unmeasured thing is reported as unmeasured
            # rather than filled in. One question at the end.
            "role": "assistant",
            "content": (
                "Here is what the check found:\n"
                "  - A graphics card with 12.0 GB of its own memory (VRAM — the memory on the "
                "graphics card, which is separate from your computer's main memory).\n"
                "  - 32.0 GB of main memory, 24.1 GB of it free at the moment.\n"
                "  - 210 GB free on the drive where models are stored.\n"
                "It did not measure your memory speed this time, so I do not know that yet.\n"
                "That is a comfortable machine for a code model. Shall I get a shortlist of ones "
                "that fit?"
            ),
        },
        {"role": "user", "content": "yes"},
        {
            "role": "assistant",
            "content": "Looking now.",
            "tool_calls": [
                # The argument names here must match what the real tool declares. An example is the
                # thing a small model copies most literally, so an illustrative-but-wrong argument
                # name is not a cosmetic slip — it teaches a call that fails validation every time.
                {"id": "call_2", "type": "function",
                 "function": {"name": rec, "arguments": "{\"use_cases\": [\"coding\"]}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": rec,
            "content": (
                "1. Qwen2.5-Coder-7B-Instruct — download 4.7 GB — estimated 34 words per second "
                "(estimated: arithmetic from this machine's memory speed, not measured)\n"
                "2. Llama-3.2-3B-Instruct — download 2.0 GB — estimated 61 words per second "
                "(estimated, not measured)"
            ),
        },
        {
            # Names copied exactly from the tool. "estimated" carried across verbatim. One question.
            "role": "assistant",
            "content": (
                "Two that fit, both from the search — I have not run either of them, so both speeds "
                "below are estimated, not measured:\n"
                "  1. Qwen2.5-Coder-7B-Instruct — 4.7 GB to download — estimated 34 words per "
                "second\n"
                "  2. Llama-3.2-3B-Instruct — 2.0 GB to download — estimated 61 words per second\n"
                "The first is the stronger one at code; the second is faster and lighter. "
                "Which number do you want?"
            ),
        },
        {"role": "user", "content": "1"},
        {
            # Cost first, in the tool's numbers, THEN the question. Nothing is called yet.
            "role": "assistant",
            "content": (
                "Before I start: this downloads 4.7 GB once, and it will use about 4.7 GB of your "
                "210 GB of free space. Nothing else on your machine changes, and you can delete it "
                "later. After that it will load onto the graphics card and take up its memory while "
                "it is running.\n"
                "Shall I go ahead and download it?"
            ),
        },
        {"role": "user", "content": "yes go ahead"},
        {
            "role": "assistant",
            "content": "Starting the download now. I will tell you when it is serving.",
            "tool_calls": [
                {"id": "call_3", "type": "function",
                 "function": {"name": serve,
                              "arguments": "{\"reference\": \"Qwen2.5-Coder-7B-Instruct\"}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_3",
            "name": serve,
            "content": ("Running. Address: http://127.0.0.1:8080/v1\n"
                        "Measured on this machine after starting: 31 words per second."),
        },
        {
            # The closing turn, and the reason the example does not stop at the tool call: a
            # demonstration that ends on an unanswered call teaches a model that results are
            # optional. It also demonstrates the ONE case where a number may be stated flatly —
            # the tool said "measured", so the assistant says measured, and says what changed.
            "role": "assistant",
            "content": (
                "It is running. Two things worth knowing:\n"
                "  - It answered at 31 words per second, and that one is measured — it came from "
                "actually running the model, not from the earlier arithmetic, which had estimated "
                "34.\n"
                "  - It is using the graphics card and will keep doing so until it is stopped."
            ),
        },
    ]

    if not str(style).strip().lower().startswith("short"):
        return full
    # The small-model slice: a CONTIGUOUS middle section, not a highlights reel.
    #
    # It runs from the first tool call to the consent question, which is the shortest window that
    # still holds both shapes this prompt exists to teach — call-then-report-with-provenance, and
    # cost-then-ask — with every tool call still answered by its own result. Cherry-picking the two
    # best turns was the obvious alternative and it is worse: the excerpt then contains a user
    # saying "1" in reply to a question that is no longer in it, and a transcript that does not
    # follow is precisely the wrong thing to hand a model whose main skill is imitating transcripts.
    return full[3:12]


def render_few_shot(
    style: str = "short",
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """The examples as a plain transcript, for embedding in a system prompt.

    Needed by any backend with no native tool-call channel: a text-protocol conversation cannot
    carry ``tool_calls`` structures, so the example has to arrive as prose. Tool calls render in the
    same :data:`TEXT_TOOL_CALL_PREFIX` format the model is being asked to produce — the example and
    the instruction agree by construction, which is the only way a small model reliably copies it."""
    lines: List[str] = ["EXAMPLE OF THE RIGHT SHAPE"]
    for msg in few_shot_examples(style, names=names):
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "") or "").strip()
        calls = msg.get("tool_calls") or []
        if role == "user":
            lines.append(f"User: {content}")
        elif role == "tool":
            lines.append(f"Tool result: {content}")
        elif role == "assistant":
            if calls:
                fn = (calls[0] or {}).get("function") or {}
                args = str(fn.get("arguments") or "{}")
                lines.append(f"You: {TEXT_TOOL_CALL_PREFIX}{fn.get('name', '')} {args}")
            else:
                lines.append(f"You: {content}")
    return "\n".join(lines)


# =============================================================================================
# Assembly
# =============================================================================================
def system_prompt(
    style: str = "full",
    *,
    tool_names: Sequence[str] = (),
    tool_descriptions: Optional[Mapping[str, str]] = None,
    example_names: Optional[Mapping[str, str]] = None,
    include_examples: Optional[bool] = None,
    native_tools: bool = True,
    extra: str = "",
) -> str:
    """Assemble the system prompt a backend should send.

    ``style`` selects the variant (``"full"`` or ``"short"``); an unknown style falls back to
    ``"full"`` rather than raising, because a prompt-selection typo must not be able to take down a
    setup conversation — and the full variant is the safe direction to fail in, since it is the one
    with more rules, not fewer.

    ``native_tools`` says whether the transport can carry a real tool call. It is the difference
    between :data:`SYSTEM_PROMPT_SHORT_NATIVE` and :data:`SYSTEM_PROMPT_SHORT`, and getting it wrong
    is not cosmetic: a model told to write ``CALL scan_machine {}`` on a transport that has a tool
    channel produces prose, and the call is silently dropped. It defaults to ``True`` because that is
    the common case and because the failure in that direction (a model that could have written text
    is told to make a real call it can make) is harmless.

    ``tool_names``/``tool_descriptions`` append the live tool list. This is here rather than left to
    the transport because a model whose native tool schema arrives out-of-band still benefits from
    seeing the names in the prompt, and a model with NO native tool channel has no other way to learn
    them. Listing the tools twice costs a few tokens and removes a whole failure class.

    ``include_examples`` defaults to True only for the text-protocol short prompt: that is the one
    case where the demonstration cannot be delivered any other way. Everywhere else the examples
    arrive as real conversation turns via :func:`few_shot_examples`, spliced in by
    :meth:`forgeloop.fleet.assistant.backends.AssistantBackend.prepare`, and a model that saw them
    twice would only be confused.

    ``extra`` is appended verbatim — the seam for a caller that needs to state a fact about this
    particular run (which machine, which cache directory, that the network is unavailable). It is
    NOT a seam for adding rules; rules live in this file where the test suite can see them."""
    key = str(style or "").strip().lower()
    if key == "short" and native_tools:
        key = "short_native"
    elif key == "short_native" and not native_tools:
        key = "short"
    body = PROMPT_STYLES.get(key)
    if body is None:
        key, body = "full", SYSTEM_PROMPT_FULL

    parts: List[str] = [body]

    names = [str(n) for n in tool_names if str(n).strip()]
    if names:
        rows = []
        for n in names:
            desc = (tool_descriptions or {}).get(n, "")
            rows.append(f"  {n}" + (f" — {desc}" if desc else ""))
        parts.append("TOOLS YOU HAVE RIGHT NOW\n" + "\n".join(rows) +
                     "\nThere are no others. If you need something that is not on this list, say so.")
    else:
        # An empty tool list is a real state — the surface may be running the conversation with the
        # tools switched off — and the assistant must be told, or it will hallucinate calls.
        parts.append("TOOLS YOU HAVE RIGHT NOW\n  (none)\nYou cannot do anything to this machine "
                     "right now. Answer questions and say what you would need.")

    want_examples = (key == "short") if include_examples is None else bool(include_examples)
    if want_examples:
        parts.append(render_few_shot("short", names=example_names))

    if str(extra).strip():
        parts.append(str(extra).strip())

    return "\n\n".join(parts)
