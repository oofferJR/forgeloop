/**
 * chat.js — the reason a non-technical person opens this application.
 *
 * ## What it has to get right, and why each one is not optional here
 *
 * **Streaming.** This machine has a model that answers at about two tokens a second. A chat that
 * renders nothing until the response is complete looks broken for the better part of a minute, and
 * the user's next action is to press the button again. The backend already emits one
 * `UiEvent::Token` per delta; this screen appends each one as it lands.
 *
 * **Reasoning, shown separately and collapsed.** A reasoning model emits a long chain of thought
 * before any visible answer. A window that shows nothing during it is indistinguishable from a
 * hang; a window that dumps it inline answers a question with the model's scratch work. The backend
 * already made the split — `forgeloop/fleet/bench.py` owns the rules and `chat.rs` mirrors them,
 * emitting `UiEvent::Reasoning` as its own variant — so the only decision left here is where to put
 * it: behind a disclosure that is collapsed by default, with a live character count on the summary
 * so that "it is thinking" is visible without the thought being in the way.
 *
 * **A stop button that stops.** `cancel_chat` cancels the in-flight HTTP stream on the Rust side;
 * this is not a UI-only "hide the output" button. A cancel is not a failure and is not rendered as
 * one — it arrives as `Done { reason: "cancelled" }` and the partial answer stays on screen, because
 * the user asked for it to stop, not for it to be thrown away.
 *
 * **Measured, and visibly so.** Nearly every number in this application is an estimate and wears a
 * badge saying so. The decode rate on this screen is not: it comes from `serve --json`'s `measured`
 * block, produced by timing an actual generation on this machine. It gets its own marker, styled
 * differently from `est.`, because the whole point of being scrupulous about the distinction is that
 * the rare measured number should look different.
 *
 * ## Rendering model output
 *
 * **Nothing the model writes is ever HTML.** {@link renderMarkdown} builds DOM nodes with
 * `createElement` and `textContent` and there is no string-to-HTML path anywhere in it — not an
 * escaped one, not a sanitised one. That is stronger than "escape first, then transform", and
 * deliberately so: escape-then-transform is correct only while every branch remembers to escape, and
 * it takes one `${language}` interpolated into a class name to lose it. The consequence of losing it
 * here is not a defaced page. Tauri injects its IPC bridge into this document (that is what
 * `lib/ipc.js` talks to), so a `<script>` that a model emitted — from a web page it was quoting,
 * from a training set, from a user pasting an attack into their own chat — would run with the IPC
 * surface of an application that can start processes on this machine. The app's CSP
 * (`script-src 'self'`) would stop an inline script today; this does not depend on that holding.
 *
 * **And it is tested by attack, not only by grep.** `tests/test_desktop_xss.py` runs
 * {@link renderMarkdown} on a DOM shim with no HTML parser in it and feeds it
 * `<img src=x onerror=...>`, a `<script>` whose body calls `invoke`, a `javascript:` href, an
 * attribute break-out and a `</pre>` inside a fence, then asserts that the only elements the
 * renderer *created* are ones it names itself — and, separately, that the markup is still visible
 * as text, because a renderer that silently dropped it would pass the first check and be a
 * different bug. The grep for `innerHTML` in `test_desktop_shell.py` stays; it is the cheaper half
 * and it does not survive somebody using a sink it has never heard of.
 *
 * (The bridge global is deliberately not named here. `tests/test_desktop_shell.py` asserts it
 * appears in exactly one module, so that "ipc.js is the only boundary to Rust" is checkable rather
 * than conventional — and a mention in a comment is indistinguishable from a use to a grep.)
 *
 * The renderer is small on purpose and its limits are stated at {@link renderMarkdown}. A chat window
 * needs code blocks to be copyable and lists to be readable; it does not need tables, footnotes or
 * images, and every construct it does not implement is one that cannot be got wrong.
 *
 * ## Why the conversation and its stream live outside `mount`
 *
 * See {@link CONVERSATION} and {@link ensureWired}. Briefly: the router destroys a screen the moment
 * you navigate away, which is right for DOM and listeners and wrong for a two-minute generation.
 * The transcript and the in-flight stream are held at module scope and the mounted screen renders
 * them, so stepping over to Run to check the server and coming back does not put a hole in the
 * middle of an answer.
 */

import {
  button,
  caption,
  copyField,
  el,
  emptyState,
  errorNotice,
  labelledValue,
  panel,
} from "../lib/components.js";
import { count, duration, isKnown, tps } from "../lib/format.js";
import { COMMANDS, EVENT_KINDS, invoke, isOk, isTauri, listenEvents } from "../lib/ipc.js";
import { hashFor } from "../lib/router.js";
import { launchRecord } from "./run.js";

// =================================================================================================
// State that outlives the screen
// =================================================================================================

/**
 * @typedef {Object} Message
 * @property {"user"|"assistant"} role
 * @property {string} content        visible text; for an assistant turn this accumulates from tokens
 * @property {string} reasoning      chain-of-thought, accumulated separately. Never sent back.
 * @property {boolean} streaming
 * @property {string} [streamId]
 * @property {string} [doneReason]   `done` | `endOfStream` | `cancelled`
 * @property {string} [finishReason] the server's own, passed through
 * @property {number} [elapsedS]     wall clock for the turn, measured here
 * @property {import("../lib/ipc.js").IpcError} [error]
 * @property {object} [nodes]        the DOM handles for the current mount, or undefined when unmounted
 */

/**
 * The transcript.
 *
 * Kept at module scope so that leaving this screen and coming back does not throw it away. The
 * router tears a screen down completely when you navigate away — that is what stops a departed
 * screen appending into a detached node forever — so anything that should outlive a navigation has
 * to live outside the mount, and a conversation plainly should.
 *
 * Keyed by the supervisor's run id and **cleared when that changes**. A transcript from a previous
 * model is not this model's conversation: the window it was built for is gone, the model that wrote
 * half of it is gone, and resending it would be silently asking a different model to continue
 * somebody else's answer.
 *
 * @type {{run: number|null, messages: Message[]}}
 */
const CONVERSATION = { run: null, messages: [] };

/** The one stream in flight, if any. Module scope for the same reason as the transcript. */
const INFLIGHT = {
  /** @type {string|null} */ streamId: null,
  /** @type {Message|null} */ message: null,
  startedAt: 0,
};

/** The last session snapshot seen, so a fresh mount paints before its own status call returns. */
const SESSION = { status: /** @type {object|null} */ (null) };

/**
 * Whoever is currently rendering the state above. Zero or one, in practice — a Set because
 * "there is no screen mounted" has to be a normal case and not a null check at every call site.
 *
 * @type {Set<(what: string, message?: Message) => void>}
 */
const WATCHERS = new Set();

function notify(what, message) {
  for (const watcher of WATCHERS) {
    try {
      watcher(what, message);
    } catch (error) {
      // A render fault in one watcher must not stop the state from being updated for the next
      // event; the alternative is a transcript that silently stops growing after one bad token.
      console.error("[chat] watcher threw", error);
    }
  }
}

/** Reset the transcript for a new session. See {@link CONVERSATION}. */
function adoptRun(run) {
  const id = run === undefined ? null : run;
  if (CONVERSATION.run === id) return;
  CONVERSATION.run = id;
  CONVERSATION.messages = [];
  INFLIGHT.streamId = null;
  INFLIGHT.message = null;
}

/**
 * @type {Promise<import("../lib/ipc.js").Result<() => void>>|null}
 */
let wired = null;

/**
 * Subscribe to the event channel once, for the lifetime of the window, and never unsubscribe.
 *
 * **This is a deliberate exception to the router's teardown discipline, and it is worth stating
 * plainly rather than hiding.** Every other subscription in this app is torn down with its screen,
 * because a screen that keeps listening keeps painting into a detached DOM. This one does not touch
 * the DOM at all: it appends to {@link CONVERSATION} and calls {@link notify}, and when nothing is
 * mounted there are no watchers and nothing happens beyond the string concatenation.
 *
 * The alternative is worse in a way that is specific to this machine. A generation here takes
 * minutes. If the subscription died with the screen, then walking over to the Run screen to check
 * on the server — which is exactly what somebody watching a slow answer does — would drop every
 * token emitted while they were away, and they would come back to an answer with a hole in the
 * middle and no indication there was one. Losing data silently to preserve a lifecycle rule is the
 * wrong trade.
 *
 * The cost is one listener, installed the first time Chat is opened (this module is lazily imported
 * by the router, so it does not exist before then) and held until the window closes. It is bounded,
 * it is idempotent, and the buffer it feeds is the conversation the user is looking at.
 */
async function ensureWired() {
  if (wired) return wired;
  wired = listenEvents({
    [EVENT_KINDS.TOKEN]: (event) => {
      if (!INFLIGHT.message || event.stream !== INFLIGHT.streamId) return;
      INFLIGHT.message.content += event.text;
      notify("token");
    },
    [EVENT_KINDS.REASONING]: (event) => {
      if (!INFLIGHT.message || event.stream !== INFLIGHT.streamId) return;
      INFLIGHT.message.reasoning += event.text;
      notify("reasoning");
    },
    [EVENT_KINDS.DONE]: (event) => {
      if (!INFLIGHT.message || event.stream !== INFLIGHT.streamId) return;
      finishTurn({ doneReason: event.reason, finishReason: event.finishReason });
    },
    [EVENT_KINDS.ERROR]: (event) => {
      // Chat-scoped errors only. A session error (`run` set, `stream` null) belongs to the Run
      // screen, which renders it with the server's own log tail beside it.
      if (!event.stream || event.stream !== INFLIGHT.streamId || !INFLIGHT.message) return;
      const payload = event.error || {};
      INFLIGHT.message.error = {
        code: typeof payload.code === "string" ? payload.code : "internal",
        message: payload.message || "The answer stopped part way.",
        detail: Array.isArray(payload.detail) ? payload.detail.join("\n") : undefined,
        retryable: payload.code === "transport",
      };
      finishTurn({});
    },
    [EVENT_KINDS.STATUS]: (event) => {
      SESSION.status = event.status;
      adoptRun(event.status && event.status.run);
      // The endpoint went away underneath an answer. The stream is already finished on the Rust
      // side (`ModelSupervisor` cancels everything when it stops a model); this is the transcript
      // catching up rather than waiting for a terminal event that will not come.
      if (INFLIGHT.message && !isReady()) finishTurn({});
      notify("status");
    },
  });
  return wired;
}

/** Close out the in-flight turn. Safe to call when there is none. */
function finishTurn({ doneReason, finishReason }) {
  const message = INFLIGHT.message;
  if (!message) return;
  message.streaming = false;
  message.doneReason = doneReason;
  message.finishReason = finishReason;
  message.elapsedS = INFLIGHT.startedAt ? (performance.now() - INFLIGHT.startedAt) / 1000 : undefined;
  INFLIGHT.message = null;
  INFLIGHT.streamId = null;
  INFLIGHT.startedAt = 0;
  notify("done", message);
}

/** Is there a live endpoint to send to? The single condition the composer is gated on. */
function isReady() {
  const s = SESSION.status;
  return Boolean(s && s.state === "ready" && s.endpoint);
}

// =================================================================================================
// Screen-local styles
// =================================================================================================

/**
 * See the note on the same helper in `run.js`: these are this screen's own styles, adopted through
 * CSSOM because the app's `style-src 'self'` blocks a `<style>` element's contents, and the shared
 * sheet is for the shared vocabulary. Every colour here is a token or a `color-mix()` over one, so
 * the palette stays generated from `forgeloop/tui/theme.py`.
 */
const STYLES = `
.flc-transcript {
  display: flex;
  flex-direction: column;
  gap: var(--fl-space-4);
  min-height: 220px;
  max-height: min(58vh, 720px);
  overflow: auto;
  overscroll-behavior: contain;
  padding: var(--fl-space-1);
}
.flc-turn { display: flex; flex-direction: column; gap: var(--fl-space-2); min-width: 0; }
.flc-turn__who {
  font-size: var(--fl-fs-xs);
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--fl-text-dim);
}
.flc-turn--user .flc-bubble {
  background: color-mix(in srgb, var(--fl-accent) 10%, var(--fl-bg-panel));
  border-color: color-mix(in srgb, var(--fl-accent) 35%, transparent);
}
.flc-bubble {
  border: 1px solid var(--fl-line-hairline);
  border-radius: var(--fl-radius);
  background: var(--fl-bg-panel);
  padding: var(--fl-space-3);
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: var(--fl-space-2);
}
.flc-md { display: flex; flex-direction: column; gap: var(--fl-space-2); min-width: 0; }
.flc-p {
  margin: 0;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.flc-list { margin: 0; padding-inline-start: var(--fl-space-5); line-height: 1.6; }
.flc-list li { margin: var(--fl-space-1) 0; overflow-wrap: anywhere; }
.flc-inline-code {
  font-family: var(--fl-font-mono);
  font-size: 0.94em;
  padding: 1px 4px;
  border-radius: var(--fl-radius-sm);
  background: var(--fl-bg-sunken);
  color: var(--fl-text);
}
.flc-think { border: 1px dashed var(--fl-line); border-radius: var(--fl-radius); }
.flc-think > summary {
  cursor: pointer;
  padding: var(--fl-space-2) var(--fl-space-3);
  font-size: var(--fl-fs-sm);
  color: var(--fl-text-muted);
  list-style: none;
}
.flc-think > summary::-webkit-details-marker { display: none; }
.flc-think > summary::before { content: "\\25B8 "; color: var(--fl-text-dim); }
.flc-think[open] > summary::before { content: "\\25BE "; }
.flc-think__body {
  margin: 0;
  padding: 0 var(--fl-space-3) var(--fl-space-3);
  font-family: var(--fl-font-mono);
  font-size: var(--fl-fs-sm);
  line-height: 1.6;
  color: var(--fl-text-muted);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  max-height: 320px;
  overflow: auto;
  overscroll-behavior: contain;
}
.flc-waiting {
  display: inline-flex;
  align-items: center;
  gap: var(--fl-space-2);
  color: var(--fl-text-muted);
  font-size: var(--fl-fs-sm);
}
.flc-waiting__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--fl-accent);
  animation: flc-pulse 1400ms ease-in-out infinite;
}
@keyframes flc-pulse { 0%, 100% { opacity: 0.25; } 50% { opacity: 1; } }
.flc-caret {
  display: inline-block;
  width: 7px;
  height: 1em;
  vertical-align: text-bottom;
  background: var(--fl-cursor);
  animation: flc-blink 1000ms steps(2, start) infinite;
}
@keyframes flc-blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
.flc-composer { display: flex; flex-direction: column; gap: var(--fl-space-2); }
.flc-input {
  width: 100%;
  min-height: 76px;
  max-height: 220px;
  resize: vertical;
  padding: var(--fl-space-3);
  border: 1px solid var(--fl-line);
  border-radius: var(--fl-radius);
  background: var(--fl-bg-sunken);
  color: var(--fl-text);
  font-family: var(--fl-font);
  font-size: var(--fl-fs-md);
  line-height: 1.55;
}
.flc-input:focus-visible { outline: 2px solid var(--fl-accent); outline-offset: 1px; }
.flc-actions { display: flex; align-items: center; gap: var(--fl-space-2); flex-wrap: wrap; }
.flc-actions__spacer { flex: 1; }
.flc-hint { color: var(--fl-text-dim); font-size: var(--fl-fs-xs); line-height: 1.5; }
.flc-stats { display: flex; flex-wrap: wrap; gap: var(--fl-space-3) var(--fl-space-5); }
/* A model name is as long as its publisher made it. Wrapping is correct; clipping loses the
 * quantization tag at the end, which is the part that distinguishes two otherwise identical rows. */
.flc-stats > * { min-width: 0; max-width: 100%; }
.flc-stats .fl-value__text { overflow-wrap: anywhere; }
.flc-badge--measured {
  display: inline-flex;
  align-items: center;
  margin-inline-start: var(--fl-space-2);
  padding: 1px 6px;
  border-radius: 9px;
  border: 1px solid color-mix(in srgb, var(--fl-success) 55%, transparent);
  background: var(--fl-tint-success);
  color: var(--fl-success);
  font-size: var(--fl-fs-xs);
  letter-spacing: 0.03em;
  white-space: nowrap;
}
.flc-turn__foot { color: var(--fl-text-dim); font-size: var(--fl-fs-xs); }
@media (prefers-reduced-motion: reduce) {
  .flc-waiting__dot, .flc-caret {
    animation-duration: 1ms !important;
    animation-iteration-count: 1 !important;
    opacity: 1;
  }
}
`;

/** Adopt a screen's stylesheet once per document. Safe to call on every mount. */
function adoptStyles(key, css) {
  if (typeof document === "undefined" || typeof CSSStyleSheet !== "function") return;
  if (!Array.isArray(document.adoptedStyleSheets)) return;
  if (document.adoptedStyleSheets.some((sheet) => sheet.forgeloopKey === key)) return;
  try {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(css);
    sheet.forgeloopKey = key;
    document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
  } catch (error) {
    // A webview without constructable stylesheets renders this screen with the shared styles only
    // — denser than intended, entirely readable. Not worth failing a mount over.
    console.warn("[chat] screen styles not adopted", error);
  }
}

/**
 * The counterpart to `components.estimatedBadge()` — the marker for a number that was actually
 * timed on this machine.
 *
 * The shared vocabulary has a badge for estimates and none for measurements, because until this
 * screen there was nothing measured to put one on. It lives here rather than in `components.js` for
 * that reason: a component with one caller belongs with its caller. When a second screen needs it —
 * the Advanced screen's saved benchmark table is the obvious candidate — it should move, and the two
 * definitions should not both exist for a day longer than that.
 *
 * Deliberately louder than the estimated badge. `est.` is quiet because it sits beside almost every
 * number in the application, and a loud marker on everything is a marker nobody reads. This one sits
 * beside one number, and it is the one that earned the emphasis.
 */
function measuredBadge(words) {
  const explanation = words || "timed on this machine, not predicted";
  return el(
    "span",
    {
      class: "flc-badge--measured",
      title: `Measured — ${explanation}.`,
      "aria-label": `Measured: ${explanation}`,
    },
    "measured",
  );
}

// =================================================================================================
// Markdown — small, and only the parts a chat window needs
// =================================================================================================

/**
 * Inline spans: `` `code` `` and `**bold**`, and nothing else.
 *
 * Code first in the alternation because a code span wins over emphasis inside it — `` `**x**` `` is
 * a literal, which is what somebody typing about markdown expects. Everything outside a match is
 * plain text.
 */
const INLINE = /`([^`]+)`|\*\*([\s\S]+?)\*\*/g;

/**
 * One run of inline markdown as an array of DOM nodes.
 *
 * There is no HTML string anywhere in here and therefore nothing to escape: text goes through
 * `createTextNode` and `textContent`, both of which treat every byte as data. See the module note
 * for why that is the rule rather than "escape carefully".
 *
 * @param {string} text
 * @returns {Node[]}
 */
function inlineNodes(text) {
  const nodes = [];
  let at = 0;
  INLINE.lastIndex = 0;
  let match = INLINE.exec(text);
  while (match !== null) {
    if (match.index > at) nodes.push(document.createTextNode(text.slice(at, match.index)));
    if (match[1] !== undefined) nodes.push(el("code", { class: "flc-inline-code", text: match[1] }));
    else nodes.push(el("strong", { text: match[2] }));
    at = match.index + match[0].length;
    match = INLINE.exec(text);
  }
  if (at < text.length) nodes.push(document.createTextNode(text.slice(at)));
  return nodes;
}

/** An opening or closing fence, with an optional language on the opener. */
const FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([^\s`]*)\s*$/;
/** A list item: `- `, `* `, `+ `, `1. `, `1) `. */
const BULLET = /^\s{0,3}([-*+]|\d{1,9}[.)])\s+(.*)$/;

/**
 * Model output as DOM.
 *
 * **What it handles:** fenced code blocks (with the language shown and a copy button), unordered and
 * ordered lists, paragraphs with their internal line breaks preserved, inline code, bold.
 *
 * **What it deliberately does not:** headings, tables, block quotes, links, images, nested lists,
 * HTML passthrough. Each is either unnecessary in a chat pane or a way to get something wrong — a
 * link is a navigation the user did not ask for, an image is a network request in an application
 * whose CSP forbids them, and HTML passthrough is the thing this renderer exists to make impossible.
 * Unhandled markdown renders as the literal characters the model wrote, which is an honest failure:
 * the reader sees `## Heading` and knows exactly what happened.
 *
 * **Unterminated fences are treated as code.** A response is rendered while it streams, so a code
 * block is open for as long as it takes to write it. Waiting for the closing fence would show code
 * first as reflowed prose and then jump it into a block; and if the generation is cut short, code is
 * what it was.
 *
 * **Exported for one reason: so it can be attacked.** `tests/test_desktop_xss.py` mounts this
 * function on a minimal DOM shim and feeds it `<img src=x onerror=...>`, `<script>`, `javascript:`
 * hrefs and a `</pre>` inside a fence, then asserts that not one element was *created* from any of
 * it. That is the strongest form the claim can take: in the shim, `document.createElement` is the
 * only way an element can come to exist, so "no `img` element was created" is a proof rather than
 * an escaping argument. `test_desktop_shell.py` already forbids `innerHTML` by grep; this is the
 * behavioural half, and it is the half that would still hold if somebody added a sink the grep
 * does not know about. Nothing else imports it.
 *
 * @param {string} source
 * @returns {DocumentFragment}
 */
export function renderMarkdown(source) {
  const frag = document.createDocumentFragment();
  const lines = String(source ?? "").split("\n");
  let i = 0;

  while (i < lines.length) {
    const fence = FENCE.exec(lines[i]);
    if (fence) {
      const marker = fence[1][0];
      const language = fence[2] || "";
      const body = [];
      i += 1;
      while (i < lines.length) {
        const close = FENCE.exec(lines[i]);
        if (close && close[1][0] === marker && close[2] === "") {
          i += 1;
          break;
        }
        body.push(lines[i]);
        i += 1;
      }
      // `copyField` gives a selectable block, a real copy button and a failure path that says so
      // rather than pretending. Reusing it is what keeps every copyable thing in the app behaving
      // the same way, including when the clipboard refuses.
      frag.append(copyField({ label: language || "code", value: body.join("\n"), multiline: true }));
      continue;
    }

    if (lines[i].trim() === "") {
      i += 1;
      continue;
    }

    const bullet = BULLET.exec(lines[i]);
    if (bullet) {
      const ordered = /\d/.test(bullet[1][0]);
      const items = [];
      while (i < lines.length) {
        const next = BULLET.exec(lines[i]);
        if (!next || /\d/.test(next[1][0]) !== ordered) break;
        items.push(el("li", {}, ...inlineNodes(next[2])));
        i += 1;
      }
      frag.append(el(ordered ? "ol" : "ul", { class: "flc-list" }, ...items));
      continue;
    }

    // A paragraph: every line up to a blank line, a fence or a bullet. The lines are joined with
    // newlines and the element preserves them (`white-space: pre-wrap`), because a model that put a
    // line break somewhere meant it — reflowing its output into one block is a rewrite.
    const paragraph = [];
    while (i < lines.length) {
      if (lines[i].trim() === "" || FENCE.test(lines[i]) || BULLET.test(lines[i])) break;
      paragraph.push(lines[i]);
      i += 1;
    }
    frag.append(el("p", { class: "flc-p" }, ...inlineNodes(paragraph.join("\n"))));
  }

  return frag;
}

// =================================================================================================
// The screen
// =================================================================================================

/**
 * @param {HTMLElement} container
 * @param {import("../lib/router.js").RouteContext} ctx
 */
export async function mount(container, ctx) {
  adoptStyles("chat", STYLES);
  const { signal, navigate } = ctx;

  if (!isTauri()) {
    container.replaceChildren(
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "There is no Rust side to ask, so there is no endpoint to talk to. The chat layout " +
          "renders here; nothing can be sent.",
      }),
    );
    return () => {};
  }

  const statsSlot = el("div", {});
  const composerSlot = el("div", {});
  const shellSlot = el("div", {});
  const transcript = el("div", {
    class: "flc-transcript",
    role: "log",
    "aria-label": "Conversation",
    "aria-live": "polite",
  });
  container.append(shellSlot);

  // ---------------------------------------------------------------------------------------------
  // Following the tail, without fighting the user
  //
  // The same rule `components.logPane` uses: scroll to the newest content only while the reader is
  // already at the bottom. Scrolling up to re-read something during a two-minute generation and
  // being yanked back on every token makes a slow model impossible to read.
  // ---------------------------------------------------------------------------------------------
  let following = true;
  transcript.addEventListener("scroll", () => {
    following = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 32;
  });
  const followTail = () => {
    if (following) transcript.scrollTop = transcript.scrollHeight;
  };

  // ---------------------------------------------------------------------------------------------
  // Turn rendering
  // ---------------------------------------------------------------------------------------------

  /**
   * Build the DOM for one message and hang the handles off it.
   *
   * The nodes are kept on the message rather than looked up by selector: a token event fires up to
   * dozens of times a second and a `querySelector` per token over a growing transcript is the kind
   * of cost that only shows up on the longest conversation, which is the one that matters.
   */
  function buildTurn(message) {
    const bodyEl = el("div", { class: "flc-md" });
    const waitingEl = el(
      "div",
      { class: "flc-waiting" },
      el("span", { class: "flc-waiting__dot", "aria-hidden": "true" }),
      el("span", { class: "flc-waiting__words", text: "waiting for the first token" }),
    );
    const thinkSummary = el("summary", { text: "Thinking…" });
    const thinkBody = el("div", { class: "flc-think__body" });
    // Collapsed by default, and never opened from code. The disclosure state belongs to the reader;
    // a UI that pops the chain of thought open the moment it starts is the inline dump this
    // separation exists to avoid, with an extra click to undo it.
    const thinkEl = el("details", { class: "flc-think", hidden: true }, thinkSummary, thinkBody);
    const footEl = el("div", { class: "flc-turn__foot" });

    const turn = el(
      "div",
      { class: `flc-turn flc-turn--${message.role}` },
      el("div", { class: "flc-turn__who", text: message.role === "user" ? "You" : "Model" }),
      el(
        "div",
        { class: "flc-bubble" },
        message.role === "assistant" ? thinkEl : null,
        bodyEl,
        footEl,
      ),
    );

    message.nodes = { turn, bodyEl, waitingEl, thinkEl, thinkSummary, thinkBody, footEl };
    paintTurn(message);
    return turn;
  }

  /** Repaint one message from its current text. Cheap enough to run on a frame boundary. */
  function paintTurn(message) {
    const n = message.nodes;
    if (!n) return;

    if (message.reasoning) {
      n.thinkEl.hidden = false;
      n.thinkBody.textContent = message.reasoning;
      const chars = count(message.reasoning.length);
      n.thinkSummary.textContent = message.streaming
        ? `Thinking… ${chars} characters so far`
        : `Thought for ${chars} characters before answering`;
    } else {
      n.thinkEl.hidden = true;
    }

    if (message.content) {
      n.bodyEl.replaceChildren(renderMarkdown(message.content));
      if (message.streaming) {
        n.bodyEl.append(el("span", { class: "flc-caret", "aria-hidden": "true" }));
      }
    } else if (message.streaming) {
      // Nothing visible yet. Say what is actually happening rather than showing an empty bubble —
      // for a reasoning model this state lasts tens of seconds, and an empty bubble during it is
      // exactly the "looks hung" failure this screen exists to avoid.
      n.waitingEl.querySelector(".flc-waiting__words").textContent = message.reasoning
        ? "thinking — the answer itself has not started yet"
        : "waiting for the first token";
      n.bodyEl.replaceChildren(n.waitingEl);
    } else {
      n.bodyEl.replaceChildren();
    }

    if (message.error) n.footEl.replaceChildren(errorNotice(message.error, { compact: true }));
    else if (message.streaming || message.role === "user") n.footEl.replaceChildren();
    else n.footEl.replaceChildren(document.createTextNode(turnFooter(message)));
  }

  /**
   * The line under a finished answer.
   *
   * Characters, not tokens, and it says so. Nothing in this process tokenizes and the backend
   * refuses to pretend otherwise — `Done` carries `visibleChars` and `reasoningChars` for exactly
   * that reason — so a token count here would be a number nobody measured. The elapsed time is wall
   * clock, taken here, which is why it is allowed to be stated plainly.
   */
  function turnFooter(message) {
    const parts = [];
    if (message.doneReason === "cancelled") parts.push("stopped by you");
    else if (message.doneReason === "endOfStream") {
      parts.push("the connection ended without a completion marker");
    }
    if (message.finishReason === "length") parts.push("cut off at the token limit");
    if (isKnown(message.elapsedS)) parts.push(`${duration(message.elapsedS)} wall clock`);
    if (message.content) parts.push(`${count(message.content.length)} characters`);
    if (message.reasoning) parts.push(`${count(message.reasoning.length)} characters of thinking`);
    return parts.join(" · ");
  }

  /** Rebuild the whole transcript. On mount and after a session change; never per token. */
  function paintTranscript() {
    transcript.replaceChildren(...CONVERSATION.messages.map((m) => buildTurn(m)));
    following = true;
    followTail();
  }

  // A repaint of the streaming message is coalesced onto an animation frame. At two tokens a second
  // this changes nothing; at forty on a short prompt it is the difference between re-rendering the
  // markdown of a growing document forty times a second and doing it once per painted frame.
  let framePending = false;
  function scheduleFlush() {
    if (framePending) return;
    framePending = true;
    requestAnimationFrame(() => {
      framePending = false;
      const message = INFLIGHT.message;
      if (!message || !message.nodes) return;
      paintTurn(message);
      followTail();
    });
  }

  // ---------------------------------------------------------------------------------------------
  // Composer
  // ---------------------------------------------------------------------------------------------

  const input = el("textarea", {
    class: "flc-input",
    rows: "3",
    placeholder: "Ask it something. Enter sends, Shift+Enter starts a new line.",
    "aria-label": "Message",
  });
  const sendButton = button({ label: "Send", variant: "primary", onClick: () => send() });
  const stopButton = button({ label: "Stop", variant: "danger", onClick: () => stop(), disabled: true });

  /**
   * The two buttons read two different facts, and conflating them would be a lie in one direction
   * or the other. A turn is *claimed* the moment Send is pressed (`INFLIGHT.message`), which is
   * when Send must stop accepting clicks — `send_chat` is a round trip and a second click during it
   * would start a second generation. A turn is *cancellable* only once the bridge has handed back a
   * stream id (`INFLIGHT.streamId`), because there is nothing to name in a cancel before that; a
   * Stop button that is enabled and does nothing is worse than one that is visibly not ready yet.
   */
  function setBusy() {
    sendButton.disabled = Boolean(INFLIGHT.message) || !isReady();
    stopButton.disabled = !INFLIGHT.streamId;
    input.disabled = !isReady();
  }

  async function send() {
    const text = input.value.trim();
    if (!text || INFLIGHT.message || INFLIGHT.streamId || !isReady()) return;
    const endpoint = SESSION.status.endpoint;

    /** @type {Message} */
    const userMessage = { role: "user", content: text, reasoning: "", streaming: false };
    /** @type {Message} */
    const assistant = { role: "assistant", content: "", reasoning: "", streaming: true };
    CONVERSATION.messages.push(userMessage, assistant);
    transcript.append(buildTurn(userMessage), buildTurn(assistant));
    input.value = "";
    following = true;
    followTail();

    INFLIGHT.message = assistant;
    INFLIGHT.startedAt = performance.now();
    setBusy();
    paintStats();

    // The whole transcript goes back every turn, which is how a stateless completions endpoint holds
    // a conversation. Reasoning is NOT sent back: it is the model's scratch work, the server did not
    // put it in `content`, and echoing it into the next prompt would both waste the window and feed
    // a model its own thinking as though it had said it out loud.
    const request = {
      messages: CONVERSATION.messages
        .filter((m) => m !== assistant && m.content)
        .map((m) => ({ role: m.role, content: m.content })),
      // `model_id` is what a request body wants. llama-server serves one model and ignores the
      // field; the gateway in front of it does not.
      model: endpoint.modelId || endpoint.model || "",
    };

    // **No `signal`.** Everywhere else in this app a call is abandoned when the screen goes away,
    // and here that would open a hole: `send_chat` returns the stream id, and abandoning the call
    // does not abandon the request — Rust has already dispatched it. The tokens would then arrive
    // for an id nothing recorded, be dropped by the stream filter, and the turn would sit in
    // "waiting for the first token" forever while a generation ran invisibly. The result belongs to
    // module state, not to this view, so this view does not get to cancel it. Stop does.
    const result = await invoke(COMMANDS.SEND_CHAT, { request });
    if (isOk(result)) {
      INFLIGHT.streamId = result.value;
      assistant.streamId = result.value;
      setBusy();
      return;
    }
    // The send itself failed — no stream was ever created, so no terminal event is coming and this
    // has to close the turn out itself.
    assistant.error = result.error;
    INFLIGHT.message = assistant;
    finishTurn({});
  }

  /**
   * Cancel the stream on the Rust side.
   *
   * `cancel_chat` returns `false` when there was no such stream — already finished, or never started
   * — and that is not an error and gets no dialog: pressing stop as the last token lands is a race
   * the user should never be told about. The terminal `Done { reason: "cancelled" }` event is what
   * actually ends the turn here, so the button does not guess at the outcome.
   */
  async function stop() {
    const id = INFLIGHT.streamId;
    if (!id) return;
    stopButton.disabled = true;
    // No `signal`, for the same reason as `send`: a stop the user asked for must still reach Rust
    // if they navigate away in the same breath. Leaving a generation running because the screen
    // changed would be the opposite of what the button says.
    await invoke(COMMANDS.CANCEL_CHAT, { streamId: id });
  }

  // Enter sends; Shift+Enter is a newline. This is the one place in the app where a keystroke
  // commits something, so it also declines to fire while an IME composition is open — pressing Enter
  // to accept a candidate in a Japanese or Chinese input method would otherwise send half a word.
  input.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" || ev.shiftKey || ev.isComposing) return;
    ev.preventDefault();
    send();
  });

  // ---------------------------------------------------------------------------------------------
  // The stats strip
  // ---------------------------------------------------------------------------------------------

  /**
   * What is answering, how fast it was measured to be, and how much of its window this conversation
   * is taking up.
   *
   * **On the speed.** `endpoint.measured` is `serve --json`'s block, passed through the bridge
   * untouched — so its keys are the Python dataclass's, snake_cased (`decode_tps`, `samples`),
   * unlike every other field on the snapshot. That is deliberate on the Rust side ("this app must
   * not summarise a measurement into a single number and lose the basis that says it was one") and
   * is flagged here because it reads like a typo.
   *
   * **On the context, and why there is no percentage.** ForgeLoop knows the size of the window it
   * launched — the planner chose it, and `run.js` remembers it. It does not know how many tokens
   * this conversation has become: nothing in this window tokenizes, `session_status` carries no
   * counter, and the completions response the bridge relays carries no usage block. A percentage
   * would therefore have to come from a characters-per-token ratio invented here, and an invented
   * denominator drawn as a progress bar is exactly the confident wrongness this application is built
   * not to commit. So both true facts are shown — the window, and the size of the conversation in
   * characters — and the gap between them is stated instead of filled in.
   */
  function paintStats() {
    const endpoint = (SESSION.status && SESSION.status.endpoint) || {};
    const measured =
      endpoint.measured && typeof endpoint.measured === "object" ? endpoint.measured : null;
    const launched = launchRecord(SESSION.status && SESSION.status.run);
    const characters = CONVERSATION.messages.reduce((n, m) => n + m.content.length, 0);

    const speed =
      measured && measured.ok !== false && isKnown(measured.decode_tps)
        ? el(
            "span",
            {},
            el("span", { text: tps(measured.decode_tps) }),
            measuredBadge(
              Number(measured.samples) > 0
                ? `timed on this machine over ${count(measured.samples)} generation(s)`
                : "timed on this machine",
            ),
          )
        : el("span", { text: "not measured for this run" });

    statsSlot.replaceChildren(
      panel({
        dense: true,
        children: [
          el(
            "div",
            { class: "flc-stats" },
            labelledValue({
              label: "Answering",
              value: endpoint.model || "?",
              hint: endpoint.modelId ? `sent as ${endpoint.modelId}` : undefined,
            }),
            el(
              "div",
              { class: "fl-value" },
              el("div", { class: "fl-value__label", text: "Decode speed" }),
              el("div", { class: "fl-value__body" }, speed),
              el("div", {
                class: "fl-value__hint",
                text: "The one number on this screen that was not predicted.",
              }),
            ),
            labelledValue({
              label: "Context window",
              value:
                launched && launched.context ? `${count(launched.context)} tokens` : "not known here",
              hint:
                launched && launched.context
                  ? "what ForgeLoop launched this model with"
                  : "this window did not start this model, so it cannot say",
            }),
            labelledValue({
              label: "Conversation so far",
              value: `${count(CONVERSATION.messages.length)} messages, ${count(characters)} characters`,
              hint: "characters counted here — only the server knows what that is in tokens",
            }),
          ),
        ],
      }),
    );
  }

  // ---------------------------------------------------------------------------------------------
  // Shell
  // ---------------------------------------------------------------------------------------------

  /**
   * The empty state, which is a state and not an absence.
   *
   * It names the actual condition — starting, failed, stopped, never started — because those want
   * different next actions, and it points at the screen that can change it. A blank pane here would
   * be indistinguishable from a broken one, and the user's next move would be to reload and get the
   * same nothing.
   */
  function paintEmpty() {
    const state = String((SESSION.status && SESSION.status.state) || "idle");
    const copy = {
      starting: {
        title: "A model is on its way up.",
        body:
          "The Run screen shows how far it has got and what the server is saying. This becomes " +
          "usable the moment the endpoint answers.",
        action: "Watch it start",
      },
      failed: {
        title: "The last attempt to start a model did not work.",
        body:
          "The Run screen has the server's own last lines and what ForgeLoop made of them. Nothing " +
          "is running, so there is nothing here to talk to.",
        action: "See what happened",
      },
      stopped: {
        title: "The model that was running has stopped.",
        body: "It exited on its own — ForgeLoop did not ask it to. Start one again on the Run screen.",
        action: "Go to Run",
      },
      stopping: {
        title: "The model is shutting down.",
        body: "Once it has exited, the Run screen will start it — or another one — again.",
        action: "Go to Run",
      },
    }[state] || {
      title: "No model is running here.",
      body:
        "Nothing is serving on this machine yet, so there is nothing to talk to. The Run screen " +
        "plans a model against this machine and starts it — it says what it will download and how " +
        "much memory it needs before anything happens.",
      action: "Go to Run",
    };

    shellSlot.replaceChildren(
      emptyState({
        title: copy.title,
        body: copy.body,
        actions: [
          button({ label: copy.action, variant: "primary", onClick: () => navigate(hashFor("run")) }),
        ],
      }),
    );
  }

  function paintShell() {
    if (!isReady()) {
      paintEmpty();
      return;
    }

    paintStats();
    composerSlot.replaceChildren(
      el(
        "div",
        { class: "flc-composer" },
        input,
        el(
          "div",
          { class: "flc-actions" },
          sendButton,
          stopButton,
          el("span", { class: "flc-actions__spacer" }),
          button({
            label: "Clear conversation",
            variant: "quiet",
            title: "Forget everything above. The model keeps nothing; the history is only here.",
            onClick: () => {
              if (INFLIGHT.streamId) return;
              CONVERSATION.messages = [];
              paintTranscript();
              paintStats();
            },
          }),
        ),
        el("div", {
          class: "flc-hint",
          text:
            "This talks to the local endpoint the same way any other client would — the same " +
            "gateway, the same key, which stays in ForgeLoop and never enters this window. Nothing " +
            "leaves this machine.",
        }),
      ),
    );

    shellSlot.replaceChildren(statsSlot, panel({ children: [transcript] }), composerSlot);
    paintTranscript();
    setBusy();
  }

  // ---------------------------------------------------------------------------------------------
  // Wiring
  // ---------------------------------------------------------------------------------------------

  await ensureWired();

  /**
   * The bridge between the module-level store and this mount's DOM.
   *
   * `token` and `reasoning` are the hot path and only ever touch the streaming message, coalesced
   * onto a frame. Everything else is rare enough to repaint properly.
   */
  let wasReady = isReady();
  let shownRun = SESSION.status ? SESSION.status.run : null;

  const watcher = (what, message) => {
    if (what === "token" || what === "reasoning") {
      scheduleFlush();
      return;
    }
    if (what === "done") {
      if (message && message.nodes) paintTurn(message);
      setBusy();
      // The strip counts the conversation, and the conversation just grew by an answer. Without
      // this it keeps reporting whatever it said when the endpoint last changed, which on a fresh
      // session is "0 messages, 0 characters" underneath a screen full of them.
      paintStats();
      followTail();
      return;
    }
    // `status`. A whole rebuild is only correct when the *shape* of the screen changed — the
    // endpoint appeared or went away, or a different model is now running. Rebuilding on every
    // status event would tear down the transcript, and with it the user's scroll position and any
    // text they had selected, for a snapshot that says the same thing as the last one.
    const readyNow = isReady();
    const runNow = SESSION.status ? SESSION.status.run : null;
    if (readyNow !== wasReady || runNow !== shownRun) {
      wasReady = readyNow;
      shownRun = runNow;
      paintShell();
    } else if (readyNow) {
      paintStats();
    }
  };
  WATCHERS.add(watcher);

  /**
   * Tear down the view and only the view.
   *
   * The subscription, the transcript and any stream in flight are module state and stay — see
   * {@link ensureWired}. What must go is this mount's claim on the DOM: the watcher, and the node
   * handles hanging off each message, so that a frame callback scheduled a moment ago cannot paint
   * into a transcript that is no longer in the document.
   *
   * Defined once and returned from every exit below, including the early ones. A cleanup that
   * differs by which branch built it is a cleanup that is incomplete on the rare path.
   */
  const cleanup = () => {
    WATCHERS.delete(watcher);
    for (const message of CONVERSATION.messages) message.nodes = undefined;
  };

  // Paint immediately from whatever the store already knows, so returning to this screen mid-answer
  // shows the answer rather than a flash of the empty state while the status call is in flight.
  if (SESSION.status) paintShell();
  else shellSlot.replaceChildren(caption("Asking ForgeLoop what is running…"));

  const first = await invoke(COMMANDS.SESSION_STATUS, {}, { signal, timeoutMs: 8000 });
  if (signal.aborted) return cleanup;
  if (!isOk(first)) {
    // Only replace the pane when there was nothing to show. A failed status poll must not wipe a
    // conversation that is still streaming perfectly well.
    if (!SESSION.status) {
      container.replaceChildren(
        caption("Talk to the model that is running here."),
        errorNotice(first.error),
      );
    }
    return cleanup;
  }
  SESSION.status = first.value;
  adoptRun(SESSION.status.run);
  wasReady = isReady();
  shownRun = SESSION.status.run;
  paintShell();
  if (isReady() && !INFLIGHT.streamId) input.focus();

  return cleanup;
}
