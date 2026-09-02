/**
 * ipc.js — the only module in the frontend that talks to Rust.
 *
 * ## The contract, and why it is shaped like this
 *
 * Every call returns a **discriminated result** — `{ok: true, value}` or `{ok: false, error}` — and
 * never throws and never rejects. That is not a style preference; it removes two specific failures
 * that a screen written the obvious way will have:
 *
 * 1. **A missing `catch` becomes a blank pane.** `invoke()` returns a promise that rejects when the
 *    Rust side returns `Err`. A screen that forgets one `try` gets an unhandled rejection, its
 *    render function never finishes, and the user sees an empty box with no explanation. There is
 *    no lint that catches the one place you forgot. Making rejection impossible removes the class.
 * 2. **A raw Rust error reaches the window.** `Err(std::io::Error)` stringifies to things like
 *    `The system cannot find the file specified. (os error 2)`. That is a fine thing to put in a
 *    log and a terrible thing to put in a dialog: it names no file, suggests no action, and looks
 *    like a crash. {@link normalizeError} turns whatever comes back into a
 *    {@link IpcError} with a sentence a person can read, and keeps the original in `detail`,
 *    where `components.errorNotice()` renders it behind a disclosure and lets the user copy it for
 *    a bug report. Both audiences are served, and neither is served the other's text.
 *
 * ## The architecture this file protects
 *
 * The desktop app is a **view**. Rust shells out to `forgeloop fleet ... --json` and hands the
 * parsed payload back; it does not re-implement memory arithmetic, placement, ranking or key
 * handling, and neither does this file. If a screen needs a number the CLI does not emit, the fix
 * is a new `--json` field in the Python package — not a computation here. Concretely, that means
 * this module has no arithmetic in it at all, and the day it acquires some is the day the second
 * implementation started.
 *
 * The command and event names live in {@link COMMANDS}, {@link EVENT_CHANNEL} and
 * {@link EVENT_KINDS} and nowhere else in the frontend, so that renaming a Tauri command is a
 * one-line change on this side and a compile error on the other, rather than a string typo that
 * fails at runtime on one screen. `tests/test_desktop_shell.py` asserts that no other module
 * reaches for the injected bridge global, which is what keeps that true.
 *
 * ## Requirements on the Rust side
 *
 * - `app.withGlobalTauri = true` in `tauri.conf.json`. There is no bundler in this frontend by
 *   design, so `import { invoke } from "@tauri-apps/api"` is not available; the global injection is
 *   the supported no-build path. {@link isTauri} reports whether it is present, and every call has
 *   a defined answer when it is not — which is also what lets the whole UI, including the
 *   styleguide, be opened in a plain browser during design work.
 * - Commands return `Err` as a **structured** value, and today that means `CliError` from
 *   `src-tauri/src/cli.rs` — a `kind`-tagged enum whose variants carry the command, the stderr, the
 *   exit code and, where the CLI managed to emit one, its JSON document. {@link normalizeError}
 *   renders each variant into a sentence. A bare `Err(String)` still works, but the message the
 *   user reads is then generic, because a generic sentence is the most this side can honestly say
 *   about an unstructured error — which is the incentive pointing the right way.
 */

/**
 * @typedef {Object} IpcError
 * @property {string} code        stable machine-readable tag, e.g. `"cli-missing"`. Screens may
 *                                branch on this; they must never branch on `message`.
 * @property {string} message     one sentence, addressed to the user, safe to show as a headline.
 * @property {string} [hint]      what to do about it, when there is something to do.
 * @property {string} [detail]    the underlying text — a Rust error, a CLI stderr tail, a JSON
 *                                parse failure. Diagnostic, shown only behind a disclosure.
 * @property {boolean} [retryable] whether trying again could plausibly succeed.
 */

/**
 * @template T
 * @typedef {{ok: true, value: T} | {ok: false, error: IpcError}} Result
 */

/** Build a success result. Exported so screens can return the same shape from their own helpers. */
export const ok = (value) => ({ ok: true, value });

/**
 * Build a failure result.
 * @param {string} code
 * @param {string} message one sentence, user-facing
 * @param {{hint?: string, detail?: string, retryable?: boolean}} [extra]
 * @returns {Result<never>}
 */
export const err = (code, message, extra = {}) => ({
  ok: false,
  error: { code, message, ...extra },
});

/** Narrow a {@link Result}. Exists so screens read `if (isOk(r))` instead of `if (r.ok)`, which is
 *  one character away from `if (r.ok === undefined)` on a value that is not a Result at all. */
export const isOk = (r) => Boolean(r) && r.ok === true;

/**
 * The value if the call succeeded, otherwise `fallback`.
 *
 * For the genuinely optional case — a stat that is nice to show and fine to omit. It is the wrong
 * tool for anything a user asked for: silently substituting a default for a failed request is how
 * a UI ends up confidently displaying nothing. Prefer branching on {@link isOk} and rendering
 * `components.errorNotice()`.
 *
 * No screen uses it, and that is the right outcome rather than an oversight: every call in this app
 * so far has been something the user asked for. It stays as the named, discouraged way to do the
 * optional case, so the first screen that needs one does not invent `r.ok ? r.value : x` inline.
 */
export const unwrapOr = (r, fallback) => (isOk(r) ? r.value : fallback);

// =================================================================================================
// Command and event names — the whole frontend's vocabulary for the bridge
// =================================================================================================

/**
 * Tauri command names. **This map and `main.rs`'s `generate_handler![...]` are the same list in two
 * languages with no compiler between them**, which is why both sides keep it in exactly one place.
 *
 * Each maps to one `forgeloop fleet ... --json` invocation on the Rust side, which parses the
 * document and hands it back untouched. They mirror the CLI's subcommands rather than the app's
 * screens, deliberately: a screen may compose two of these, but it must not need a command that
 * exists only for it. The moment a command is shaped around a pane, the bridge has started making
 * decisions the CLI should own.
 *
 * **Five of these are spelled the bridge's way, not this file's.** `start_model`, `stop_model`,
 * `session_status`, `send_chat` and `cancel_chat` were `serve_*` / `chat_*` here first. One side
 * had to move and it is this one: the Rust names live in the modules that own the long-running
 * process and the streaming connection, a name should be spelled the way its owner spells it, and
 * the frontend is the caller — callers adapt.
 *
 * **The agreement is checked, not asserted.** `tests/test_desktop_shell.py` reads this frozen map
 * and `main.rs`'s `generate_handler![...]` and requires the two sets to be equal. That test exists
 * because the previous arrangement — the two lists side by side in `apps/desktop/README.md`,
 * "checked against each other by eye" — did not work: the README and `main.rs` both went on
 * describing the `serve_*` disagreement for a batch after this file had already resolved it. A
 * name only one side knows is not a build error; it is `Command <x> not found`, at runtime, on the
 * first click.
 *
 * Names for commands that do not exist are deliberately **absent**, not stubbed: `clipboard_write`,
 * `reveal_path`, `open_external`, `cache_remove` and `doctor` are all discussed in the README. The
 * last two are absent for reasons worth repeating — `forgeloop fleet cache` reports, it does not
 * delete, so there is no CLI to call, and `forgeloop doctor` has no `--json`, so there is no
 * document to parse. Adding either decision in Rust would be the fifth duplicated decision this
 * project has been bitten by. The right order is the flag or the `--json` first, in
 * `forgeloop/fleet/cli.py`, then a wrapper, then a name here.
 *
 * `advanced.js` reads `COMMANDS.CACHE_REMOVE` and `COMMANDS.DOCTOR`, finds `undefined`, and
 * **checks** rather than calling — which is what turns "there is no such command" into a pane that
 * says what is missing, instead of an error about a machine that is fine.
 * `tests/test_desktop_shell.py` asserts both halves: that every name declared here has a caller,
 * and that every name a screen references is either declared or on this deliberate list.
 */
export const COMMANDS = Object.freeze({
  /** Which interpreter was found, whether the CLI answers, the cache root. Cheap; call it first. */
  VERSIONS: "versions",
  /** Throw away the cached interpreter and search again, after the user has fixed something. */
  RECHECK_INTERPRETER: "recheck_interpreter",
  /** `fleet scan [--bench]`. Arg: `bench`. Without it the bandwidth fields are `null`, not zero —
   *  which the UI must render as unknown rather than as a measurement of zero. */
  SCAN: "scan_machine",
  /** `fleet recommend --top N [--use-case ...] [--make-it-run]`. */
  RECOMMEND: "recommend_models",
  /** `fleet search <query> --limit N`. Every verdict here is `basis: estimated-from-name`. */
  SEARCH: "search_models",
  /** `fleet model <reference>` — the versions of one model and which of them fit. */
  MODEL: "inspect_model",
  /** `fleet plan <reference>` — the chosen config, its memory estimate and its prediction. */
  PLAN: "plan_model",
  /** `fleet connect [--tool]` — base URLs, the exposure sentence, the client recipes. Never carries
   *  a key, and `reachable: false` is still a successful call. */
  CONNECT: "connect_info",
  /** `fleet cache` — what has been downloaded and what it costs on disk. Reports only. */
  CACHE: "cache_status",
  /** `fleet key list` — metadata only; the keystore holds hashes, not keys. */
  KEYS_LIST: "keys_list",
  /** `fleet key new` — the one document anywhere that carries a key. Shown once, never again. */
  KEY_NEW: "key_new",
  /** `fleet key revoke <id>` — takes the public id, never a key. Consequential: confirm first. */
  KEY_REVOKE: "key_revoke",

  // Long-running: these own a process or a stream rather than a request and a response, and they
  // report their progress on {@link EVENT_CHANNEL} instead of in their return value.
  /** Start the managed local server. Progress and log lines arrive as events. */
  START_MODEL: "start_model",
  /** Stop the server this app started. */
  STOP_MODEL: "stop_model",
  /** The current session snapshot without starting anything. Safe to poll. */
  SESSION_STATUS: "session_status",
  /** One chat turn against the running endpoint; tokens arrive as events. */
  SEND_CHAT: "send_chat",
  /** Cancel an in-flight chat stream by its id. */
  CANCEL_CHAT: "cancel_chat",
});

/**
 * **One event channel, not several.** The Rust side emits every push on `forgeloop://event` as a
 * `kind`-tagged object (`events.rs`'s `UiEvent`), and this is that name.
 *
 * A single channel is why {@link listenEvents} exists: subscribing once and dispatching on `kind`
 * is the shape the backend actually has, and a screen that subscribed to four separate names would
 * be modelling a bridge that does not exist.
 */
export const EVENT_CHANNEL = "forgeloop://event";

/**
 * The `kind` discriminants on {@link EVENT_CHANNEL}'s payload — Rust's `UiEvent` variants, which
 * serialise camelCased.
 *
 * `progress` and `status` both carry a **whole snapshot**, not a delta. That is a property worth
 * relying on: render the latest one and the screen is correct regardless of what it missed, whereas
 * a UI that applies deltas is permanently wrong after a single dropped event. Every event also
 * carries a monotonic `seq`, so a screen that cares can notice a gap rather than assume there was
 * none.
 */
export const EVENT_KINDS = Object.freeze({
  /** `{seq, run, phase, elapsedS, lastLine}` — the server is still coming up, and how long for. */
  PROGRESS: "progress",
  /** `{seq, run, stream, line}` — one line from the child, verbatim. `stream` is stdout|stderr. */
  LOG: "log",
  /** `{seq, run, status}` — the whole session snapshot. */
  STATUS: "status",
  /** `{seq, stream, text}` — visible assistant text to append. */
  TOKEN: "token",
  /** `{seq, stream, text}` — chain-of-thought, to be shown somewhere else or not at all. */
  REASONING: "reasoning",
  /** A chat stream ended. */
  DONE: "done",
  /** A chat stream failed. */
  ERROR: "error",
});

// =================================================================================================
// Transport
// =================================================================================================

/**
 * The injected Tauri API object, or `undefined` outside a Tauri window.
 *
 * Read lazily on every call rather than captured at module load: the global is injected by the
 * webview before scripts run in normal operation, but reading it late costs nothing and removes an
 * ordering assumption that would only ever fail on somebody else's machine.
 */
function tauri() {
  return typeof window !== "undefined" ? window.__TAURI__ : undefined;
}

/** Whether this page is running inside the Tauri window (rather than a plain browser tab). */
export function isTauri() {
  const t = tauri();
  return Boolean(t && t.core && typeof t.core.invoke === "function");
}

/**
 * Test/design seam: replace the transport.
 *
 * Set to a function `(command, args) => Promise<any>` to answer calls without Rust.
 *
 * **Nothing calls it today, and this note used to claim otherwise.** It said the styleguide route
 * was a user; the styleguide builds its components from literals and never touches the transport,
 * so the sentence described a wiring that did not exist — the same failure this repository keeps
 * finding in prose. What it is actually for is a headless test of a screen, which does not exist
 * yet either. It is kept rather than deleted because the seam is one assignment and the alternative
 * (a screen test that has to build a Tauri window) is not a test anybody would run.
 *
 * Production code must never call this — a UI that can fake its own data source is a UI that can
 * ship showing fake data.
 *
 * @type {null | ((command: string, args: object) => Promise<any>)}
 */
let transport = null;

/** @param {null | ((command: string, args: object) => Promise<any>)} fn */
export function setTransport(fn) {
  transport = fn;
}

/**
 * Does this stderr tail read as a sentence a person wrote, or as a crash?
 *
 * `forgeloop.fleet.cli`'s `Out` class writes deliberate, human-authored refusals to stderr —
 * "offline: nothing to plan against", "no key with id 4d22", "needs more memory than this machine
 * has". Those are far better headlines than anything this module could compose, and passing one
 * straight through is not the same as showing a raw Rust error: it is Python's message *to the
 * user*, which is exactly what we want on screen.
 *
 * A traceback is the opposite. It is addressed to us, it is unbounded, and its last line
 * (`KeyError: 'gpus'`) is meaningless to the person reading it. So the test is deliberately
 * conservative: short, no traceback markers, no leading punctuation of a stack frame. Anything that
 * fails it falls back to the generic sentence and keeps the whole text in `detail`, which is the
 * safe direction — a slightly vague headline over a confusing one.
 */
function readsAsProse(line) {
  const t = String(line || "").trim();
  if (!t || t.length > 200) return false;
  if (/^(Traceback|\s*File ")/.test(t)) return false;
  if (/^[A-Za-z_.]*(Error|Exception|Warning)\b\s*:/.test(t)) return false;
  return true;
}

/** The last non-empty line of a blob. What a CLI's actual complaint usually is. */
function lastLine(text) {
  const lines = String(text || "").split(/\r?\n/).filter((l) => l.trim() !== "");
  return lines.length ? lines[lines.length - 1].trim() : "";
}

/**
 * The bridge's `CliError` variants (`src-tauri/src/cli.rs`, a `kind`-tagged enum) rendered as
 * sentences.
 *
 * Each returns the headline, the hint, and what belongs in the disclosure. The Rust side owns the
 * facts; this owns the wording, because the wording is a UI decision and Rust should not be
 * carrying English for a window it cannot see.
 *
 * @type {Record<string, (e: any) => {message: string, hint?: string, detail?: string, retryable?: boolean}>}
 */
const CLI_ERRORS = {
  no_interpreter: (e) => ({
    // PythonError already carries a headline written for a person, plus ranked remedies. Using
    // them is the whole reason that type is structured rather than a string.
    message: e.headline || "ForgeLoop could not find a Python it can use.",
    // `title` is what `python.rs`'s `Remedy` actually carries. This read `summary` first, a field
    // no Rust type has ever produced — harmless, because the `||` fell through, and misleading for
    // exactly as long as nobody checked.
    hint: Array.isArray(e.remedies) && e.remedies.length
      ? e.remedies[0].title || undefined
      : undefined,
    detail: [e.detail, ...(Array.isArray(e.attempts) ? e.attempts.map((a) => JSON.stringify(a)) : [])]
      .filter(Boolean)
      .join("\n"),
    retryable: false,
  }),
  spawn: (e) => ({
    message: "ForgeLoop could not start Python.",
    hint: "It was there a moment ago. A permission change or antivirus is the usual cause.",
    detail: `${e.command || ""}\n${e.message || ""}`.trim(),
    retryable: true,
  }),
  timed_out: (e) => ({
    message: `This step did not finish within ${e.seconds} seconds and was given up on.`,
    hint: "The detail below is what it had said by then, which usually names what it is stuck on.",
    detail: `${e.command || ""}\n${e.stderr || ""}`.trim(),
    retryable: true,
  }),
  non_zero_exit: (e) => {
    // Most CLI refusals emit a JSON document anyway. When they do, its own error text is the most
    // accurate thing available and beats guessing from stderr.
    const fromPayload =
      e.payload && typeof e.payload === "object" && typeof e.payload.error === "string"
        ? e.payload.error
        : "";
    const tail = lastLine(e.stderr);
    const message = fromPayload || (readsAsProse(tail) ? tail : "");
    return {
      message: message || "ForgeLoop asked the fleet to do something and it declined.",
      hint: message ? undefined : "The detail below is what it said.",
      detail: e.stderr || "",
      retryable: false,
    };
  },
  not_json: (e) => ({
    message: "ForgeLoop could not read the fleet's answer.",
    // This one is genuinely a fault in the tooling rather than in the machine, and saying so stops
    // the user hunting for a setting that would fix it.
    hint: "Something wrote to the command's output channel that should not have. This is a bug.",
    detail: [e.parse_error, e.stdout_head, e.stderr].filter(Boolean).join("\n---\n"),
    retryable: false,
  }),
  refused: (e) => ({
    message: e.reason || "ForgeLoop declined to run that.",
    hint: "This is a rule in the app, not a failure on this machine.",
    detail: e.command || "",
    retryable: false,
  }),
};

/**
 * Turn anything a rejected `invoke` can produce into a renderable {@link IpcError}.
 *
 * The cases, in the order they actually occur:
 *
 * - **A `CliError` from the bridge** — a `kind`-tagged object from `src-tauri/src/cli.rs`. Rendered
 *   by {@link CLI_ERRORS} above, which is where every sentence the user reads about a failed CLI
 *   call is written.
 * - **A structured error** (`{code, message, ...}`) — this module's own errors, and anything a
 *   future command returns in that shape. Passed through.
 * - **A string** — an `Err(String)` or a panic message. The string goes to `detail` and the user
 *   sees a sentence naming the operation instead. This is the case the "no raw Rust strings in
 *   front of a user" rule exists for. It is deliberately a *worse* experience than the structured
 *   case, so the incentive points at keeping Rust errors structured.
 * - **Anything else** — an object with no message, a number, `undefined`. Serialised into `detail`
 *   under the same generic sentence.
 *
 * @param {string} command
 * @param {unknown} raw
 * @returns {IpcError}
 */
export function normalizeError(command, raw) {
  const generic = `ForgeLoop could not complete this step (${command}).`;

  if (raw && typeof raw === "object" && typeof raw.kind === "string" && CLI_ERRORS[raw.kind]) {
    const rendered = CLI_ERRORS[raw.kind](raw);
    return {
      code: raw.kind,
      message: rendered.message,
      hint: rendered.hint,
      detail: rendered.detail || undefined,
      retryable: rendered.retryable === true,
    };
  }

  if (raw && typeof raw === "object" && typeof raw.message === "string" && raw.message) {
    return {
      code: typeof raw.code === "string" && raw.code ? raw.code : "backend-error",
      message: raw.message,
      hint: typeof raw.hint === "string" ? raw.hint : undefined,
      detail: typeof raw.detail === "string" ? raw.detail : undefined,
      retryable: raw.retryable === true,
    };
  }

  if (typeof raw === "string") {
    return {
      code: "backend-error",
      message: generic,
      hint: "The technical detail below is what the underlying step reported.",
      detail: raw,
      retryable: false,
    };
  }

  let detail;
  try {
    detail = raw === undefined ? "undefined" : JSON.stringify(raw, null, 2);
  } catch {
    detail = String(raw);
  }
  return { code: "backend-error", message: generic, detail, retryable: false };
}

/**
 * Call a Tauri command. **Never throws, never rejects.**
 *
 * @template T
 * @param {string} command one of {@link COMMANDS}
 * @param {object} [args] serialisable arguments
 * @param {{signal?: AbortSignal, timeoutMs?: number}} [opts]
 * @returns {Promise<Result<T>>}
 *
 * `signal` lets a screen abandon a call when the user navigates away — the router hands every
 * screen an `AbortSignal` for exactly this. Abandoning is not cancelling: Rust keeps working and
 * finishes whatever it started. That is honest and it is the only thing this side can promise,
 * because an OS process cannot be un-spawned from JavaScript. Commands that genuinely need to stop
 * something have their own stop command ({@link COMMANDS.STOP_MODEL}, {@link COMMANDS.CANCEL_CHAT}).
 *
 * `timeoutMs` is opt-in and has no default, for a reason worth stating: the useful default would be
 * wrong. A `scan` should answer in under a second, but a `start_model` that pulls a 18 GB model is
 * legitimately a twenty-minute operation, and a formatter-style default timeout would abort it and
 * tell the user the app is broken. Screens that know their own budget pass one; the rest wait and
 * show progress.
 */
export async function invoke(command, args = {}, opts = {}) {
  const { signal, timeoutMs } = opts;

  if (signal && signal.aborted) {
    return err("abandoned", "This step was abandoned because the screen changed.", {
      retryable: true,
    });
  }

  const call = transport
    ? transport(command, args)
    : (() => {
        const t = tauri();
        if (!t || !t.core || typeof t.core.invoke !== "function") {
          return Promise.reject({
            code: "no-bridge",
            message: "This page is not running inside the ForgeLoop window.",
            hint:
              "Open the app itself. In a plain browser the layout renders but nothing can talk to " +
              "the machine, because there is no Rust side to ask.",
            detail: "window.__TAURI__ is absent (tauri.conf.json needs app.withGlobalTauri = true).",
          });
        }
        return t.core.invoke(command, args);
      })();

  /** @type {Promise<any>[]} */
  const races = [call];
  let timer = null;
  if (typeof timeoutMs === "number" && timeoutMs > 0) {
    races.push(
      new Promise((_, reject) => {
        timer = setTimeout(
          () =>
            reject({
              code: "timeout",
              message: "This step is taking longer than expected and was given up on.",
              hint: "It may still be running. Check the log, then try again.",
              detail: `${command} exceeded ${timeoutMs} ms`,
              retryable: true,
            }),
          timeoutMs,
        );
      }),
    );
  }
  if (signal) {
    races.push(
      new Promise((_, reject) => {
        signal.addEventListener(
          "abort",
          () =>
            reject({
              code: "abandoned",
              message: "This step was abandoned because the screen changed.",
              detail: `${command} abandoned by the router`,
              retryable: true,
            }),
          { once: true },
        );
      }),
    );
  }

  try {
    const value = await Promise.race(races);
    return ok(value);
  } catch (raw) {
    return { ok: false, error: normalizeError(command, raw) };
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

/**
 * Subscribe to a Rust-emitted event.
 *
 * Resolves to a {@link Result} whose value is the **unsubscribe function**, so a screen can write
 * the same `isOk` branch it writes everywhere else instead of learning a second error idiom for
 * events. A failed subscription carries no unsubscribe function at all — rather than a no-op one —
 * because a screen holding something callable would have no way to tell "subscribed" from "not
 * subscribed", and would report itself as live when it is deaf. Cleanup goes through
 * {@link unsubscribeAll}, which skips the failures.
 *
 * In practice the only channel is {@link EVENT_CHANNEL} and the thing to call is
 * {@link listenEvents}; this stays exported because Tauri's own `tauri://` events exist and a
 * screen that needs one should not have to reach past this module to get it.
 *
 * @param {string} event the channel name
 * @param {(payload: any) => void} handler called with the event payload, not the envelope
 * @returns {Promise<Result<() => void>>}
 */
export async function listen(event, handler) {
  const t = tauri();
  if (!t || !t.event || typeof t.event.listen !== "function") {
    return err("no-bridge", "Live updates are not available outside the ForgeLoop window.", {
      detail: "window.__TAURI__.event is absent",
    });
  }
  try {
    const unlisten = await t.event.listen(event, (e) => {
      // A handler that throws must not kill the subscription — one bad render would silence every
      // later event on that channel, and the symptom (a log pane that stops updating halfway) is
      // very hard to trace back to a stray TypeError in a formatter.
      try {
        handler(e && "payload" in e ? e.payload : e);
      } catch (handlerError) {
        console.error(`[ipc] handler for ${event} threw`, handlerError);
      }
    });
    return ok(unlisten);
  } catch (raw) {
    return { ok: false, error: normalizeError(`listen:${event}`, raw) };
  }
}

/**
 * Subscribe to {@link EVENT_CHANNEL} and dispatch each event to the handler for its `kind`.
 *
 * This exists because the bridge has **one** channel carrying a tagged union, not one channel per
 * kind. A screen that wants tokens and log lines subscribes once and gets both, which is also the
 * only way to preserve their relative order — two subscriptions to two names would interleave by
 * whatever order the listeners happened to be registered in.
 *
 * `handlers` is `{[kind]: fn}` using {@link EVENT_KINDS} values. An event whose kind has no handler
 * is ignored silently: a screen that only cares about `log` should not have to write five empty
 * functions, and a new variant added on the Rust side must not break the screens that predate it.
 * That is the one place in this module where something is dropped without a word, and it is safe
 * because every event is a snapshot or an append — never an instruction a screen must not miss.
 *
 * @param {Record<string, (payload: any) => void>} handlers
 * @returns {Promise<Result<() => void>>}
 */
export async function listenEvents(handlers) {
  return listen(EVENT_CHANNEL, (payload) => {
    const kind = payload && payload.kind;
    const handler = handlers[kind];
    if (handler) handler(payload);
  });
}

/**
 * Unsubscribe a batch of {@link listen} results, ignoring the ones that never subscribed.
 *
 * Cleanup runs on the unmount path, where there is nobody to report to and nothing to be done about
 * a failure. Swallowing here is correct for that reason and for no other; nothing else in this file
 * swallows anything.
 *
 * @param {Array<Result<() => void>>} subscriptions
 */
export function unsubscribeAll(subscriptions) {
  for (const sub of subscriptions) {
    if (!isOk(sub)) continue;
    try {
      sub.value();
    } catch {
      /* already gone; the window is closing or the listener was dropped Rust-side */
    }
  }
}

/**
 * Copy text to the clipboard, as a {@link Result} like everything else here.
 *
 * Uses the web API, which is available inside the webview over the app's own origin. It can still
 * be refused — a browser tab opened for design work is not a secure context on every host, and
 * platform clipboard permissions vary — and **a refusal is reported rather than swallowed**. That
 * matters more than it sounds: a copy button that silently does nothing leaves the user believing
 * they hold the value, pasting stale content somewhere else, and blaming the other application.
 *
 * There is deliberately no Rust fallback. The bridge exposes no clipboard command today, and adding
 * one to paper over a permission problem we have not actually observed on the target platform would
 * be a command that exists for a hypothetical. If Windows turns out to refuse this in the packaged
 * app, the fix is a `clipboard_write` command in `src-tauri/src/commands.rs` and one more branch
 * here — and the failure path below is what will tell us, because it says so on screen.
 *
 * @param {string} text
 * @returns {Promise<Result<true>>}
 */
export async function copyText(text) {
  const value = String(text ?? "");
  if (typeof navigator !== "undefined" && navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(value);
      return ok(true);
    } catch (error) {
      return err("clipboard-denied", "ForgeLoop could not put that on the clipboard.", {
        hint: "Select the text and copy it by hand.",
        detail: String(error),
      });
    }
  }
  return err("clipboard-unavailable", "ForgeLoop could not put that on the clipboard.", {
    hint: "Select the text and copy it by hand.",
    detail: "the clipboard API is not available in this context",
  });
}
