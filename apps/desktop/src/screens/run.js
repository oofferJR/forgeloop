/**
 * run.js — the moment of commitment.
 *
 * ## What this screen is for
 *
 * Everything before this screen is reversible. Reading a plan costs nothing, and browsing models
 * costs nothing. Pressing the button here spends bandwidth, fills memory and starts a process that
 * will hold a graphics card for as long as it runs. So the whole design of this pane is: **say
 * exactly what is about to happen, in words a non-specialist can act on, and then ask.**
 *
 * The four waits behind that button are genuinely different — the plan, the download, the runtime
 * install, the model load — and they fail in different ways. On this machine a 17 GiB model spends
 * over two minutes in the last one alone. A spinner is not an acceptable rendering of that: it says
 * "something is happening" for two minutes and then either stops or does not, and the user has no
 * way to tell a slow load from a wedged one. So the server's own output is on screen the whole
 * time, and the phase, and the elapsed clock the supervisor is keeping.
 *
 * ## Where every number comes from
 *
 * `forgeloop fleet plan <reference> --json`, and nothing else. Not one figure below is computed
 * here: the memory split is `estimate.vram_bytes` / `estimate.ram_bytes`, the speed is
 * `prediction.decode_tps` with `prediction.basis` deciding whether it wears the estimated badge,
 * the context is `config.context`, the download is `download_bytes`. This screen chooses labels and
 * layout. It does not choose facts. The one place it comes close is documented at length at
 * {@link MOE_STREAM_SPEED_CAVEAT}, because it is a real gap in the contract and pretending
 * otherwise would be worse than the gap.
 *
 * ## The levers, which are the interesting part
 *
 * Batch 15 made ForgeLoop's placement decisions explicit and gave each one a `plain` sentence
 * written for somebody who does not know what an expert layer is. `plan --json`'s `levers[]` array
 * carries them: `name`, `applies`, `reason` (the fleet's technical account), `plain` (its
 * jargon-free one) and `detail` (the actual flags). This screen shows `plain` at the top level and
 * puts `detail`, `reason` and `notes` behind an Advanced disclosure. That split is the whole point:
 * a person who wants to know why their graphics card is not holding the whole model gets a sentence
 * they can read, and a person who wants `--n-cpu-moe 38` is one click away from it.
 *
 * ## Events
 *
 * One channel (`forgeloop://event`), dispatched on `kind`, exactly as `src-tauri/src/events.rs`
 * defines it. `progress` and `status` carry whole snapshots rather than deltas, so this screen
 * paints the latest one and is correct regardless of what it missed. Every session event carries a
 * `run` id and events from an older run are dropped — stopping one model and starting another
 * leaves the dying child's last lines in flight, and without that filter they would paint the new
 * session's panel with the old session's death.
 */

import {
  button,
  caption,
  copyField,
  confirmDialog,
  el,
  emptyState,
  errorNotice,
  estimatedBadge,
  grid,
  labelledValue,
  logPane,
  panel,
  progressLine,
  row,
  statTile,
} from "../lib/components.js";
import { bytes, count, duration, isKnown, tps } from "../lib/format.js";
import { COMMANDS, EVENT_KINDS, invoke, isOk, isTauri, listenEvents, unsubscribeAll } from "../lib/ipc.js";
import { hashFor } from "../lib/router.js";

// =================================================================================================
// The one sentence this screen has to carry that `plan --json` does not
// =================================================================================================

/**
 * The speed caveat for a mixture-of-experts stream, mirrored from `forgeloop/fleet/plan.py`.
 *
 * **This is a duplicated string and it should not have to be.** `Plan.summary()` composes it into
 * the human rendering of `fleet plan`, gated on `cfg.mode == ExecutionMode.MOE_STREAM`; the
 * `--json` document carries `config.mode` but not the sentence, because `Plan.to_dict()` exports
 * fields and not prose. So the GUI has two options and both are bad: drop the caveat, or keep a
 * copy.
 *
 * Dropping it is the worse one, and not marginally. `prediction.decode_tps` for this machine's
 * 30B mixture-of-experts is about 20 tok/s, and ForgeLoop has *measured* 2.08 tok/s for that
 * placement on this hardware — the predictor says so itself, in `prediction.notes`. A window that
 * prints "20 tokens a second" with nothing but an `est.` badge beside it has set an expectation the
 * machine will miss by an order of magnitude, to the one audience least equipped to notice. The
 * badge says *how* we know; this sentence says *how wrong we expect to be*, and they are not the
 * same warning.
 *
 * So it is copied, and copied with the mitigations that make a copy survivable:
 *
 * - **It is gated on a structural field, never on prose.** `config.mode === "moe_stream"` is the
 *   same condition `plan.py` uses. No substring search over an English sentence decides anything
 *   here — that is the failure mode `events.rs` warns about for start phases and it applies with
 *   equal force to a caveat.
 * - **The fleet's own words are on the same screen anyway.** `prediction.notes[]` is rendered
 *   verbatim and in full in the Advanced disclosure below, including the note that names the
 *   measured 2.08 tok/s and says the arithmetic runs "SEVERAL TIMES optimistic". If this copy ever
 *   drifts, the authoritative text is still one click away and still correct.
 * - **The fix is named.** A `speed_caveat` string (or a `summary_lines` block) in
 *   `Plan.to_dict()`, added to `GUI_JSON_KEYS` in `tests/test_desktop_contract.py`, and this
 *   constant becomes a fallback and then goes away. That is a change to the Python package, which
 *   owns the wording, and it is where it belongs.
 */
const MOE_STREAM_SPEED_CAVEAT =
  "but for this kind of split ForgeLoop's estimate has measured several times too optimistic, " +
  "so expect noticeably less";

/** The `config.mode` token the caveat above applies to. Owned by `forgeloop/fleet/types.py`. */
const MOE_STREAM_MODE = "moe_stream";

// =================================================================================================
// Vocabulary
// =================================================================================================

/**
 * Words for `StartPhase` (`src-tauri/src/events.rs`), which serialises camelCased.
 *
 * The phases are decided from structural evidence on the Rust side — a process exists, a socket
 * refuses, a socket answers 503, a socket answers 200 — so these sentences describe *what is
 * true*, not what the CLI happened to print. The CLI's own narration rides along in `lastLine` and
 * is displayed beside them, uninterpreted.
 */
const PHASE_WORDS = Object.freeze({
  preparing:
    "Getting ready — reading the plan, downloading the model if it is not here yet, and " +
    "installing the local server if it is not here yet",
  loading: "Loading the model into memory. This is the long one",
  endpointUp: "The server is answering. ForgeLoop is measuring how fast it actually is",
});

/** Words for `SessionState`. Same source, same camelCase. */
const STATE_WORDS = Object.freeze({
  idle: "nothing is running",
  starting: "starting",
  ready: "running",
  stopping: "stopping",
  stopped: "stopped on its own",
  failed: "did not start",
});

/**
 * Turn an `ErrorPayload` (`events.rs`) into the shape `components.errorNotice()` renders.
 *
 * `ipc.normalizeError` handles the `CliError` variants the bridge's shell-out produces, but the
 * session and chat commands reject with a different type: `{code, message, detail: string[]}`,
 * where `detail` is **the tail of the server's own log**. That array is the entire reason the type
 * exists — "a start that fails surfaces the server's last lines, not a bare exit code" — and
 * `normalizeError` drops it, because it looks for a `detail` that is a string. So it is joined
 * here rather than lost.
 *
 * **This recovers the payloads that arrive as events and as snapshots, which is where it matters,
 * and it cannot recover the ones that arrive as a rejected `invoke`.** By the time a rejection
 * reaches a screen, `ipc.js` has already normalised it and the array is gone. That is a gap in
 * `lib/ipc.js` and the fix belongs there: one more branch in `normalizeError` joining an array
 * `detail`, which would cover all five session and chat commands at once. In practice the loss is
 * bounded — `ModelSupervisor::start`'s early refusals (`alreadyRunning`, `launcherMissing`) carry
 * no detail to lose, and a server that gets far enough to *have* a log tail records it in the
 * snapshot, where `paintSession` reads it. It is written down because "small today" is how a gap
 * survives to the day it is not.
 *
 * @param {{code?: string, message?: string, detail?: string[]}} payload
 * @param {string} [hint]
 * @returns {import("../lib/ipc.js").IpcError}
 */
function fromErrorPayload(payload, hint) {
  const e = payload || {};
  const detail = Array.isArray(e.detail) ? e.detail.join("\n") : e.detail;
  return {
    code: typeof e.code === "string" && e.code ? e.code : "internal",
    message: e.message || "ForgeLoop could not start the model.",
    hint,
    detail: detail || undefined,
    // Only the codes where trying the same thing again could plausibly do something different.
    // A retry button on "this machine does not have the memory" trains people to click through.
    retryable: e.code === "transport" || e.code === "startTimeout",
  };
}

// =================================================================================================
// What Chat needs to know, and cannot ask for
// =================================================================================================

/**
 * What the last launch from this window asked for, remembered so the Chat screen can name the
 * context window it is filling.
 *
 * **This exists because of a specific hole in the contract, not because screens should share
 * state.** `serve --json` emits a `config` block containing `context`; `ServeEndpoint` in
 * `src-tauri/src/events.rs` does not parse it, so `session_status` — which is everything Chat can
 * see — carries the model, the URLs, the pid and the measurement, and no window size. Chat can
 * therefore count what it is sending and cannot say what it is sending it into.
 *
 * The alternatives were worse. Chat could call `plan_model` again, but it has no reference to plan
 * against: `endpoint.model` is a display name (`Qwen3-Coder-30B-A3B-Instruct`), not a hub repo, and
 * feeding a display name to the planner would be a guess. Chat could assume a default context,
 * which would be inventing the number this repo is most careful never to invent. So Run — which
 * *did* read `config.context` out of a real plan document, and *did* pass it to the launch — leaves
 * it here, keyed by the supervisor's run id.
 *
 * Keyed by run id, and that is what makes it honest: after a window reload the record is empty and
 * Chat says the window size is unknown rather than showing a stale one, and after a second launch
 * an old value cannot be read for a new run. It degrades to "we do not know", which is the correct
 * answer when we do not know.
 *
 * **The real fix** is `context` on `ServeEndpoint`, parsed from `serve --json`'s `config.context`
 * in `parse_serve_document`, at which point Chat reads it from the snapshot and this goes away.
 *
 * @type {{run: number|null, reference: string, context: number|null}}
 */
const LAUNCH_RECORD = { run: null, reference: "", context: null };

/**
 * What Run launched for this run id, or `null` when it did not launch it (or the window reloaded).
 * Read by `chat.js`. See {@link LAUNCH_RECORD}.
 *
 * @param {number|null|undefined} run the `run` field of the session snapshot Chat is looking at
 * @returns {{reference: string, context: number|null}|null}
 */
export function launchRecord(run) {
  if (LAUNCH_RECORD.run === null || run === null || run === undefined) return null;
  if (Number(run) !== Number(LAUNCH_RECORD.run)) return null;
  return { reference: LAUNCH_RECORD.reference, context: LAUNCH_RECORD.context };
}

// =================================================================================================
// Screen-local styles
// =================================================================================================

/**
 * Styles for the handful of things this screen has that the shared vocabulary does not.
 *
 * Adopted through `CSSStyleSheet` rather than written into `styles/components.css` for two
 * reasons. The shared sheet is the *shared* vocabulary — a rule that only the Run screen uses does
 * not belong in the file every screen loads, and a screen whose styles ship inside it is a screen
 * that can be deleted in one file. And a constructed stylesheet is CSSOM, which the app's
 * `style-src 'self'` does not cover, where a `<style>` element with text in it would be dropped by
 * the webview exactly like the `style` attribute is (see the note in index.html).
 *
 * Everything here is a token or a `color-mix()` over one, so the palette stays generated from
 * `forgeloop/tui/theme.py` and there is still exactly one place a colour literal exists.
 */
const STYLES = `
.flr-plain {
  display: grid;
  grid-template-columns: minmax(0, 12rem) minmax(0, 1fr);
  gap: var(--fl-space-2) var(--fl-space-4);
  align-items: baseline;
}
.flr-plain__term {
  color: var(--fl-text-dim);
  font-size: var(--fl-fs-sm);
}
.flr-plain__def {
  color: var(--fl-text);
  min-width: 0;
}
.flr-caveat {
  display: block;
  margin-top: 2px;
  color: var(--fl-warning);
  font-size: var(--fl-fs-sm);
  line-height: 1.5;
}
.flr-lever {
  padding: var(--fl-space-2) 0;
  border-top: 1px solid var(--fl-line-hairline);
}
.flr-lever:first-child { border-top: none; }
.flr-lever__plain { color: var(--fl-text); line-height: 1.55; }
.flr-lever__name {
  font-family: var(--fl-font-mono);
  font-size: var(--fl-fs-xs);
  color: var(--fl-text-dim);
  text-transform: none;
}
.flr-lever--skipped .flr-lever__plain { color: var(--fl-text-muted); }
.flr-prose {
  margin: 0 0 var(--fl-space-2) 0;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
.flr-prose:last-child { margin-bottom: 0; }
.flr-notes {
  margin: 0;
  padding-inline-start: var(--fl-space-4);
  color: var(--fl-text-muted);
  font-size: var(--fl-fs-sm);
  line-height: 1.6;
}
.flr-notes li { margin: var(--fl-space-1) 0; overflow-wrap: anywhere; }
.flr-lastline {
  margin-top: var(--fl-space-2);
  padding: var(--fl-space-2);
  border-radius: var(--fl-radius-sm);
  background: var(--fl-bg-sunken);
  font-family: var(--fl-font-mono);
  font-size: var(--fl-fs-sm);
  color: var(--fl-text-muted);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  min-height: 1.5em;
}
.flr-flags {
  margin: 0;
  font-family: var(--fl-font-mono);
  font-size: var(--fl-fs-sm);
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  color: var(--fl-text-muted);
}
.flr-disclosure > summary {
  font-size: var(--fl-fs-sm);
  color: var(--fl-text-muted);
  cursor: pointer;
  padding: 2px 0;
  width: fit-content;
}
.flr-disclosure > summary:hover { color: var(--fl-text); }
.flr-disclosure[open] > summary { margin-bottom: var(--fl-space-2); }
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
    console.warn("[run] screen styles not adopted", error);
  }
}

// =================================================================================================
// Small builders
// =================================================================================================

/** A term/definition row in the plain-language plan. `extra` sits under the value, dimmer. */
function plainRow(term, valueNode, extra) {
  return [
    el("div", { class: "flr-plain__term", text: term }),
    el("div", { class: "flr-plain__def" }, valueNode, extra || null),
  ];
}

/** A paragraph of the fleet's own prose. Always `textContent`; never parsed, never trimmed. */
function prose(text) {
  return el("p", { class: "flr-prose", text: String(text) });
}

/**
 * What the last `/health` probe saw, as words.
 *
 * `status` is `null` when nothing was listening, which is a different fact from any HTTP code and
 * has to read as one — "no answer" rather than "HTTP null". The server's own `detail` is appended
 * by the caller verbatim; llama.cpp puts `"loading model"` there while the weights go in, and that
 * is its account of itself, not ours.
 */
function healthWords(health) {
  const status = health && health.status;
  return status === null || status === undefined ? "no answer" : `HTTP ${status}`;
}

/** A bulleted list of the fleet's own sentences, verbatim. */
function noteList(items) {
  const lines = (items || []).filter((n) => typeof n === "string" && n.trim() !== "");
  if (!lines.length) return null;
  return el("ul", { class: "flr-notes" }, ...lines.map((n) => el("li", { text: n })));
}

/**
 * A collapsed disclosure — this screen's one gesture for "the technical version is right here".
 *
 * Its own class rather than `components.errorNotice`'s `fl-error__details`, which looks identical
 * and would have worked. That class is BEM-scoped to the error block, and borrowing it here would
 * mean the plan's Advanced section broke the day somebody legitimately restyled errors. Six lines
 * of CSS is cheaper than that coupling.
 */
function disclosure(summaryText, ...children) {
  return el(
    "details",
    { class: "flr-disclosure" },
    el("summary", { text: summaryText }),
    ...children.filter(Boolean),
  );
}

// =================================================================================================
// The plan, in plain words
// =================================================================================================

/**
 * The four or five sentences a person needs before agreeing to a launch.
 *
 * Deliberately the same five questions `Plan.summary()` answers in the terminal — where it runs,
 * how fast, how much it keeps in view, what memory it needs, what it will download — because a
 * user who has read one should recognise the other. The *labels* are written here (that is a UI
 * decision); every *value* is a field.
 *
 * @param {object} plan the `plan --json` document
 */
function plainPlan(plan) {
  const config = plan.config || {};
  const estimate = plan.estimate || {};
  const prediction = plan.prediction || {};
  const rows = [];

  // Where it runs. Stated as the two quantities rather than as a phrase like "mostly on the
  // graphics card", because the phrase would be a mapping this screen invented over two numbers,
  // and the numbers are both more informative and not ours to summarise.
  const placement = [
    `${bytes(estimate.vram_bytes)} on the graphics card`,
    `${bytes(estimate.ram_bytes)} in ordinary system memory`,
  ];
  if (isKnown(estimate.disk_bytes) && Number(estimate.disk_bytes) > 0) {
    placement.push(`${bytes(estimate.disk_bytes)} left on disk and read while it runs`);
  }
  rows.push(...plainRow("Where it runs", el("span", { text: placement.join(", ") })));

  // How fast. The badge says the number is arithmetic rather than a stopwatch; the caveat below it
  // says how far off that arithmetic has been measured to be on this kind of placement.
  const speed = el(
    "span",
    {},
    el("span", { text: `${tps(prediction.decode_tps)} once it starts answering ` }),
    estimatedBadge({ basis: prediction.basis }),
  );
  const caveat =
    String(config.mode || "") === MOE_STREAM_MODE
      ? el("span", { class: "flr-caveat", text: `— ${MOE_STREAM_SPEED_CAVEAT}.` })
      : null;
  rows.push(...plainRow("How fast", speed, caveat));

  rows.push(
    ...plainRow(
      "How much it keeps in view",
      el("span", { text: `${count(config.context)} tokens of conversation at a time` }),
    ),
  );

  rows.push(
    ...plainRow(
      "Memory it needs",
      el(
        "span",
        {},
        el("span", { text: `${bytes(estimate.total_bytes)} in total ` }),
        estimatedBadge({ words: "the planner's arithmetic over the model's own tensor table" }),
      ),
    ),
  );

  // The download line is the one with a cost attached, so it is stated here and again inside the
  // confirmation. `download_bytes` is 0 when the file is already in the cache — which is a
  // different and much better fact than "unknown", and is worded as such.
  const download = Number(plan.download_bytes || 0);
  rows.push(
    ...plainRow(
      "What it will download",
      el("span", {
        text:
          download > 0
            ? `${bytes(download)}, once — after that it starts from disk`
            : "nothing — the file is already on this machine",
      }),
    ),
  );

  return el("div", { class: "flr-plain" }, ...rows);
}

/**
 * The levers, which since Batch 15 are the interesting part of a plan.
 *
 * The top level is `plain` and only `plain` — the sentence the fleet wrote for somebody who has
 * never heard of an expert layer. Everything else about a lever (`detail`, which is the literal
 * flags; `reason`, which is the technical account; `notes`, which say which parts of it are
 * estimates) goes behind the disclosure, along with the levers that did **not** apply and the
 * fleet's reason for each. Those refusals are worth keeping: "ForgeLoop considered 23 candidate
 * draft models and could not use any of them" is the answer to a question the user is about to
 * ask.
 *
 * @param {object} plan
 */
function leversPanel(plan) {
  const levers = Array.isArray(plan.levers) ? plan.levers : [];
  const applied = levers.filter((l) => l && l.applies);

  const children = [];
  if (applied.length === 0) {
    children.push(
      caption(
        "ForgeLoop did not have to do anything special for this machine — the model fits the way " +
          "it comes.",
      ),
    );
  } else {
    children.push(
      caption(
        "This machine cannot hold the whole model the obvious way, so ForgeLoop changed how it is " +
          "laid out. In its own words:",
      ),
    );
    for (const lever of applied) {
      children.push(
        el(
          "div",
          { class: "flr-lever" },
          el("div", { class: "flr-lever__plain", text: lever.plain || lever.reason || "" }),
          el("div", { class: "flr-lever__name", text: lever.name || "" }),
        ),
      );
    }
  }

  // The Advanced view. Every string in it is the CLI's, printed as it arrived.
  const advancedChildren = [];
  for (const lever of levers) {
    advancedChildren.push(
      el(
        "div",
        { class: `flr-lever${lever.applies ? "" : " flr-lever--skipped"}` },
        el("div", {
          class: "flr-lever__name",
          text: `${lever.name || "?"} — ${lever.applies ? "applied" : "not applied"}`,
        }),
        lever.detail ? el("pre", { class: "flr-flags", text: lever.detail }) : null,
        lever.reason ? prose(lever.reason) : null,
        noteList(lever.notes),
      ),
    );
  }
  const config = plan.config || {};
  const extra = config.extra && typeof config.extra === "object" ? config.extra : {};
  const flagLines = [
    `model_path      ${config.model_path ?? "?"}`,
    `mode            ${config.mode ?? "?"}`,
    `context         ${count(config.context)}`,
    `gpu_layers      ${config.gpu_layers ?? "?"} of ${config.layers_total ?? "?"}`,
    `cache_type_k/v  ${config.cache_type_k ?? "?"} / ${config.cache_type_v ?? "?"}`,
    `batch / ubatch  ${config.batch ?? "?"} / ${config.ubatch ?? "?"}`,
    `threads         ${config.threads ?? "?"}`,
    // `?? "?"` and not `|| "?"`: `false` is a real answer here and must print as `false`, where a
    // missing field must print as unknown. `||` would collapse the two into "?".
    `flash_attn      ${config.flash_attn ?? "?"}`,
    `mmap / mlock    ${config.mmap ?? "?"} / ${config.mlock ?? "?"}`,
    `host:port       ${config.host ?? "?"}:${config.port ?? "?"}`,
    ...Object.entries(extra).map(([k, v]) => `extra           ${k}${v === "" ? "" : ` ${v}`}`),
  ];
  advancedChildren.push(
    el(
      "div",
      { class: "flr-lever" },
      el("div", { class: "flr-lever__name", text: "the configuration that will be launched" }),
      el("pre", { class: "flr-flags", text: flagLines.join("\n") }),
    ),
  );

  children.push(
    disclosure("Advanced — the actual flags, and the ones ForgeLoop turned down", ...advancedChildren),
  );

  return panel({
    title: "What ForgeLoop chose for this machine",
    children,
  });
}

/**
 * The predictor's own assumption list and the planner's notes, verbatim and in full.
 *
 * Not summarised, not filtered, not searched for keywords. This is where the fleet says which of
 * its inputs were priors rather than measurements — "VRAM bandwidth 300 GB/s (PRIOR: the GPU did
 * not report one)" — and which of its outputs it distrusts, including the note that names the
 * measured 2.08 tok/s that {@link MOE_STREAM_SPEED_CAVEAT} exists to reflect. Rendering all of it
 * is the only rendering that cannot be wrong.
 */
function assumptionsPanel(plan) {
  const prediction = plan.prediction || {};
  const planNotes = Array.isArray(plan.notes) ? plan.notes : [];
  const predictionNotes = Array.isArray(prediction.notes) ? prediction.notes : [];
  if (!planNotes.length && !predictionNotes.length) return null;

  const children = [];
  if (planNotes.length) {
    children.push(caption("Worth knowing:"), noteList(planNotes));
  }
  if (predictionNotes.length) {
    const confidence = isKnown(prediction.confidence)
      ? `, confidence ${Math.round(Number(prediction.confidence) * 100)}%`
      : "";
    children.push(
      disclosure(
        `How the speed above was arrived at (basis: ${prediction.basis || "unknown"}${confidence})`,
        caption(
          "These are the predictor's own words. Every line that says PRIOR is an assumption rather " +
            "than a measurement of this machine.",
        ),
        noteList(predictionNotes),
      ),
    );
  }
  return panel({ title: "The fine print", children });
}

// =================================================================================================
// The screen
// =================================================================================================

/**
 * @param {HTMLElement} container
 * @param {import("../lib/router.js").RouteContext} ctx
 */
export async function mount(container, ctx) {
  adoptStyles("run", STYLES);
  const { signal, navigate, params, query } = ctx;

  /** The reference to plan and launch: `#/run/<encoded ref>`, or typed into the field below. */
  let reference = (params.rest || "").trim();
  /** A context override, from `#/run/<ref>?context=8192` or the field. `null` = let the planner choose. */
  let contextOverride = (() => {
    const raw = query.get("context");
    const n = raw === null ? NaN : Number(raw);
    return Number.isFinite(n) && n > 0 ? Math.trunc(n) : null;
  })();

  /** @type {object|null} the last `plan --json` document */
  let plan = null;
  /** @type {import("../lib/ipc.js").IpcError|null} */
  let planError = null;
  let planning = false;
  /** @type {object|null} the last `SessionSnapshot` */
  let status = null;
  /** Guards the button between the click and the supervisor's first answer. */
  let launching = false;
  /**
   * The last session-scoped failure, from a `UiEvent::Error` or from a snapshot's own `error`.
   *
   * Kept separately from `planError` because they are different things with different remedies: a
   * plan that could not be produced is a question about this machine, and a server that died is a
   * question about the run. Putting a session failure in the plan slot would report it twice — once
   * where the plan should be and once in the session panel — and hide the plan the user needs in
   * order to try again.
   *
   * @type {import("../lib/ipc.js").IpcError|null}
   */
  let sessionError = null;

  // ---------------------------------------------------------------------------------------------
  // Persistent nodes
  //
  // The log pane and the progress line are built once and moved between repaints rather than
  // rebuilt. Rebuilding them would throw away every line the server has written, which is the one
  // thing on this screen that cannot be recovered — the supervisor keeps only a 40-line tail.
  // ---------------------------------------------------------------------------------------------
  const log = logPane({ label: "Server output", max: 4000 });
  const progress = progressLine({ label: "Starting", detail: "" });
  const lastLineEl = el("div", { class: "flr-lastline", text: "" });

  const planSlot = el("div", {});
  const sessionSlot = el("div", {});
  const referenceSlot = el("div", {});
  container.append(referenceSlot, sessionSlot, planSlot);

  // ---------------------------------------------------------------------------------------------
  // Data
  // ---------------------------------------------------------------------------------------------

  async function refreshStatus() {
    const result = await invoke(COMMANDS.SESSION_STATUS, {}, { signal, timeoutMs: 8000 });
    if (isOk(result)) status = result.value;
    return result;
  }

  async function refreshPlan() {
    if (!reference) {
      plan = null;
      planError = null;
      return;
    }
    planning = true;
    paint();
    // No `timeoutMs`. A first plan for a model that is not in the cache reaches the Hub for a file
    // listing, and the bridge already caps it (`NETWORK_TIMEOUT` in cli.rs). A second, shorter
    // deadline here would abort a call that is working and report it as a failure of the machine.
    const result = await invoke(
      COMMANDS.PLAN,
      { reference, context: contextOverride ?? undefined },
      { signal },
    );
    planning = false;
    if (signal.aborted) return;
    if (isOk(result)) {
      plan = result.value;
      planError = null;
    } else {
      plan = null;
      planError = result.error;
    }
    paint();
  }

  // ---------------------------------------------------------------------------------------------
  // Actions
  // ---------------------------------------------------------------------------------------------

  /**
   * Ask, then start.
   *
   * The confirmation is explicit and states the download size before it is spent, because that is
   * the gate `fleet serve` puts in the terminal and a GUI that skipped it would be strictly less
   * careful than the CLI it is a view of. `StartOptions.assumeYes` answers the CLI's own prompt —
   * a child with no terminal cannot be asked — so this dialog *is* that prompt, moved.
   */
  async function startModel({ replaceExisting = false } = {}) {
    if (!plan || !plan.ok || launching) return;
    const config = plan.config || {};
    const download = Number(plan.download_bytes || 0);
    const estimate = plan.estimate || {};

    const detail = el(
      "div",
      { class: "flr-plain" },
      ...plainRow("Model", el("span", { text: plan.display_name || reference })),
      ...plainRow(
        "Download",
        el("span", {
          text: download > 0 ? `${bytes(download)} over the network, once` : "nothing to download",
        }),
      ),
      ...plainRow(
        "Memory",
        el("span", {
          text:
            `${bytes(estimate.vram_bytes)} on the graphics card, ` +
            `${bytes(estimate.ram_bytes)} in system memory (estimated)`,
        }),
      ),
      ...plainRow("Context", el("span", { text: `${count(config.context)} tokens` })),
      ...(replaceExisting
        ? plainRow(
            "Also",
            el("span", {
              text:
                "the model that is running now will be stopped first, and anything talking to " +
                "it will lose its endpoint",
            }),
          )
        : []),
    );

    const agreed = await confirmDialog({
      title: replaceExisting ? "Replace the running model?" : "Start this model?",
      body:
        download > 0
          ? `ForgeLoop will download ${bytes(download)} and then start the model. The download ` +
            "happens once; after that it starts from disk."
          : "ForgeLoop will start the model. Nothing needs downloading.",
      confirmLabel: replaceExisting ? "Replace it" : "Start it",
      danger: replaceExisting,
      detail,
    });
    if (!agreed || signal.aborted) return;

    launching = true;
    sessionError = null;
    log.clear();
    progress.set({ label: "Starting", detail: "asking ForgeLoop to launch it", total: 0 });
    lastLineEl.textContent = "";
    paint();

    const options = {
      reference,
      // The planner picks the port and, when the user has not said otherwise, the context. Both are
      // passed through only when this screen has an actual answer for them — `undefined` means
      // "you choose", which is the CLI's own default and its job.
      context: contextOverride ?? undefined,
      // Measured speed is the only speed this app is allowed to present as a fact, and the
      // benchmark is what would produce it.
      //
      // **On this exact combination it does not, today, and that is a fleet bug rather than a
      // choice made here.** `serve --api-key <id>` locks llama-server with `--api-key-file`, and
      // `bench.run_benchmark` builds its `HttpBenchClient(handle.openai_base_url, ...)` with no
      // `api_key` — the parameter exists on the client and nothing passes one. So the decode phase
      // gets HTTP 401, the run ends there (a failed decode phase ends a benchmark by design), and
      // `measured` comes back `{"ok": false, ..., "decode_tps": 0.0}`. The panes gate on
      // `ok !== false` and show "not measured for this run", which is the truth; what the user
      // does not get is the one unbadged number on any screen.
      //
      // It is left ON rather than turned off with `auth`, for two reasons. The failure is cheap —
      // one refused request, not the half-minute a real measurement costs — so nobody is paying
      // for it. And the day `bench.py` passes the key it already has a parameter for, this starts
      // working with no change here; a `bench: !auth` written now would have to be found and undone
      // instead. The fix belongs to `forgeloop/fleet/bench.py`, and
      // `test_desktop_shell.py::test_every_reader_of_the_measured_block_checks_that_it_succeeded`
      // carries the measurement that says so.
      bench: true,
      auth: true,
      assumeYes: true,
      replaceExisting,
    };
    // **No `signal`.** Abandoning this call does not abandon the launch — the supervisor is already
    // downloading and the model server is already coming up — and the answer is what writes
    // LAUNCH_RECORD, which is module state the Chat screen reads. Dropping it because the user
    // clicked another tab during a two-minute start would cost Chat its context window for the rest
    // of the session, with nothing to show for it.
    const result = await invoke(COMMANDS.START_MODEL, { options });
    launching = false;

    if (isOk(result)) {
      status = result.value;
      // Remember what was launched so Chat can name the window it is filling. See LAUNCH_RECORD.
      // Written before the abandonment check, deliberately: the launch happened whether or not
      // this screen is still on display.
      LAUNCH_RECORD.run = status && status.run !== undefined ? status.run : null;
      LAUNCH_RECORD.reference = reference;
      LAUNCH_RECORD.context = Number.isFinite(Number(config.context))
        ? Number(config.context)
        : null;
      if (!signal.aborted) paint();
      return;
    }

    // One managed session at a time. The bridge refuses rather than silently leaving two model
    // servers holding VRAM, and the second answer — replace — is the user's to give, not ours.
    if (result.error.code === "alreadyRunning" && !replaceExisting) {
      await startModel({ replaceExisting: true });
      return;
    }
    // A launch that never started is a fact about the run, not about the plan. It goes in the
    // session slot beside the log, and the plan stays where it is — which is where the user has to
    // look to decide whether to try again with a smaller context.
    sessionError = result.error;
    if (!signal.aborted) paint();
  }

  async function stopModel() {
    const agreed = await confirmDialog({
      title: "Stop the model?",
      body:
        "The endpoint goes away immediately. Anything pointed at it — this window's Chat, an " +
        "editor, an agent — will stop getting answers until something is started again.",
      confirmLabel: "Stop it",
      danger: true,
    });
    if (!agreed || signal.aborted) return;
    const result = await invoke(COMMANDS.STOP_MODEL, {}, { signal });
    if (isOk(result)) status = result.value;
    paint();
  }

  // ---------------------------------------------------------------------------------------------
  // Painting
  // ---------------------------------------------------------------------------------------------

  // The reference bar is built **once** and only updated afterwards.
  //
  // Rebuilding it inside `paint()` would be simpler and is wrong: `paint()` runs on every session
  // state change, and a user who is halfway through typing a model name when the server finishes
  // loading would have the field replaced under their cursor — text gone, focus gone, with no
  // action of theirs to explain it. Persistent input is the one part of a screen that must not be
  // rendered from state.
  const referenceField = el("input", {
    class: "fl-copy__value fl-mono",
    type: "text",
    spellcheck: "false",
    value: reference,
    placeholder: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF, or a path to a .gguf file",
    "aria-label": "Model to run",
  });
  const contextField = el("input", {
    class: "fl-copy__value fl-mono",
    type: "text",
    spellcheck: "false",
    inputmode: "numeric",
    value: contextOverride === null ? "" : String(contextOverride),
    placeholder: "blank = let ForgeLoop choose",
    "aria-label": "Context size in tokens",
  });
  const planButton = button({ label: "Plan it", variant: "default", onClick: () => applyReference() });

  function applyReference() {
    const next = referenceField.value.trim();
    const raw = contextField.value.trim();
    const n = raw === "" ? null : Number(raw);
    contextOverride = raw === "" ? null : Number.isFinite(n) && n > 0 ? Math.trunc(n) : null;
    reference = next;
    // Navigating rather than re-planning in place, so that the plan somebody is reading is
    // linkable and survives a reload — see router.js on why a fragment is worth having in a window
    // with no address bar.
    const q = new URLSearchParams();
    if (contextOverride !== null) q.set("context", String(contextOverride));
    const target = hashFor("run", next, q);
    if (window.location.hash === target) refreshPlan();
    else navigate(target);
  }

  for (const field of [referenceField, contextField]) {
    field.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") applyReference();
    });
  }

  referenceSlot.append(
    panel({
      dense: true,
      children: [
        el(
          "div",
          { class: "fl-copy" },
          el("div", { class: "fl-copy__label", text: "Model" }),
          el("div", { class: "fl-copy__row" }, referenceField, planButton),
        ),
        el(
          "div",
          { class: "fl-copy" },
          el("div", { class: "fl-copy__label", text: "Context" }),
          el("div", { class: "fl-copy__row" }, contextField),
          el("div", {
            class: "fl-copy__hint",
            text:
              "How many tokens it keeps in view. Leave it blank and ForgeLoop picks the largest " +
              "window that still fits this machine.",
          }),
        ),
      ],
    }),
  );

  /** Update the bar in place. Never rebuilds it — see the note above. */
  function paintReference() {
    planButton.disabled = planning;
    planButton.textContent = planning ? "Planning…" : "Plan it";
  }

  /** The plan, or why there is none. */
  function paintPlan() {
    const running = status && (status.state === "starting" || status.state === "ready");

    if (!reference) {
      // With a live endpoint above it, "Nothing chosen yet" would read as a contradiction — there
      // is very obviously something running. It is still true that *this pane* has nothing to plan,
      // which happens after a reload: the window did not launch what is running and cannot name it
      // (see LAUNCH_RECORD). Saying that plainly is better than either the chooser's headline or an
      // empty box.
      planSlot.replaceChildren(
        running
          ? caption(
              "To plan a different model, put its name in the box above. ForgeLoop will show what " +
                "it would do before anything is downloaded or stopped.",
            )
          : emptyState({
              title: "Nothing chosen yet.",
              body:
                "Pick a model on the Models screen, or type a Hugging Face repository (or a path " +
                "to a .gguf file you already have) in the box above. ForgeLoop will work out how " +
                "to run it here before anything is downloaded.",
              actions: [
                button({
                  label: "Browse models",
                  variant: "primary",
                  onClick: () => navigate(hashFor("models")),
                }),
              ],
            }),
      );
      return;
    }

    if (planning && !plan) {
      planSlot.replaceChildren(
        panel({
          title: "Working out how to run this",
          children: [
            caption(
              "ForgeLoop is reading the model's own metadata and trying configurations against " +
                "this machine's memory. Nothing is being downloaded.",
            ),
            progressLine({ label: `Planning ${reference}`, detail: "" }),
          ],
        }),
      );
      return;
    }

    if (planError) {
      planSlot.replaceChildren(
        errorNotice(planError, { onRetry: planError.retryable ? () => refreshPlan() : undefined }),
      );
      return;
    }

    if (!plan) {
      planSlot.replaceChildren();
      return;
    }

    if (!plan.ok) {
      // A refusal is a real answer and it comes with reasons. `error` is the sentence, `next_step`
      // is the one thing to try, and `rejected[]` is every configuration that was evaluated with
      // the shortfall in bytes — which is what turns "it does not fit" into "it is 111.6 MB short".
      const rejected = Array.isArray(plan.rejected) ? plan.rejected.slice(0, 6) : [];
      planSlot.replaceChildren(
        panel({
          title: `ForgeLoop cannot run ${plan.display_name || reference} on this machine`,
          children: [
            plan.error ? prose(plan.error) : null,
            plan.next_step ? caption(`What to try: ${plan.next_step}`) : null,
            noteList(plan.notes),
            rejected.length
              ? disclosure(
                  "The configurations it tried, closest first",
                  el(
                    "ul",
                    { class: "flr-notes" },
                    ...rejected.map((r) =>
                      el("li", {
                        text:
                          Number(r.short_by_bytes) > 0
                            ? `${r.reason} (short by ${bytes(r.short_by_bytes)})`
                            : String(r.reason || ""),
                      }),
                    ),
                  ),
                )
              : null,
          ].filter(Boolean),
        }),
      );
      return;
    }

    // With something already running the button stays live and changes its words, rather than
    // greying out. One managed session at a time is the rule, and the two defensible answers to
    // "start a second" are replace or refuse — the bridge implements both and the choice is the
    // user's. A disabled button would make the replace path unreachable from the only screen that
    // knows what would replace what, and would leave them to work out that Stop-then-Start is the
    // way. The confirmation for it is the danger variant and says the running model will be
    // stopped first.
    const startButton = button({
      label: launching ? "Starting…" : running ? "Replace what is running" : "Start this model",
      variant: "primary",
      disabled: launching,
      title: running
        ? "Stops the model that is running now, then starts this one. You will be asked first."
        : undefined,
      onClick: () => startModel({ replaceExisting: Boolean(running) }),
    });

    // `.filter(Boolean)` and not a bare argument list: `assumptionsPanel` returns null for a plan
    // with no notes, and `ParentNode.replaceChildren(null)` does not skip the argument — it inserts
    // the four-character string "null". `components.el()` filters for exactly this reason; the
    // slot-level calls have to do it themselves.
    planSlot.replaceChildren(
      ...[
        panel({
          title: `ForgeLoop will run ${plan.display_name || reference} on this machine`,
          subtitle:
            plan.runtime && plan.runtime.available === false
              ? "The local server is not installed yet. Starting will install it first — you will " +
                "see it happen in the output below."
              : undefined,
          actions: [startButton],
          children: [plainPlan(plan)],
        }),
        leversPanel(plan),
        assumptionsPanel(plan),
      ].filter(Boolean),
    );
  }

  /** The session: starting, running, failed, or stopped. */
  function paintSession() {
    const snap = status || {};
    const state = String(snap.state || "idle");

    if (state === "idle" && !launching) {
      // A launch that was refused before a session existed leaves the supervisor idle and this
      // screen with the only copy of the reason. Showing nothing here would lose it.
      sessionSlot.replaceChildren(
        ...(sessionError
          ? [
              panel({
                title: "It did not start",
                children: [
                  errorNotice(sessionError, {
                    onRetry: plan && plan.ok ? () => startModel() : undefined,
                  }),
                ],
              }),
            ]
          : []),
      );
      return;
    }

    if (state === "starting" || launching) {
      const phase = String(snap.phase || "preparing");
      // The clock comes from the supervisor's snapshot, and only once there IS one. In the second
      // between the click and `start_model` returning, `status` is still the old idle snapshot with
      // `elapsedS: 0`, and rendering that would put "0 ms" on screen as though a start that has not
      // begun had already taken no time. Leaving the detail alone keeps the sentence `startModel`
      // put there ("asking ForgeLoop to launch it") until the first real reading arrives.
      progress.set({
        label: PHASE_WORDS[phase] || "Starting",
        ...(state === "starting" && isKnown(snap.elapsedS) ? { detail: duration(snap.elapsedS) } : {}),
      });
      if (state === "starting") lastLineEl.textContent = snap.lastLine || "";
      sessionSlot.replaceChildren(
        panel({
          title: `Starting ${plan && plan.display_name ? plan.display_name : reference}`,
          subtitle:
            "A large model takes minutes to load. Every line the server writes is below, as it " +
            "writes it.",
          actions: [button({ label: "Stop", variant: "danger", onClick: () => stopModel() })],
          children: [progress, lastLineEl, log],
        }),
      );
      return;
    }

    if (state === "ready") {
      sessionSlot.replaceChildren(readyPanel(snap), log);
      return;
    }

    if (state === "failed") {
      const tail = Array.isArray(snap.logTail) ? snap.logTail : [];
      const failure =
        (snap.error && snap.error.message
          ? fromErrorPayload(
              snap.error,
              "The server's own last lines are in the technical detail, and the whole output is below.",
            )
          : sessionError) || fromErrorPayload({});
      sessionSlot.replaceChildren(
        panel({
          title: "It did not start",
          children: [
            errorNotice(failure, { onRetry: plan && plan.ok ? () => startModel() : undefined }),
            tail.length
              ? disclosure(
                  "The last lines the server wrote",
                  copyField({ value: tail.join("\n"), multiline: true }),
                )
              : null,
          ].filter(Boolean),
        }),
        log,
      );
      return;
    }

    if (state === "stopping" || state === "stopped") {
      const tail = Array.isArray(snap.logTail) ? snap.logTail : [];
      sessionSlot.replaceChildren(
        panel({
          title: state === "stopping" ? "Stopping" : "The model stopped",
          children: [
            caption(
              state === "stopping"
                ? "Waiting for the server to exit."
                : "The server exited on its own — ForgeLoop did not ask it to.",
            ),
            // A server that died while serving arrives as an `Error` event and then a `stopped`
            // snapshot with no error on it. Showing what was said is the whole difference between
            // "it stopped" and a reason somebody can act on.
            state === "stopped" && sessionError ? errorNotice(sessionError) : null,
            state === "stopped" && !sessionError && tail.length
              ? disclosure(
                  "The last lines it wrote",
                  copyField({ value: tail.join("\n"), multiline: true }),
                )
              : null,
            state === "stopped" && plan && plan.ok
              ? row(button({ label: "Start it again", variant: "primary", onClick: () => startModel() }))
              : null,
          ].filter(Boolean),
        }),
        log,
      );
      return;
    }

    sessionSlot.replaceChildren(caption(`Session state: ${STATE_WORDS[state] || state}`));
  }

  /**
   * What is running, and how to reach it.
   *
   * The measured block is `serve --json`'s `measured`, passed through the bridge untouched — which
   * means its keys are the Python dataclass's (`decode_tps`, `ttft_s`, `samples`), snake_cased,
   * unlike every other field on the snapshot. That asymmetry is deliberate on the Rust side: "this
   * app must not summarise a measurement into a single number and lose the basis that says it was
   * one." It is noted here because it is exactly the kind of thing that looks like a typo.
   */
  function readyPanel(snap) {
    const endpoint = snap.endpoint || {};
    const measured = endpoint.measured && typeof endpoint.measured === "object" ? endpoint.measured : null;

    const stats = [];
    if (measured && measured.ok !== false) {
      stats.push(
        statTile({
          label: "Decode speed",
          value: isKnown(measured.decode_tps) ? tps(measured.decode_tps) : "?",
          hint:
            measured.samples > 0
              ? `measured here, over ${count(measured.samples)} timed generation(s)`
              : "measured here",
          basis: "measured",
          tone: "ok",
        }),
      );
      if (isKnown(measured.ttft_s)) {
        stats.push(
          statTile({
            label: "Time to first token",
            value: duration(measured.ttft_s),
            hint: "measured here",
            basis: "measured",
          }),
        );
      }
      if (isKnown(measured.load_time_s)) {
        stats.push(
          statTile({
            label: "Load time",
            value: duration(measured.load_time_s),
            hint: "measured here",
            basis: "measured",
          }),
        );
      }
    }

    const children = [
      // The one place in this application where the numbers are not predictions, and it says so
      // above them rather than relying on the absence of an `est.` badge to carry the difference.
      // An absent badge is an easy thing not to notice; a sentence is not.
      stats.length ? caption("Timed on this machine after it started. These are not estimates.") : null,
      stats.length
        ? grid(...stats)
        : caption(
            "No measurement was taken for this run, so there is no speed to show. ForgeLoop will " +
              "not show the prediction here — a served endpoint reporting an estimate as a fact is " +
              "the one thing it refuses to do.",
          ),
      copyField({
        label: "OpenAI-compatible base URL",
        value: endpoint.openaiBaseUrl || "",
        hint: "This is the one to give a client.",
      }),
      endpoint.anthropicBaseUrl
        ? copyField({ label: "Anthropic-compatible base URL", value: endpoint.anthropicBaseUrl })
        : null,
      el(
        "div",
        { class: "fl-grid" },
        labelledValue({ label: "Model", value: endpoint.model || "?" }),
        labelledValue({
          label: "Model id to send",
          value: endpoint.modelId || endpoint.model || "?",
          mono: true,
          hint: "What goes in the `model` field of a request.",
        }),
        labelledValue({
          label: "Key required",
          value: endpoint.authRequired ? "yes" : "no",
          hint: endpoint.authRequired
            ? "ForgeLoop minted one for this session and holds it. Connect can issue one for other programs."
            : "Every process on this machine can reach it.",
          tone: endpoint.authRequired ? "ok" : "warn",
        }),
        labelledValue({ label: "Server pid", value: endpoint.pid || "?", mono: true }),
      ),
      Number(endpoint.attempts) > 1
        ? caption(
            `It took ${count(endpoint.attempts)} attempts to launch. What ForgeLoop changed each ` +
              "time is below.",
          )
        : null,
      endpoint.recovery && endpoint.recovery.length
        ? disclosure("What ForgeLoop had to change to make it start", noteList(endpoint.recovery))
        : null,
      endpoint.notes && endpoint.notes.length ? noteList(endpoint.notes) : null,
      snap.health
        ? caption(
            `Last health check: ${healthWords(snap.health)}` +
              `${snap.health.detail ? ` — ${snap.health.detail}` : ""}`,
          )
        : null,
    ].filter(Boolean);

    return panel({
      title: `${endpoint.model || "A model"} is running`,
      subtitle: `up for ${duration(snap.elapsedS)}`,
      actions: [
        button({ label: "Chat with it", variant: "primary", onClick: () => navigate(hashFor("chat")) }),
        button({ label: "Connect something", onClick: () => navigate(hashFor("connect")) }),
        button({ label: "Stop", variant: "danger", onClick: () => stopModel() }),
      ],
      children,
    });
  }

  function paint() {
    paintReference();
    paintSession();
    paintPlan();
  }

  // ---------------------------------------------------------------------------------------------
  // Wiring
  // ---------------------------------------------------------------------------------------------

  if (!isTauri()) {
    container.replaceChildren(
      caption(
        "Start a local endpoint and watch it come up. Every figure here comes from " +
          "`forgeloop fleet plan <reference> --json`.",
      ),
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "There is no Rust side to ask, so there is no machine to plan against and nothing to " +
          "start. The layout renders; the facts cannot.",
      }),
    );
    return () => {};
  }

  /** @type {Array<import("../lib/ipc.js").Result<() => void>>} */
  const subscriptions = [];

  // Subscribe BEFORE the first status read, so nothing that happens in the gap is missed. A `status`
  // event carries a whole snapshot, so an event that arrives before the read simply wins and the
  // read's older answer is discarded by `seq` ordering on the Rust side — there is nothing to
  // reconcile.
  subscriptions.push(
    await listenEvents({
      [EVENT_KINDS.PROGRESS]: (event) => {
        if (!isCurrentRun(event.run)) return;
        progress.set({
          label: PHASE_WORDS[event.phase] || "Starting",
          detail: duration(event.elapsedS),
        });
        if (event.lastLine) lastLineEl.textContent = event.lastLine;
      },
      [EVENT_KINDS.LOG]: (event) => {
        if (!isCurrentRun(event.run)) return;
        log.write(event.line, { stream: event.stream === "stderr" ? "stderr" : "stdout" });
      },
      [EVENT_KINDS.STATUS]: (event) => {
        const previous = status;
        status = event.status;
        // A repaint per token would be wasteful; a repaint per state change is exactly right, and
        // `elapsedS` alone must not trigger one or the whole pane would rebuild once a second and
        // the user could never click anything.
        if (
          !previous ||
          previous.state !== status.state ||
          previous.phase !== status.phase ||
          previous.run !== status.run ||
          Boolean(previous.endpoint) !== Boolean(status.endpoint)
        ) {
          paint();
        } else if (status.state === "ready") {
          // Uptime and the health line live in the ready panel; refresh just that.
          sessionSlot.replaceChildren(readyPanel(status), log);
        }
      },
      [EVENT_KINDS.ERROR]: (event) => {
        // A session-scoped error. Chat-scoped ones (`stream` set, `run` null) belong to chat.js.
        //
        // This event is worth handling separately from the snapshot that follows it, because the
        // two do not always agree: when a running server dies, the supervisor emits
        // `Error { code: childDied }` with the log tail and then a snapshot whose state is
        // `stopped` and whose own `error` field is empty. Without this the window would report a
        // server crash as "the model stopped" and throw the reason away.
        if (event.run === null || event.run === undefined) return;
        if (!isCurrentRun(event.run)) return;
        sessionError = fromErrorPayload(event.error);
        paintSession();
      },
    }),
  );

  /**
   * Is this event about the session we are showing?
   *
   * Before the first snapshot arrives there is nothing to compare against, and the honest answer is
   * yes: the events are about *some* run and it is the only one there has been. Afterwards an older
   * run's trailing lines are dropped, which is the case this filter exists for — a `fleet serve`
   * child takes a second or two to drain its pipes after the endpoint has gone.
   */
  function isCurrentRun(run) {
    if (status === null || status.run === undefined) return true;
    return Number(run) === Number(status.run);
  }

  const first = await refreshStatus();
  if (signal.aborted) return () => unsubscribeAll(subscriptions);
  if (!isOk(first)) {
    container.replaceChildren(errorNotice(first.error, { onRetry: () => refreshStatus().then(paint) }));
    return () => unsubscribeAll(subscriptions);
  }

  // Seed the log with what the supervisor kept, so arriving mid-start (or after a reload) shows the
  // same lines as having been here the whole time rather than an empty pane.
  if (Array.isArray(status.logTail)) {
    for (const line of status.logTail) log.write(line);
  }

  // Arriving at `#/run` with something already running and no reference in the URL: plan the thing
  // that is running rather than showing an empty chooser above a live endpoint. The reference is
  // only known when this window is what launched it — see LAUNCH_RECORD.
  if (!reference) {
    const remembered = launchRecord(status.run);
    if (remembered) {
      reference = remembered.reference;
      if (contextOverride === null) contextOverride = remembered.context;
      // The fields were built from the URL, which did not have these. They are only ever written
      // here, before the user can have touched them.
      referenceField.value = reference;
      contextField.value = contextOverride === null ? "" : String(contextOverride);
    }
  }

  paint();
  if (reference) await refreshPlan();

  return () => unsubscribeAll(subscriptions);
}
