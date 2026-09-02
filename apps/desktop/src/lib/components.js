/**
 * components.js — the shared vocabulary the six screens compose.
 *
 * ## The rule this file exists to enforce
 *
 * The fleet is scrupulous about the difference between a number it **measured** on this machine and
 * a number it **assumed** from a prior. `PerfPrediction.basis` is `analytic` / `measured` /
 * `learned`; the search fit guess carries `basis: "estimated-from-name"`; `plan --json`'s prediction
 * ships a `notes` list that says things like "VRAM bandwidth 300 GB/s (PRIOR: the GPU did not
 * report one)". All of that care is undone by one screen that renders a prior in the same type as a
 * measurement. So {@link estimatedBadge} lives here, {@link estimatedFromBasis} maps the CLI's own
 * tokens onto it, and **every component that shows a number takes an `estimated` option**. A screen
 * that wants the distinction does not have to invent it, and a screen that forgets it is the one
 * place to look.
 *
 * The default direction is chosen deliberately: an unrecognised `basis` counts as *estimated*.
 * Being wrong toward "we are not sure" costs the user a badge they did not need; being wrong toward
 * "we measured this" costs them the ability to trust any number in the window.
 *
 * ## Shape
 *
 * Every constructor returns a **DOM element**, so composition is `parent.append(statTile(...))` with
 * no unwrapping. Components that change after construction attach their methods to that element —
 * `progressLine(...).set({done: 3})`, `logPane(...).write("…")`. There is no virtual DOM, no
 * reactive store and no template language: a window that renders a few hundred nodes does not need
 * one, and not having one is what keeps this frontend inspectable with the devtools element picker.
 *
 * ## Safety
 *
 * Nothing here ever assigns `innerHTML` from data. Every string a component displays goes through
 * `textContent`. This is not paranoia about a hostile machine — it is that model names, file paths
 * and error strings come from Hugging Face, from a user's disk and from a Rust error, and exactly
 * one of those needs to contain a `<` before an "escaping is handled upstream" assumption becomes a
 * script injection. The `el()` helper has no HTML-string path at all, so there is nothing to
 * forget.
 *
 * ## Motion
 *
 * Nothing here animates for longer than 120 ms and nothing animates position. See layout.css: the
 * app is dense and keyboard-first, and a control that slides is a control you cannot click yet.
 */

import { UNKNOWN } from "./format.js";
import { copyText, isOk } from "./ipc.js";

// =================================================================================================
// The element helper
// =================================================================================================

/**
 * Build an element.
 *
 * `props` handles the few things this app actually does: `class`, `text` (via `textContent`),
 * `dataset`, `style` (as an OBJECT — see below), and everything else as an attribute, plus `on*`
 * keys as listeners. Children may be elements, strings, or nullish (skipped), which is what makes
 * conditional composition read as `el("div", {}, maybeBadge && badge)` without a filter at every
 * call site.
 *
 * There is no way to pass HTML. That is the point; see the module note.
 *
 * **`style` must be an object, never a string, and that is a CSP requirement rather than a taste.**
 * The app ships `style-src 'self'` with no `'unsafe-inline'` (see index.html), which blocks the
 * `style="..."` *attribute* outright — a `setAttribute("style", ...)` here is silently dropped by
 * the webview and the element renders unstyled, with only a console warning to show for it. CSSOM
 * assignment (`node.style.background = ...`) is not covered by that directive and works. So the
 * helper accepts `{style: {background: value}}` and applies it through CSSOM, and a string is
 * refused loudly instead of failing quietly at runtime in the one build where anyone would notice.
 * Keeping the directive strict is worth this: it is the difference between "an injected string
 * cannot restyle this window" and a promise with an exception in it.
 *
 * @param {string} tag
 * @param {Record<string, any>} [props]
 * @param {...(Node|string|null|undefined|false)} children
 * @returns {HTMLElement}
 */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = String(value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "style") {
      if (typeof value === "string") {
        throw new TypeError(
          "el(): pass style as an object — the style attribute is blocked by this app's CSP " +
            "(style-src 'self'), so a string here would be dropped silently.",
        );
      }
      for (const [prop, v] of Object.entries(value)) {
        // setProperty covers custom properties (--fl-*) as well as ordinary ones; plain assignment
        // to node.style does not.
        node.style.setProperty(prop, String(v));
      }
    } else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** Inline SVG icon. Kept to a handful of 16px glyphs — no icon font, no sprite sheet, no network. */
function icon(path, { size = 14 } = {}) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  svg.append(p);
  return svg;
}

const ICONS = {
  copy: "M5 2h7a1 1 0 0 1 1 1v7h-1.5V3.5H5V2Zm-2 2.5h7A1 1 0 0 1 11 5.5v8a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1Zm.5 1.5v7h6v-7h-6Z",
  check: "M13.5 4.5 6.5 11.5 2.5 7.5l1-1 3 3 6-6 1 1Z",
  chevron: "M6 3.5 10.5 8 6 12.5l-1-1L8.5 8 5 4.5l1-1Z",
};

// =================================================================================================
// The estimated badge — the load-bearing one
// =================================================================================================

/**
 * The CLI's `basis` tokens, and whether each one means the number was actually observed here.
 *
 * These strings are owned by the Python package (`forgeloop/fleet/types.py`'s `PerfPrediction` and
 * `forgeloop/fleet/assistant/tools.py`'s `rough_fit`). They are listed rather than pattern-matched
 * so that a new one added upstream shows up as unrecognised — and therefore as *estimated* — rather
 * than being guessed at by a substring test that happens to contain "measure".
 */
const MEASURED_BASES = new Set(["measured"]);

/** Human wording for each known basis, used as the badge's explanation. */
const BASIS_WORDS = Object.freeze({
  measured: "measured on this machine",
  analytic: "calculated from bandwidth and model size — an upper bound, not a measurement",
  learned: "fitted from earlier measurements on this machine, not a run of this exact setup",
  "estimated-from-name": "guessed from the model's name alone; nothing was inspected",
});

/**
 * Does this `basis` describe a measurement? Anything unrecognised is treated as an estimate.
 *
 * @param {string|null|undefined} basis one of the CLI's `basis` values
 * @returns {boolean} true when the badge should be shown
 */
export function estimatedFromBasis(basis) {
  return !MEASURED_BASES.has(String(basis ?? "").toLowerCase());
}

/** The wording for a basis, for a tooltip or a caption. Unknown tokens get an honest fallback. */
export function basisWords(basis) {
  const key = String(basis ?? "").toLowerCase();
  return BASIS_WORDS[key] || "not measured on this machine";
}

/**
 * The small "est." marker that sits beside a number the fleet did not measure.
 *
 * Deliberately quiet — it is next to a number on nearly every screen, and a badge loud enough to
 * argue with the number is a badge people learn to ignore. It carries its explanation in `title`
 * and in an `aria-label`, so the meaning is available to a mouse, to a screen reader, and (through
 * the styleguide) to whoever is deciding what to show next to it.
 *
 * @param {{basis?: string, words?: string}} [opts] `words` overrides the wording, for the case
 *        where a CLI payload carries its own sentence (e.g. `prediction.notes`).
 */
export function estimatedBadge({ basis, words } = {}) {
  const explanation = words || basisWords(basis);
  return el(
    "span",
    {
      class: "fl-badge fl-badge--estimated",
      title: `Estimated — ${explanation}.`,
      "aria-label": `Estimated: ${explanation}`,
    },
    "est.",
  );
}

// =================================================================================================
// Values and stats
// =================================================================================================

/**
 * A label with a value, optionally carrying the estimated badge.
 *
 * The workhorse: everything in this app that is "a name and a number" is one of these, which is
 * what makes the badge placement consistent without every screen deciding where it goes.
 *
 * `mono` puts the value in the monospace face — correct for paths, ids, ports and hashes, wrong for
 * prose. `copy` turns it into a {@link copyField} instead, for values a user will paste elsewhere.
 *
 * @param {{label: string, value?: string|number|null, estimated?: boolean, basis?: string,
 *          words?: string, mono?: boolean, hint?: string, tone?: "ok"|"warn"|"bad"|"muted"}} opts
 */
export function labelledValue({
  label,
  value,
  estimated = false,
  basis,
  words,
  mono = false,
  hint,
  tone,
}) {
  const showBadge = estimated || (basis !== undefined && estimatedFromBasis(basis));
  const text = value === null || value === undefined || value === "" ? UNKNOWN : String(value);
  return el(
    "div",
    { class: "fl-value" },
    el("div", { class: "fl-value__label", text: label }),
    el(
      "div",
      { class: `fl-value__body${tone ? ` fl-tone--${tone}` : ""}` },
      el("span", { class: `fl-value__text${mono ? " fl-mono" : ""}`, text }),
      showBadge ? estimatedBadge({ basis, words }) : null,
    ),
    hint ? el("div", { class: "fl-value__hint", text: hint }) : null,
  );
}

/**
 * A big number in a bordered tile: the top-of-screen summary figures.
 *
 * The unit is a separate, dimmer span rather than part of the value string, so a column of tiles
 * has its digits aligned on the same baseline and the same weight — which is the entire reason to
 * use a tile instead of a {@link labelledValue}. If you are not comparing it to the tile next to
 * it, it is not a stat tile.
 *
 * @param {{label: string, value?: string|number|null, unit?: string, hint?: string,
 *          estimated?: boolean, basis?: string, tone?: "ok"|"warn"|"bad"|"muted"}} opts
 */
export function statTile({ label, value, unit, hint, estimated = false, basis, tone }) {
  const showBadge = estimated || (basis !== undefined && estimatedFromBasis(basis));
  const text = value === null || value === undefined || value === "" ? UNKNOWN : String(value);
  return el(
    "div",
    { class: `fl-stat${tone ? ` fl-tone--${tone}` : ""}` },
    el(
      "div",
      { class: "fl-stat__head" },
      el("span", { class: "fl-stat__label", text: label }),
      showBadge ? estimatedBadge({ basis }) : null,
    ),
    el(
      "div",
      { class: "fl-stat__value" },
      el("span", { class: "fl-stat__number", text }),
      unit ? el("span", { class: "fl-stat__unit", text: unit }) : null,
    ),
    hint ? el("div", { class: "fl-stat__hint", text: hint }) : null,
  );
}

// =================================================================================================
// Fit verdict
// =================================================================================================

/**
 * The CLI's fit verdict tokens, mapped to a label and a tone.
 *
 * **This table is presentation, not policy.** The decision "will this model fit" is made in
 * `forgeloop/fleet/feasibility.py` and reported as one of these tokens; all that happens here is
 * choosing a colour and a two-word label for a token that already exists. There is no threshold
 * here, no byte arithmetic, and no comparison of an estimate against a capacity — if this file ever
 * grows one, the GUI has started deciding feasibility for itself and will drift from the CLI the
 * first time the planner's rules change.
 *
 * If a verdict the CLI can reach is missing from this table, the right fix is to add the row (or,
 * where the CLI cannot yet express a distinction the GUI needs to draw, to add a `--json` field on
 * the Python side). An unrecognised token renders as "unknown" rather than as a guess.
 *
 * **One row is a stretch, and it is named here rather than hidden.** `fits_in_ram` is rendered as
 * "tight". Those are not the same statement: the CLI means "it will run, on the processor, slower",
 * and "tight" suggests "it barely fits". They share a tone — proceed, but look before you do — and
 * the pill carries the CLI's own sentence in its title and beside it in `describe` mode, so the
 * precise meaning is never more than a hover away. But it is an approximation, and the reason it is
 * tolerable is that the CLI has no token today for the *other* thing the GUI would like to say:
 * fits on the GPU with almost no headroom. `feasibility.check` knows that — it computes a signed
 * `margin_bytes` and writes "(tight — this leaves the machine little spare system memory)" into a
 * prose `reason` — but it is prose, and parsing an English sentence to colour a pill would be a
 * policy decision smuggled into a regex. **The correct fix is a `--json` field**: a `tightness`
 * token, or a boolean beside the verdict. When that lands, it takes this row, and `fits_in_ram`
 * gets an accurate label of its own.
 */
const FIT_VERDICTS = Object.freeze({
  // from forgeloop/fleet/assistant/tools.py :: rough_fit
  fits_on_gpu: { label: "fits", tone: "ok" },
  fits_in_ram: { label: "tight", tone: "warn" },
  too_big: { label: "will not fit", tone: "bad" },
  unknown: { label: "unknown", tone: "muted" },
  // the planner's own vocabulary, for a candidate it actually evaluated
  feasible: { label: "fits", tone: "ok" },
  infeasible: { label: "will not fit", tone: "bad" },
});

/**
 * A pill stating whether a model fits this machine.
 *
 * `words` is the CLI's own sentence about the verdict (`rough_fit` returns one, e.g. "probably, but
 * on the processor — slower"). It is shown as the pill's title and, when `describe` is set, beside
 * it. Using the CLI's sentence rather than writing a second one here means the window and the
 * terminal explain the same verdict in the same words.
 *
 * Nearly every fit verdict is about an *estimate* — the planner reasons over a memory model, not a
 * completed load — so `estimated` defaults to **true**. A caller that has actually launched the
 * thing passes `estimated: false`.
 *
 * @param {string} verdict a CLI verdict token
 * @param {{words?: string, estimated?: boolean, basis?: string, describe?: boolean}} [opts]
 */
export function fitPill(verdict, { words, estimated = true, basis, describe = false } = {}) {
  const key = String(verdict ?? "").toLowerCase();
  const spec = FIT_VERDICTS[key] || FIT_VERDICTS.unknown;
  const showBadge = basis !== undefined ? estimatedFromBasis(basis) : estimated;
  const pill = el(
    "span",
    {
      class: `fl-pill fl-pill--${spec.tone}`,
      title: words || `Fit verdict: ${spec.label}`,
      dataset: { verdict: key in FIT_VERDICTS ? key : "unknown" },
    },
    el("span", { class: "fl-pill__dot", "aria-hidden": "true" }),
    el("span", { text: spec.label }),
    // The badge explains why the verdict is provisional, so it gets the BASIS wording, not the
    // verdict's own sentence. Handing it `words` here would produce "Estimated — probably, on the
    // graphics card", which reads as if the estimate were about the graphics card.
    showBadge ? estimatedBadge({ basis }) : null,
  );
  if (!describe || !words) return pill;
  return el("span", { class: "fl-pill-group" }, pill, el("span", { class: "fl-muted", text: words }));
}

// =================================================================================================
// Buttons, panels, tables
// =================================================================================================

/**
 * A real button. Not a styled `<div>`: it must be reachable by Tab, activate on Space and Enter,
 * and be announced as a button, and getting all three back by hand is work that is always half done.
 *
 * @param {{label: string, onClick?: (ev: MouseEvent) => void, variant?: "primary"|"default"|"quiet"|"danger",
 *          disabled?: boolean, title?: string, type?: string}} opts
 */
export function button({ label, onClick, variant = "default", disabled = false, title, type = "button" }) {
  return el("button", {
    class: `fl-btn fl-btn--${variant}`,
    type,
    text: label,
    title,
    disabled: disabled || undefined,
    onClick: onClick || undefined,
  });
}

/**
 * A bordered region with a title and optional actions in its header — the app's unit of grouping.
 *
 * @param {{title?: string, subtitle?: string, actions?: Node[], children?: Node[], dense?: boolean}} opts
 */
export function panel({ title, subtitle, actions = [], children = [], dense = false } = {}) {
  const head =
    title || actions.length
      ? el(
          "header",
          { class: "fl-panel__head" },
          el(
            "div",
            { class: "fl-panel__titles" },
            title ? el("h2", { class: "fl-panel__title", text: title }) : null,
            subtitle ? el("p", { class: "fl-panel__subtitle", text: subtitle }) : null,
          ),
          actions.length ? el("div", { class: "fl-panel__actions" }, ...actions) : null,
        )
      : null;
  return el(
    "section",
    { class: `fl-panel${dense ? " fl-panel--dense" : ""}` },
    head,
    el("div", { class: "fl-panel__body" }, ...children),
  );
}

/**
 * A dense table.
 *
 * `columns` is `[{key, label, align?, mono?, render?}]`. `render(row)` may return a Node — which is
 * how a fit pill or an estimated badge ends up inside a cell without the table knowing what either
 * of those is.
 *
 * @param {{columns: Array<object>, rows: Array<object>, empty?: Node, caption?: string}} opts
 */
export function dataTable({ columns, rows, empty, caption }) {
  if (!rows || rows.length === 0) {
    return empty || emptyState({ title: "Nothing here yet." });
  }
  const head = el(
    "tr",
    {},
    ...columns.map((c) =>
      el("th", { class: c.align === "right" ? "fl-num" : "", scope: "col", text: c.label }),
    ),
  );
  const body = rows.map((row) =>
    el(
      "tr",
      {},
      ...columns.map((c) => {
        const rendered = c.render ? c.render(row) : row[c.key];
        const cls = [c.align === "right" ? "fl-num" : "", c.mono ? "fl-mono" : ""]
          .filter(Boolean)
          .join(" ");
        if (rendered instanceof Node) return el("td", { class: cls }, rendered);
        const text = rendered === null || rendered === undefined || rendered === "" ? UNKNOWN : String(rendered);
        return el("td", { class: cls, text });
      }),
    ),
  );
  return el(
    "div",
    { class: "fl-table-wrap" },
    el(
      "table",
      { class: "fl-table" },
      caption ? el("caption", { text: caption }) : null,
      el("thead", {}, head),
      el("tbody", {}, ...body),
    ),
  );
}

// =================================================================================================
// Copy-to-clipboard field
// =================================================================================================

/**
 * A read-only value with a copy button — base URLs, API keys, file paths, shell snippets.
 *
 * Three decisions worth stating:
 *
 * - **The text is selectable and the input is real.** A user who does not trust a copy button (a
 *   reasonable position) can select the text with the mouse or with Ctrl+A after clicking into it.
 *   A `<div>` that only a button can copy from is a dead end when the button fails.
 * - **What is copied is the value, never what is displayed.** Long paths are elided for display
 *   elsewhere in the app; a copy that produced an ellipsis would be worse than no copy at all.
 * - **The result is reported.** `ipc.copyText` returns a {@link import("./ipc.js").Result}; on
 *   failure the button says so instead of showing a checkmark it did not earn. A copy button that
 *   silently does nothing makes the user paste stale content somewhere else and blame that program.
 *
 * @param {{label?: string, value: string, multiline?: boolean, hint?: string, secret?: boolean}} opts
 */
export function copyField({ label, value, multiline = false, hint, secret = false }) {
  const text = String(value ?? "");
  const field = multiline
    ? el("pre", { class: "fl-copy__value fl-copy__value--block", tabindex: "0", text })
    : el("input", {
        class: "fl-copy__value fl-mono",
        type: "text",
        readonly: true,
        spellcheck: "false",
        value: text,
      });

  const btnLabel = el("span", { class: "fl-copy__btn-label", text: "Copy" });
  const defaultTitle = `Copy ${label || "value"}`;
  const btn = el(
    "button",
    { class: "fl-btn fl-btn--quiet fl-copy__btn", type: "button", title: defaultTitle },
    icon(ICONS.copy),
    btnLabel,
  );
  // The glyph is swapped in place, so it is looked up rather than captured: a captured reference is
  // detached after the first swap and every later swap silently does nothing.
  const setGlyph = (path) => btn.querySelector("svg").replaceWith(icon(path));

  let resetTimer = null;
  btn.addEventListener("click", async () => {
    const result = await copyText(text);
    if (resetTimer) clearTimeout(resetTimer);
    btn.classList.toggle("is-ok", isOk(result));
    btn.classList.toggle("is-bad", !isOk(result));
    setGlyph(isOk(result) ? ICONS.check : ICONS.copy);
    btnLabel.textContent = isOk(result) ? "Copied" : "Could not copy";
    btn.title = isOk(result) ? defaultTitle : result.error.hint || result.error.message;
    // 1400 ms is long enough to read and short enough that the button is not lying about the state
    // of a clipboard somebody may have overwritten since.
    resetTimer = setTimeout(() => {
      btn.classList.remove("is-ok", "is-bad");
      btnLabel.textContent = "Copy";
      btn.title = defaultTitle;
      setGlyph(ICONS.copy);
    }, 1400);
  });

  return el(
    "div",
    { class: `fl-copy${secret ? " fl-copy--secret" : ""}` },
    label ? el("div", { class: "fl-copy__label", text: label }) : null,
    el("div", { class: "fl-copy__row" }, field, btn),
    hint ? el("div", { class: "fl-copy__hint", text: hint }) : null,
  );
}

// =================================================================================================
// Progress
// =================================================================================================

/**
 * A one-line progress readout: label on the left, detail on the right, a bar underneath.
 *
 * Returns the element with a `set(patch)` method. Determinate when `total > 0`; otherwise
 * indeterminate, which is drawn as a slow shimmer rather than a marching bar — a bar that moves
 * without meaning it is a lie about progress, and a 20-minute download that appears to be 40% done
 * for nineteen of them is worse than one that plainly says it is working.
 *
 * @param {{label: string, done?: number, total?: number, detail?: string}} opts
 */
export function progressLine({ label, done = 0, total = 0, detail = "" } = {}) {
  const labelEl = el("span", { class: "fl-progress__label", text: label });
  const detailEl = el("span", { class: "fl-progress__detail", text: detail });
  const bar = el("div", { class: "fl-progress__fill" });
  const track = el(
    "div",
    {
      class: "fl-progress__track",
      role: "progressbar",
      "aria-valuemin": "0",
      "aria-label": label,
    },
    bar,
  );
  const node = el(
    "div",
    { class: "fl-progress" },
    el("div", { class: "fl-progress__row" }, labelEl, detailEl),
    track,
  );

  /** @param {{label?: string, done?: number, total?: number, detail?: string}} patch */
  node.set = (patch = {}) => {
    if (patch.label !== undefined) {
      labelEl.textContent = patch.label;
      track.setAttribute("aria-label", patch.label);
    }
    if (patch.detail !== undefined) detailEl.textContent = patch.detail;
    if (patch.done !== undefined) done = patch.done;
    if (patch.total !== undefined) total = patch.total;

    const determinate = Number.isFinite(total) && total > 0;
    node.classList.toggle("is-indeterminate", !determinate);
    if (determinate) {
      const fraction = Math.max(0, Math.min(1, done / total));
      bar.style.width = `${(fraction * 100).toFixed(2)}%`;
      track.setAttribute("aria-valuemax", String(total));
      track.setAttribute("aria-valuenow", String(done));
    } else {
      bar.style.width = "";
      track.removeAttribute("aria-valuenow");
    }
    return node;
  };

  return node.set({});
}

// =================================================================================================
// Log pane
// =================================================================================================

/**
 * A scrolling pane of log lines, with a bounded buffer and honest tail-following.
 *
 * Two things it does that a naive implementation does not, both of them about not fighting the user:
 *
 * - **It follows the tail only while the user is already at the bottom.** Scroll up to read
 *   something and new lines stop yanking the view away; scroll back down and following resumes.
 *   Auto-scrolling unconditionally is the log-pane version of scroll-jacking, and it makes a
 *   long-running install impossible to read while it runs.
 * - **It caps the buffer** (`max`, default 2000 lines) by dropping from the front. A llama.cpp
 *   build emits tens of thousands of lines; keeping them all is a slow leak that ends as an
 *   unresponsive window at exactly the moment the user most needs to read the error.
 *
 * @param {{max?: number, lines?: string[], label?: string}} [opts]
 */
export function logPane({ max = 2000, lines = [], label = "Output" } = {}) {
  const body = el("div", { class: "fl-log__body", role: "log", "aria-label": label, tabindex: "0" });
  const node = el("div", { class: "fl-log" }, body);

  const atBottom = () => body.scrollHeight - body.scrollTop - body.clientHeight < 24;
  let follow = true;
  body.addEventListener("scroll", () => {
    follow = atBottom();
    node.classList.toggle("is-detached", !follow);
  });

  /**
   * Append one line. `stream` may be `"stderr"` to tint it — the fleet's CLI writes progress to
   * stderr and payloads to stdout, and losing that distinction in a merged pane makes a normal
   * install look like a wall of errors.
   * @param {string} line
   * @param {{stream?: "stdout"|"stderr"}} [opts]
   */
  node.write = (line, { stream = "stdout" } = {}) => {
    const wasFollowing = follow;
    body.append(el("div", { class: `fl-log__line fl-log__line--${stream}`, text: String(line) }));
    while (body.childElementCount > max) body.firstElementChild.remove();
    if (wasFollowing) body.scrollTop = body.scrollHeight;
    return node;
  };

  node.clear = () => {
    body.replaceChildren();
    follow = true;
    node.classList.remove("is-detached");
    return node;
  };

  /** Jump to the newest line and re-engage following. Bound to the "jump to end" affordance. */
  node.follow = () => {
    follow = true;
    node.classList.remove("is-detached");
    body.scrollTop = body.scrollHeight;
    return node;
  };

  node.text = () => Array.from(body.children, (c) => c.textContent).join("\n");

  for (const line of lines) node.write(line);
  return node;
}

// =================================================================================================
// Empty state
// =================================================================================================

/**
 * What a pane shows when it has nothing — which is a state, not an absence.
 *
 * An empty pane with no words in it is indistinguishable from a pane that failed to load, and the
 * user's next move is to reload and get the same nothing. So an empty state always says what would
 * be here and, where there is one, offers the action that would put something here.
 *
 * @param {{title: string, body?: string, actions?: Node[], compact?: boolean}} opts
 */
export function emptyState({ title, body, actions = [], compact = false }) {
  return el(
    "div",
    { class: `fl-empty${compact ? " fl-empty--compact" : ""}` },
    el("p", { class: "fl-empty__title", text: title }),
    body ? el("p", { class: "fl-empty__body", text: body }) : null,
    actions.length ? el("div", { class: "fl-empty__actions" }, ...actions) : null,
  );
}

/** A quiet "working on it" line, for the gap between asking Rust something and hearing back. */
export function busyLine(label = "Working…") {
  return el(
    "div",
    { class: "fl-busy", role: "status" },
    el("span", { class: "fl-busy__dot", "aria-hidden": "true" }),
    el("span", { text: label }),
  );
}

// =================================================================================================
// Error notice
// =================================================================================================

/**
 * Render an {@link import("./ipc.js").IpcError} the way every screen should render one.
 *
 * The headline is the sentence Rust wrote for a person. The hint, when there is one, says what to
 * do. The raw text — a Rust `io::Error`, a CLI stderr tail, a JSON parse failure — goes inside a
 * collapsed `<details>` with a copy button, because it is exactly what a bug report needs and
 * exactly what a user should not be handed first.
 *
 * `onRetry` adds a retry button, and should be passed only when retrying could plausibly work; a
 * retry button on a "the CLI is not installed" error trains people to click through errors.
 *
 * @param {import("./ipc.js").IpcError} error
 * @param {{onRetry?: () => void, compact?: boolean}} [opts]
 */
export function errorNotice(error, { onRetry, compact = false } = {}) {
  const e = error || { code: "unknown", message: "Something went wrong." };
  return el(
    "div",
    { class: `fl-error${compact ? " fl-error--compact" : ""}`, role: "alert" },
    el(
      "div",
      { class: "fl-error__head" },
      el("span", { class: "fl-error__mark", "aria-hidden": "true", text: "!" }),
      el(
        "div",
        { class: "fl-error__text" },
        el("p", { class: "fl-error__message", text: e.message }),
        e.hint ? el("p", { class: "fl-error__hint", text: e.hint }) : null,
      ),
      onRetry && e.retryable !== false
        ? button({ label: "Try again", variant: "quiet", onClick: onRetry })
        : null,
    ),
    e.detail
      ? el(
          "details",
          { class: "fl-error__details" },
          el("summary", { text: "Technical detail" }),
          copyField({ value: e.detail, multiline: true }),
        )
      : null,
    el("div", { class: "fl-error__code", text: `code: ${e.code}` }),
  );
}

// =================================================================================================
// Confirm dialog
// =================================================================================================

/**
 * Ask before doing something consequential. Resolves `true` if the user confirms.
 *
 * Uses the platform `<dialog>` element rather than a hand-rolled overlay, which buys the three
 * things a hand-rolled one always gets wrong: focus is trapped inside while it is open and restored
 * to where it came from when it closes, Escape dismisses it, and the rest of the page is inert to
 * clicks and to the accessibility tree. None of that is decoration on a dialog whose other button
 * deletes an 18 GB download.
 *
 * The cancel button holds initial focus, including for `danger`. Defaulting focus to the
 * destructive action means a stray Enter — from a user who was typing when the dialog appeared —
 * performs it.
 *
 * @param {{title: string, body?: string, confirmLabel?: string, cancelLabel?: string,
 *          danger?: boolean, detail?: Node}} opts
 * @returns {Promise<boolean>}
 */
export function confirmDialog({
  title,
  body,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  danger = false,
  detail,
}) {
  return new Promise((resolve) => {
    let answer = false;
    const dialog = el("dialog", { class: `fl-dialog${danger ? " fl-dialog--danger" : ""}` });

    const cancel = button({
      label: cancelLabel,
      variant: "default",
      onClick: () => {
        answer = false;
        dialog.close();
      },
    });
    const confirm = button({
      label: confirmLabel,
      variant: danger ? "danger" : "primary",
      onClick: () => {
        answer = true;
        dialog.close();
      },
    });

    dialog.append(
      el(
        "form",
        { method: "dialog", class: "fl-dialog__form" },
        el("h2", { class: "fl-dialog__title", text: title }),
        body ? el("p", { class: "fl-dialog__body", text: body }) : null,
        detail || null,
        el("div", { class: "fl-dialog__actions" }, cancel, confirm),
      ),
    );

    // Escape and the backdrop both mean "no". `close` fires for every route out of the dialog,
    // including Escape, so resolving there is what makes "no answer" impossible.
    dialog.addEventListener("close", () => {
      resolve(answer);
      dialog.remove();
    });
    dialog.addEventListener("click", (ev) => {
      if (ev.target === dialog) dialog.close(); // clicked the backdrop, not the panel
    });

    document.body.append(dialog);
    dialog.showModal();
    cancel.focus();
  });
}

// =================================================================================================
// Small shared bits
// =================================================================================================

/** A dim caption, for the sentence under a heading. */
export function caption(text) {
  return el("p", { class: "fl-caption", text });
}

/** A horizontal row of children with consistent spacing. */
export function row(...children) {
  return el("div", { class: "fl-row" }, ...children);
}

/** A responsive grid of tiles or values. */
export function grid(...children) {
  return el("div", { class: "fl-grid" }, ...children);
}

// `externalLink` was here. It is gone, and the reason is worth leaving a line for: it built a
// button that called an `onOpen(href)` the caller had to supply, and there is nothing in this app
// that can open a browser. `open_external` is one of the five names discussed in the README as
// deliberately absent — a webview cannot navigate away (the CSP forbids every remote origin) and
// there is no Tauri shell plugin here. So the component promised a behaviour that could not be
// delivered, and no screen used it. A component that cannot work is worse than a missing one: the
// first screen to reach for it ships a button that does nothing and nobody finds out until a user
// clicks it. If an external link is ever needed, the order is a `shell:allow-open` capability and
// a command first, then a component.

export { ICONS, icon };
