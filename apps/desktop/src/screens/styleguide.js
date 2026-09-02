/**
 * styleguide.js — every shared component, in every state it can be in.
 *
 * ## Why this is a route and not a document
 *
 * A written component list goes stale the first time someone changes a default. This one is built
 * by calling the actual constructors from `lib/components.js` against the actual stylesheets, so it
 * cannot describe a component that does not exist or a state that no longer renders. If a component
 * breaks, this screen breaks, and it breaks in the one place somebody is looking at all of them.
 *
 * Its job is to make the six real screens buildable **without guessing**: what an estimated badge
 * looks like beside a number, what an error with no `hint` looks like, what a progress line looks
 * like when the total is unknown, what an empty table does. Every one of those is a decision that
 * would otherwise be made six times, differently.
 *
 * ## Two things it demonstrates that are easy to get wrong
 *
 * - **The estimated badge, in every basis the CLI can emit.** The fleet distinguishes measured
 *   numbers from priors everywhere; the badge is how that survives into a window. Seeing
 *   `analytic`, `learned`, `estimated-from-name` and `measured` side by side is the fastest way to
 *   understand that only one of the four is a fact.
 * - **What a raw Rust error becomes.** The error section runs a real `Err(String)` through
 *   `ipc.normalizeError` and shows the result, so the "no raw Rust strings in front of a user" rule
 *   is visible rather than merely stated: the sentence is ours, the raw text is one disclosure away.
 *
 * The formatter table at the end is not decoration either — those strings are asserted against
 * `forgeloop/fleet/util.py` by `tests/test_desktop_format_parity.py`, and seeing them rendered is
 * how you notice that `?` really is what an unknown looks like on screen.
 */

import {
  busyLine,
  button,
  caption,
  confirmDialog,
  copyField,
  dataTable,
  el,
  emptyState,
  errorNotice,
  estimatedBadge,
  fitPill,
  grid,
  labelledValue,
  logPane,
  panel,
  progressLine,
  row,
  statTile,
} from "../lib/components.js";
import { normalizeError } from "../lib/ipc.js";
import * as fmt from "../lib/format.js";

/** A titled block with a one-paragraph note about the decision the components encode. */
function section(title, note, ...children) {
  return el(
    "section",
    { class: "fl-sg__section" },
    el("h2", { class: "fl-panel__title", text: title }),
    note ? el("p", { class: "fl-sg__note", text: note }) : null,
    ...children,
  );
}

/** A row of specimens, wrapping. */
function specimens(...children) {
  return el("div", { class: "fl-sg__specimens" }, ...children);
}

/**
 * Read the palette back out of the loaded `tokens.css` rather than from a list written here.
 *
 * The whole point of generating tokens.css from `forgeloop/tui/theme.py` is that there is one
 * palette; a styleguide with its own hardcoded list of colour names would be a third copy and would
 * silently stop showing a role the day one was added. So the custom property names are enumerated
 * from the stylesheet's own CSSOM. Same-origin, so `cssRules` is readable; if a browser ever
 * refuses, the section says so instead of showing an empty grid.
 *
 * @returns {{names: string[], error: string|null}}
 */
function paletteRoles() {
  const names = [];
  try {
    for (const sheet of document.styleSheets) {
      if (!sheet.href || !sheet.href.endsWith("tokens.css")) continue;
      for (const rule of sheet.cssRules) {
        if (!rule.selectorText || !rule.selectorText.includes(":root")) continue;
        for (const prop of rule.style) {
          if (!prop.startsWith("--fl-")) continue;
          if (prop.startsWith("--fl-rgb-") || prop === "--fl-theme-name") continue;
          names.push(prop);
        }
      }
    }
  } catch (error) {
    return { names: [], error: String(error) };
  }
  return { names, error: null };
}

function paletteSection() {
  const { names, error } = paletteRoles();
  const themeName =
    getComputedStyle(document.documentElement).getPropertyValue("--fl-theme-name").trim() ||
    "unknown";

  if (error || names.length === 0) {
    return section(
      "Palette",
      "The palette could not be read back out of tokens.css, so this section is showing nothing " +
        "rather than a hand-written list that might be wrong.",
      errorNotice({
        code: "palette-unreadable",
        message: "The generated palette could not be enumerated from the stylesheet.",
        detail: error || "no :root custom properties found in tokens.css",
      }),
    );
  }

  const style = getComputedStyle(document.documentElement);
  const swatches = names.map((name) => {
    const value = style.getPropertyValue(name).trim();
    return el(
      "div",
      { class: "fl-sg__swatch" },
      el("span", { class: "fl-sg__chip", style: { background: value } }),
      el(
        "span",
        {},
        el("div", { class: "fl-sg__swatch-name", text: name.replace("--fl-", "") }),
        el("div", { class: "fl-sg__swatch-hex", text: value }),
      ),
    );
  });

  return section(
    `Palette — ${themeName}`,
    "Generated from forgeloop/tui/theme.py by apps/desktop/tools/gen_theme.py, and enumerated here " +
      "from the stylesheet itself rather than from a list in this file. Eight of these are " +
      "published tokyonight values, two are role assignments of those, and one (selection) is a " +
      "stated prior chosen by eye — tokens.css says which is which, per line. Every other shade in " +
      "the app is a color-mix() over these; there is no hex literal anywhere else in the CSS.",
    el("div", { class: "fl-sg__swatches" }, ...swatches),
  );
}

/** The estimated badge across every `basis` the CLI can emit. */
function badgeSection() {
  const bases = ["measured", "analytic", "learned", "estimated-from-name", "something-new"];
  return section(
    "The estimated badge",
    "The most important element in the app, and deliberately the quietest. The fleet is careful " +
      "about which numbers it measured and which it assumed; this is how that survives into a " +
      "window. Note the last column: an unrecognised basis is treated as ESTIMATED. Being wrong " +
      "toward 'we are not sure' costs a badge nobody needed; being wrong the other way costs the " +
      "user the ability to trust any number here.",
    dataTable({
      columns: [
        { key: "basis", label: "basis from the CLI", mono: true },
        {
          key: "badge",
          label: "renders as",
          render: (r) =>
            el(
              "span",
              { class: "fl-row" },
              el("span", { class: "fl-mono", text: "80.0 tok/s" }),
              r.badge,
            ),
        },
        { key: "meaning", label: "what it means" },
      ],
      rows: bases.map((basis) => ({
        basis,
        badge: estimatedBadgeFor(basis),
        meaning:
          basis === "measured"
            ? "no badge — this was run and timed on this machine"
            : "badge shown",
      })),
    }),
    specimens(
      labelledValue({ label: "decode rate", value: fmt.tps(80.012), basis: "analytic" }),
      labelledValue({ label: "decode rate", value: fmt.tps(32.878), basis: "measured" }),
      labelledValue({ label: "decode rate", value: fmt.tps(null), basis: "analytic" }),
    ),
  );
}

/** Helper: the badge, or nothing, for a basis. Mirrors what every component does internally. */
function estimatedBadgeFor(basis) {
  return basis === "measured" ? el("span", { class: "fl-dim", text: "—" }) : estimatedBadge({ basis });
}

function statSection() {
  return section(
    "Stat tiles",
    "For figures you are meant to compare to the tile next to them — which is the only reason to " +
      "use a tile instead of a labelled value. Units are a separate dimmer span so the digits share " +
      "a baseline, and the numerals are tabular so a column of them does not read as ragged.",
    grid(
      statTile({ label: "VRAM", value: fmt.bytes(6442450944), hint: "RTX 2060, reported by the driver" }),
      statTile({
        label: "decode",
        value: "80.0",
        unit: "tok/s",
        basis: "analytic",
        hint: "arithmetic upper bound",
      }),
      statTile({ label: "measured decode", value: "32.9", unit: "tok/s", basis: "measured" }),
      statTile({ label: "memory bandwidth", value: fmt.bytes(null), hint: "not measured on this box" }),
      statTile({ label: "free disk", value: fmt.bytes(36978548736), tone: "warn", hint: "getting tight" }),
      statTile({ label: "headroom", value: fmt.bytes(-2254857830), tone: "bad", basis: "analytic" }),
    ),
  );
}

function valueSection() {
  return section(
    "Labelled values",
    "The workhorse. Everything that is 'a name and a number' is one of these, which is what keeps " +
      "the badge in the same place on every screen. `mono` is for paths, ids and ports; unknown " +
      "values render as ? rather than being hidden, because 'we could not measure this' is itself " +
      "information.",
    grid(
      labelledValue({ label: "model", value: "Qwen3-4B-Q4_K_M" }),
      labelledValue({ label: "context", value: "8,192 tokens" }),
      labelledValue({ label: "weights", value: fmt.bytes(2497280256) }),
      labelledValue({ label: "KV cache", value: fmt.bytes(641728512), basis: "analytic" }),
      labelledValue({ label: "PCIe width", value: null, hint: "pynvml is not installed" }),
      labelledValue({ label: "port", value: 8098, mono: true }),
      labelledValue({ label: "time to first token", value: fmt.duration(59.1434), basis: "analytic" }),
      labelledValue({ label: "state", value: "serving", tone: "ok" }),
      labelledValue({ label: "state", value: "failed to start", tone: "bad" }),
    ),
  );
}

function fitSection() {
  return section(
    "Fit verdicts",
    "The pill states a verdict the PLANNER reached; nothing here compares bytes to capacities. The " +
      "tokens come from forgeloop/fleet/assistant/tools.py's rough_fit and from the planner's own " +
      "feasible/infeasible, and this module maps them to a colour and two words — that is the whole " +
      "of the logic. A token the table does not know renders as 'unknown' rather than as a guess. " +
      "Colour is never the only signal: there is a word and a dot as well. One caveat, stated in " +
      "the code too: 'tight' is currently how fits_in_ram renders, which is an approximation — the " +
      "CLI has no token yet for 'fits on the GPU with almost no headroom', and inferring one from " +
      "the planner's prose would be a policy decision hidden in a regex.",
    specimens(
      fitPill("fits_on_gpu", { words: "probably, on the graphics card — the fast case" }),
      fitPill("fits_in_ram", { words: "probably, but on the processor — slower" }),
      fitPill("too_big", { words: "probably not — it looks too big for this machine" }),
      fitPill("unknown", { words: "ForgeLoop cannot tell from the name alone" }),
      fitPill("feasible", { estimated: false }),
      fitPill("something_the_cli_added_later"),
    ),
    el(
      "div",
      { class: "fl-row" },
      fitPill("fits_in_ram", {
        words: "probably, but on the processor — slower",
        describe: true,
        basis: "estimated-from-name",
      }),
    ),
  );
}

function buttonSection() {
  return section(
    "Buttons",
    "Real <button> elements: Tab reaches them, Space and Enter activate them, a screen reader calls " +
      "them buttons. Destructive actions are outlined rather than filled — the most eye-catching " +
      "thing on a screen should not be the control that deletes an 18 GB download.",
    specimens(
      button({ label: "Primary", variant: "primary", onClick: () => {} }),
      button({ label: "Default", onClick: () => {} }),
      button({ label: "Quiet", variant: "quiet", onClick: () => {} }),
      button({ label: "Delete download", variant: "danger", onClick: () => {} }),
      button({ label: "Disabled", disabled: true, title: "Start a model first" }),
      button({ label: "Disabled primary", variant: "primary", disabled: true }),
    ),
  );
}

function copySection() {
  return section(
    "Copy fields",
    "The text is a real focusable field, so someone who does not trust a copy button can select it " +
      "by hand. What gets copied is the value, never the elided display form. The button reports " +
      "failure instead of showing a checkmark it did not earn — a copy that silently does nothing " +
      "makes the user paste stale content somewhere else and blame that program.",
    el(
      "div",
      { class: "fl-panel__body" },
      copyField({ label: "OpenAI base URL", value: "http://127.0.0.1:8098/v1" }),
      copyField({
        label: "API key",
        value: "fl_sk_0f2c8b1e7a9d4c3b8e5f1a2d6c7b9e04",
        secret: true,
        hint: "Shown once. ForgeLoop stores a hash, so this cannot be displayed again.",
      }),
      copyField({
        label: "PowerShell recipe",
        multiline: true,
        value:
          '$env:OPENAI_BASE_URL = "http://127.0.0.1:8098/v1"\n' +
          '$env:OPENAI_API_KEY  = "not-needed"\n' +
          "\n# ask for this model by name: Qwen3-4B-Q4_K_M",
        hint: "these last for this terminal only",
      }),
    ),
  );
}

function progressSection() {
  const determinate = progressLine({
    label: "Downloading Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    done: 7_600_000_000,
    total: 18_556_689_568,
    detail: `${fmt.bytes(7_600_000_000)} of ${fmt.bytes(18_556_689_568)}`,
  });
  const indeterminate = progressLine({
    label: "Building llama.cpp",
    detail: "no total to report",
  });
  const complete = progressLine({ label: "Loading weights", done: 1, total: 1, detail: "done" });

  const demo = progressLine({ label: "Click to animate", done: 0, total: 100, detail: "0%" });
  let at = 0;
  const step = button({
    label: "Advance",
    variant: "quiet",
    onClick: () => {
      at = at >= 100 ? 0 : at + 20;
      demo.set({ done: at, detail: `${at}%` });
    },
  });

  return section(
    "Progress",
    "Determinate when there is a real total. Indeterminate is a shimmer that stays put, not a bar " +
      "that marches — a moving bar is a claim about progress, and a 20-minute download that appears " +
      "40% done for nineteen of them is worse than one that plainly says it is working.",
    el("div", { class: "fl-panel__body" }, determinate, indeterminate, complete, demo, row(step)),
  );
}

function logSection() {
  const pane = logPane({ label: "Styleguide log" });
  const lines = [
    "llama_model_loader: loaded meta data with 31 key-value pairs",
    "llm_load_tensors: offloading 36 repeating layers to GPU",
    "llm_load_tensors: offloaded 36/36 layers to GPU",
  ];
  lines.forEach((l) => pane.write(l));
  pane.write("ggml_cuda_init: found 1 CUDA device", { stream: "stderr" });
  pane.write("srv    load_model: loading model 'Qwen3-4B-Q4_K_M.gguf'");

  let n = 0;
  const spam = button({
    label: "Append 50 lines",
    variant: "quiet",
    onClick: () => {
      for (let i = 0; i < 50; i += 1) pane.write(`slot update_slots: kv cache rm [${(n += 1)}, end)`);
    },
  });

  return section(
    "Log pane",
    "Follows the tail only while you are already at the bottom: scroll up to read something and new " +
      "lines stop yanking the view away, scroll back down and following resumes. The badge appears " +
      "when following is paused, so nothing about the state is implicit. The buffer is capped at " +
      "2000 lines — a llama.cpp build emits far more, and keeping them all ends as an unresponsive " +
      "window at exactly the moment the user needs to read the error. stderr is tinted, not alarmed: " +
      "the fleet's CLI writes progress there.",
    el(
      "div",
      { class: "fl-panel__body" },
      pane,
      row(spam, button({ label: "Clear", variant: "quiet", onClick: () => pane.clear() }),
        button({ label: "Jump to end", variant: "quiet", onClick: () => pane.follow() })),
    ),
  );
}

function emptySection() {
  return section(
    "Empty states and waiting",
    "An empty pane with no words in it is indistinguishable from a pane that failed to load, and " +
      "the user's next move is to reload and get the same nothing. So an empty state always says " +
      "what would be here, and offers the action that would put something here when there is one.",
    el(
      "div",
      { class: "fl-panel__body" },
      emptyState({
        title: "No models downloaded yet.",
        body: "ForgeLoop has not put anything in ~/.forgeloop/models. Pick one and it will fetch it.",
        actions: [button({ label: "Find a model", variant: "primary", onClick: () => {} })],
      }),
      emptyState({ compact: true, title: "No API keys.", body: "The endpoint is open to this machine only." }),
      busyLine("Reading the machine…"),
    ),
  );
}

function errorSection() {
  // A structured error, which is what a Rust command SHOULD return.
  const structured = {
    code: "cli-missing",
    message: "ForgeLoop could not find the fleet command-line tool.",
    hint: "Reinstall ForgeLoop, or set FORGELOOP_PYTHON to the interpreter that has it.",
    detail: "spawn C:\\Users\\jaabi\\.forgeloop\\bin\\forgeloop.exe ENOENT",
    retryable: false,
  };

  // A bare `Err(String)` from Rust, run through the real normaliser. This is the demonstration:
  // the sentence the user reads is ours, and the Rust text is one disclosure away.
  const fromRawString = normalizeError(
    "plan_model",
    "The system cannot find the file specified. (os error 2)",
  );

  const noBridge = normalizeError("scan_machine", {
    code: "no-bridge",
    message: "This page is not running inside the ForgeLoop window.",
    hint: "Open the app itself; in a browser there is no Rust side to ask.",
    // Deliberately paraphrased rather than naming the global: tests/test_desktop_shell.py asserts
    // that the injected-bridge identifier appears in exactly one file, lib/ipc.js, and sample data
    // that happens to contain it would make that check unenforceable.
    detail: "the Tauri bridge global was not injected into this page",
  });

  const minimal = { code: "unknown", message: "Something went wrong." };

  // The two that will actually happen most, both put through the real normaliser so what is on
  // screen is what a user would see. `non_zero_exit` is the interesting one: the fleet CLI's
  // refusals are written for a person, so its own last line becomes the headline — that is not a
  // raw Rust string leaking through, it is Python's message to the user, which is the best sentence
  // available and better than anything this layer could compose.
  const cliRefusal = normalizeError("plan_model", {
    kind: "non_zero_exit",
    command: "forgeloop fleet plan Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF --json",
    code: 2,
    stderr:
      "reading the model card...\n" +
      "this needs more memory than this machine has, even at the smallest quantisation",
    payload: null,
  });

  const noPython = normalizeError("scan_machine", {
    kind: "no_interpreter",
    headline: "ForgeLoop could not find a Python with the fleet package in it",
    detail: "searched 4 candidates under FORGELOOP_ROOT",
    // The field names are `python.rs`'s `Remedy` — `title`, `detail`, `command`. This mock said
    // `summary`, which no Rust type has ever produced, so the styleguide was demonstrating a state
    // the application cannot reach. A styleguide showing an impossible state is worse than one
    // missing a real state: it is where a screen author goes to learn the shape.
    remedies: [
      {
        title: "Install ForgeLoop's dependencies into that interpreter",
        detail: "It starts and it is new enough; it cannot see the `forgeloop` package.",
        command: ".venv\\Scripts\\python.exe -m pip install -e .",
      },
    ],
    attempts: [
      {
        candidate: "C:\\Users\\you\\forgeloop\\.venv\\Scripts\\python.exe",
        origin: "venv",
        outcome: "not present",
        usable: false,
      },
      { candidate: "py -3", origin: "path", outcome: "Python 3.9 is too old", usable: false },
    ],
  });

  return section(
    "Errors",
    "The headline is a sentence written for a person. The raw text — a Rust io::Error, a CLI stderr " +
      "tail — goes in a collapsed disclosure with its own copy button, because that is exactly what " +
      "a bug report needs and exactly what a user should not be handed first. Every one of these is " +
      "produced by the real ipc.normalizeError, so what is on screen is what a user would see. Note " +
      "the second: the fleet CLI's refusals are written for a person, so its own last line becomes " +
      "the headline — that is Python's message to the user, not a Rust error leaking through. And " +
      "the fourth: a bare Err(String) gets a generic sentence and keeps its text in the disclosure, " +
      "which is how the 'no raw Rust strings' rule survives a command that has not been made " +
      "structured yet.",
    el(
      "div",
      { class: "fl-panel__body" },
      errorNotice(structured),
      errorNotice(cliRefusal),
      errorNotice(noPython),
      errorNotice(fromRawString),
      errorNotice({ ...noBridge, retryable: true }, { onRetry: () => {} }),
      errorNotice(minimal, { compact: true }),
    ),
  );
}

function dialogSection() {
  const answer = el("span", { class: "fl-muted", text: "no answer yet" });
  const ask = async (opts) => {
    const said = await confirmDialog(opts);
    answer.textContent = said ? "confirmed" : "cancelled";
    answer.className = said ? "fl-tone--ok" : "fl-muted";
  };

  return section(
    "Confirm dialog",
    "The platform <dialog>, not a hand-rolled overlay: focus is trapped and restored, Escape " +
      "dismisses, and the page behind is inert to clicks and to the accessibility tree. Cancel holds " +
      "initial focus even for the destructive variant — defaulting focus to the destructive action " +
      "means a stray Enter performs it.",
    specimens(
      button({
        label: "Ask something ordinary",
        onClick: () => ask({ title: "Stop the running model?", body: "Anything talking to it will get connection refused until it is started again.", confirmLabel: "Stop it" }),
      }),
      button({
        label: "Ask something destructive",
        variant: "danger",
        onClick: () =>
          ask({
            title: "Delete this download?",
            body: `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf — ${fmt.bytes(18556689568)}. Getting it back means downloading it again.`,
            confirmLabel: "Delete",
            danger: true,
          }),
      }),
      answer,
    ),
  );
}

function tableSection() {
  const rows = [
    { model: "Qwen3-4B-Q4_K_M", size: 2497280256, verdict: "fits_on_gpu", tps: 80.012, basis: "analytic" },
    { model: "Qwen3-Coder-30B-A3B-Q4_K_M", size: 18556689568, verdict: "fits_in_ram", tps: 4.1, basis: "analytic" },
    { model: "Llama-3.3-70B-Q4_K_M", size: 42520413696, verdict: "too_big", tps: null, basis: "analytic" },
    { model: "Qwen3-0.6B-Q8_0", size: 639446688, verdict: "fits_on_gpu", tps: 132.4, basis: "measured" },
  ];
  return section(
    "Tables",
    "Dense, one hairline per row, numbers right-aligned and tabular. Cells may hold components — " +
      "which is how a fit pill and an estimated badge end up in a table without the table knowing " +
      "what either of them is. Note the last row: a measured rate carries no badge.",
    dataTable({
      columns: [
        { key: "model", label: "model", mono: true },
        { key: "size", label: "on disk", align: "right", render: (r) => fmt.bytes(r.size) },
        { key: "verdict", label: "fit", render: (r) => fitPill(r.verdict, { estimated: false }) },
        {
          key: "tps",
          label: "decode",
          align: "right",
          render: (r) =>
            el(
              "span",
              { class: "fl-row" },
              el("span", { text: fmt.tps(r.tps) }),
              r.basis === "measured" ? null : estimatedBadge({ basis: r.basis }),
            ),
        },
      ],
      rows,
    }),
    caption("And the same table with nothing in it:"),
    dataTable({ columns: [{ key: "a", label: "model" }], rows: [] }),
  );
}

function formatSection() {
  const cases = [
    ["bytes(2497280256)", fmt.bytes(2497280256)],
    ["bytes(18556689568)", fmt.bytes(18556689568)],
    ["bytes(1342177280)", fmt.bytes(1342177280)],
    ["bytes(512)", fmt.bytes(512)],
    ["bytes(-2254857830)", fmt.bytes(-2254857830)],
    ["bytes(null)", fmt.bytes(null)],
    ["tps(80.012)", fmt.tps(80.012)],
    ["tps(null)", fmt.tps(null)],
    ["pct(0.734)", fmt.pct(0.734)],
    ["pct(null)", fmt.pct(null)],
    ["duration(0.0008)", fmt.duration(0.0008)],
    ["duration(0.82)", fmt.duration(0.82)],
    ["duration(4.25)", fmt.duration(4.25)],
    ["duration(72)", fmt.duration(72)],
    ["duration(7325)", fmt.duration(7325)],
    ["duration(null)", fmt.duration(null)],
    ["count(1234567)", fmt.count(1234567)],
    ["elidePath(long windows path)", fmt.elidePath("C:\\Users\\jaabi\\AppData\\Local\\forgeloop\\fleet\\models\\models--Qwen--Qwen3-4B-GGUF\\Qwen3-4B-Q4_K_M.gguf")],
  ];
  return section(
    "Formatters",
    "These are the CLI's conventions, not ours: binary divisor with SI-looking labels (a GB printed " +
      "anywhere in ForgeLoop means 2^30 bytes), one decimal, ? for unknown, and negatives keeping " +
      "their sign because the planner formats deficits. bytes(1342177280) is the interesting one — " +
      "exactly 1.25 GB, a tie that Python rounds down and JavaScript's toFixed rounds up, which is " +
      "why format.js rounds in BigInt. tests/test_desktop_format_parity.py asserts every one of " +
      "these against forgeloop/fleet/util.py.",
    dataTable({
      columns: [
        { key: "call", label: "call", mono: true },
        { key: "out", label: "renders as", mono: true, align: "right" },
      ],
      rows: cases.map(([call, out]) => ({ call, out })),
    }),
  );
}

export function mount(container) {
  container.append(
    caption(
      "Everything below is built by calling the real constructors in lib/components.js against the " +
        "real stylesheets. If a component changes, this page changes with it — which is the only " +
        "kind of styleguide that stays true.",
    ),
    paletteSection(),
    badgeSection(),
    statSection(),
    valueSection(),
    fitSection(),
    buttonSection(),
    copySection(),
    progressSection(),
    logSection(),
    tableSection(),
    emptySection(),
    errorSection(),
    dialogSection(),
    formatSection(),
  );
}
