/**
 * advanced.js — the machinery, for the person who wants to see it.
 *
 * ## What this screen is for
 *
 * Every other screen in this window answers "what should I do". This one answers "what did you
 * decide, and on what evidence". It is the GUI equivalent of `--advanced`, which the fleet's CLI has
 * had since Batch 12 and which is where the vocabulary stops being softened: VRAM, KV cache,
 * ubatch, `analytic` basis, `short_by_bytes`.
 *
 * Five panes and a footnote, in the order a person actually needs them when something is wrong:
 *
 * 1. **Diagnostics** — `forgeloop doctor`'s fleet checks, pass/warn/fail.
 * 2. **The plan, in full** — every candidate the planner generated, the ranked runners-up with the
 *    sentences the ranker wrote about each, and the rejected ones with the byte figure they were
 *    short by. (Why the *winner* won is the one part `--json` does not carry; see
 *    {@link planPanel}, which says so on the screen rather than leaving a hole.)
 * 3. **Estimated vs measured** — the ledger. Which of the numbers currently on this screen came off
 *    a stopwatch on this machine, and which came out of arithmetic.
 * 4. **The server's log** — live, with copy-all, because the first thing anyone filing an issue
 *    needs is what the child process actually said.
 * 5. **The cache** — what is on this disk and what it costs.
 *
 * Then {@link runtimePanel}: the llama.cpp build the fleet installed and the flags it detected on
 * it, straight out of `scan --json`'s `runtime` block. Last because it is a fact rather than a
 * question, and because nobody opens this screen to read it.
 *
 * ## The ledger is the point of this screen
 *
 * `forgeloop/fleet/predict.py` returns a `PerfPrediction` carrying a `basis` (`analytic` /
 * `measured` / `learned`), a `confidence`, and a `notes` list whose entries read like *"VRAM
 * bandwidth 300 GB/s (PRIOR: the GPU did not report one)"*. `fleet scan --json` carries a
 * `measured` boolean that says whether the memory-bandwidth fields are a measurement or a `null` —
 * and there is deliberately **no spec-sheet fallback**, because a plausible number is worse than a
 * missing one. `memory.estimate` records whether the weights figure came off the file's real size.
 * All of that care is a rounding error away from being wasted: a window that prints `80.0 tok/s` in
 * the same type as a measurement has undone it.
 *
 * A terminal can only interleave those labels into prose. A window can put them in a table, side by
 * side, sorted into two groups — and that is the best home this discipline has ever had, which is
 * why {@link ledgerPanel} exists and why it is built **only** from fields the CLI emits for exactly
 * this purpose. There is no threshold here, no arithmetic, and not one number that this file
 * produced.
 *
 * ## Where a number comes from, and where it does not
 *
 * Nothing on this screen is computed. Two consequences worth stating because they look like gaps:
 *
 * - **The plan is rendered generically.** {@link documentRows} walks whatever object the CLI sent
 *   and renders it. It reads no field by name, so a rename upstream changes a row label rather than
 *   emptying a pane, and a *new* knob appears here the day it is added without anyone touching this
 *   file. That is the right shape for a view of "every knob, in the fleet's own vocabulary".
 * - **Two things this screen wants do not exist in the CLI yet**, and they are named rather than
 *   worked around: `forgeloop doctor` has no `--json`, and `forgeloop fleet cache` reports but does
 *   not delete. See {@link diagnosticsPanel} and {@link cachePanel}. Both degrade into a panel that
 *   says precisely what is missing and where the fix goes, and both light up with no change here the
 *   moment the name appears in `COMMANDS`.
 *
 * @see tests/test_desktop_contract.py — `GUI_JSON_KEYS["plan"]`, `["scan"]`, `["cache"]`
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
  basisWords,
  estimatedFromBasis,
  grid,
  labelledValue,
  logPane,
  panel,
  statTile,
} from "../lib/components.js";
import { COMMANDS, EVENT_KINDS, copyText, invoke, isOk, isTauri, listenEvents, unsubscribeAll } from "../lib/ipc.js";
import { bytes, count, duration, elidePath, fixed, isKnown, pct, timestamp, tps, UNKNOWN } from "../lib/format.js";
import { hashFor } from "../lib/router.js";

// =================================================================================================
// Small shared bits
// =================================================================================================

/**
 * A status pill from the shared classes, identical to `screens/connect.js`'s.
 *
 * Same rationale: `components.fitPill()` owns the fit-verdict vocabulary and should not be taught a
 * second, unrelated one. Same duplication, and the same fix — a generic `pill()` in
 * `lib/components.js`, which this batch's screen work does not own. Two copies is where it should
 * move; do not write a third.
 */
function pill(text, tone, title) {
  return el(
    "span",
    { class: `fl-pill fl-pill--${tone}`, title },
    el("span", { class: "fl-pill__dot", "aria-hidden": "true" }),
    el("span", { text }),
  );
}

/**
 * A button that copies a computed string and reports whether it worked.
 *
 * `getText` is a function rather than a value because everything this is attached to changes after
 * the button exists — a log pane grows, a plan document is replaced. Capturing the text at
 * construction would put a stale blob on the clipboard, which is worse than failing, because it
 * looks like it worked.
 */
function copyAllButton(label, getText) {
  const node = button({ label, variant: "quiet" });
  let timer = null;
  node.addEventListener("click", async () => {
    const result = await copyText(getText());
    if (timer) clearTimeout(timer);
    node.textContent = isOk(result) ? "Copied" : "Could not copy";
    node.title = isOk(result) ? "" : result.error.hint || result.error.message;
    timer = setTimeout(() => {
      node.textContent = label;
      node.title = "";
    }, 1400);
  });
  return node;
}

/**
 * The two keys in `estimate.breakdown` that are flags rather than byte counts.
 *
 * Not a guess and not a threshold: `forgeloop/fleet/memory.py`'s `estimate()` docstring names these
 * two and says why — *"Two of its keys are FLAGS rather than byte counts, and are named so:
 * `weights_from_file_size` (1 = the weight figure is a measured file size, 0 = derived from a
 * bits-per-weight prior) and `unified_memory` (1 = VRAM and RAM are one physical pool)"*. Every
 * other term in that block is bytes, by the same docstring, which is what lets {@link documentTable}
 * format the whole block without inspecting the values.
 *
 * The alternative — the CLI's own `v > 4096` test in `plan.py`'s `_estimate_block` — is a display
 * threshold, and a threshold copied into a second language is a threshold that will disagree with
 * the first one on the day somebody tunes it. A named list of exceptions cannot drift silently: if
 * a third flag is added upstream, this renders it as a byte count and the wrongness is visible in
 * the table rather than hidden in a comparison.
 */
const MEMORY_FLAGS = new Set(["weights_from_file_size", "unified_memory"]);

/**
 * Format one leaf value out of a CLI document for display.
 *
 * Deliberately shallow, and it formats exactly one thing: byte counts. A key ending in `_bytes` is
 * the fleet's convention throughout (`weights_bytes`, `vram_bytes`, `short_by_bytes`,
 * `download_bytes`), and `opts.allBytes` extends that to a block whose contract says every term is
 * a size. The exact integer stays in the cell's `title`, so nothing is lost to rounding.
 *
 * **Everything else is rendered as the CLI sent it, ungrouped.** A `params_total` of `4022468096`
 * reads as a long digit string rather than `4,022,468,096`, and that is the deliberate choice: the
 * CLI groups some integers and not others (`params_total` with commas, `context` without), so a
 * generic renderer cannot match both, and printing the document's own value is the one option that
 * is never wrong. This is the advanced screen; its readers are comparing these against `--json` in
 * a terminal, and a figure that differs by a separator is a figure they have to think about.
 *
 * `null` renders as `-`, not as `?`. Those mean different things and the difference matters here:
 * `format.UNKNOWN` is "we could not find this out", while a `null` in a config document is usually
 * a knob that is deliberately not set (`draft_model: null` means "no draft model", not "unknown
 * draft model"). `-` is the dash the CLI's own advanced view prints for the same case.
 *
 * @param {string} key
 * @param {unknown} value
 * @param {{allBytes?: boolean}} [opts]
 * @returns {{text: string, title?: string}}
 */
function leafValue(key, value, opts = {}) {
  if (value === null || value === undefined) return { text: "-" };
  if (typeof value === "boolean") return { text: value ? "yes" : "no" };
  if (Array.isArray(value)) {
    return value.length ? { text: value.map((v) => String(v)).join(", ") } : { text: "-" };
  }
  if (typeof value === "number") {
    const isSize = /_bytes$/.test(key) || (opts.allBytes === true && !MEMORY_FLAGS.has(key));
    if (isSize) return { text: bytes(value), title: `${value} bytes` };
    return { text: String(value) };
  }
  return { text: String(value) };
}

/**
 * Flatten a CLI document into `{key, value}` rows for a table.
 *
 * Nested objects are flattened with a dotted path rather than rendered as nested tables: the
 * documents here are two or three levels deep at most, and a flat list of `estimate.breakdown.kv_k`
 * is both easier to scan and easier to search with the browser's own find. Lists of objects are
 * NOT flattened — they get their own table at the call site, because a list of six candidate
 * configurations rendered as `alternatives.0.config.context` is not a thing anyone can read.
 *
 * @param {object} node
 * @param {string} [prefix]
 * @param {{allBytes?: boolean}} [opts]
 * @returns {Array<{key: string, text: string, title?: string}>}
 */
function documentRows(node, prefix = "", opts = {}) {
  const rows = [];
  if (!node || typeof node !== "object") return rows;
  for (const [key, value] of Object.entries(node)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (value && typeof value === "object" && !Array.isArray(value)) {
      rows.push(...documentRows(value, path, opts));
      continue;
    }
    if (Array.isArray(value) && value.some((v) => v && typeof v === "object")) {
      // A list of objects is somebody else's table; say how many there are and move on.
      rows.push({ key: path, text: `${value.length} item(s) — shown separately` });
      continue;
    }
    const leaf = leafValue(key, value, opts);
    rows.push({ key: path, text: leaf.text, title: leaf.title });
  }
  return rows;
}

/**
 * A two-column table of a flattened document. The generic renderer this screen leans on.
 *
 * @param {object} node
 * @param {{allBytes?: boolean, caption?: string}} [opts] `allBytes` for a block whose own contract
 *        says every numeric term is a size — see {@link MEMORY_FLAGS}.
 */
function documentTable(node, opts = {}) {
  const rows = documentRows(node, "", opts);
  if (!rows.length) return emptyState({ title: "Nothing in this block.", compact: true });
  return dataTable({
    caption: opts.caption,
    columns: [
      { key: "key", label: "field", mono: true },
      {
        key: "text",
        label: "value",
        align: "right",
        mono: true,
        render: (r) => el("span", { text: r.text, title: r.title }),
      },
    ],
    rows,
  });
}

/**
 * A short summary of one `InferenceConfig`, in the CLI's own shorthand.
 *
 * The field order and the abbreviations are `_candidate_line`'s in `forgeloop/fleet/plan.py`, so a
 * row in this table and a line in `fleet plan --advanced` describing the same candidate read the
 * same. That is worth more than a prettier arrangement: the two views are read side by side when
 * somebody is working out why a configuration lost, and two spellings of one candidate is two
 * things to reconcile.
 *
 * **`kv` is in here for a specific reason.** Without it, two candidates that differ only in KV
 * quantization render as identical rows — which is exactly the pair the ranker most often has to
 * choose between, and a table where the winner and the runner-up look the same explains nothing.
 */
function configLine(config) {
  if (!config) return UNKNOWN;
  return [
    `ctx=${config.context ?? "?"}`,
    `ngl=${config.gpu_layers ?? "?"}/${config.layers_total ?? "?"}`,
    `kv=${config.cache_type_k ?? "?"}/${config.cache_type_v ?? "?"}`,
    `b=${config.batch ?? "?"}/${config.ubatch ?? "?"}`,
    `th=${config.threads ?? "?"}`,
    `mmap=${config.mmap ? "y" : "n"}`,
    `mode=${config.mode ?? "?"}`,
  ].join("  ");
}

// =================================================================================================
// 1. Diagnostics
// =================================================================================================

/**
 * `forgeloop doctor`'s fleet section, as pass / warn / fail.
 *
 * ## Why this panel is usually an explanation rather than a report
 *
 * The checks exist and they are already in exactly the shape this panel wants:
 * `forgeloop/fleet/cli.py`'s `doctor_checks()` returns a list of `Check(state, label)` where `state`
 * is `"pass"` / `"warn"` / `"fail"` — the same three-way vocabulary rendered below. What does not
 * exist is a way to *get* them here. `forgeloop doctor` has no `--json`, so there is no document to
 * parse, and consequently no `doctor` wrapper in `src-tauri/src/cli.rs` and no name in
 * `COMMANDS`.
 *
 * Three things would have to land, in this order, and none of them is in this file:
 *
 * 1. `--json` on `forgeloop doctor` in `forgeloop/cli.py`, emitting `checks: [{state, label}]`.
 *    A `fix` string beside `label` would be worth adding at the same time — see the note on
 *    {@link checkRow} — but the panel works without one.
 * 2. A `doctor()` wrapper in `cli.rs` and a `#[tauri::command]` in `commands.rs`.
 * 3. `DOCTOR: "doctor"` in `COMMANDS`, plus a `"doctor"` entry in `GUI_JSON_KEYS` so a later rename
 *    fails a Python test instead of blanking this pane.
 *
 * Until then this reads `COMMANDS.DOCTOR` and finds `undefined` — which is not a bug, it is how
 * `lib/ipc.js` deliberately represents "there is no such command", and it is a better signal than
 * calling a name that does not exist and reading the failure back as an error. The panel says what
 * is missing and hands over the command that answers the question today. **What it does not do is
 * work the checks out for itself**: `doctor_checks()` calls `feasibility.usable_vram_bytes`,
 * probes the endpoint and reads the keystore, and a JavaScript re-run of that would be the fifth
 * duplicated decision this repository has been bitten by.
 */
function diagnosticsPanel(checks) {
  if (!Array.isArray(checks)) {
    return panel({
      title: "Diagnostics",
      subtitle: "What `forgeloop doctor` checks about the fleet on this machine.",
      children: [
        caption(
          "ForgeLoop's diagnostics are not readable from this window yet. The checks exist and are " +
            "already pass/warn/fail — `doctor_checks()` in forgeloop/fleet/cli.py — but `forgeloop " +
            "doctor` has no --json, so there is no document for the bridge to hand over and no " +
            "command to call. This pane will render them as soon as there is; it will not work them " +
            "out for itself, because the answers depend on the same feasibility and keystore code " +
            "the fleet owns.",
        ),
        copyField({
          label: "Run this in a terminal for the answer today",
          value: "forgeloop doctor",
          hint: "The fleet section is at the bottom: the model server, the GPU, usable memory, the " +
            "cache, your keys, and whether anything is answering on the recorded endpoint.",
        }),
      ],
    });
  }

  const tally = { pass: 0, warn: 0, fail: 0 };
  for (const check of checks) {
    const state = String(check && check.state);
    if (state in tally) tally[state] += 1;
  }

  return panel({
    title: "Diagnostics",
    subtitle: `${tally.pass} pass · ${tally.warn} warn · ${tally.fail} fail`,
    actions: [
      copyAllButton("Copy all", () =>
        checks.map((c) => `[${String(c.state).toUpperCase()}] ${c.label}`).join("\n"),
      ),
    ],
    children: [el("div", {}, ...checks.map(checkRow))],
  });
}

/** Tone per doctor state. `warn` is amber and not red on purpose — see `doctor_checks`'s docstring:
 *  warn means "this works but something is missing that you will want", which is the honest verdict
 *  for a machine with no GPU, and colouring it as a failure would send people hunting for a break
 *  that is not there. */
const CHECK_TONES = Object.freeze({ pass: "ok", warn: "warn", fail: "bad" });

/**
 * One check: its state, its sentence verbatim, and any command inside it made copyable.
 *
 * **The full label is always rendered, unchanged.** The command chips are additive — they do not
 * replace, summarise or reword anything, so there is no way for the extraction to misrepresent a
 * check. That is what makes the extraction safe where parsing a sentence to decide a *verdict*
 * would not be: this reads a backtick-delimited span, which is an explicit delimiter the check's
 * author wrote, and the worst case of getting it wrong is a chip nobody wanted next to text that is
 * still complete.
 *
 * It is still a workaround. `Check` is `(state, label)` and the remedy lives inside the prose —
 * *"run `forgeloop fleet install` and ForgeLoop will fetch the right build"*. A `fix` field beside
 * `label` would let this render a real, unambiguous action, and it belongs on the dataclass in
 * `forgeloop/fleet/cli.py`.
 */
function checkRow(check) {
  const state = String((check && check.state) || "warn");
  const label = String((check && check.label) || "");
  const commands = [...label.matchAll(/`([^`]+)`/g)].map((m) => m[1]).filter((c) => c.includes(" "));

  return el(
    "div",
    { class: "fl-value" },
    el(
      "div",
      { class: "fl-row" },
      pill(state, CHECK_TONES[state] || "muted"),
      el("span", { class: "fl-value__text", text: label }),
    ),
    commands.length
      ? el(
          "div",
          {},
          ...commands.map((command) =>
            copyField({ value: command, hint: "the fix this check names" }),
          ),
        )
      : null,
  );
}

// =================================================================================================
// 2. The plan, in full
// =================================================================================================

/**
 * The whole planning record: the winner, the runners-up, the rejects and the levers.
 *
 * Rendered from `fleet plan --json`, which carries **everything the terminal's `--advanced` view
 * prints** — the same document either way, as it happens: `--advanced` changes the human rendering
 * and not the JSON, so there is nothing this screen is being shown a lesser version of.
 *
 * ## One thing the document does not carry, and it is the headline
 *
 * `Plan.to_dict()` emits `config`, `estimate` and `prediction` for the winner, and it emits the
 * *runners-up* as whole `Candidate` objects — each with its `score`, its `feasibility` and its
 * `reasons`, which are the sentences the CLI prints under "why it won". The **winner's** `score`,
 * `feasibility` and `reasons` are not in the document at all; `to_dict` reaches into `self.chosen`
 * for its config and its estimate and stops there.
 *
 * So the pane below can show you why each runner-up scored what it did and cannot show you why the
 * winner beat them, which is the one question somebody opening this screen is most likely to have.
 * It is left as a stated gap rather than papered over: the fix is three keys in
 * `Plan.to_dict()` — `chosen_reasons`, `chosen_score`, `chosen_feasibility`, or simply emitting
 * `chosen` as a `Candidate` the way `alternatives` already are — and it belongs in
 * `forgeloop/fleet/plan.py`. Reconstructing the ranking here to produce those sentences would be a
 * second ranker, in a second language, drifting from the first.
 */
function planPanel(document_) {
  const chosen = document_.config || null;
  const alternatives = Array.isArray(document_.alternatives) ? document_.alternatives : [];
  const rejected = Array.isArray(document_.rejected) ? document_.rejected : [];
  const levers = Array.isArray(document_.levers) ? document_.levers : [];
  const prediction = document_.prediction || {};
  const notes = Array.isArray(document_.notes) ? document_.notes : [];

  const children = [];

  if (!document_.ok) {
    // A failed plan is still a full document — `stage` says how far the pipeline got, and `error`
    // and `next_step` are one sentence each, written for a person. Rendered as they are.
    children.push(
      errorNotice({
        code: `plan-${document_.stage || "failed"}`,
        message: String(document_.error || "The plan did not produce a configuration."),
        hint: document_.next_step ? String(document_.next_step) : undefined,
      }),
    );
  }

  children.push(
    grid(
      labelledValue({ label: "Model", value: document_.display_name, hint: document_.reference }),
      labelledValue({
        label: "Stage reached",
        value: document_.stage,
        hint: "parse → resolve → inspect → generate → screen → rank → done",
      }),
      labelledValue({
        label: "Still to download",
        value: isKnown(document_.download_bytes) ? bytes(document_.download_bytes) : UNKNOWN,
      }),
      labelledValue({ label: "Planned offline", value: document_.offline ? "yes" : "no" }),
    ),
  );

  if (notes.length) {
    children.push(
      el("div", {}, ...notes.map((note) => caption(String(note)))),
    );
  }

  if (document_.model) {
    children.push(
      el("h3", { class: "fl-panel__title", text: "The model, as the fleet read it" }),
      el("p", {
        class: "fl-caption",
        text:
          "`source` is the provenance of every other number in this block: `gguf` means they were " +
          "read out of the file's own metadata and tensor table, `config.json` means the " +
          "architecture is exact and the parameter count was reconstructed, and `heuristic` means " +
          "they were inferred from the model's name and are frequently wrong. The sentence for " +
          "each token lives in `inspect.SOURCE_NOTES` on the Python side and is not carried in " +
          "--json; a `source_words` field beside it would let this line quote the fleet instead of " +
          "summarising it.",
      }),
      documentTable(document_.model),
    );
  }

  if (chosen) {
    children.push(
      el("h3", { class: "fl-panel__title", text: "Chosen configuration" }),
      el("p", { class: "fl-caption", text: configLine(chosen) }),
      documentTable(chosen),
      el("h3", { class: "fl-panel__title", text: "Memory arithmetic" }),
      el("p", {
        class: "fl-caption",
        text:
          "Every figure in this block is an ESTIMATE — the planner reasons over a memory model, it " +
          "does not load anything to find out. That is the CLI's own label for this section, not a " +
          "hedge added here. The `breakdown.*` rows are the named terms the estimator carries so " +
          "the arithmetic can be checked; two of them (`weights_from_file_size`, `unified_memory`) " +
          "are flags rather than sizes and are shown as the 1 or 0 they are.",
      }),
      documentTable(document_.estimate, { allBytes: true }),
    );
  }

  children.push(
    el("h3", { class: "fl-panel__title", text: "Predicted performance" }),
    predictionBlock(prediction),
  );

  // -- why the winner won, and the part of that answer the document does not carry ---------------
  //
  // Said on the screen and not only in this comment. A pane that quietly has no "why it won"
  // section leaves the reader assuming they missed it; a pane that says the sentences are not in
  // the document tells them where to go and what would have to change.
  if (chosen) {
    children.push(
      el("h3", { class: "fl-panel__title", text: "Why this one won" }),
      el("p", {
        class: "fl-caption",
        text:
          "The planner writes a sentence for each factor behind a candidate's score, and " +
          "`fleet plan --advanced` prints the winner's under this heading in a terminal. They are " +
          "not in `--json`: `Plan.to_dict()` takes the winner's config, estimate and prediction " +
          "out of `chosen` and stops, while the runners-up below travel as whole candidates and " +
          "keep their score, their feasibility verdict and their reasons. So this window can show " +
          "you why every option that lost, lost — and cannot quote the winner's own sentences.",
      }),
      el("p", {
        class: "fl-caption",
        text:
          "ForgeLoop will not reconstruct them here. Producing those sentences means re-running the " +
          "ranking, and a second ranker in a second language is the exact failure this app is built " +
          "to avoid. The fix is in `forgeloop/fleet/plan.py`: emit `chosen` as a candidate the way " +
          "`alternatives` already are, and this heading fills itself in. `forgeloop fleet plan " +
          "--advanced` prints them today.",
      }),
    );
  }

  // -- the runners-up ---------------------------------------------------------------------------
  children.push(
    el("h3", { class: "fl-panel__title", text: `Alternatives considered (${alternatives.length})` }),
    el("p", {
      class: "fl-caption",
      text:
        "Ranked, best first, capped by the planner at MAX_ALTERNATIVES, and numbered from 2 the way " +
        "the CLI numbers them — the winner is rank 1 and is not in this list. Each row carries its " +
        "own score, its own feasibility verdict, and the sentences the ranker wrote about it.",
    }),
    alternatives.length
      ? dataTable({
          columns: [
            { key: "n", label: "#", align: "right" },
            { key: "config", label: "configuration", mono: true },
            {
              key: "score",
              label: "score",
              align: "right",
              render: (r) => (isKnown(r.candidate.score) ? fixed(r.candidate.score, 3) : UNKNOWN),
            },
            {
              key: "decode",
              label: "decode",
              align: "right",
              render: (r) => {
                const p = r.candidate.prediction || {};
                return el(
                  "span",
                  { class: "fl-row" },
                  el("span", { text: tps(p.decode_tps) }),
                  estimatedFromBasis(p.basis) ? estimatedBadge({ basis: p.basis }) : null,
                );
              },
            },
            {
              key: "total",
              label: "total memory",
              align: "right",
              render: (r) => bytes((r.candidate.estimate || {}).total_bytes),
            },
            {
              key: "why",
              label: "why",
              render: (r) =>
                el(
                  "div",
                  {},
                  ...(Array.isArray(r.candidate.reasons) ? r.candidate.reasons : []).map((reason) =>
                    el("div", { class: "fl-caption", text: String(reason) }),
                  ),
                  r.candidate.feasibility && r.candidate.feasibility.reason
                    ? el("div", { class: "fl-muted", text: String(r.candidate.feasibility.reason) })
                    : null,
                ),
            },
          ],
          // The CLI numbers these from 2 because the winner is 1. Kept, so a row here and a line in
          // `fleet plan --advanced` name the same candidate.
          rows: alternatives.map((candidate, i) => ({
            n: i + 2,
            config: configLine(candidate.config),
            candidate,
          })),
        })
      : emptyState({
          title: "No runners-up.",
          body: "The planner produced one feasible configuration and nothing else cleared the gate.",
          compact: true,
        }),
  );

  // -- the rejects ------------------------------------------------------------------------------
  children.push(
    el("h3", { class: "fl-panel__title", text: `Rejected (${rejected.length})` }),
    el("p", {
      class: "fl-caption",
      text:
        "Configurations the feasibility gate dropped, closest-to-fitting first. `short_by_bytes` is " +
        "the size of the deficit — a rejection three hundred megabytes short is a different fact " +
        "from one eight gigabytes short, and keeping the magnitude is what lets the planner say " +
        "which knob would close the gap.",
    }),
    rejected.length
      ? dataTable({
          columns: [
            { key: "config", label: "configuration", mono: true },
            { key: "reason", label: "why it was dropped" },
            {
              key: "short",
              label: "short by",
              align: "right",
              render: (r) =>
                el("span", {
                  text: bytes(r.entry.short_by_bytes),
                  title: `${r.entry.short_by_bytes} bytes`,
                }),
            },
          ],
          rows: rejected.map((entry) => ({
            config: configLine(entry.config),
            reason: String(entry.reason || ""),
            entry,
          })),
        })
      : emptyState({
          title: "Nothing was rejected.",
          body: "Every configuration the planner generated fit on this machine.",
          compact: true,
        }),
  );

  // -- the levers -------------------------------------------------------------------------------
  if (levers.length) {
    children.push(
      el("h3", { class: "fl-panel__title", text: "Machine-specific levers" }),
      el("p", {
        class: "fl-caption",
        text:
          "The Batch-15 knobs, in the order the planner applies them. `applies` is the planner's " +
          "verdict and `reason` is its own sentence about why — including, for the ones that did " +
          "not apply, exactly what would have to be true for them to.",
      }),
      dataTable({
        columns: [
          { key: "name", label: "lever", mono: true },
          {
            key: "applies",
            label: "applied",
            render: (r) => pill(r.lever.applies ? "applied" : "not applied", r.lever.applies ? "ok" : "muted"),
          },
          { key: "reason", label: "why" },
        ],
        rows: levers.map((lever) => ({
          name: String(lever.name || ""),
          reason: String(lever.reason || lever.plain || ""),
          lever,
        })),
      }),
    );
  }

  return panel({
    title: "The plan, in full",
    subtitle: `fleet plan ${document_.reference || ""}`.trim(),
    actions: [
      copyAllButton("Copy the whole document", () => JSON.stringify(document_, null, 2)),
    ],
    children,
  });
}

/**
 * The prediction block, with its basis and every assumption the predictor wrote down.
 *
 * `prediction.notes` is the load-bearing part and it is rendered in full, verbatim, never
 * truncated. Those lines are where the fleet says which of its inputs were priors — *"VRAM
 * bandwidth 300 GB/s (PRIOR: the GPU did not report one)"*, *"bandwidth efficiency prior 0.70
 * applied (real runtimes land well under peak; NOT measured here)"* — and a screen that showed the
 * rate and dropped the notes would have converted a carefully-qualified estimate into an assertion.
 */
function predictionBlock(prediction) {
  const basis = prediction.basis;
  const notes = Array.isArray(prediction.notes) ? prediction.notes : [];
  return el(
    "div",
    {},
    grid(
      statTile({
        label: "Decode",
        value: isKnown(prediction.decode_tps) ? fixed(prediction.decode_tps, 1) : UNKNOWN,
        unit: "tok/s",
        basis,
        hint: basisWords(basis),
      }),
      statTile({
        label: "Prefill",
        value: isKnown(prediction.prefill_tps) ? fixed(prediction.prefill_tps, 1) : UNKNOWN,
        unit: "tok/s",
        basis,
      }),
      statTile({
        label: "Time to first token",
        // `format.duration`, the app's own port of `util.human_duration`, and not the plan block's
        // `f"{ttft_s:.2f} s"`. The two differ in the last digit (`59.1 s` here, `59.14 s` in the
        // terminal) and that is the lesser of two evils: one formatter for every duration in this
        // window means an 80-second prediction reads as `1m 20s` rather than `80.00 s`, and a
        // second convention introduced for one tile is how a window ends up with four. Nobody
        // reads `59.1` and `59.14` as different facts; they do read `80.00 s` and `1m 20s` that way.
        value: isKnown(prediction.ttft_s) ? duration(prediction.ttft_s) : UNKNOWN,
        basis,
        hint: "at the fixed prompt length the planner predicts against.",
      }),
      statTile({
        label: "Confidence",
        value: isKnown(prediction.confidence) ? pct(prediction.confidence) : UNKNOWN,
        hint: "the predictor's own confidence in the number beside it.",
      }),
    ),
    notes.length
      ? el(
          "div",
          {},
          el("p", { class: "fl-caption", text: "What went into that, in the predictor's own words:" }),
          el("ul", { class: "fl-caption" }, ...notes.map((note) => el("li", { text: String(note) }))),
        )
      : null,
  );
}

// =================================================================================================
// 3. The estimated / measured ledger
// =================================================================================================

/**
 * One ledger entry. `measured` is never inferred — it is read off a field the CLI emits for the
 * purpose, and the `source` string names that field so a reader can go and check.
 *
 * @typedef {{what: string, value: string, source: string, says: string}} LedgerEntry
 */

/**
 * The ledger: which numbers on this screen were measured on this machine, and which are priors.
 *
 * **Nothing here is a judgement.** Every row lands in one of the two groups because of a specific
 * field in a specific document:
 *
 * | row | the field that decides it |
 * |---|---|
 * | memory bandwidth | `scan --json`'s `measured`, and whether `measured_read_gbps` is `null` |
 * | the running server's rate | `session_status`'s `endpoint.measured`, which `events.rs` documents as "a measurement by construction" — it is `serve --json`'s own `measured` block, passed through |
 * | saved configurations | `cache --json`'s `configs[]`, each of which is the record of a benchmark that ran here |
 * | the weights figure | `estimate.breakdown.weights_from_file_size` — the planner's own note that the number came off the file rather than out of params × bits-per-weight |
 * | the predicted rate | `prediction.basis`, through `components.estimatedFromBasis()`, which is where that mapping lives for the whole app |
 *
 * When a document is not loaded its rows are simply absent. An empty group says so rather than
 * being hidden, because "nothing on this machine has been measured" is the single most useful thing
 * this panel can tell somebody who is wondering why a number looks optimistic.
 *
 * **Two fields read here are not on the contract yet**, and that is worth fixing rather than
 * leaving: `prediction.notes` and `estimate.breakdown.weights_from_file_size`. Both are read
 * defensively — absent means the row is dropped or falls to the estimated side, never that the pane
 * breaks — but neither is in `GUI_JSON_KEYS`, so a rename upstream would go green in CI and quietly
 * empty a row here. Whoever owns `tests/test_desktop_contract.py` should add them to
 * `GUI_JSON_KEYS["plan"]` as `"prediction": (..., "notes")` and
 * `"estimate.breakdown": ("weights_from_file_size",)`.
 *
 * @param {{scan: object|null, plan: object|null, cache: object|null, session: object|null}} sources
 */
function ledgerPanel(sources) {
  /** @type {LedgerEntry[]} */
  const measured = [];
  /** @type {LedgerEntry[]} */
  const estimated = [];

  // -- memory bandwidth -------------------------------------------------------------------------
  if (sources.scan) {
    const memory = (sources.scan.hardware || {}).memory || {};
    const wasMeasured = sources.scan.measured === true && isKnown(memory.measured_read_gbps);
    if (wasMeasured) {
      measured.push({
        what: "System memory bandwidth (read)",
        value: `${fixed(memory.measured_read_gbps, 1)} GB/s`,
        source: "scan --json · hardware.memory.measured_read_gbps",
        says: "timed on this machine by `fleet scan --bench`.",
      });
      if (isKnown(memory.measured_copy_gbps)) {
        measured.push({
          what: "System memory bandwidth (copy)",
          value: `${fixed(memory.measured_copy_gbps, 1)} GB/s`,
          source: "scan --json · hardware.memory.measured_copy_gbps",
          says: "timed on this machine by `fleet scan --bench`.",
        });
      }
    } else {
      estimated.push({
        what: "System memory bandwidth",
        value: UNKNOWN,
        source: "scan --json · measured = false",
        says:
          "not measured, and no spec-sheet number is substituted. The predictor falls back to a " +
          "prior for the memory kind, which its own notes say out loud. `fleet scan --bench` " +
          "replaces it with a measurement in about a second.",
      });
    }
  }

  // -- the running server -----------------------------------------------------------------------
  const endpoint = sources.session && sources.session.endpoint;
  const runMeasured = endpoint && endpoint.measured;
  if (runMeasured && isKnown(runMeasured.decode_tps)) {
    measured.push({
      what: "Decode rate of the model running now",
      value: tps(runMeasured.decode_tps),
      source: "session_status · endpoint.measured.decode_tps",
      says:
        `timed against this endpoint after it came up` +
        (isKnown(runMeasured.samples) ? `, over ${count(runMeasured.samples)} sample(s).` : "."),
    });
    if (isKnown(runMeasured.prefill_tps) && runMeasured.prefill_tps > 0) {
      measured.push({
        what: "Prefill rate of the model running now",
        value: tps(runMeasured.prefill_tps),
        source: "session_status · endpoint.measured.prefill_tps",
        says: "timed against this endpoint.",
      });
    }
  } else if (endpoint) {
    estimated.push({
      what: "Speed of the model running now",
      value: UNKNOWN,
      source: "session_status · endpoint.measured = null",
      says:
        "this server was started without the measurement step, so there is no reading for it. The " +
        "only speed figure available for it is the planner's prediction, which is in the group " +
        "below.",
    });
  }

  // -- saved benchmark configurations -----------------------------------------------------------
  const configs = Array.isArray(sources.cache && sources.cache.configs) ? sources.cache.configs : [];
  for (const config of configs) {
    if (!isKnown(config.decode_tps)) continue;
    measured.push({
      what: `Saved configuration for ${config.model_key || config.key}`,
      value: tps(config.decode_tps),
      source: "cache --json · configs[].decode_tps",
      says:
        `measured here on ${timestamp(config.saved_at)} against ` +
        `${config.runtime_name || "the runtime"} ${config.runtime_version || ""}`.trim() +
        ". A configuration saved for this machine's fingerprint, not a prior.",
    });
  }

  // -- the plan ---------------------------------------------------------------------------------
  if (sources.plan) {
    const estimate = sources.plan.estimate || {};
    const breakdown = estimate.breakdown || {};
    const prediction = sources.plan.prediction || {};

    // `weights_from_file_size` is the planner's own note that this figure is the file's real size
    // rather than params x bits-per-weight. Absent counts as "not stated", which is the estimated
    // side — the same direction components.js takes for an unrecognised basis, and for the same
    // reason: being wrong toward "we are not sure" is survivable and being wrong the other way is
    // not.
    const weightsFromFile = breakdown.weights_from_file_size;
    const weightsEntry = {
      what: "Model weights on disk",
      value: bytes(estimate.weights_bytes),
      source: "plan --json · estimate.breakdown.weights_from_file_size",
      says: weightsFromFile
        ? "the file's real size, read from the listing rather than derived."
        : "derived from the parameter count and the format's bits-per-weight, not read off a file.",
    };
    (weightsFromFile ? measured : estimated).push(weightsEntry);

    estimated.push({
      what: "KV cache for the planned context",
      value: bytes(estimate.kv_bytes),
      source: "plan --json · estimate.kv_bytes",
      says:
        "computed from the architecture's KV dimensions, the context length and the cache's " +
        "quantization. Arithmetic, not an allocation.",
    });

    estimated.push({
      what: "Total memory this configuration would need",
      value: bytes(estimate.total_bytes),
      source: "plan --json · estimate.total_bytes",
      says:
        "weights plus KV cache plus compute buffer plus runtime overhead, none of it allocated. " +
        "The CLI labels this whole block ESTIMATED for that reason; the last two terms are " +
        "explicitly priors.",
    });

    const basis = prediction.basis;
    const entry = {
      what: "Predicted decode rate for the planned configuration",
      value: tps(prediction.decode_tps),
      source: `plan --json · prediction.basis = ${basis || "?"}`,
      // `basisWords` returns a phrase without terminal punctuation (it is written to sit after an
      // em dash in a badge tooltip), so the full stop belongs here rather than there.
      says:
        `${basisWords(basis)}.` +
        (isKnown(prediction.confidence)
          ? ` The predictor puts ${pct(prediction.confidence)} confidence in it.`
          : ""),
    };
    (estimatedFromBasis(basis) ? estimated : measured).push(entry);
  }

  const table = (entries, empty) =>
    entries.length
      ? dataTable({
          columns: [
            { key: "what", label: "number" },
            { key: "value", label: "value", align: "right", mono: true },
            { key: "says", label: "what the fleet says about it" },
            { key: "source", label: "field", mono: true },
          ],
          rows: entries,
        })
      : emptyState({ title: empty, compact: true });

  return panel({
    title: "Estimated vs measured",
    subtitle: "For the numbers currently on this screen.",
    children: [
      caption(
        "The fleet distinguishes a number it timed on this machine from a number it calculated, " +
          "everywhere, and it carries the distinction in the documents rather than in prose. This " +
          "table is those fields, and nothing else: every row is in the group it is in because a " +
          "named field put it there. The `field` column says which one, so any row here can be " +
          "checked against `--json` in a terminal.",
      ),
      el(
        "div",
        { class: "fl-row" },
        pill(`${measured.length} measured here`, "ok"),
        pill(`${estimated.length} estimated`, "warn"),
        // The same badge every other screen puts beside an unmeasured number, shown once here with
        // its meaning attached — this is the pane that explains the marker, so it should contain one.
        estimatedBadge({ words: "the marker beside every unmeasured number in this window" }),
      ),
      el("h3", { class: "fl-panel__title", text: "Measured on this machine" }),
      table(
        measured,
        "Nothing on this screen was measured here. Every number is arithmetic until something is timed.",
      ),
      el("h3", { class: "fl-panel__title", text: "Analytic priors and estimates" }),
      table(estimated, "Nothing on this screen is an estimate."),
    ],
  });
}

// =================================================================================================
// 4. The server's log
// =================================================================================================

/**
 * Live output from the model server this app started, with copy-all.
 *
 * ## What "live" means, precisely
 *
 * Two sources, and the seam between them is worth knowing about when you are reading a failure:
 *
 * - **The backlog** is `session_status`'s `log_tail` — spelled `logTail` on this side, because
 *   `SessionSnapshot` is `#[serde(rename_all = "camelCase")]` and the bridge's types camelCase on
 *   the way out while the fleet's `--json` documents stay snake_case. The bridge keeps it at
 *   `events::LOG_TAIL_LINES` (40) so a failure can show what the server actually said. It is a
 *   *tail*: lines older than that are gone, from the bridge as well as from here. This is not a
 *   full log viewer and does not pretend to be — the complete output is llama.cpp's own, and
 *   `fleet serve` in a terminal is where you watch all of it.
 * - **The live half** is the `log` events on `forgeloop://event`, one per line, tagged with the
 *   stream they came from. `stderr` is tinted rather than reddened: the fleet's CLI writes progress
 *   to stderr and payloads to stdout, so colouring stderr as failure would make a perfectly normal
 *   llama.cpp build look like a catastrophe.
 *
 * A `run` change clears the pane. The bridge stamps every event with the start it belongs to, and
 * mixing two runs' output in one pane is how a person spends ten minutes debugging an error that
 * was fixed by the restart they are looking at the log of.
 */
function logSection() {
  const pane = logPane({ label: "Model server output", max: 4000 });
  const header = el("p", { class: "fl-caption", text: "Nothing has been started from this window." });
  let currentRun = null;

  const section = panel({
    title: "The server's log",
    subtitle: "What the model server said, as it says it.",
    actions: [
      copyAllButton("Copy all", () => pane.text()),
      button({ label: "Jump to end", variant: "quiet", onClick: () => pane.follow() }),
    ],
    children: [header, pane],
  });

  /** Seed from a snapshot. Called once on mount and again on any `status` event. */
  section.applySnapshot = (snapshot) => {
    const snap = snapshot || {};
    const run = snap.run;
    if (run !== undefined && run !== currentRun) {
      currentRun = run;
      pane.clear();
      for (const line of Array.isArray(snap.logTail) ? snap.logTail : []) pane.write(line);
    }
    header.textContent =
      snap.state && snap.state !== "idle"
        ? `run ${snap.run} · ${snap.state}${snap.phase ? ` · ${snap.phase}` : ""} · ` +
          `${duration(snap.elapsedS)} elapsed`
        : "Nothing has been started from this window. The Run screen starts one; its output appears here.";
    return section;
  };

  /** Append one live line. */
  section.applyLog = (event) => {
    if (event.run !== undefined && event.run !== currentRun) {
      currentRun = event.run;
      pane.clear();
    }
    pane.write(String(event.line ?? ""), { stream: event.stream === "stderr" ? "stderr" : "stdout" });
    return section;
  };

  return section;
}

// =================================================================================================
// 5. The cache
// =================================================================================================

/**
 * What the fleet has put on this disk, and what it costs.
 *
 * ## The delete button, and why it is usually not here
 *
 * `forgeloop fleet cache` **reports**; it does not delete. There is no `--remove`, so there is no
 * wrapper in `cli.rs`, no `cache_remove` command, and `COMMANDS.CACHE_REMOVE` is `undefined` — which
 * `lib/ipc.js` documents as a deliberate absence rather than an oversight, and which
 * `apps/desktop/README.md` has a row about.
 *
 * The temptation is obvious and it is exactly the wrong move. Deleting a cached model is not
 * `unlink(path)`: it is a decision about what is safe to remove — whether a file is the one a
 * running server has mapped, whether a config entry that refers to it should go too, whether a
 * partially-downloaded shard set is one object or several. That decision belongs beside the code
 * that created the layout, in `forgeloop/fleet/cache.py` and `forgeloop/fleet/cli.py`. Putting it in
 * Rust or in JavaScript would be the fifth time this repository duplicated a decision away from its
 * owner, and the first four all ended the same way.
 *
 * So: a `--remove` flag on the fleet command, then three lines in `cli.rs`, then a name in
 * `COMMANDS`, and the button below appears with no change to this file. {@link confirmCacheDelete}
 * is written and waiting — **the confirmation states the size in bytes**, because "are you sure?"
 * about an 18 GB download that took an hour to fetch is not a question anybody can answer.
 */
function cachePanel(document_, onChanged) {
  const models = Array.isArray(document_.models) ? document_.models : [];
  const configs = Array.isArray(document_.configs) ? document_.configs : [];
  // `COMMANDS.CACHE_REMOVE` is absent, not stubbed — `lib/ipc.js` says so in as many words. Reading
  // it and finding `undefined` is how this screen learns the bridge cannot delete, without calling
  // a name that does not exist and reading the failure back as an error the user would have to
  // interpret.
  const canDelete = typeof COMMANDS.CACHE_REMOVE === "string";
  const notice = el("div", {});
  const report = (node) => notice.replaceChildren(node);

  const columns = [
    { key: "name", label: "file", mono: true },
    {
      key: "path",
      label: "where",
      mono: true,
      render: (r) => el("span", { text: elidePath(r.entry.path), title: r.entry.path }),
    },
    {
      key: "size",
      label: "size",
      align: "right",
      render: (r) => el("span", { text: bytes(r.entry.bytes), title: `${r.entry.bytes} bytes` }),
    },
  ];
  if (canDelete) {
    columns.push({
      key: "action",
      label: "",
      render: (r) =>
        button({
          label: "Delete",
          variant: "danger",
          title: `Delete ${r.entry.name} (${bytes(r.entry.bytes)})`,
          onClick: () => confirmCacheDelete(r.entry, onChanged, report),
        }),
    });
  }

  return panel({
    title: "The cache",
    subtitle: String(document_.root || ""),
    children: [
      grid(
        statTile({
          label: "On disk",
          value: bytes(document_.total_bytes),
          hint: `${models.length} model file(s)`,
        }),
        statTile({
          label: "Saved configurations",
          value: String(configs.length),
          hint: "settings that were measured on this machine and kept",
        }),
        statTile({
          label: "Benchmark records",
          value: String(document_.benchmarks ?? UNKNOWN),
        }),
        labelledValue({
          label: "Writable",
          value: document_.writable ? "yes" : "NO",
          tone: document_.writable ? "ok" : "bad",
          hint: document_.writable ? undefined : "nothing can be downloaded there.",
        }),
      ),
      copyField({ label: "Cache root", value: String(document_.root || "") }),
      notice,
      dataTable({
        columns,
        rows: models.map((entry) => ({ name: entry.name, entry })),
        empty: emptyState({
          title: "No models on this disk yet.",
          body: "Nothing has been downloaded through the fleet.",
          compact: true,
        }),
      }),
      canDelete
        ? null
        : caption(
            "There is no delete button here because `forgeloop fleet cache` reports and does not " +
              "delete — the CLI has no --remove flag, so there is nothing for this window to call. " +
              "That is deliberate: what is safe to remove is a decision that belongs beside the " +
              "code that laid the cache out, not in a second implementation here. Until then, the " +
              "cache root above is a real path and a file manager can be pointed at it.",
          ),
      configs.length
        ? el(
            "div",
            {},
            el("h3", { class: "fl-panel__title", text: "Saved configurations" }),
            el("p", {
              class: "fl-caption",
              text:
                "Each of these is a setting that was measured on this machine and kept, keyed by " +
                "the hardware fingerprint. The rate beside it is a measurement, not a prediction — " +
                "which is why they are in the measured half of the ledger above.",
            }),
            dataTable({
              columns: [
                { key: "model", label: "model", mono: true },
                { key: "runtime", label: "runtime" },
                { key: "saved", label: "saved" },
                {
                  key: "tps",
                  label: "decode",
                  align: "right",
                  render: (r) => tps(r.entry.decode_tps),
                },
              ],
              rows: configs.map((entry) => ({
                model: entry.model_key || entry.key,
                runtime: `${entry.runtime_name || ""} ${entry.runtime_version || ""}`.trim(),
                saved: timestamp(entry.saved_at),
                entry,
              })),
            }),
          )
        : null,
    ],
  });
}

/**
 * Ask before deleting a cached file, **naming the size**.
 *
 * The size is the whole point of this dialog. A confirm that says "this cannot be undone" is
 * describing every confirm ever written; a confirm that says "18.6 GB, which took an hour to
 * download over this connection" is describing *this* decision, and it is the difference between a
 * user who can answer the question and a user who clicks the blue button. The figure comes from
 * `cache --json`'s `models[].bytes`, formatted with `format.bytes` — the same convention the CLI
 * prints, so the number in the dialog is the number in the terminal.
 *
 * Reachable only once the CLI grows a `--remove` — see {@link cachePanel}. Written now because the
 * confirmation is the part of the feature that has to be right, and writing it down is how the
 * requirement survives to whoever adds the flag.
 */
async function confirmCacheDelete(entry, onChanged, report) {
  const go = await confirmDialog({
    title: `Delete ${entry.name}?`,
    body:
      `This removes ${bytes(entry.bytes)} from this disk. It cannot be undone, and getting it back ` +
      `means downloading it again. Anything currently serving this file will keep running — it ` +
      `already has the file open — but it will not start again.`,
    confirmLabel: `Delete ${bytes(entry.bytes)}`,
    cancelLabel: "Keep it",
    danger: true,
    detail: copyField({ label: "Full path", value: String(entry.path || "") }),
  });
  if (!go) return;

  report(busyLine(`Deleting ${entry.name}…`));
  // No `signal` here, deliberately. Abandoning the *wait* on a destructive call does not stop it —
  // Rust finishes whatever it started — so a screen change would only mean nobody ever finds out
  // whether the delete worked. Letting it resolve into a pane that may be detached costs nothing;
  // not reporting the outcome of a deletion costs the user their next ten minutes.
  const result = await invoke(COMMANDS.CACHE_REMOVE, { path: entry.path }, { timeoutMs: 60000 });
  if (isOk(result)) {
    onChanged();
    return;
  }
  // Reported in the panel rather than in a second dialog. A modal that appears to tell you an
  // action failed is a modal you dismiss without reading; a notice that stays next to the row you
  // acted on is still there when you go looking for it.
  report(errorNotice(result.error, { onRetry: () => confirmCacheDelete(entry, onChanged, report) }));
}

// =================================================================================================
// The runtime block
// =================================================================================================

/** The llama.cpp build the fleet installed, and the flags it detected on it. Straight from
 *  `scan --json`'s `runtime`, rendered generically so a new field appears without an edit here. */
function runtimePanel(scan) {
  const runtime = (scan && scan.runtime) || null;
  if (!runtime) {
    return panel({
      title: "The runtime",
      children: [emptyState({ title: "The scan carried no runtime block.", compact: true })],
    });
  }
  return panel({
    title: "The runtime",
    subtitle: runtime.available
      ? `${runtime.name || "?"} ${runtime.version || ""}`.trim()
      : "not installed",
    children: [
      runtime.available
        ? null
        : caption(
            "No model server is installed. `forgeloop fleet install` fetches the right build for " +
              "this machine, or set FORGELOOP_LLAMA_SERVER to one you already have.",
          ),
      documentTable(runtime),
    ],
  });
}

// =================================================================================================
// This app — the panel that gives `versions` and `recheck_interpreter` a caller
// =================================================================================================

/**
 * What ForgeLoop is running on: the interpreter, the cache root, this app's version — or the whole
 * structured diagnosis of why there is no interpreter, and a button to search again.
 *
 * **This panel exists because the two commands behind it had no caller.** `versions` and
 * `recheck_interpreter` were registered in `main.rs`, listed in `COMMANDS`, spelled identically on
 * both sides and checked by `test_desktop_shell.py` — and no screen invoked either. `commands.rs`
 * describes `Health` as "what the first screen needs to decide whether to show the app or the setup
 * instructions, and what the About box needs to say what it is running on"; there was no first
 * screen doing that and no About box. So the richest failure report in the whole application —
 * `PythonError`'s `attempts` (every candidate that was tried and what happened to it) and
 * `remedies` (what to do about it, most likely first) — was reachable only as the *hint* line of
 * whichever data call happened to fail first, and `rediscover()`'s entire reason for existing, so
 * that a user who installs Python because the app told them to does not have to restart it, was
 * unreachable.
 *
 * That matters most on the machine where nothing else works. `python.rs` opens by calling the
 * interpreter search "the single most likely reason the desktop app fails on somebody else's
 * machine", and an installed build (no checkout above it, so `FORGELOOP_ROOT` unset and no marker
 * to walk up to) lands here every time.
 *
 * It renders the document and does not interpret it: `attempts` and `remedies` are the Rust side's
 * own words, in its own order.
 *
 * @param {object} health the `versions` / `recheck_interpreter` document
 * @param {() => void} onRecheck
 */
function appPanel(health, onRecheck) {
  const problem = health && health.problem;
  const interpreter = health && health.interpreter;

  const children = [];

  if (problem) {
    children.push(
      errorNotice({
        code: `python-${problem.kind || "unknown"}`,
        message: problem.headline || "ForgeLoop could not find a Python it can use.",
        hint: problem.detail,
        retryable: true,
      }),
    );
    if (Array.isArray(problem.remedies) && problem.remedies.length) {
      children.push(caption("What to do about it, most likely first:"));
      for (const remedy of problem.remedies) {
        children.push(
          remedy.command
            ? copyField({ label: remedy.title, value: remedy.command, hint: remedy.detail })
            : el(
                "div",
                { class: "fl-copy" },
                el("div", { class: "fl-copy__label", text: remedy.title || "" }),
                el("div", { class: "fl-copy__hint", text: remedy.detail || "" }),
              ),
        );
      }
    }
    if (Array.isArray(problem.attempts) && problem.attempts.length) {
      children.push(
        dataTable({
          caption: "Everywhere it looked, in order.",
          columns: [
            { key: "candidate", label: "candidate", mono: true },
            { key: "origin", label: "from" },
            { key: "outcome", label: "what happened" },
          ],
          rows: problem.attempts,
        }),
      );
    }
  } else if (interpreter) {
    children.push(
      grid(
        labelledValue({
          label: "Python",
          value: `${interpreter.version ? interpreter.version.join(".") : UNKNOWN}`,
          hint: interpreter.detail,
        }),
        labelledValue({ label: "This app", value: health.app_version || UNKNOWN }),
        labelledValue({
          label: "Fleet cache",
          value: health.cache_root ? elidePath(health.cache_root) : UNKNOWN,
          hint: health.cache_root || "the CLI did not report one",
        }),
      ),
      copyField({
        label: "The command every screen runs behind",
        value: `${(interpreter.argv || []).join(" ")} -m forgeloop.cli fleet <command> --json`,
        hint: `Working directory: ${interpreter.repo_root || UNKNOWN}`,
      }),
    );
    // Discovery proving an interpreter exists is not the same as the CLI answering — a checkout
    // whose dependencies were never installed passes the first and fails the second, which is
    // exactly what `cli_ok` is for. Reporting them separately is the point of the two fields.
    if (!health.cli_ok) {
      children.push(
        caption(
          "That interpreter starts and can see the `forgeloop` package, but a real command did " +
            "not answer. That is usually a checkout whose dependencies were never installed.",
        ),
        // Dumping the whole `CliError` into a detail the user can copy is safe because
        // `src-tauri/src/cli.rs` types its free-text fields as `Masked` — this pane is a new call
        // site that never heard of `redact_keys`, which is the case the type exists for.
        health.cli_error
          ? errorNotice({
              code: "cli-probe",
              message: "The probe command failed.",
              detail: JSON.stringify(health.cli_error, null, 2),
              retryable: true,
            })
          : null,
      );
    }
  } else {
    children.push(emptyState({ title: "The bridge said nothing about itself.", compact: true }));
  }

  return panel({
    title: "This app",
    subtitle: problem
      ? "No usable Python — nothing else on any screen can work until this does"
      : "The interpreter every number on every screen came from",
    actions: [button({ label: "Look for Python again", variant: "quiet", onClick: onRecheck })],
    children,
  });
}

// =================================================================================================
// mount
// =================================================================================================

/**
 * @param {HTMLElement} container
 * @param {import("../lib/router.js").RouteContext} ctx
 */
export async function mount(container, ctx) {
  container.append(
    caption(
      "Nothing here is softened and nothing here is computed by this window. Every figure is a " +
        "field out of `fleet scan`, `fleet plan` or `fleet cache`; where the CLI cannot yet answer " +
        "a question this screen asks, it says so and names what would have to change.",
    ),
  );

  if (!isTauri()) {
    container.append(
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "There is no Rust side to ask, so there is no machine to profile, no plan to render and " +
          "no cache to read.",
      }),
    );
    return;
  }

  const appSlot = el("div", {});
  const diagnosticsSlot = el("div", {});
  const planSlot = el("div", {});
  const ledgerSlot = el("div", {});
  const cacheSlot = el("div", {});
  const runtimeSlot = el("div", {});
  const log = logSection();

  // `appSlot` first: when there is no interpreter, nothing below it can have an answer, and the
  // panel that says why should not be underneath five panes explaining that they are empty.
  container.append(appSlot, diagnosticsSlot, planSlot, ledgerSlot, log, cacheSlot, runtimeSlot);

  /**
   * Ask the bridge about itself, and offer the search again.
   *
   * `force` is what separates the two commands: `versions` uses the cached discovery result (it is
   * up to four subprocesses, and the answer does not change while the app is open) while
   * `recheck_interpreter` throws that cache away first. The cache is a `Mutex` rather than a
   * `OnceLock` for exactly this, and this button is the reason — a user who installs Python
   * *because this panel told them to* should not have to restart the app to benefit from it.
   *
   * Its own timeout, and a generous one: discovery runs each candidate to see whether it is real
   * (a `where python` hit on Windows can be a Microsoft Store stub that starts nothing), and
   * `versions` then proves the CLI answers by running `fleet cache` behind `CACHE_TIMEOUT`.
   */
  const loadHealth = async (force) => {
    appSlot.replaceChildren(
      panel({
        title: "This app",
        children: [busyLine(force ? "Looking for Python again…" : "Asking the bridge…")],
      }),
    );
    const result = await invoke(
      force ? COMMANDS.RECHECK_INTERPRETER : COMMANDS.VERSIONS,
      {},
      { signal: ctx.signal, timeoutMs: 180000 },
    );
    if (ctx.signal.aborted) return;
    appSlot.replaceChildren(
      isOk(result)
        ? appPanel(result.value, () => loadHealth(true))
        : panel({
            title: "This app",
            children: [errorNotice(result.error, { onRetry: () => loadHealth(force) })],
          }),
    );
  };
  // Not awaited: it is independent of the three documents below and the slowest thing on the screen
  // when there is no Python to find, which is precisely when the rest of the screen is empty anyway.
  loadHealth(false);

  /**
   * Ask for the diagnostics, if there is anything to ask.
   *
   * `COMMANDS.DOCTOR` is `undefined` until the bridge grows the command, and that absence is
   * checked rather than called: `invoke("undefined")` would reach Rust, fail, and be rendered as an
   * error the user cannot act on, when the honest answer is "this window cannot ask yet". The
   * expected document is `{checks: [{state, label}, ...]}` with `state` in `pass`/`warn`/`fail` —
   * `doctor_checks()`'s `Check` dataclass, serialised.
   */
  const loadDiagnostics = async () => {
    if (typeof COMMANDS.DOCTOR !== "string") {
      diagnosticsSlot.replaceChildren(diagnosticsPanel(null));
      return;
    }
    diagnosticsSlot.replaceChildren(
      panel({ title: "Diagnostics", children: [busyLine("Running the checks…")] }),
    );
    const result = await invoke(COMMANDS.DOCTOR, {}, { signal: ctx.signal, timeoutMs: 60000 });
    if (ctx.signal.aborted) return;
    // A command that answered without a `checks` list is a contract break, not an absent feature,
    // and it is reported as one — falling through to the "not available yet" panel would tell the
    // user the wrong thing about a bridge that plainly answered.
    const checks =
      isOk(result) && Array.isArray(result.value && result.value.checks) ? result.value.checks : null;
    diagnosticsSlot.replaceChildren(
      checks
        ? diagnosticsPanel(checks)
        : panel({
            title: "Diagnostics",
            children: [
              errorNotice(
                isOk(result)
                  ? {
                      code: "doctor-shape",
                      message: "ForgeLoop could not read the diagnostics.",
                      hint: "The command answered, but the document had no `checks` list. This is a bug.",
                      detail: JSON.stringify(result.value, null, 2),
                      retryable: false,
                    }
                  : result.error,
                { onRetry: loadDiagnostics },
              ),
            ],
          }),
    );
  };
  loadDiagnostics();

  /** The documents currently on screen. The ledger is a view over exactly these. */
  const state = { scan: null, plan: null, cache: null, session: null };
  const paintLedger = () => ledgerSlot.replaceChildren(ledgerPanel(state));

  planSlot.append(busyLine("Reading the cache, so this can offer what is already on disk…"));
  ledgerSlot.append(busyLine("Building the ledger…"));

  // -- the three documents every pane below needs, fetched together -----------------------------
  //
  // In parallel because none of them needs another's answer, and serially they would add up: `scan`
  // profiles the hardware and is the slowest of the three by a wide margin. Each keeps its own
  // failure — a scan that fails does not blank the cache pane, because they are separate documents
  // about separate things and the screen should degrade one pane at a time.
  const [scanResult, cacheResult, sessionResult] = await Promise.all([
    invoke(COMMANDS.SCAN, { bench: false }, { signal: ctx.signal, timeoutMs: 60000 }),
    invoke(COMMANDS.CACHE, {}, { signal: ctx.signal, timeoutMs: 60000 }),
    invoke(COMMANDS.SESSION_STATUS, {}, { signal: ctx.signal, timeoutMs: 10000 }),
  ]);
  if (ctx.signal.aborted) return;

  if (isOk(scanResult)) state.scan = scanResult.value;
  if (isOk(sessionResult)) state.session = sessionResult.value;

  runtimeSlot.replaceChildren(
    isOk(scanResult)
      ? runtimePanel(scanResult.value)
      : panel({ title: "The runtime", children: [errorNotice(scanResult.error)] }),
  );

  /**
   * Repaint the cache pane from `state.cache`, and reload it when something changed the disk.
   *
   * `reloadCache` re-reads rather than patching the list in place. Deleting a file can change more
   * than one row of that document — the total, and any saved configuration that referred to it —
   * and a UI that removed the row it clicked and left the total alone would be showing a sum that
   * does not match its own table.
   */
  const paintCache = (result) => {
    if (isOk(result)) state.cache = result.value;
    cacheSlot.replaceChildren(
      isOk(result)
        ? cachePanel(result.value, reloadCache)
        : panel({
            title: "The cache",
            children: [errorNotice(result.error, { onRetry: reloadCache })],
          }),
    );
  };

  async function reloadCache() {
    cacheSlot.replaceChildren(panel({ title: "The cache", children: [busyLine("Re-reading the cache…")] }));
    const fresh = await invoke(COMMANDS.CACHE, {}, { signal: ctx.signal, timeoutMs: 60000 });
    if (ctx.signal.aborted) return;
    paintCache(fresh);
    paintLedger();
  }

  paintCache(cacheResult);

  log.applySnapshot(isOk(sessionResult) ? sessionResult.value : null);
  paintLedger();

  // -- the plan ---------------------------------------------------------------------------------
  //
  // Not loaded on mount unless the route names a target. `fleet plan` on a hub reference reaches the
  // network and can take twenty seconds, and a screen that spends that on every visit — including
  // the visits where somebody came to read the log — is a screen people stop opening.
  const planTarget = (ctx.params.rest || "").trim();

  /**
   * The "what should I plan" controls, as a list of panel children rather than a panel.
   *
   * Children and not a panel because there are two callers: the empty state, where they are the
   * whole pane, and the failure state, where they sit under the error in the *same* panel. Two
   * stacked panels would be two headings saying "The plan, in full" about one thing.
   */
  const chooserBody = () => {
    const input = el("input", {
      class: "fl-copy__value fl-mono",
      type: "text",
      spellcheck: "false",
      value: planTarget,
      placeholder: "Qwen/Qwen3-4B-GGUF, or a path to a .gguf on this disk",
      "aria-label": "What to plan",
    });
    const go = () => {
      const value = input.value.trim();
      if (value) ctx.navigate(hashFor("advanced", value));
    };
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        go();
      }
    });

    const cached = Array.isArray(state.cache && state.cache.models) ? state.cache.models : [];

    return [
      caption(
          "Planning is a real run of the pipeline — it resolves the reference, reads the model's " +
            "own metadata where it can, generates candidate configurations, screens them against " +
            "this machine's memory and ranks the survivors. Against a hub reference it uses the " +
            "network; against a file already on this disk it does not.",
        ),
        el(
          "div",
          { class: "fl-copy" },
          el("div", { class: "fl-copy__label", text: "What to plan" }),
          el("div", { class: "fl-copy__row" }, input, button({ label: "Plan it", variant: "primary", onClick: go })),
        ),
        cached.length
          ? el(
              "div",
              {},
              el("p", { class: "fl-caption", text: "Already on this disk — these plan without touching the network:" }),
              el(
                "div",
                { class: "fl-row" },
                ...cached.map((entry) =>
                  button({
                    label: entry.name,
                    variant: "quiet",
                    title: entry.path,
                    onClick: () => ctx.navigate(hashFor("advanced", entry.path)),
                  }),
                ),
              ),
            )
          : null,
    ];
  };

  if (!planTarget) {
    planSlot.replaceChildren(
      panel({
        title: "The plan, in full",
        subtitle: "Every candidate the planner generated, and why each one lost.",
        children: chooserBody(),
      }),
    );
    return subscribe();
  }

  /**
   * Run the planner and paint the result.
   *
   * A function rather than a straight line so that the retry button re-runs it. Retrying by
   * navigating back to the same fragment would be a no-op — `Router.navigate` ignores a hash it is
   * already on, which is correct for a re-click on a sidebar link and useless here — and a retry
   * button that visibly does nothing is worse than no retry button.
   *
   * The three-minute budget is not a guess at how long planning takes; it is a bound on how long
   * the window will wait before saying so. A hub reference has to reach the network, and the
   * timeout that would be right for a local file would abort it.
   */
  const loadPlan = async () => {
    planSlot.replaceChildren(
      panel({
        title: "The plan, in full",
        subtitle: planTarget,
        children: [busyLine("Planning — resolving, inspecting, generating, screening, ranking…")],
      }),
    );

    const planResult = await invoke(
      COMMANDS.PLAN,
      { reference: planTarget },
      { signal: ctx.signal, timeoutMs: 180000 },
    );
    if (ctx.signal.aborted) return;

    if (isOk(planResult)) {
      state.plan = planResult.value;
      planSlot.replaceChildren(planPanel(planResult.value));
    } else {
      state.plan = null;
      // The error is about the reference that was asked for; the chooser under it is how you ask
      // for a different one. One panel, because two headings saying "The plan, in full" about the
      // same pane is a layout describing itself rather than the problem.
      planSlot.replaceChildren(
        panel({
          title: "The plan, in full",
          subtitle: planTarget,
          children: [errorNotice(planResult.error, { onRetry: loadPlan }), ...chooserBody()],
        }),
      );
    }
    paintLedger();
  };

  await loadPlan();
  return subscribe();

  /**
   * Subscribe to the event channel for the log pane and the session snapshot.
   *
   * Declared as a hoisted function and called from both exits so that neither path can forget it —
   * a screen that returns early and leaves the log pane deaf is a screen that looks broken in
   * exactly the situation the log pane exists for.
   */
  function subscribe() {
    const subscriptions = [];
    listenEvents({
      [EVENT_KINDS.LOG]: (event) => log.applyLog(event),
      [EVENT_KINDS.STATUS]: (event) => {
        state.session = event.status;
        log.applySnapshot(event.status);
        paintLedger();
      },
    }).then((subscription) => {
      if (ctx.signal.aborted) {
        unsubscribeAll([subscription]);
        return;
      }
      subscriptions.push(subscription);
    });
    return () => unsubscribeAll(subscriptions);
  }
}
