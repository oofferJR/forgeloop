/**
 * home.js — what this machine is, what is running on it, and what it could run.
 *
 * ## What this screen has to answer
 *
 * A user who has just opened ForgeLoop for the first time has two questions and they arrive in this
 * order: *what have I got*, and *what can I do with it*. So the screen is four panels in that
 * order, and each one is a rendering of exactly one `--json` document:
 *
 * 1. **Set up the runtime** — only present when `scan`'s `runtime.available` is false. It is first
 *    because it gates everything below it: with no llama.cpp there is nothing to run and every
 *    recommendation underneath is advice about a machine that cannot act on it yet.
 * 2. **This machine** — `fleet scan --json`. Processor, memory, graphics, disk, local server.
 * 3. **Right now** — the session snapshot from the bridge, plus live `status` events.
 * 4. **Models ForgeLoop would run here** — `fleet recommend --json`.
 *
 * ## The rule this file is most at risk of breaking
 *
 * `recommend`'s numbers are **priors**, and the fleet says so in three separate places per
 * recommendation: `expected.basis` is `analytic`, `expected.notes` names each prior that fed it,
 * and `caveats` repeats the important ones in the user's own vocabulary. A card that showed
 * "74.3 tok/s" and dropped the rest would be a lie assembled entirely out of true fields. So:
 *
 * - every speed goes through {@link labelledValue}'s `basis` option, which is what puts the
 *   `est.` badge beside it — see `components.estimatedFromBasis`, where `analytic` is not measured;
 * - **every** note and **every** caveat is rendered, not the first two. `_cmd_recommend` learned
 *   this the hard way: its caveats sort provenance last, so a fixed truncation deletes exactly the
 *   sentences that keep the numbers above them honest;
 * - `expected.prefill_tps` and `expected.ttft_s` are **not** rendered at all, because `recommend`
 *   ships them as `0.0` and its own note says "Prompt processing is compute-bound and is NOT
 *   estimated here". Rendering a sentinel as `0.0 tok/s` would be the worst kind of invented
 *   number: one that came out of the document.
 *
 * The one number on this screen that is *not* an estimate is `endpoint.measured.decode_tps` in the
 * "Right now" panel — `serve --json`'s measured block, which exists only because something was
 * actually timed. It is rendered with `estimated: false`, and it is the only place in this file
 * where that is passed.
 *
 * ## Where the fit verdicts come from
 *
 * Nothing here decides whether a model fits. `recommend` only emits configurations its feasibility
 * gate passed — an empty list is a real answer and the command exits non-zero — so the pill on a
 * recommendation card reports the planner's verdict rather than a fresh one, and the placement
 * sentences beside it are the CLI's own `why` lines, verbatim. There is no byte comparison in this
 * file and there must never be one.
 *
 * ## Timeouts
 *
 * No screen call passes `timeoutMs`. `cli.rs` already gives every wrapper a budget chosen for what
 * that command does (`SCAN_TIMEOUT`, `NETWORK_TIMEOUT`), and a second, shorter deadline here would
 * abort work that was going fine and report it to the user as a fault on their machine.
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
  fitPill,
  grid,
  labelledValue,
  logPane,
  panel,
  progressLine,
  row,
} from "../lib/components.js";
import {
  COMMANDS,
  EVENT_KINDS,
  invoke,
  isOk,
  isTauri,
  listenEvents,
  unsubscribeAll,
} from "../lib/ipc.js";
import { hashFor } from "../lib/router.js";
import * as fmt from "../lib/format.js";

// =================================================================================================
// Small shared bits
// =================================================================================================

/**
 * A list of sentences the CLI wrote, rendered verbatim under a heading.
 *
 * Used for a recommendation's `why` and `caveats`, its `expected.notes`, an endpoint's `recovery`
 * and `notes`, and an install result's `devices`. It takes strings and puts them in `<li>` elements
 * through `textContent`; it never joins, truncates, sentence-cases or reorders them. Those
 * sentences are the fleet's account of its own uncertainty and this screen is a window onto them,
 * not an editor of them.
 *
 * Returns `null` for an empty list, so a caller can `append()` it unconditionally.
 *
 * @param {string} title
 * @param {unknown} lines
 * @returns {HTMLElement|null}
 */
function sentences(title, lines) {
  const items = Array.isArray(lines) ? lines.filter((l) => typeof l === "string" && l.trim()) : [];
  if (items.length === 0) return null;
  return el(
    "div",
    {},
    el("p", { class: "fl-caption", text: title }),
    el("ul", { class: "fl-caption" }, ...items.map((line) => el("li", { text: line }))),
  );
}

/**
 * `slot.replaceChildren(...)` with the nulls dropped.
 *
 * `ParentNode.replaceChildren(null)` does not skip the argument — it inserts the four-character
 * string `"null"`. Every helper in this file returns `null` for "there is nothing to show", which
 * is the right shape for a caller that composes with `el()` (which filters) and a trap for one that
 * does not. `scaffold.js` hit exactly this and left a note about it; this is that note as a
 * function, so no call site has to remember.
 *
 * @param {HTMLElement} slot
 * @param {...(Node|null|undefined|false)} children
 */
function paint(slot, ...children) {
  slot.replaceChildren(...children.filter(Boolean));
}

/** `<details>` around a block that is worth having and not worth showing first. */
function disclosure(summaryText, ...children) {
  const kids = children.filter(Boolean);
  if (kids.length === 0) return null;
  return el(
    "details",
    { class: "fl-error__details" },
    el("summary", { text: summaryText }),
    ...kids,
  );
}

/** Read a nested field without a chain of `&&`. Returns `undefined` for any missing step. */
function at(object, path) {
  let node = object;
  for (const step of path.split(".")) {
    if (node === null || node === undefined || typeof node !== "object") return undefined;
    node = node[step];
  }
  return node;
}

/**
 * The plural of a count, for a label. Not a formatter — {@link fmt} owns numbers, this owns the
 * word beside one, and it exists only so "1 cores" does not appear on the first screen of the app.
 */
function plural(n, one, many) {
  return `${fmt.count(n)} ${Number(n) === 1 ? one : many}`;
}

/**
 * Was this **hardware detection** field actually detected?
 *
 * Zero is the fleet's undetected sentinel across `HardwareProfile`, not a measurement — this
 * machine reports `cpu.base_mhz: 0.0` and certainly has a base clock, and `_cmd_scan`'s own default
 * view guards on truthiness for exactly that reason ("an unknown number of cores", the free-memory
 * clause omitted entirely). `format.isKnown` is the wrong test here because it accepts 0: it is
 * about whether a value would *format*, and 0 formats fine into a claim nobody measured.
 *
 * Deliberately scoped to {@link machinePanel} and used nowhere else in this file. A planner output
 * of 0 is a real answer — `estimate.ram_bytes` is legitimately zero for a placement that holds
 * everything on the graphics card — and applying this rule there would hide a fact.
 */
function detected(n) {
  return fmt.isKnown(n) && Number(n) > 0;
}

// =================================================================================================
// Panel 2 — This machine (`fleet scan --json`)
// =================================================================================================

/**
 * The processor / memory / graphics / disk / server readout.
 *
 * The labels are `_cmd_scan`'s own — "Processor", "Memory", "Graphics", "Free disk", "Local
 * server", "Models are kept in" — because a user who has run `forgeloop fleet scan` in a terminal
 * should recognise this pane as the same seven facts rather than have to re-learn them. The values
 * are `hardware.*` read straight out of the document and put through `format.js`, which prints `?`
 * for a null. That is the whole of the contract: the fleet leaves a field null when it could not
 * detect it, and `?` is what a reader can act on where `0.0 GB/s` is a measurement of nothing.
 *
 * `measured` (the document's own top-level flag) is what separates "we did not look" from "we
 * looked and the machine would not say". Without it a null bandwidth is ambiguous, so the two
 * cases get different sentences and only one of them offers the measure button.
 *
 * @param {any} doc a `scan --json` document
 * @param {{onRescan: () => void, onBench: () => void}} actions
 */
function machinePanel(doc, actions) {
  const hardware = at(doc, "hardware") || {};
  const cpu = hardware.cpu || {};
  const memory = hardware.memory || {};
  const gpus = Array.isArray(hardware.gpus) ? hardware.gpus : [];
  const storage = Array.isArray(hardware.storage) ? hardware.storage : [];
  const runtime = doc.runtime || {};
  const measured = doc.measured === true;

  const values = [
    labelledValue({
      label: "Processor",
      value: cpu.model || fmt.UNKNOWN,
      hint: [
        // `_cmd_scan` prints "an unknown number of cores" rather than "0 cores" for an undetected
        // count, and the distinction is the whole rule: zero is a claim, absence is not.
        detected(cpu.physical_cores)
          ? plural(cpu.physical_cores, "core", "cores")
          : "an unknown number of cores",
        detected(cpu.logical_cores) ? `${fmt.count(cpu.logical_cores)} threads` : "",
        cpu.arch || "",
      ]
        .filter(Boolean)
        .join(" · "),
    }),
    labelledValue({
      label: "Memory",
      value: detected(memory.total_bytes) ? `${fmt.bytes(memory.total_bytes)} total` : fmt.UNKNOWN,
      hint: [
        detected(memory.available_bytes)
          ? `${fmt.bytes(memory.available_bytes)} free right now`
          : "",
        memory.kind || "",
        detected(memory.speed_mhz) ? `${fmt.count(memory.speed_mhz)} MHz` : "",
        detected(memory.channels) ? `${fmt.count(memory.channels)} channels` : "",
      ]
        .filter(Boolean)
        .join(" · "),
    }),
    // The bandwidth row is the one place on this screen where the *absence* of a number is the
    // point. `scan` without `--bench` leaves these null on purpose and says so in its docstring:
    // no spec-sheet fallback is used. So neither is one used here.
    labelledValue({
      label: "Memory speed",
      value: detected(memory.measured_read_gbps)
        ? `${fmt.fixed(Number(memory.measured_read_gbps), 1)} GB/s reading`
        : "not measured",
      estimated: false,
      tone: detected(memory.measured_read_gbps) ? undefined : "muted",
      hint: detected(memory.measured_read_gbps)
        ? [
            detected(memory.measured_copy_gbps)
              ? `${fmt.fixed(Number(memory.measured_copy_gbps), 1)} GB/s copying`
              : "",
            "measured on this machine",
          ]
            .filter(Boolean)
            .join(" · ")
        : measured
          ? "ForgeLoop measured, and this machine would not report a figure."
          : "ForgeLoop has not measured it, and does not substitute a spec-sheet number.",
    }),
  ];

  if (gpus.length === 0) {
    values.push(
      labelledValue({
        label: "Graphics",
        tone: "muted",
        value: "none ForgeLoop can use",
        hint: "Models would run on the processor.",
      }),
    );
  } else {
    for (const gpu of gpus) {
      values.push(
        labelledValue({
          label: gpus.length > 1 ? `Graphics ${fmt.count(gpu.index)}` : "Graphics",
          value: gpu.name || gpu.vendor || fmt.UNKNOWN,
          hint: [
            detected(gpu.vram_total_bytes)
              ? `${fmt.bytes(gpu.vram_total_bytes)} ${
                  gpu.unified_memory ? "shared with the system" : "of its own memory"
                }`
              : "ForgeLoop could not read how much memory it has",
            detected(gpu.vram_available_bytes)
              ? `${fmt.bytes(gpu.vram_available_bytes)} free right now`
              : "",
            gpu.backend || "",
            gpu.driver_version ? `driver ${gpu.driver_version}` : "",
          ]
            .filter(Boolean)
            .join(" · "),
        }),
      );
    }
  }

  const disk = storage[0];
  values.push(
    labelledValue({
      label: "Free disk",
      value: disk && detected(disk.free_bytes) ? fmt.bytes(disk.free_bytes) : fmt.UNKNOWN,
      hint: disk
        ? [
            detected(disk.total_bytes) ? `of ${fmt.bytes(disk.total_bytes)}` : "",
            disk.kind || "",
            disk.filesystem || "",
            fmt.elidePath(disk.path),
          ]
            .filter(Boolean)
            .join(" · ")
        : "no volume reported",
    }),
    // `_cmd_scan` prints "ready — llama.cpp <version>" or "not installed yet — run
    // `forgeloop fleet install` and ForgeLoop will fetch it". Same two sentences, same two
    // conditions; the install panel above is the button half of the second one.
    labelledValue({
      label: "Local server",
      tone: runtime.available ? "ok" : "warn",
      value: runtime.available
        ? `ready — ${[runtime.name, runtime.version].filter(Boolean).join(" ")}`
        : "not installed yet",
      hint: runtime.available
        ? [
            // `backends` is scraped from the build's version banner and says what it was
            // COMPILED with — not what it can drive on this machine. `_cmd_install` is emphatic
            // about the difference, so the wording here stays on the compile-time claim.
            Array.isArray(runtime.backends) && runtime.backends.length
              ? `compiled with ${runtime.backends.join(", ")}`
              : "",
            runtime.binary ? fmt.elidePath(runtime.binary) : "",
          ]
            .filter(Boolean)
            .join(" · ")
        : "This is the program that actually runs models. Nothing can start without it.",
    }),
  );

  const body = [
    grid(...values),
    caption("Models are kept in:"),
    copyField({ value: String(doc.cache_root ?? ""), label: "cache root" }),
    disclosure(
      "Identifiers, for a bug report",
      grid(
        labelledValue({ label: "Machine fingerprint", value: doc.fingerprint, mono: true }),
        labelledValue({
          label: "Operating system",
          value: [hardware.os_name, hardware.os_version].filter(Boolean).join(" ") || fmt.UNKNOWN,
        }),
        labelledValue({ label: "Detected at", value: fmt.timestamp(hardware.detected_at) }),
      ),
    ),
  ].filter(Boolean);

  return panel({
    title: "This machine",
    subtitle: "Everything here is what `forgeloop fleet scan` reported. Nothing is recomputed.",
    actions: [
      button({
        label: measured ? "Measure memory speed again" : "Measure memory speed",
        variant: "quiet",
        title:
          "Runs `fleet scan --bench`, which takes about a second and turns the memory-speed row " +
          "from an absence into a measurement.",
        onClick: actions.onBench,
      }),
      button({
        label: "Re-read",
        variant: "quiet",
        title: "Runs `fleet scan` again, without the measurement.",
        onClick: actions.onRescan,
      }),
    ],
    children: body,
  });
}

// =================================================================================================
// Panel 3 — Right now (the session snapshot)
// =================================================================================================

/**
 * The words for each `SessionState`.
 *
 * The same six as `main.js`'s title-strip indicator, character for character, and that is the
 * point: the strip and this panel describe one fact, and two spellings of it in one window is how
 * a user starts wondering whether they are two facts. `stopped` and `idle` stay separate — "never
 * started" and "died on its own" want different reactions from the reader.
 *
 * The empty state's headline is prose rather than one of these ("No model is running.") because it
 * is a sentence addressed to somebody who has just opened the app, not a status word next to a dot.
 */
const SESSION_WORDS = Object.freeze({
  idle: "nothing running",
  starting: "starting",
  ready: "serving",
  stopping: "stopping",
  stopped: "stopped on its own",
  failed: "failed to start",
});

/** The tone for each state, for the pill-free value colouring. */
const SESSION_TONE = Object.freeze({
  idle: "muted",
  starting: "warn",
  ready: "ok",
  stopping: "warn",
  stopped: "warn",
  failed: "bad",
});

/**
 * What is running on this machine right now, or the honest absence of it.
 *
 * The empty state is a state, not a blank: it says "no model running" in words and carries the one
 * button that changes it. Exactly one button, and it goes to the Run screen rather than starting
 * something from here — starting a model is a consequential, multi-minute act with a download and a
 * plan to agree to, and a screen that could kick it off from a summary panel would be a screen
 * where a stray Enter spends 18 GB of somebody's bandwidth.
 *
 * @param {any|null} snapshot a `SessionSnapshot`, or null when the bridge could not be asked
 * @param {import("../lib/ipc.js").IpcError|null} error
 * @param {{navigate: (path: string) => void, onRetry: () => void}} ctx
 */
function runningPanel(snapshot, error, ctx) {
  const startButton = button({
    label: "Start a model",
    variant: "primary",
    title: "Opens the Run screen, which shows the plan and the download before anything happens.",
    onClick: () => ctx.navigate(hashFor("run")),
  });

  if (error) {
    return panel({
      title: "Right now",
      children: [errorNotice(error, { onRetry: ctx.onRetry }), row(startButton)],
    });
  }

  const state = String(at(snapshot, "state") || "idle");
  const endpoint = at(snapshot, "endpoint") || null;

  if (!endpoint) {
    // Idle is the ordinary empty state. Failed and stopped are not: something was tried and did not
    // survive, and the log tail the bridge kept is the only account of why.
    const unhappy = state === "failed" || state === "stopped";
    // `SessionSnapshot` serialises camelCased (`#[serde(rename_all = "camelCase")]` in events.rs),
    // so it is `logTail` here and `log_tail` in the Rust source. The nested `measured` block is the
    // exception: it is a `serde_json::Value` passed through from Python and keeps its snake_case.
    const tail = Array.isArray(at(snapshot, "logTail")) ? snapshot.logTail : [];
    const failure = at(snapshot, "error");
    return panel({
      title: "Right now",
      children: [
        emptyState({
          title: unhappy ? SESSION_WORDS[state] : "No model is running.",
          body: unhappy
            ? at(failure, "message") ||
              "The server this app started is no longer answering. The output below is what it " +
                "said before it went."
            : "Nothing is serving on this machine. ForgeLoop starts nothing on its own.",
          actions: [startButton],
        }),
        unhappy && tail.length ? logPane({ lines: tail, label: "What the server said" }) : null,
      ].filter(Boolean),
    });
  }

  // `endpoint.measured` is `serve --json`'s measured block, passed through the bridge untouched. It
  // is the only speed number in this whole application that is not an estimate, because it exists
  // only when something was actually timed — hence `estimated: false` here and nowhere else.
  const bench = endpoint.measured || null;
  const benchIsUsable = Boolean(bench) && bench.ok === true && bench.sane === true;

  return panel({
    title: "Right now",
    subtitle: `${SESSION_WORDS[state] || state}${
      fmt.isKnown(at(snapshot, "elapsedS")) ? ` · up ${fmt.duration(snapshot.elapsedS)}` : ""
    }`,
    actions: [
      button({
        label: "Open Chat",
        variant: "default",
        disabled: state !== "ready",
        onClick: () => ctx.navigate(hashFor("chat")),
      }),
      button({
        label: "Connect a tool",
        variant: "quiet",
        onClick: () => ctx.navigate(hashFor("connect")),
      }),
    ],
    children: [
      grid(
        labelledValue({
          label: "Model",
          value: endpoint.model || fmt.UNKNOWN,
          tone: SESSION_TONE[state],
        }),
        labelledValue({
          label: "Needs a key",
          value: endpoint.authRequired ? "yes" : "no",
          hint: endpoint.authRequired
            ? `${plural((endpoint.keyIds || []).length, "key works", "keys work")} right now`
            : "every process on this machine can reach it",
        }),
        benchIsUsable
          ? labelledValue({
              label: "Measured speed",
              value: fmt.tps(bench.decode_tps),
              estimated: false,
              hint:
                Number(bench.samples) > 0
                  ? `timed here over ${plural(bench.samples, "sample", "samples")}`
                  : "timed here",
            })
          : labelledValue({
              label: "Measured speed",
              value: "not measured",
              tone: "muted",
              hint: "This run did not time itself, so there is no speed to show.",
            }),
      ),
      endpoint.openaiBaseUrl
        ? copyField({ label: "OpenAI-compatible base URL", value: endpoint.openaiBaseUrl })
        : null,
      endpoint.anthropicBaseUrl
        ? copyField({ label: "Anthropic-compatible base URL", value: endpoint.anthropicBaseUrl })
        : null,
      sentences("ForgeLoop had to recover during the launch:", endpoint.recovery),
      sentences("Notes from the launch:", endpoint.notes),
    ].filter(Boolean),
  });
}

// =================================================================================================
// Panel 1 — Set up the runtime (`fleet install --json`)
// =================================================================================================

/**
 * The two bridge commands the install flow needs — **named here, and that is a knowing exception.**
 *
 * `lib/ipc.js` publishes a frozen `COMMANDS` map and says, correctly, that command names live there
 * and nowhere else in the frontend. These two are not in it, and the bridge does not implement them
 * today: `cli.rs`'s `REFUSED_COMMANDS` refuses `install` outright, because `run_json` kills its
 * direct child on timeout and killing a half-finished install is worse than not starting one.
 *
 * So why name them at all rather than send the user to a terminal? Because the CLI already has
 * exactly the right shape for this, and it is the shape this screen needs:
 * `forgeloop fleet install --json` **without** `--yes` resolves the release, lists every asset with
 * its size, names the directory, and stops — no writes, no download, one metadata request. That is
 * the "state the size and the source before anything downloads" half of the requirement, available
 * for the asking. `--yes` is the other half, and the CLI is explicit that consent may only be
 * passed as an argument.
 *
 * The honest position, then, is: ask for the description; if the bridge cannot answer — today it
 * cannot — say so in the bridge's own words and hand the user the exact command instead. That is
 * what {@link installPanel} does, and it is why the flow is written against these names now rather
 * than replaced by a terminal handover that would have to be deleted the week the command lands.
 *
 * **What has to happen for the button to work**, in the order it has to happen:
 *   1. `install` leaves `REFUSED_COMMANDS` for a wrapper that owns the child for its lifetime, the
 *      way `session.rs` owns `serve`;
 *   2. `commands.rs` gains `install_plan` (describe) and `install_runtime` (`--yes`), registered in
 *      `main.rs`;
 *   3. `COMMANDS` in `lib/ipc.js` gains the two names and this constant is deleted;
 *   4. `GUI_JSON_KEYS["install"]` in `tests/test_desktop_contract.py` pins the keys read below.
 */
const RUNTIME_INSTALL = Object.freeze({
  /** `fleet install --json` — describes and stops. Downloads nothing. */
  DESCRIBE: "install_plan",
  /** `fleet install --json --yes` — the download. Long-running; reports on the event channel. */
  RUN: "install_runtime",
});

/** The terminal equivalent, for the handover path. One string, so it cannot drift between uses. */
const INSTALL_COMMAND_LINE = "forgeloop fleet install";

/**
 * Turn an install plan into the block that goes inside the confirmation dialog.
 *
 * Every figure is a field: one row per asset from `assets[]`, the total from `total_bytes`, the
 * transfer from `download_bytes` (they differ when part of the install is already on disk), the
 * destination from `install_dir`. `_cmd_install`'s docstring is blunt about why the plural matters
 * — a Windows CUDA install is a server bundle *and* the CUDA runtime it will not start without, and
 * "a prompt that said 238.9 MB for a 630 MB install is consent obtained for something else".
 *
 * `checksum_published` is shown because its absence is a real, stated weakening: the installer
 * size-checks an asset whose publisher gave it no digest. The user agreeing to the download is the
 * right person to know that.
 */
function installPlanDetail(plan) {
  const assets = Array.isArray(plan.assets) ? plan.assets : [];
  return el(
    "div",
    {},
    grid(
      labelledValue({ label: "Build", value: plan.backend || fmt.UNKNOWN }),
      labelledValue({ label: "Release", value: at(plan, "asset.release_tag") || fmt.UNKNOWN }),
      labelledValue({
        label: "To transfer",
        value: fmt.bytes(plan.download_bytes),
        hint:
          Number(plan.download_bytes) !== Number(plan.total_bytes)
            ? `${fmt.bytes(plan.total_bytes)} once unpacked`
            : undefined,
      }),
    ),
    plan.backend_words
      ? el("p", { class: "fl-caption", text: `Why this build: ${plan.backend_words}` })
      : null,
    plan.why ? el("p", { class: "fl-caption", text: String(plan.why) }) : null,
    dataTable({
      caption: "Every file this would fetch",
      columns: [
        { key: "name", label: "File", mono: true },
        {
          key: "size_bytes",
          label: "Size",
          align: "right",
          render: (a) => fmt.bytes(a.size_bytes),
        },
        {
          key: "companion_for",
          label: "Why",
          render: (a) =>
            a.companion_for
              ? `the libraries ${a.companion_for} will not start without`
              : "the server itself",
        },
        {
          key: "checksum_published",
          label: "Checksum",
          render: (a) => (a.checksum_published ? "published" : "none — size-checked only"),
        },
      ],
      rows: assets,
    }),
    copyField({ label: "It goes here", value: String(plan.install_dir ?? "") }),
  );
}

/**
 * The panel that appears when `scan` says `runtime.available` is false.
 *
 * The sequence is the CLI's, and it is the sequence because it is the one that never spends
 * anything the user did not agree to: **describe, show, ask, then fetch.** The button does not
 * start a download. It asks the fleet what a download would consist of, puts that in a dialog with
 * a real total, and only a confirmed dialog reaches the command that writes anything.
 *
 * When the description cannot be obtained — which is the case today, because the bridge has no
 * install command (see {@link RUNTIME_INSTALL}) — the panel says so using the bridge's own error
 * and hands over the exact command line. It deliberately does **not** offer to install anyway with
 * an unknown size: a consent dialog that cannot state what it is asking for is not consent.
 *
 * @param {{onInstalled: () => void, signal: AbortSignal}} ctx
 */
function installPanel(ctx) {
  const slot = el("div", { class: "fl-panel__body" });

  /** The handover: what to type, and why the app is not doing it. */
  const handover = (error) =>
    el(
      "div",
      {},
      error ? errorNotice(error) : null,
      caption(
        "ForgeLoop will not start a download it cannot describe first, so it is not going to " +
          "guess. This command does the same thing from a terminal, and it shows the file, the " +
          "size and the destination before it asks:",
      ),
      copyField({ value: INSTALL_COMMAND_LINE, label: "run this" }),
    );

  /**
   * The resting state: the pitch, the button, and the terminal route.
   *
   * `focus` is false on the first render and true on every return to it. Moving focus when a screen
   * first paints is a grab — the user did not ask to be put anywhere. Moving it when a modal has
   * just closed is a restoration: `<dialog>` returns focus to the element it came from, and that
   * element no longer exists because this panel replaced itself underneath it, so without this the
   * caret falls to `<body>` and a keyboard user has to Tab in from the top of the window.
   */
  const idle = (focus = false) => {
    const install = button({
      label: "Install llama.cpp",
      variant: "primary",
      title:
        "Asks the fleet what it would download, shows you the files and the total, and only then " +
        "offers to fetch them.",
      onClick: () => describe(),
    });
    paint(
      slot,
      el("p", {
        class: "fl-caption",
        text:
          "llama.cpp is the program that actually runs a model. ForgeLoop can fetch the right " +
          "build for this machine — it picks between the CUDA, Vulkan, ROCm and processor-only " +
          "builds itself, which is the choice this whole subsystem exists to remove.",
      }),
      row(install),
      el("p", {
        class: "fl-caption",
        text: "Nothing is downloaded until you have seen the size and agreed to it.",
      }),
      disclosure("Do it from a terminal instead", copyField({ value: INSTALL_COMMAND_LINE })),
    );
    if (focus) install.focus();
  };

  const describe = async () => {
    paint(
      slot,
      busyLine("Asking the release server what would be downloaded. Nothing is being fetched."),
    );
    const result = await invoke(RUNTIME_INSTALL.DESCRIBE, {}, { signal: ctx.signal });
    if (ctx.signal.aborted) return;
    if (!isOk(result)) {
      paint(slot, handover(result.error));
      return;
    }
    const plan = result.value || {};

    // The two commands can disagree, and when they do the newer answer wins. `scan` said the
    // runtime was absent (that is why this panel exists) and `install` says it is already there and
    // complete — which is what a `FORGELOOP_LLAMA_SERVER` set, or a build unpacked by hand, between
    // the two calls looks like. Opening a download dialog for 0 B would be the wrong response to a
    // machine that has just told us it is fine.
    if (plan.already_installed === true && plan.repair !== true) {
      paint(
        slot,
        emptyState({
          title: "llama.cpp is already installed.",
          body:
            "The scan above was taken before this check and has not caught up. Nothing was " +
            "downloaded.",
          actions: [
            button({
              label: "Read this machine again",
              variant: "primary",
              onClick: ctx.onInstalled,
            }),
          ],
        }),
      );
      return;
    }

    const total = fmt.bytes(plan.download_bytes);
    const agreed = await confirmDialog({
      title: plan.repair
        ? "Repair the llama.cpp install?"
        : `Download ${total} and install llama.cpp?`,
      body: plan.repair
        ? "Part of the install is present and part of it is missing. This fetches what is absent."
        : `ForgeLoop would fetch ${total} from the llama.cpp release named below and unpack it ` +
          "into its own cache. Nothing outside that directory is touched.",
      confirmLabel: `Download ${total}`,
      cancelLabel: "Not now",
      detail: installPlanDetail(plan),
    });
    if (!agreed || ctx.signal.aborted) {
      idle(true);
      return;
    }
    await run(plan);
  };

  const run = async (plan) => {
    const progress = progressLine({
      label: "Downloading and unpacking llama.cpp",
      // Indeterminate deliberately: the bridge publishes no byte-level progress for this, and a bar
      // that advanced on a guess would be a lie about how far along a several-hundred-megabyte
      // transfer is. The log underneath is the real evidence that something is happening.
      detail: fmt.bytes(plan.download_bytes),
    });
    const log = logPane({ label: "Installer output", max: 400 });
    paint(slot, progress, log);

    // The bridge emits one tagged channel; `log` lines are the only kind this flow can rely on, and
    // their shape (`{stream, line}`) is published in ipc.js. No model server can be running while
    // llama.cpp is missing, so nothing else can be writing to this channel right now.
    const sub = await listenEvents({
      [EVENT_KINDS.LOG]: (event) => log.write(event.line, { stream: event.stream }),
    });

    const result = await invoke(RUNTIME_INSTALL.RUN, { yes: true }, { signal: ctx.signal });
    unsubscribeAll([sub]);
    if (ctx.signal.aborted) return;

    if (!isOk(result)) {
      paint(
        slot,
        errorNotice(result.error, { onRetry: () => idle(true) }),
        log.text() ? log : null,
        caption("Or do it from a terminal:"),
        copyField({ value: INSTALL_COMMAND_LINE }),
      );
      return;
    }
    const done = result.value || {};
    paint(
      slot,
      emptyState({
        title: "llama.cpp is installed.",
        body: [done.version, done.binary].filter(Boolean).join(" — ") || undefined,
        actions: [
          button({ label: "Read this machine again", variant: "primary", onClick: ctx.onInstalled }),
        ],
      }),
      // `devices` is what the installed binary answered when asked to enumerate its hardware —
      // a measurement — and not `runtime.backends`, which only says what the build was compiled
      // with. `_cmd_install`'s docstring is emphatic about the difference: a CUDA build with no
      // CUDA runtime beside it prints `cuda` in its banner and sees no devices.
      sentences("What the installed build can drive:", done.devices),
      sentences("Notes:", done.notes),
      // Only when it caught something. An empty log box below a success message reads as a pane
      // that failed to load.
      log.text() ? log : null,
    );
  };

  idle();

  const node = panel({
    title: "Set up the runtime",
    subtitle: "ForgeLoop cannot run anything until this is here.",
  });
  // `panel()` builds its own body; replacing it with the live one keeps the header markup and the
  // states in one element rather than rebuilding the panel on every transition.
  node.querySelector(".fl-panel__body").replaceWith(slot);
  return node;
}

// =================================================================================================
// Panel 4 — Models ForgeLoop would run here (`fleet recommend --json`)
// =================================================================================================

/**
 * One recommendation.
 *
 * The fit pill says `feasible`, and that verdict is **read off the fact that the fleet emitted this
 * record at all**, not computed here. `_cmd_recommend` returns only configurations its feasibility
 * gate passed and exits non-zero with an empty list when none did — so "it is in this list" and
 * "the planner found it feasible" are the same statement. The alternative would be comparing
 * `estimate.vram_bytes` against a budget in this file, which is precisely the memory arithmetic the
 * GUI is forbidden to own.
 *
 * The speed carries `expected.basis`, so `components.estimatedFromBasis` puts the `est.` badge
 * there without this file deciding anything; `analytic` is not in `MEASURED_BASES` and never will
 * be. Every note and every caveat travels with it.
 */
function recommendationCard(rec, ctx) {
  const expected = rec.expected || {};
  const estimate = rec.estimate || {};
  const reference = rec.reference || rec.model_id || "";

  return panel({
    dense: true,
    title: rec.display_name || rec.model_id || reference,
    subtitle: reference,
    actions: [
      // The bare reference, **not** `reference:quant` — which is what the CLI itself hands over
      // here (`try it  forgeloop fleet plan {reference}`), and for a reason worth keeping. A
      // recommendation's `quant` is a catalog-level choice made before any file listing was read;
      // its own caveat says the size is "estimated from bits-per-weight; the hub stage confirms the
      // real file". Pinning it would turn a recommendation into a demand for a build the repository
      // might not publish, and the Run screen's plan is the stage that reads the listing and picks
      // for real. The Models screen is where a specific build is chosen on purpose.
      button({
        label: "Set this up",
        variant: "primary",
        title: `Opens the Run screen for ${reference}.`,
        onClick: () => ctx.navigate(hashFor("run", reference)),
      }),
      button({
        label: "See its versions",
        variant: "quiet",
        onClick: () => ctx.navigate(hashFor("models", reference)),
      }),
    ],
    children: [
      row(
        fitPill("feasible", {
          words:
            "ForgeLoop's planner built this configuration and its feasibility gate passed it. " +
            "That is a judgement about a memory estimate, not a completed load.",
        }),
        el("span", { class: "fl-muted", text: `format ${rec.quant || fmt.UNKNOWN}` }),
      ),
      grid(
        labelledValue({
          label: "Predicted speed",
          value: fmt.tps(expected.decode_tps),
          basis: expected.basis,
        }),
        // No badge on this one. It is not an estimated quantity — it is the fleet's own statement
        // about how much to trust the estimate beside it, and badging a hedge as a hedge is how a
        // reader learns to stop seeing the badge that matters.
        labelledValue({
          label: "Confidence in that",
          value: fmt.pct(expected.confidence),
          hint: `how far the fleet trusts the number to its left (basis: ${
            expected.basis || fmt.UNKNOWN
          })`,
        }),
        labelledValue({
          label: "Graphics-card memory",
          value: fmt.bytes(estimate.vram_bytes),
          estimated: true,
          words: "a memory estimate from the planner, not a figure from a loaded model",
        }),
        labelledValue({
          label: "System memory",
          value: fmt.bytes(estimate.ram_bytes),
          estimated: true,
          words: "a memory estimate from the planner, not a figure from a loaded model",
        }),
      ),
      sentences("Why this one:", rec.why),
      sentences("Watch out:", rec.caveats),
      // The notes are the provenance of the speed above and they are always shown, just not first:
      // four sentences of bandwidth-prior arithmetic above the fold would bury the recommendation,
      // and hiding them entirely would leave the number unqualified. The badge is the pointer.
      disclosure(
        "How that speed was arrived at",
        sentences(`Basis: ${expected.basis || fmt.UNKNOWN}.`, expected.notes),
      ),
    ].filter(Boolean),
  });
}

/**
 * The recommendations panel, including the two ways it can legitimately have nothing to show.
 *
 * `recommend` exits non-zero when nothing in the catalog fits at the requested profile, and the CLI
 * names its own escape hatch for that: `--make-it-run`, which accepts a slower option. The bridge
 * turns a non-zero exit into a `CliError` whose payload this side cannot reach, so the failure is
 * rendered as the bridge wrote it — and the escape hatch is offered beside it rather than
 * substituted for it, because "nothing fits" and "the call failed" arrive here as the same shape
 * and guessing which one it was would be putting words in the CLI's mouth.
 */
function recommendPanel(doc, error, ctx) {
  const makeItRun = button({
    label: "Look again, accepting a slower option",
    variant: "default",
    title:
      "Runs `fleet recommend --make-it-run`, which lets the planner offer configurations it would " +
      "otherwise reject as too slow.",
    onClick: ctx.onMakeItRun,
  });

  if (error) {
    return panel({
      title: "Models ForgeLoop would run here",
      children: [
        errorNotice(error, { onRetry: ctx.onRetry }),
        caption(
          "`fleet recommend` also exits with a failure when nothing in its catalog fits this " +
            "machine at the quality asked for. If that is what happened, this is the CLI's own " +
            "next step:",
        ),
        row(makeItRun),
      ],
    });
  }

  const recs = Array.isArray(at(doc, "recommendations")) ? doc.recommendations : [];
  if (recs.length === 0) {
    return panel({
      title: "Models ForgeLoop would run here",
      children: [
        emptyState({
          title: "Nothing in the catalog fits this machine at that quality.",
          body: "That is a real answer, not a failure to look.",
          actions: [makeItRun],
        }),
      ],
    });
  }

  return panel({
    title: "Models ForgeLoop would run here",
    subtitle: `profile: ${doc.profile || fmt.UNKNOWN}${
      ctx.makingItRun ? " · accepting slower options (--make-it-run)" : ""
    }`,
    actions: [ctx.makingItRun ? null : makeItRun].filter(Boolean),
    children: [
      caption(
        "Every configuration below was built and screened by the planner — that is what being on " +
          "this list means. The speeds are predictions from a bandwidth model, and each one says " +
          "so beside it.",
      ),
      ...recs.map((rec) => recommendationCard(rec, ctx)),
    ],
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
  if (!isTauri()) {
    container.append(
      // Same reason as the live path below: the router header already carries this route's
      // subtitle, so repeating it here doubled it on screen.
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "This screen is a rendering of what the fleet CLI reports about this machine, and there " +
          "is no Rust side here to ask. Open the app itself. `#/styleguide` is the route that " +
          "works in a plain browser, because it renders components rather than facts.",
      }),
    );
    return undefined;
  }

  /** @type {Array<import("../lib/ipc.js").Result<() => void>>} */
  const subscriptions = [];

  // Four slots, appended before anything is awaited, so the screen has a shape while it waits and
  // each panel can arrive on its own schedule. `scan` answers in about a second; `recommend` runs
  // the planner over a catalog and takes noticeably longer, and a screen that waited for both
  // before painting either would feel broken for the duration.
  const installSlot = el("div");
  const machineSlot = el("div");
  const runningSlot = el("div");
  const adviceSlot = el("div");
  container.append(
    // No caption here: the router already renders this route's `subtitle` (main.js) directly under
    // the "Home" heading, so appending the same sentence again printed it twice, once in the header
    // and once at the top of the body. The route definition owns the subtitle; screens own content.
    installSlot,
    machineSlot,
    runningSlot,
    adviceSlot,
  );

  // ---------------------------------------------------------------------------------------------
  // This machine, and the install panel that depends on it
  // ---------------------------------------------------------------------------------------------
  /**
   * Read the machine and paint both the machine panel and, when it is needed, the install panel
   * above it.
   *
   * While it runs, the panel is replaced by a placeholder that carries no buttons — which is also
   * what makes a re-entrancy guard unnecessary: there is nothing on screen to click twice.
   *
   * @param {boolean} bench pass `--bench`, which measures memory bandwidth (about a second)
   */
  const loadMachine = async (bench) => {
    machineSlot.replaceChildren(
      panel({
        title: "This machine",
        children: [
          busyLine(
            bench
              ? "Measuring memory bandwidth (about a second), then reading this machine."
              : "Reading the processor, memory, graphics card and disk.",
          ),
        ],
      }),
    );

    const result = await invoke(COMMANDS.SCAN, { bench }, { signal: ctx.signal });
    if (ctx.signal.aborted) return;

    if (!isOk(result)) {
      installSlot.replaceChildren();
      machineSlot.replaceChildren(
        panel({
          title: "This machine",
          children: [errorNotice(result.error, { onRetry: () => loadMachine(false) })],
        }),
      );
      return;
    }

    const doc = result.value || {};
    machineSlot.replaceChildren(
      machinePanel(doc, {
        onRescan: () => loadMachine(false),
        onBench: () => loadMachine(true),
      }),
    );

    // The install panel exists only in the state that needs it, and it is rebuilt from each scan
    // rather than toggled: after a successful install the next scan reports `available: true` and
    // the panel simply is not constructed.
    if (at(doc, "runtime.available") === true) {
      installSlot.replaceChildren();
    } else {
      installSlot.replaceChildren(
        installPanel({ signal: ctx.signal, onInstalled: () => loadMachine(false) }),
      );
    }
  };

  // ---------------------------------------------------------------------------------------------
  // Right now
  // ---------------------------------------------------------------------------------------------
  /**
   * How many times a **pushed** snapshot has painted this panel.
   *
   * The panel has two sources — a poll (`session_status`) and the event stream — and they can
   * finish out of order. A start that completes while the poll is in flight emits a `ready`
   * snapshot the moment it happens, and the poll then resolves with the `starting` reading it took
   * before that; painting it would move the panel backwards and leave it there until the next
   * event, which for a server that has just settled may be never. So the poll checks whether a push
   * overtook it and declines to paint if one did. `ipc.js` explains the shape that makes this safe:
   * every `status` event is a whole snapshot, so the newest one is always the whole truth.
   */
  let pushedPaints = 0;

  const paintRunning = (snapshot, error) => {
    runningSlot.replaceChildren(
      runningPanel(snapshot, error, {
        navigate: ctx.navigate,
        onRetry: () => loadSession(),
      }),
    );
  };

  const loadSession = async () => {
    runningSlot.replaceChildren(
      panel({ title: "Right now", children: [busyLine("Asking whether anything is serving…")] }),
    );
    const pushesBefore = pushedPaints;
    const result = await invoke(COMMANDS.SESSION_STATUS, {}, { signal: ctx.signal });
    if (ctx.signal.aborted) return;
    if (pushedPaints !== pushesBefore) return; // a newer snapshot arrived while we were asking
    if (isOk(result)) paintRunning(result.value, null);
    else paintRunning(null, result.error);
  };

  // ---------------------------------------------------------------------------------------------
  // Recommendations
  // ---------------------------------------------------------------------------------------------
  let makingItRun = false;

  const loadRecommendations = async () => {
    adviceSlot.replaceChildren(
      panel({
        title: "Models ForgeLoop would run here",
        children: [
          busyLine(
            "Planning every model in the catalog against this machine. This takes a few seconds.",
          ),
        ],
      }),
    );
    const result = await invoke(
      COMMANDS.RECOMMEND,
      { top: 3, makeItRun: makingItRun },
      { signal: ctx.signal },
    );
    if (ctx.signal.aborted) return;

    const shared = {
      navigate: ctx.navigate,
      makingItRun,
      onRetry: () => loadRecommendations(),
      onMakeItRun: () => {
        makingItRun = true;
        loadRecommendations();
      },
    };
    adviceSlot.replaceChildren(
      isOk(result)
        ? recommendPanel(result.value, null, shared)
        : recommendPanel(null, result.error, shared),
    );
  };

  // `status` events carry a whole snapshot, so repainting from the latest is always correct no
  // matter what was missed — there is nothing accumulated here to get out of step.
  subscriptions.push(
    await listenEvents({
      [EVENT_KINDS.STATUS]: (event) => {
        pushedPaints += 1;
        paintRunning(event.status, null);
      },
    }),
  );

  // Started together, awaited together. They are independent commands and serialising them would
  // add the slower one's latency to the faster one's for no benefit.
  await Promise.all([loadMachine(false), loadSession(), loadRecommendations()]);

  return () => unsubscribeAll(subscriptions);
}
