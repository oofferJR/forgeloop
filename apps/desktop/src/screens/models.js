/**
 * models.js — find something to run, and see what it would cost.
 *
 * ## Two views on one route
 *
 * `#/models` browses; `#/models/<reference>` inspects one model. They are one module because they
 * are one task with a middle — you search, you pick, you look, you go back and pick another — and a
 * user who presses Back after opening a model should land on their results, not on an empty search
 * box. Routing the query as `#/models?q=qwen3` is what buys that: Back, Forward, reload and a
 * pasted link all work, and none of it is state this file has to keep.
 *
 * ## The three documents, and what each one is worth
 *
 * They are not equally trustworthy and the screen must not present them as if they were.
 *
 * - **`fleet search <q> --json`** — hub hits, trust-ranked, each with a `fit` whose `basis` is
 *   `estimated-from-name`. That verdict is two stacked guesses: the parameter count is parsed out
 *   of the repository's *name*, and the byte figure is that count times a bits-per-weight constant
 *   for one assumed format. Nothing was opened. So every result carries the badge, the
 *   `assumed_format`, and the CLI's own closing sentence about what these verdicts are.
 * - **`fleet model <ref> --json`** — the real file listing, and the planner's own verdicts read off
 *   candidates it actually built. This is the answer; search is the way to find the question.
 * - **`fleet cache --json`** — what is on this disk already. Shown on both views, because the
 *   moment it is worth knowing is the moment before somebody fetches 17 GB they already have.
 *
 * ## Telling two 10.8 GB rows apart
 *
 * A repository that ships six near-identical builds produces six rows whose size and quality band
 * are the same to the eye. `model_options` in `forgeloop/fleet/cli.py` solved this on the CLI side
 * by sorting largest-first and labelling positionally — `v1`, `v2`, … — so a row has a **name** the
 * next command accepts. The version table below carries that name, the exact format tag beside it,
 * the file count, and the planner's own sentence about the fit. Four independent discriminators,
 * all of them the CLI's.
 *
 * ## Carrying a choice to the Run screen
 *
 * `#/run/<reference>` where the reference is `owner/repo:FORMAT` — the CLI's own reference grammar,
 * the same string `fleet plan` and `fleet serve` accept, verified against both. Not a `?version=`
 * parameter: that would be a second contract between two screens, invented here, that the CLI knows
 * nothing about and that `plan_model`'s `version` argument would then have to be kept in step with.
 * The colon form travels through the router, through the bridge and into the planner unchanged, and
 * the Run screen needs no knowledge of this screen to honour it.
 *
 * The tag is used rather than the `v3` label for the same reason `model_options` documents: a
 * positional label shifts if the publisher adds a build between two existing ones, and a link that
 * silently comes to mean a different file is worse than one that breaks.
 */

import {
  busyLine,
  button,
  caption,
  copyField,
  dataTable,
  el,
  emptyState,
  errorNotice,
  estimatedBadge,
  fitPill,
  grid,
  labelledValue,
  panel,
  row,
} from "../lib/components.js";
import { COMMANDS, invoke, isOk, isTauri } from "../lib/ipc.js";
import { hashFor } from "../lib/router.js";
import * as fmt from "../lib/format.js";

// =================================================================================================
// Small shared bits
// =================================================================================================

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
 * A list of the CLI's own sentences, verbatim. `null` when there are none.
 *
 * The fleet's `reasons`, `notes` and fit `words` are written for a person and are the most accurate
 * account of themselves available; this renders them and does not edit them.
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
 * Build a fragment for this screen, preserving whatever else is in the query.
 *
 * @param {string} rest a model reference, or `""` for the browse view
 * @param {Record<string, string>} params query parameters, empty values dropped
 */
function modelsHash(rest, params = {}) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && String(value) !== "") query.set(key, String(value));
  }
  return hashFor("models", rest, query);
}

// =================================================================================================
// The cache panel (`fleet cache --json`) — on both views
// =================================================================================================

/**
 * What is already on this disk.
 *
 * `fleet cache` **reports**; it does not delete, and neither does this panel. There is no remove
 * button here and there must not be one until the CLI grows a `--remove` flag — deletion policy
 * (which of two files backing the same model is safe to drop, what a half-written download looks
 * like) belongs to the component that owns the cache, not to a window rendering it. That is written
 * down in `apps/desktop/README.md` as one of four deliberately-absent commands.
 *
 * The panel does **not** try to match a cached filename against a version row. That would be a
 * string-matching heuristic in the GUI standing in for a decision the planner already makes and
 * reports exactly: `plan --json`'s `download_bytes` is `0` for a model that is already here. The
 * Run screen plans, so the Run screen is where that number belongs.
 */
function cachePanel(doc, error, opts = {}) {
  const compact = opts.compact === true;

  if (error) {
    return panel({
      title: "Already downloaded",
      children: [errorNotice(error, { onRetry: opts.onRetry })],
    });
  }

  const models = Array.isArray(at(doc, "models")) ? doc.models : [];
  const root = String(at(doc, "root") ?? "");

  if (models.length === 0) {
    return panel({
      title: "Already downloaded",
      children: [
        emptyState({
          compact: true,
          title: "Nothing is downloaded yet.",
          body: `Model files land in ${root || "the fleet cache"} and stay there.`,
        }),
      ],
    });
  }

  return panel({
    title: "Already downloaded",
    subtitle: `${fmt.bytes(at(doc, "total_bytes"))} across ${
      models.length === 1 ? "one file" : `${fmt.count(models.length)} files`
    }`,
    children: [
      caption("Check here before you fetch something. These are already on this disk."),
      // Filename and size, and no path column. Every one of these lives under the cache root shown
      // below, the filenames are what identify them, and the full path is on the cell's `title` for
      // anyone who wants it. (There is also a live bug in `format.elidePath` for a long filename
      // under a tight budget — it returns fewer characters the *more* room it is given — and this
      // table is where it showed up. Not eliding is the right answer here anyway.)
      dataTable({
        columns: [
          {
            key: "name",
            label: "File",
            render: (m) => el("span", { class: "fl-mono", text: m.name, title: m.path }),
          },
          { key: "bytes", label: "Size", align: "right", render: (m) => fmt.bytes(m.bytes) },
        ],
        rows: models,
      }),
      compact
        ? null
        : el(
            "div",
            {},
            copyField({ label: "Cache root", value: root }),
            at(doc, "writable") === false
              ? el("p", {
                  class: "fl-caption fl-tone--warn",
                  text: "ForgeLoop cannot write to that directory, so nothing new can be fetched.",
                })
              : null,
          ),
    ].filter(Boolean),
  });
}

// =================================================================================================
// Search (`fleet search <query> --json`)
// =================================================================================================

/**
 * One search hit.
 *
 * The repository id is the title and it is also a copy field, because it is the only thing on the
 * card the user has to reproduce exactly — `_cmd_search` makes the same point about its first
 * column, which it prints verbatim and gives twice the width of any other. A friendly display name
 * here would be a name that cannot be pasted into anything.
 *
 * The fit pill takes `fit.basis` rather than a boolean, so `components.estimatedFromBasis` decides
 * the badge: `estimated-from-name` is not in `MEASURED_BASES`, so every one of these is badged, and
 * it would keep being badged if the CLI invented a new guessing basis tomorrow.
 */
function searchResultCard(result, ctx) {
  const fit = result.fit || {};
  const repoId = String(result.repo_id ?? "");

  return panel({
    dense: true,
    title: repoId,
    actions: [
      button({
        label: "See its versions",
        variant: "primary",
        title: `Reads the real file listing for ${repoId}.`,
        onClick: () => ctx.navigate(modelsHash(repoId)),
      }),
    ],
    children: [
      row(
        fitPill(fit.verdict, { basis: fit.basis, words: fit.words, describe: true }),
        result.gated
          ? el("span", {
              class: "fl-tone--warn",
              text: "gated — the hub restricts downloads until you accept its terms",
            })
          : null,
      ),
      grid(
        labelledValue({
          label: "Estimated weights",
          value: fmt.isKnown(fit.estimated_bytes) && Number(fit.estimated_bytes) > 0
            ? fmt.bytes(fit.estimated_bytes)
            : fmt.UNKNOWN,
          basis: fit.basis,
          hint: fit.assumed_format
            ? `assuming ${fit.assumed_format}; the real listing may ship other formats`
            : undefined,
        }),
        labelledValue({
          label: "Parameters",
          value: Number(fit.params_total) > 0 ? fmt.count(fit.params_total) : fmt.UNKNOWN,
          basis: fit.basis,
          hint: "read out of the repository name, not out of a file",
        }),
        labelledValue({ label: "Downloads", value: fmt.count(result.downloads) }),
        labelledValue({ label: "Likes", value: fmt.count(result.likes) }),
      ),
      sentences("Why it ranks here:", result.reasons),
      copyField({ label: "Repository id", value: repoId }),
    ].filter(Boolean),
  });
}

/** The results, the empty answer, or the failure — whichever the search produced. */
function searchPanel(query, doc, error, ctx) {
  if (error) {
    return panel({
      title: `Results for “${query}”`,
      children: [errorNotice(error, { onRetry: ctx.onRetry })],
    });
  }

  const results = Array.isArray(at(doc, "results")) ? doc.results : [];
  if (results.length === 0) {
    return panel({
      title: `Results for “${query}”`,
      children: [
        emptyState({
          title: `Nothing on the model hub matched “${query}”.`,
          body:
            "Hub search matches repository names. Try the model family on its own — “qwen3”, " +
            "“llama”, “phi” — or paste a repository id and inspect it directly.",
        }),
      ],
    });
  }

  return panel({
    title: `Results for “${query}”`,
    subtitle: `${fmt.count(at(doc, "count") ?? results.length)} repositories, most trustworthy first`,
    actions: ctx.canWiden
      ? [button({ label: "Show more", variant: "quiet", onClick: ctx.onWiden })]
      : [],
    children: [
      // `_cmd_search`'s own closing warning. The first sentence is word for word — the terminal and
      // the window should qualify the same guess the same way. The second is adapted: the CLI ends
      // it with "Run `forgeloop fleet model <id>` for a real answer", and here that command is a
      // button on every card.
      caption(
        "These verdicts are a rough guess from the model's name — ForgeLoop has not looked inside " +
          "the files yet. Open one for a real answer.",
      ),
      ...results.map((result) => searchResultCard(result, ctx)),
    ],
  });
}

/**
 * The search box.
 *
 * A labelled `<input type="search">` and two real buttons — not a `<form>`. The app ships
 * `form-action 'none'`, so a form that ever got as far as submitting would be blocked by the
 * content-security policy with only a console message to show for it; handling Enter on the input
 * has the same keyboard behaviour and no failure mode that depends on a `preventDefault` firing.
 *
 * Two buttons because there are genuinely two intents and no way to tell them apart from the text.
 * "Search" queries the hub. "Inspect this exact repository" treats what was typed as a repository
 * id and opens it. A heuristic that guessed — anything with a slash is an id — would be a private
 * copy of the CLI's `is_model_reference`, and would be wrong for the model whose name has a slash
 * in it exactly when the user least expects it.
 */
function searchBox(initial, ctx) {
  const input = el("input", {
    id: "fl-models-search",
    class: "fl-copy__value fl-mono",
    type: "search",
    spellcheck: "false",
    autocomplete: "off",
    placeholder: "qwen3, or Qwen/Qwen3-4B-GGUF",
    value: initial || "",
  });

  const value = () => input.value.trim();
  const search = () => {
    if (value()) ctx.onSearch(value());
  };
  const inspect = () => {
    if (value()) ctx.navigate(modelsHash(value()));
  };

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      search();
    }
  });

  const node = panel({
    title: "Find a model",
    subtitle: "Search Hugging Face, or open a repository you already know the id of.",
    children: [
      el(
        "div",
        { role: "search" },
        el("label", {
          class: "fl-copy__label",
          for: "fl-models-search",
          text: "Model name or repository id",
        }),
        row(
          input,
          button({ label: "Search", variant: "primary", onClick: search }),
          button({
            label: "Inspect this exact repository",
            variant: "default",
            title:
              "Skips the search and reads the file listing for whatever is in the box, treating it " +
              "as an owner/name repository id.",
            onClick: inspect,
          }),
        ),
      ),
    ],
  });
  node.focusInput = () => input.focus();
  return node;
}

// =================================================================================================
// Inspect (`fleet model <reference> --json`)
// =================================================================================================

/**
 * The fit cell for one version row.
 *
 * Three states, and they are three because `model_options` reports three. `evaluated: false` is not
 * a fourth kind of "no" — it means the planner never built a candidate for this format, so there is
 * no verdict to report and inventing one would be exactly the second opinion this app exists not to
 * have. It renders as `unknown`, and the sentence beside it is the CLI's `why_not`, which is itself
 * careful about how much it knows (see `_why_not_evaluated`: it will say "too big for this machine"
 * from a size comparison, and it will never say "it would fit").
 */
function versionFitCell(option) {
  if (option.evaluated !== true) {
    return fitPill("unknown", {
      words: option.why_not || "ForgeLoop did not try this one",
      estimated: true,
    });
  }
  return fitPill(option.fits ? "feasible" : "infeasible", {
    words: option.reason || undefined,
    estimated: true,
  });
}

/**
 * The version table — `fleet model`'s own table, with the same columns and the same verdicts.
 *
 * Every column is a field: `version` is the positional name the CLI's `--version` accepts, `quant`
 * is the exact format tag (the spelling that does not shift), `label` is ForgeLoop's stated belief
 * about quality rather than a measurement, `size_bytes` is a file-listing figure when
 * `size_measured` is true and params × bits-per-weight when it is not, and the fit cell is the
 * planner's verdict for a candidate it actually built.
 *
 * `size_measured: false` gets the badge with the CLI's own phrase for it, because a size that is an
 * arithmetic derivation and a size that is a number from the hub are different claims and the user
 * is about to spend bandwidth on one of them.
 */
function versionsTable(doc, ctx) {
  const options = Array.isArray(at(doc, "options")) ? doc.options : [];
  const reference = String(at(doc, "reference") ?? "");

  return dataTable({
    columns: [
      { key: "version", label: "Name", mono: true },
      { key: "quant", label: "Format", mono: true },
      { key: "label", label: "Quality" },
      {
        key: "size_bytes",
        label: "Download size",
        align: "right",
        render: (o) =>
          el(
            "span",
            { class: "fl-row" },
            el("span", { text: Number(o.size_bytes) > 0 ? fmt.bytes(o.size_bytes) : fmt.UNKNOWN }),
            o.size_measured
              ? null
              : estimatedBadge({ words: "estimated (params x bpw), not a figure from the listing" }),
          ),
      },
      {
        key: "files",
        label: "Files",
        align: "right",
        render: (o) => fmt.count(o.files),
      },
      { key: "fits", label: "Will it run here?", render: versionFitCell },
      // The planner's own sentence, which is where the margin lives ("with 832.2 MB to spare",
      // "short by 224.8 MB"). It is also the last discriminator between two rows of the same size:
      // two builds that both fit do not both fit by the same amount.
      {
        key: "reason",
        label: "Why",
        render: (o) => el("span", { class: "fl-muted", text: o.reason || o.why_not || "" }),
      },
      {
        key: "chosen",
        label: "",
        render: (o) =>
          el(
            "span",
            { class: "fl-row" },
            button({
              label: "Run this version",
              variant: o.chosen ? "primary" : "quiet",
              // The colon form is the CLI's own reference grammar; see the module note.
              title: `Opens the Run screen for ${reference}:${o.quant}`,
              onClick: () => ctx.navigate(hashFor("run", `${reference}:${o.quant}`)),
            }),
            o.chosen
              ? el("span", { class: "fl-muted", text: "ForgeLoop would pick this" })
              : null,
          ),
      },
    ],
    rows: options,
    empty: emptyState({
      title: "This repository ships no version ForgeLoop could list.",
      body: "That usually means the file listing had nothing in a format llama.cpp reads.",
    }),
  });
}

/** The header block: what the reference resolved to, and how much of it was read rather than guessed. */
function modelFacts(doc) {
  const model = at(doc, "model") || {};
  const source = String(at(doc, "source") ?? "");
  return el(
    "div",
    {},
    copyField({ label: "Repository id", value: String(at(doc, "reference") ?? "") }),
    grid(
      // `_cmd_model --advanced` prints the gloss "gguf = read from the file; heuristic = guessed
      // from the name". The plain half is the value and the token is the hint, rather than the
      // other way round: this qualifies every row in the table below, and "gguf" as a headline is a
      // word only somebody who already knew the answer would understand.
      labelledValue({
        label: "Where these facts came from",
        value:
          source === "gguf"
            ? "read out of the model file's own header"
            : "guessed from the name — nothing was opened",
        tone: source === "gguf" ? "ok" : "warn",
        hint: `source: ${source || fmt.UNKNOWN}`,
      }),
      labelledValue({ label: "Architecture", value: model.architecture || fmt.UNKNOWN }),
      labelledValue({
        label: "Parameters",
        value: Number(model.params_total) > 0 ? fmt.count(model.params_total) : fmt.UNKNOWN,
        estimated: source !== "gguf",
        words: "parsed from the repository name, not read from a file",
      }),
      labelledValue({
        label: "Longest context it supports",
        value: Number(model.context_native) > 0 ? fmt.count(model.context_native) : fmt.UNKNOWN,
        hint: "tokens — the planner may choose a shorter one to fit",
      }),
    ),
  );
}

/** The whole inspect view for a resolved reference. */
function inspectPanel(doc, ctx) {
  return panel({
    title: at(doc, "display_name") || at(doc, "reference") || "This model",
    subtitle: String(at(doc, "reference") ?? ""),
    actions: [
      button({
        label: "Back to search",
        variant: "quiet",
        onClick: () => ctx.navigate(modelsHash("", { q: ctx.lastQuery })),
      }),
    ],
    children: [
      modelFacts(doc),
      caption(
        "Every version this repository ships, largest first. The name in the first column is what " +
          "`forgeloop fleet plan --version` accepts, and the format tag beside it is the spelling " +
          "that will not shift if the publisher adds a build.",
      ),
      versionsTable(doc, ctx),
      caption(
        "Quality labels are ForgeLoop's belief about each version, not a measured score. The fit " +
          "verdicts are the planner's own, for candidates it actually built.",
      ),
      sentences("Notes:", at(doc, "notes")),
    ].filter(Boolean),
  });
}

// =================================================================================================
// mount
// =================================================================================================

/** How many hits a first search asks for, and how many "Show more" asks for. */
const SEARCH_LIMIT = 8;
const SEARCH_LIMIT_WIDE = 24;

/**
 * @param {HTMLElement} container
 * @param {import("../lib/router.js").RouteContext} ctx
 */
export async function mount(container, ctx) {
  const reference = String(ctx.params.rest || "").trim();
  const query = String(ctx.query.get("q") || "").trim();
  // Two values, not a number read out of the URL. `limit` becomes an argument to a command that
  // reaches the network, and the fragment is the one part of this app's state a person can type;
  // an equality test against the one value "Show more" produces means `?limit=5000` is a typo that
  // gets eight results rather than an instruction.
  const limit = Number(ctx.query.get("limit")) === SEARCH_LIMIT_WIDE ? SEARCH_LIMIT_WIDE : SEARCH_LIMIT;

  if (!isTauri()) {
    container.append(
      caption("Models this machine can run, and how well."),
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "Searching the hub and reading a model's file listing both go through the fleet CLI, " +
          "and there is no Rust side here to ask. Open the app itself; `#/styleguide` is the route " +
          "that works in a plain browser.",
      }),
    );
    return undefined;
  }

  const headSlot = el("div");
  const mainSlot = el("div");
  const cacheSlot = el("div");
  container.append(headSlot, mainSlot, cacheSlot);

  // -----------------------------------------------------------------------------------------------
  // What is already on this disk. Loaded on both views and in parallel with everything else — it
  // touches no network and is exactly the thing a user wants to know before starting a download.
  // -----------------------------------------------------------------------------------------------
  const loadCache = async () => {
    cacheSlot.replaceChildren(
      panel({
        title: "Already downloaded",
        children: [busyLine("Looking at what is already on this disk…")],
      }),
    );
    const result = await invoke(COMMANDS.CACHE, {}, { signal: ctx.signal });
    if (ctx.signal.aborted) return;
    cacheSlot.replaceChildren(
      isOk(result)
        ? cachePanel(result.value, null, { compact: Boolean(reference) })
        : cachePanel(null, result.error, { onRetry: () => loadCache() }),
    );
  };

  // -----------------------------------------------------------------------------------------------
  // Inspect one model
  // -----------------------------------------------------------------------------------------------
  if (reference) {
    headSlot.append(caption(`Everything ${reference} ships, and which of it fits this machine.`));

    const backToSearch = () =>
      button({
        label: "Back to search",
        variant: "quiet",
        onClick: () => ctx.navigate(modelsHash("", { q: query })),
      });

    const loadModel = async () => {
      mainSlot.replaceChildren(
        panel({
          title: reference,
          actions: [backToSearch()],
          children: [
            busyLine(
              "Reading the repository's file listing, then the header of the file ForgeLoop " +
                "would use. This takes longer than a search — it opens a real file over the " +
                "network.",
            ),
          ],
        }),
      );

      const result = await invoke(COMMANDS.MODEL, { reference }, { signal: ctx.signal });
      if (ctx.signal.aborted) return;

      if (isOk(result)) {
        mainSlot.replaceChildren(
          inspectPanel(result.value, { navigate: ctx.navigate, lastQuery: query }),
        );
        return;
      }

      // `_cmd_model` exits non-zero when *no* version fits, even though it printed a complete
      // document with every row in it — so the bridge reports that case as a failure and the table
      // is not reachable from here. The CLI's own sentence ("needs more memory than this machine
      // has") is what `normalizeError` puts in the headline, so the user still learns the answer;
      // they just do not get to see it row by row.
      //
      // The fix is on the bridge side, not here: `inspect_model` should hand back the document on a
      // non-zero exit whenever the CLI managed to print one, so a legitimate "nothing fits" answer
      // arrives as an answer. Rebuilding those rows in this file would be the alternative, and it
      // would be the fifth duplicated decision this project has been bitten by.
      mainSlot.replaceChildren(
        panel({
          title: reference,
          actions: [backToSearch()],
          children: [
            errorNotice(result.error, { onRetry: () => loadModel() }),
            caption(
              "`fleet model` also exits with a failure when it read the repository fine and none " +
                "of the versions fit here. If that is what happened, the sentence above is the " +
                "planner's account of why.",
            ),
          ],
        }),
      );
    };

    await Promise.all([loadModel(), loadCache()]);
    return undefined;
  }

  // -----------------------------------------------------------------------------------------------
  // Browse
  // -----------------------------------------------------------------------------------------------
  const box = searchBox(query, {
    navigate: ctx.navigate,
    // Navigating rather than searching in place: the query belongs in the URL, which is what makes
    // Back work between a set of results and the model somebody opened from it.
    onSearch: (next) => ctx.navigate(modelsHash("", { q: next })),
  });
  headSlot.append(caption("Models this machine can run, and how well."), box);
  // Focused now, before anything is awaited. Doing it after the search resolves would yank the
  // caret out of wherever the user had moved to while they waited, which is the exact behaviour
  // that makes a search box feel hostile.
  box.focusInput();

  if (!query) {
    mainSlot.replaceChildren(
      panel({
        title: "Nothing searched yet",
        children: [
          emptyState({
            title: "Type a model family and press Enter.",
            body:
              "ForgeLoop asks Hugging Face for repositories that publish GGUF files, ranks them by " +
              "how much it trusts the publisher, and guesses from each name whether it would fit " +
              "here. The guess is labelled as one.",
            actions: [
              button({
                label: "See what ForgeLoop recommends instead",
                variant: "quiet",
                title: "The Home screen plans the whole catalog against this machine.",
                onClick: () => ctx.navigate(hashFor("home")),
              }),
            ],
          }),
        ],
      }),
    );
    await loadCache();
    return undefined;
  }

  const loadSearch = async () => {
    mainSlot.replaceChildren(
      panel({
        title: `Results for “${query}”`,
        children: [
          busyLine("Searching the model hub. This reaches Hugging Face and takes a few seconds."),
        ],
      }),
    );

    const result = await invoke(COMMANDS.SEARCH, { query, limit }, { signal: ctx.signal });
    if (ctx.signal.aborted) return;

    const shared = {
      navigate: ctx.navigate,
      canWiden: limit < SEARCH_LIMIT_WIDE,
      // Widening navigates rather than re-searching in place, so the wider result set is what the
      // user goes Back to after opening one of its models.
      onWiden: () => ctx.navigate(modelsHash("", { q: query, limit: SEARCH_LIMIT_WIDE })),
      onRetry: () => loadSearch(),
    };
    mainSlot.replaceChildren(
      isOk(result)
        ? searchPanel(query, result.value, null, shared)
        : searchPanel(query, null, result.error, shared),
    );
  };

  await Promise.all([loadSearch(), loadCache()]);
  return undefined;
}
