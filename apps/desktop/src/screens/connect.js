/**
 * connect.js — the screen that turns this machine into a local API other software can use.
 *
 * ## What this screen is
 *
 * Everything else in ForgeLoop is about getting a model running. This is the screen where that
 * stops being ForgeLoop's model and becomes *an endpoint*: a base URL, a key, and the recipes a
 * person pastes into an editor plugin, an agent framework or a terminal. Three things live here and
 * nothing else does — **who can reach the endpoint**, **the keys**, and **the recipes**.
 *
 * ## THIS IS THE SECURITY-CRITICAL SURFACE OF THE APPLICATION, and it is the only one
 *
 * Every other screen in this window renders facts about a machine. This one handles a credential,
 * and it is the only one that ever will. Four rules govern it. They are not stylistic and a change
 * that breaks any of them is a security regression, not a UI regression.
 *
 * 1. **The plaintext is shown exactly once, at creation, and there is no second chance.** This is
 *    not a policy this screen enforces on top of a store that could do otherwise — it is arithmetic.
 *    `forgeloop/fleet/keys.py` persists a SHA-256 digest and its `ApiKey` record is
 *    `@dataclass(frozen=True, slots=True)` specifically so that the plaintext has *nowhere to live*
 *    on it. `fleet key new --json` is the only document in the whole CLI that carries a key, and it
 *    carries it because the caller has nowhere else to get the thing they just created. `key list`
 *    and `key show` cannot print one because there is no path from a hash back to a key. The UI's
 *    job is to say all of that **at the moment it matters** — inside the dialog, next to the value,
 *    before the user closes it — and not in a paragraph they read once a month ago.
 * 2. **The plaintext reaches exactly one function.** {@link showKeyOnce} is handed the minted
 *    record, puts the value in one field, and drops it. It is not stored in module state, not put
 *    in a `title`, not written to a log line, not passed to a formatter, not interpolated into a
 *    recipe, and not kept in a closure that outlives the dialog. Grep this file for `.key` and the
 *    only hit that is a credential is the one line inside that function (the other is a keyboard
 *    event's `ev.key`). The mirror of this rule on the other side of the
 *    bridge is `cli.rs`'s hand-written `Debug for MintedKey`, which renders `<redacted>`: a derived
 *    `Debug` is precisely how a credential ends up in a panic message.
 * 3. **The recipes are rendered, never completed.** Every recipe from `fleet connect --json` says
 *    `PASTE_YOUR_KEY_HERE`, and it stays that way. ForgeLoop *cannot* fill it in — it holds hashes —
 *    and a UI that appeared to fill it in would be inventing a credential. See {@link recipesPanel}.
 * 4. **A failure on the mint path shows no technical detail.** See {@link mintErrorNotice}. This is
 *    the one place in the app where {@link errorNotice}'s disclosure is withheld, and the reason is
 *    specific rather than general.
 *
 * ## The architecture, restated because this screen is where it would be tempting to break it
 *
 * The recipes below are **already correct in the CLI**. `connection_recipes()` in
 * `forgeloop/fleet/cli.py` knows that the OpenAI SDK requires a non-empty `api_key` even against a
 * server that ignores it, that its `base_url` must already end in `/v1`, that the Anthropic SDK's
 * `base_url` is the *root* because it appends `/v1/messages` itself, that the two shapes want
 * different auth headers, and that setting both `OPENAI_BASE_URL` and the older `OPENAI_API_BASE`
 * is why that recipe works in more places than either alone. Every one of those was learned the
 * hard way. This screen renders `recipe.body` verbatim into a copy field and does not compose a
 * single character of it — a second generator here would be a second thing to be wrong, and it
 * would be wrong silently, in a window, months after the CLI was fixed.
 *
 * @see apps/desktop/README.md for the command table
 * @see tests/test_desktop_contract.py for `GUI_JSON_KEYS["connect"]` / `["key_list"]` / `["key_new"]`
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
  grid,
  labelledValue,
  panel,
  row,
} from "../lib/components.js";
import { COMMANDS, invoke, isOk, isTauri } from "../lib/ipc.js";
import { timestamp } from "../lib/format.js";
import { hashFor } from "../lib/router.js";

// =================================================================================================
// Exposure — who can reach this endpoint
// =================================================================================================

/**
 * Hosts that mean "this machine and nothing else".
 *
 * **This list picks a colour and nothing else.** The authoritative statement about exposure is
 * `endpoint.exposure`, which is `Gateway.exposure_notice()` from
 * `forgeloop/fleet/gateway/server.py` — the same sentence the terminal prints — and it is rendered
 * verbatim below whatever this decides. What the classification is for is the difference between a
 * neutral panel and a loud one, because a user whose endpoint is on the LAN should not have to read
 * a paragraph to discover it.
 *
 * The fleet has the real predicate (`is_loopback_host`), and this is a four-entry restatement of
 * it, so it is deliberately biased: **anything not on this list is treated as routable**, which
 * means an unfamiliar host gets the loud panel and the wrong guess costs a warning nobody needed
 * rather than a warning somebody needed and did not get. The fix that removes this entirely is one
 * field — a `loopback` boolean beside `exposure` in `connect --json`'s endpoint block — and it
 * belongs in `forgeloop/fleet/cli.py` next to the sentence it would accompany.
 */
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "::1", "localhost", "0:0:0:0:0:0:0:1"]);

/** @param {string|null|undefined} host */
function isLoopback(host) {
  return LOOPBACK_HOSTS.has(String(host ?? "").trim().toLowerCase());
}

/**
 * A small status pill built from the shared pill classes.
 *
 * Not `components.fitPill()`: that one owns the *fit-verdict* vocabulary (`fits_on_gpu`, `too_big`)
 * and its table is a mapping of those specific CLI tokens. Key status and endpoint reachability are
 * different vocabularies, and teaching that component a second unrelated token set would make it
 * answer to two owners. This adds no CSS — it composes the classes `fitPill` already uses.
 *
 * **`screens/advanced.js` has the identical helper, and that is a duplication with a date on it.**
 * A generic `pill({text, tone, title})` belongs in `lib/components.js` beside `fitPill`; it is not
 * there because this batch's screen work does not own that file. Two copies is the point at which
 * it should move, not the point at which to add a third.
 *
 * @param {string} text
 * @param {"ok"|"warn"|"bad"|"muted"} tone
 * @param {string} [title]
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
 * The endpoint block: the two base URLs, who can reach them, and whether anything is answering.
 *
 * `reachable: false` is **not an error**. `fleet connect` reads the record `serve` left behind and
 * then probes the port; a recorded endpoint whose server has since stopped is still a successful
 * call, and the recipes are still correct — they will simply be correct about an address that is
 * currently refusing connections. The CLI made that decision (see `cli.rs`'s `connect` wrapper) and
 * this renders it as a note rather than promoting it into a failure.
 *
 * @param {object} document_ the parsed `fleet connect --json` payload (trailing underscore because
 *        `document` is the global this file writes into)
 * @param {(path: string) => void} navigate
 */
function endpointPanel(document_, navigate) {
  const endpoint = document_ && document_.endpoint;

  if (!endpoint) {
    return panel({
      title: "The endpoint",
      children: [
        emptyState({
          title: "Nothing has been served from this machine yet.",
          body:
            "There is no endpoint record to point anything at. Start a model on the Run screen and " +
            "this fills in — the base URLs, who can reach them, and the recipes for each kind of " +
            "client.",
          actions: [
            button({
              label: "Go to Run",
              variant: "primary",
              onClick: () => navigate(hashFor("run")),
            }),
          ],
        }),
      ],
    });
  }

  const loopback = isLoopback(endpoint.host);
  const reachable = document_.reachable === true;
  const authRequired = endpoint.auth_required === true;
  const keyIds = Array.isArray(endpoint.key_ids) ? endpoint.key_ids : [];

  // The CLI's own sentence, verbatim and first. Everything around it is framing.
  //
  // Two renderings for one sentence, because the two states are not equally urgent. Loopback is the
  // normal case and gets an ordinary labelled value — dressing it in the alert box would be the app
  // crying wolf on every screen, which is how people learn to stop reading alert boxes. A routable
  // bind gets the alert box, `role="alert"`, and the tone that goes with it.
  const exposureText = String(
    endpoint.exposure || "the CLI did not say who can reach this — treat it as routable.",
  );
  const exposureLine = loopback
    ? labelledValue({ label: "Who can reach it", value: exposureText, tone: "ok" })
    : el(
        "div",
        { class: "fl-error", role: "alert" },
        el(
          "div",
          { class: "fl-error__head" },
          el("span", { class: "fl-error__mark", "aria-hidden": "true", text: "!" }),
          el(
            "div",
            { class: "fl-error__text" },
            el("p", { class: "fl-error__message", text: "This endpoint is not loopback-only" }),
            el("p", { class: "fl-error__hint", text: exposureText }),
          ),
        ),
      );

  const children = [
    exposureLine,

    grid(
      labelledValue({ label: "Model id to send", value: endpoint.model, mono: true }),
      labelledValue({
        label: "Listening on",
        value: `${endpoint.host ?? "?"}:${endpoint.port ?? "?"}`,
        mono: true,
      }),
      labelledValue({
        label: "Authentication",
        value: authRequired ? "an API key is required" : "NO key is required",
        tone: authRequired ? "ok" : "bad",
        hint: authRequired
          ? undefined
          : "every process on this machine can use the model without presenting anything.",
      }),
      // The CLI calls these "active key ids". That is exactly right while something is answering,
      // and it needs a caveat when nothing is: `fleet connect` reads the note `serve` left behind
      // on disk, and that note was written when the server started. If a key has been revoked
      // since — possibly in the table below, on this very screen — the record still names it. The
      // GUI does not reconcile the two lists, because deciding which ids still authenticate is the
      // keystore's job and it answers that question on every request; it says which list is which
      // and points at the one that is live.
      labelledValue({
        label: reachable ? "Key ids this endpoint accepts" : "Key ids the record names",
        value: keyIds.length ? keyIds.join(", ") : "none",
        mono: true,
        hint: reachable
          ? "public ids. An id authenticates nothing and is safe to read aloud."
          : "from the note the last server wrote, so it can name a key you have revoked since. " +
            "The table below is the keystore as it is now.",
      }),
    ),

    row(
      pill(
        reachable ? "answering" : "not answering",
        reachable ? "ok" : "warn",
        reachable
          ? "ForgeLoop probed this port and something replied."
          : "ForgeLoop probed this port and nothing replied.",
      ),
      el("span", {
        class: "fl-muted",
        text: reachable
          ? "Probed just now."
          : "The record is here but the server that wrote it has stopped. The recipes below are " +
            "still correct; they point at an address that will refuse a connection until something " +
            "is serving again.",
      }),
    ),

    copyField({
      label: "OpenAI-shaped base URL",
      value: String(endpoint.openai_base_url || ""),
      hint: "already ends in /v1 — the OpenAI SDK appends /chat/completions to it.",
    }),
    copyField({
      label: "Anthropic-shaped base URL",
      value: String(endpoint.anthropic_base_url || ""),
      hint: "the ROOT, not /v1 — the Anthropic SDK appends /v1/messages itself.",
    }),

    // Stated on every endpoint, loopback or not, because "it is only on my machine" is exactly the
    // belief a user carries into the day they change it in a terminal and forget.
    caption(
      loopback
        ? "This window can only start loopback endpoints. Publishing one to your network is " +
          "`forgeloop fleet serve --lan --api-key` in a terminal, which prints exactly what is " +
          "being published — the address, who can route to it, that the connection is plain HTTP " +
          "with no encryption, and that the key and every prompt cross the network in the clear — " +
          "and then asks before it binds. That disclosure and that question are the reason the " +
          "option is not a checkbox here: a warning worth giving is worth giving in the place that " +
          "owns the decision, once."
        : "This endpoint is NOT on loopback, so it was started from a terminal with --lan. " +
          "Everything that can route to that address can use this model, the connection is plain " +
          "HTTP, and the key travels unencrypted. Revoke the key below when you are done with it.",
    ),
  ];

  return panel({
    title: "The endpoint",
    subtitle: "What to point another program at, and who else can reach it.",
    children,
  });
}

// =================================================================================================
// Recipes
// =================================================================================================

/**
 * The connection recipes, rendered and not regenerated.
 *
 * One `copyField` per recipe, in the CLI's own order, with the CLI's own title, body and note. The
 * order is not sorted or filtered here: `connection_recipes()` puts the environment-variable forms
 * first because they are what works for software ForgeLoop has never heard of, and re-ordering them
 * would be this screen having an opinion about something it did not compute.
 *
 * **`PASTE_YOUR_KEY_HERE` stays.** It is in the body because the endpoint record holds no key and
 * the keystore holds only hashes, so there is nothing anywhere in this process to substitute. The
 * caption says that in words, because a placeholder that looks like an oversight invites somebody
 * to "fix" it.
 */
function recipesPanel(document_) {
  const recipes = Array.isArray(document_ && document_.recipes) ? document_.recipes : [];
  if (!recipes.length) {
    return panel({
      title: "Recipes",
      children: [
        emptyState({
          title: "No recipes.",
          body:
            "`fleet connect --json` returned none, which happens when there is no endpoint record " +
            "to write them against.",
          compact: true,
        }),
      ],
    });
  }

  return panel({
    title: "Recipes",
    subtitle: "Copy one of these into whatever you want to point at this machine.",
    children: [
      caption(
        "Every one of these says PASTE_YOUR_KEY_HERE and ForgeLoop cannot fill it in: it stores a " +
          "hash of each key and not the key, so there is nothing here to substitute. Make a key " +
          "below, copy it once, and paste it in yourself.",
      ),
      ...recipes.map((recipe) =>
        copyField({
          label: String(recipe.title || recipe.tool || "recipe"),
          value: String(recipe.body || ""),
          multiline: true,
          hint: recipe.note ? String(recipe.note) : undefined,
        }),
      ),
    ],
  });
}

// =================================================================================================
// Keys — the part that handles a credential
// =================================================================================================

/**
 * A key record's status, in the CLI's own three words.
 *
 * `active` / `revoked <date>` / `expired <date>` is `_key_status()` in `forgeloop/fleet/cli.py`, and
 * the first two come straight off fields the document carries (`revoked`, `revoked_at`).
 *
 * **`expired` is the one thing here that is computed rather than read, and that is a gap worth
 * naming.** The CLI decides expiry with `ApiKey.is_expired()` and then does not emit the answer —
 * `key list --json` carries `expires_at` and no verdict — so a screen that wants to show the same
 * status column the terminal shows has to compare that timestamp to now. The comparison is done
 * here in the *fail-closed* direction that `keys.py` documents for its own parser: **an
 * `expires_at` that will not parse counts as expired, not as "no expiry"**, because the endpoint
 * will refuse that key on the next request either way and a UI that called it active would be
 * sending the user to look for a network problem.
 *
 * This is display only. The endpoint decides on the next request, from the file, every time; nothing
 * on this screen authenticates anything. The field that would delete this function's second half is
 * an `expired` (or `usable`) boolean in `keys[]`, and it belongs in `forgeloop/fleet/cli.py`.
 *
 * @param {object} record one element of `key list --json`'s `keys`
 * @returns {{word: string, tone: "ok"|"warn"|"muted", title: string}}
 */
function keyStatus(record) {
  if (record.revoked === true || record.revoked_at) {
    const when = String(record.revoked_at || "").slice(0, 10);
    return {
      word: when ? `revoked ${when}` : "revoked",
      tone: "muted",
      title: "Revoked. Rejected on the next request — verification re-reads the keystore every time.",
    };
  }
  if (record.expires_at) {
    const at = Date.parse(String(record.expires_at));
    const expired = Number.isNaN(at) || at <= Date.now();
    if (expired) {
      return {
        word: `expired ${String(record.expires_at).slice(0, 10)}`,
        tone: "muted",
        title: Number.isNaN(at)
          ? "The expiry timestamp could not be read, which counts as expired — the same direction " +
            "the keystore's own parser takes."
          : "Past its expiry. The endpoint refuses it.",
      };
    }
    return {
      word: "active",
      tone: "ok",
      title: `Works now; stops working ${timestamp(record.expires_at)}.`,
    };
  }
  return { word: "active", tone: "ok", title: "Works now and does not expire." };
}

/**
 * Show a freshly minted key. **The only function in this application that sees a plaintext key.**
 *
 * Purpose-built rather than reusing {@link confirmDialog}, for two reasons that are about this
 * value and not about layout:
 *
 * - **It is not a question.** `confirmDialog` resolves true or false, and both of its buttons would
 *   do the same thing here, because the key has already been minted and closing the dialog is the
 *   only remaining action. Two buttons with one meaning is a dialog that teaches people to click
 *   without reading, on the one dialog in this app where reading matters.
 * - **The value has to be dropped on the way out.** A generic dialog is handed a node and cannot
 *   promise anything about what is inside it. This one clears the field's value in its `close`
 *   handler before removing the element, so the plaintext is not left sitting in a detached node
 *   that is still reachable from a listener, a devtools reference, or an accidental re-append.
 *
 * It uses the same platform machinery for the same reasons `components.confirmDialog` does:
 * `<dialog>` + `showModal()` gives a real focus trap, Escape to dismiss, and a page that is inert
 * behind it — none of which is decoration when the content is a credential.
 *
 * **The honest limit, stated precisely.** Clearing the input drops the reference that is *readable*
 * — nothing can render, copy or serialise the value out of the DOM once it is gone. It does not
 * scrub memory and does not claim to: JavaScript strings are immutable, the garbage collector
 * decides when the bytes go, and `components.copyField()`'s own click handler holds the string in a
 * closure for as long as that detached node is reachable (its 1.4-second "Copied" reset timer keeps
 * it alive a moment longer than the dialog). None of that is addressable from a view layer, and
 * pretending otherwise would be worse than saying so. What *is* addressable is every path a bug
 * could take to put the value back on a screen after the dialog closed, and those are closed here.
 *
 * @param {{key_id: string, name: string, key: string, created_at: string,
 *          expires_at: string|null, warning: string}} minted the `MintedKey` from the bridge
 * @returns {Promise<void>} resolves when the dialog has closed
 */
function showKeyOnce(minted) {
  return new Promise((resolve) => {
    const dialog = el("dialog", { class: "fl-dialog" });

    // The one read of the plaintext in this file. It goes into a field and nowhere else: not into a
    // `title`, not into a `console`, not into a variable that outlives this scope.
    const field = copyField({
      label: "Your new key",
      value: minted.key,
      secret: true,
      hint: "Copy it now and paste it into whatever is going to use it.",
    });
    const input = field.querySelector(".fl-copy__value");

    const done = button({
      label: "I have saved it — close",
      variant: "primary",
      onClick: () => dialog.close(),
    });

    dialog.append(
      el(
        "form",
        { method: "dialog", class: "fl-dialog__form" },
        el("h2", { class: "fl-dialog__title", text: "This is the only time this key can be read" }),
        // The CLI's own sentence about the once-ness, verbatim. It is on the contract
        // (`GUI_JSON_KEYS["key_new"]`) precisely so the warning in the window is the warning the
        // CLI wrote, rather than a paraphrase that could soften over time.
        el("p", { class: "fl-dialog__body", text: String(minted.warning || "") }),
        field,
        el("p", {
          class: "fl-caption",
          text:
            "ForgeLoop stores a SHA-256 hash of this key and not the key. That is arithmetic, not " +
            "a setting: there is no path from the hash back to the value above, so no command and " +
            "no screen can show it again. If you lose it, revoke it and make another.",
        }),
        el(
          "div",
          { class: "fl-grid" },
          labelledValue({ label: "Key id", value: minted.key_id, mono: true }),
          labelledValue({ label: "Name", value: minted.name || "(unnamed)" }),
          labelledValue({ label: "Created", value: timestamp(minted.created_at) }),
          labelledValue({
            label: "Expires",
            value: minted.expires_at ? timestamp(minted.expires_at) : "never",
          }),
        ),
        el("div", { class: "fl-dialog__actions" }, done),
      ),
    );

    // `close` fires for every route out — the button, Escape, the backdrop — which is what makes
    // "the value is dropped" unconditional rather than a property of one code path.
    dialog.addEventListener("close", () => {
      if (input) input.value = "";
      dialog.remove();
      resolve();
    });
    dialog.addEventListener("click", (ev) => {
      if (ev.target === dialog) dialog.close();
    });

    document.body.append(dialog);
    dialog.showModal();
    // Focus the copy button, not the field: the next thing this user wants to do is copy, and a
    // focused readonly input with a selection is one Ctrl+A away from looking like a text box they
    // are supposed to type in.
    const copyButton = field.querySelector(".fl-copy__btn");
    if (copyButton) copyButton.focus();
    else done.focus();
  });
}

/**
 * Render a failure of `key new` — **without its technical detail.**
 *
 * This is the only place in the application that withholds {@link errorNotice}'s disclosure, and the
 * reason is narrow enough to state exactly. `CliError::NotJson` carries `stdout_head`, which is the
 * beginning of whatever the command actually printed. That field exists to catch the case where
 * something wrote to stdout that should not have, and for every other command it is the most useful
 * thing on the screen. For *this* command it is the only text in the process that could contain a
 * plaintext key: `fleet key new --json` is the one document in ForgeLoop that carries one, and a
 * malformed one is exactly the case where the bridge falls back to dumping raw stdout.
 *
 * So the headline and the hint are shown — both are written for a person and neither quotes the
 * command's output — and the raw text is dropped rather than rendered behind a disclosure that ends
 * up in a screenshot in a bug report. The user is told that it was withheld and why, so this reads
 * as a decision rather than as a missing feature.
 *
 * **The Rust-side fix this note used to ask for now exists, and this stays anyway.**
 * `src-tauri/src/redact.rs` masks key-shaped text out of every `CliError` string and every
 * `ErrorPayload`, mirroring `forgeloop.fleet.keys.redact_keys` (policed by
 * `tests/test_desktop_shell.py`). That was the necessary half: this screen was never the only
 * caller — `ModelSupervisor::start` mints the session's key too, and the Run screen renders *its*
 * failure detail into a copy field with no idea a credential could be in it. One withheld
 * disclosure in one component could not protect the other caller, which is exactly why the masking
 * had to move below both.
 *
 * What is kept here is the second layer, for the case the first cannot cover: a masker matches a
 * *shape*, and it cannot recognise a key that has been truncated, re-encoded or split by a console
 * code page — `keys.py` says the same about its own pattern. So for the one command whose output
 * can contain a key, the raw text still does not go on screen. Note that the redaction is *not*
 * done in JavaScript: this file carrying a copy of that pattern would be a leak waiting for the day
 * the pattern changes upstream.
 *
 * @param {import("../lib/ipc.js").IpcError} error
 */
function mintErrorNotice(error) {
  return el(
    "div",
    {},
    errorNotice({
      code: error.code,
      message: error.message,
      hint: error.hint,
      retryable: false,
      // detail deliberately absent — see this function's note.
    }),
    caption(
      "The technical detail for this one step is withheld on purpose. `fleet key new` is the only " +
        "command in ForgeLoop whose output can contain a key, so its raw output is not put on " +
        "screen even when it failed. Run `forgeloop fleet key new --json` in a terminal if you " +
        "need to see what it said.",
    ),
  );
}

/**
 * The keys table plus the two actions that change it.
 *
 * `onChanged` is called after anything that alters the keystore, so the endpoint panel reloads with
 * it. That panel shows `connect --json`'s `key_ids`, and while those come off a record on disk
 * rather than from the live store (see {@link endpointPanel}), re-reading is still the right move:
 * a `serve` running right now rewrites the record, so a reload is the only way the two panes can
 * agree when they can agree at all.
 *
 * @param {object} document_ the parsed `fleet key list --json` payload
 * @param {{signal: AbortSignal, onChanged: () => void, setBusy: (node: Node|null) => void}} ctx
 */
function keysPanelBody(document_, ctx) {
  const keys = Array.isArray(document_ && document_.keys) ? document_.keys : [];

  const table = dataTable({
    columns: [
      { key: "id", label: "id", mono: true },
      { key: "name", label: "name" },
      { key: "created", label: "created", render: (r) => timestamp(r.record.created_at) },
      {
        key: "used",
        label: "last used",
        // `null` here means "never used", which is information the document is carrying. Rendering
        // it as `?` (format.js's unknown) would say "we could not find out", which is a different
        // and wrong statement. `never` is the word the CLI's own listing uses.
        render: (r) => (r.record.last_used_at ? timestamp(r.record.last_used_at) : "never"),
      },
      {
        key: "status",
        label: "status",
        render: (r) => {
          const status = keyStatus(r.record);
          return pill(status.word, status.tone, status.title);
        },
      },
      {
        key: "action",
        label: "",
        render: (r) =>
          r.record.revoked === true || r.record.revoked_at
            ? el("span", { class: "fl-dim", text: "—" })
            : button({
                label: "Revoke",
                variant: "quiet",
                title: `Revoke ${r.record.id}`,
                onClick: () => revoke(r.record, ctx),
              }),
      },
    ],
    rows: keys.map((record) => ({
      id: record.id,
      name: record.name || "(unnamed)",
      record,
    })),
    empty: emptyState({
      title: "No keys issued yet.",
      body:
        "Nothing else can use this machine's endpoint until there is one. Making a key does not " +
        "start or change a server; it only mints a credential that a running one will accept.",
      actions: [button({ label: "New key", variant: "primary", onClick: () => mint(ctx) })],
    }),
  });

  return el(
    "div",
    {},
    table,
    // The CLI's own sentence about why there is no column showing the keys themselves. Rendered
    // verbatim from `note` rather than paraphrased, so the terminal and the window give the same
    // account of the same fact.
    document_ && document_.note ? caption(String(document_.note)) : null,
  );
}

/**
 * Mint a key: ask for a name and an optional expiry, call the bridge, show the value once.
 *
 * The name matters more than it looks. `keys.py`'s usage counters are advisory and exist to answer
 * "which key is my editor using" — which they can only answer if the keys have names. So the field
 * is offered first and the example is a real one.
 *
 * @param {{signal: AbortSignal, onChanged: () => void, setBusy: (node: Node|null) => void}} ctx
 */
async function mint(ctx) {
  const nameInput = el("input", {
    class: "fl-copy__value fl-mono",
    type: "text",
    spellcheck: "false",
    placeholder: "opencode on the laptop",
    "aria-label": "What this key is for",
  });
  const daysInput = el("input", {
    class: "fl-copy__value fl-mono",
    type: "number",
    min: "1",
    step: "1",
    placeholder: "leave empty: never expires",
    "aria-label": "Expires after this many days",
  });

  // A `<form method="dialog">` with no submit button does not implicitly submit while it holds two
  // fields, but relying on that is relying on a corner of the HTML spec to keep a dialog open.
  // Enter is swallowed explicitly instead.
  for (const input of [nameInput, daysInput]) {
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") ev.preventDefault();
    });
  }

  const form = el(
    "div",
    {},
    el(
      "div",
      { class: "fl-copy" },
      el("div", { class: "fl-copy__label", text: "What this key is for" }),
      el("div", { class: "fl-copy__row" }, nameInput),
      el("div", {
        class: "fl-copy__hint",
        text: "Optional, and worth filling in — it is how you tell later which program is using it.",
      }),
    ),
    el(
      "div",
      { class: "fl-copy" },
      el("div", { class: "fl-copy__label", text: "Stop accepting it after (days)" }),
      el("div", { class: "fl-copy__row" }, daysInput),
      el("div", {
        class: "fl-copy__hint",
        text: "Optional. Empty means it does not expire; you can revoke it at any time either way.",
      }),
    ),
  );

  const go = await confirmDialog({
    title: "Create an API key",
    body:
      "The key will be shown once, on the next screen, and never again — ForgeLoop stores only a " +
      "hash of it. Have somewhere to paste it before you continue.",
    confirmLabel: "Create key",
    detail: form,
  });
  if (!go) return;

  const name = nameInput.value.trim();
  const days = Number.parseFloat(daysInput.value);

  ctx.setBusy(busyLine("Minting a key…"));
  const result = await invoke(
    COMMANDS.KEY_NEW,
    {
      // Tauri v2 maps a camelCase argument name onto the Rust parameter's snake_case, so
      // `expiresDays` here reaches `expires_days` in `commands.rs`.
      name: name || null,
      expiresDays: Number.isFinite(days) && days > 0 ? days : null,
    },
    { signal: ctx.signal, timeoutMs: 30000 },
  );
  ctx.setBusy(null);

  if (!isOk(result)) {
    ctx.setBusy(mintErrorNotice(result.error));
    return;
  }

  // The minted record is handed straight to the dialog and is not retained anywhere else. `await`
  // rather than fire-and-forget so the list reloads *after* the user has closed the dialog, which
  // keeps the new row from appearing behind the value they are still copying.
  await showKeyOnce(result.value);
  ctx.onChanged();
}

/**
 * Revoke a key, behind a confirmation that says what breaks.
 *
 * Revocation is consequential in a way that is easy to underestimate: it is not "this key becomes
 * inactive", it is "whatever is currently using this key stops working, now". The confirm names the
 * key and says when it takes effect, and the reason it can promise "the next request" is structural
 * — `KeyStore.verify` re-reads the file on every call, which is the entire reason ForgeLoop runs a
 * gateway in front of llama-server at all (`llama-server --api-key-file` reads its keys once, at
 * startup, so revoking one there means restarting the model).
 *
 * @param {object} record
 * @param {{signal: AbortSignal, onChanged: () => void, setBusy: (node: Node|null) => void}} ctx
 */
async function revoke(record, ctx) {
  const label = record.name ? `"${record.name}" (${record.id})` : record.id;
  const go = await confirmDialog({
    title: `Revoke ${label}?`,
    body:
      "Anything currently using this key stops working on its next request — the endpoint re-reads " +
      "the keystore every time, so this is immediate rather than pending a restart. It cannot be " +
      "undone; a replacement is a new key with a new value.",
    confirmLabel: "Revoke it",
    danger: true,
  });
  if (!go) return;

  ctx.setBusy(busyLine(`Revoking ${record.id}…`));
  const result = await invoke(
    COMMANDS.KEY_REVOKE,
    { keyId: record.id },
    { signal: ctx.signal, timeoutMs: 30000 },
  );
  ctx.setBusy(null);

  if (!isOk(result)) {
    // A revoke failure carries no credential — `key revoke --json` takes and returns an id — so the
    // full error including its detail is shown, unlike the mint path above.
    ctx.setBusy(errorNotice(result.error, { onRetry: () => revoke(record, ctx) }));
    return;
  }
  ctx.onChanged();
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
      "This machine can answer OpenAI-shaped and Anthropic-shaped requests on a local address. " +
        "Everything below comes from `forgeloop fleet connect --json` and `fleet key list --json`, " +
        "rendered as they arrive — the recipes in particular are the CLI's, not this window's.",
    ),
  );

  if (!isTauri()) {
    container.append(
      emptyState({
        title: "Opened outside the ForgeLoop window.",
        body:
          "There is no Rust side to ask, so there is no endpoint to describe and no keystore to " +
          "read. The layout renders; the facts do not.",
      }),
    );
    return;
  }

  // Two panels that reload independently, plus one slot for whatever the last action had to say.
  // Built and appended immediately so the screen has structure while the two calls are in flight —
  // a pane that is blank until everything resolves is indistinguishable from a pane that failed.
  const endpointSlot = el("div", {});
  const keysSlot = el("div", {});
  const recipesSlot = el("div", {});
  const busySlot = el("div", {});
  container.append(endpointSlot, keysSlot, recipesSlot);

  endpointSlot.append(busyLine("Reading the endpoint record…"));
  keysSlot.append(busyLine("Reading the keystore…"));

  /** Replace the transient notice under the keys table. `null` clears it. */
  const setBusy = (node) => {
    busySlot.replaceChildren();
    if (node) busySlot.append(node);
  };

  const loadEndpoint = async () => {
    const result = await invoke(COMMANDS.CONNECT, {}, { signal: ctx.signal, timeoutMs: 30000 });
    if (ctx.signal.aborted) return;
    if (!isOk(result)) {
      endpointSlot.replaceChildren(
        panel({
          title: "The endpoint",
          children: [errorNotice(result.error, { onRetry: loadEndpoint })],
        }),
      );
      // No document, so no recipes — and rendering the last successful set beside a failed read
      // would be showing a base URL we can no longer vouch for.
      recipesSlot.replaceChildren();
      return;
    }
    endpointSlot.replaceChildren(endpointPanel(result.value, ctx.navigate));
    // With no endpoint record there is nothing for a recipe to point at, and the panel above has
    // already said so. A second empty state repeating it is the app filling space.
    recipesSlot.replaceChildren(
      ...(result.value && result.value.endpoint ? [recipesPanel(result.value)] : []),
    );
  };

  const loadKeys = async () => {
    const result = await invoke(COMMANDS.KEYS_LIST, {}, { signal: ctx.signal, timeoutMs: 30000 });
    if (ctx.signal.aborted) return;
    if (!isOk(result)) {
      keysSlot.replaceChildren(
        panel({
          title: "Keys",
          children: [errorNotice(result.error, { onRetry: loadKeys })],
        }),
      );
      return;
    }
    const keyCtx = {
      signal: ctx.signal,
      setBusy,
      // A key change moves both panels: the list obviously, and the endpoint block because
      // `connect --json`'s `key_ids` is the set that authenticates right now.
      onChanged: () => {
        loadKeys();
        loadEndpoint();
      },
    };
    keysSlot.replaceChildren(
      panel({
        title: "Keys",
        subtitle: "Metadata only. The keystore holds hashes, so no screen can show you a key twice.",
        actions: [button({ label: "New key", variant: "primary", onClick: () => mint(keyCtx) })],
        children: [keysPanelBody(result.value, keyCtx), busySlot],
      }),
    );
  };

  // In parallel: they read different files and neither needs the other's answer.
  await Promise.all([loadEndpoint(), loadKeys()]);
}
