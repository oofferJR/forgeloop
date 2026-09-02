/**
 * router.js — a hash router over the app's screens, and nothing else.
 *
 * ## Why a hash router, in a desktop app
 *
 * There is no server here. Tauri serves `src/` over a custom protocol, so a path-based route
 * (`/models`) would be a request for a file that does not exist the moment someone reloads the
 * window — and reload is the first thing anyone does when something looks wrong. The fragment never
 * reaches the loader, so `#/models` survives reload, back, forward and devtools, for free.
 *
 * The URL bar is invisible in a Tauri window, which makes it tempting to skip routing entirely and
 * swap panes with a variable. Two things are lost by doing that, and both of them are felt daily:
 * the platform's Back and Forward stop working (a webview has them, bound to mouse buttons 4 and 5
 * on most Windows mice), and a screen becomes impossible to link to from a log line or a bug
 * report. `#/plan/Qwen%2FQwen3-4B-GGUF` costs nothing and is worth having.
 *
 * ## Why no framework
 *
 * The whole job is: read the fragment, find a route, tear down the old screen, build the new one.
 * That is about a hundred lines, and it is written here in full rather than pulled in, because a
 * framework would arrive with a build step — and the absence of a build step is what makes this
 * frontend inspectable, diffable, and immune to an entire category of toolchain failure. The
 * complexity a router actually has is not in the matching; it is in the three things below, and a
 * framework would not have removed any of them.
 *
 * ## The three things that are genuinely hard, and how they are handled
 *
 * 1. **Teardown.** A screen that subscribed to `forgeloop://log` and is then navigated away from
 *    will keep appending lines to a detached DOM node forever, and its `invoke` will resolve into a
 *    pane nobody is looking at. So every screen is handed an `AbortSignal` that fires the instant
 *    it is replaced, and may return a cleanup function. `ipc.invoke` takes that signal directly.
 *    Teardown is not best-effort here: it happens before the next screen is constructed, in a
 *    `finally`, even when the outgoing screen's cleanup throws.
 * 2. **Async races.** `mount` may be async (it usually is — it asks Rust something). If the user
 *    presses Alt+2 and then Alt+3 quickly, the slower first mount can finish last and paint itself
 *    over the second. A monotonic generation counter makes every mount check, after each await,
 *    whether it is still the current one; a stale mount discards its work instead of drawing it.
 * 3. **Scroll position.** Returning to a screen you scrolled halfway down and being put back at the
 *    top is the web's most-copied mistake. Positions are remembered per route and restored — which
 *    is the opposite of scroll-jacking: the app is not moving the user, it is declining to move
 *    them.
 *
 * ## What this file does NOT do
 *
 * It does not fetch data, own screen state, or know what a model is. It takes a route table and an
 * outlet. The screens are lazily imported ES modules with one required export:
 *
 *     export function mount(container, ctx) { ... return optionalCleanupFn; }
 *     // ctx: { params, query, signal, navigate, route }
 */

/**
 * @typedef {Object} RouteContext
 * @property {Record<string, string>} params  path segments after the screen id (see {@link parseHash})
 * @property {URLSearchParams} query          anything after `?` in the fragment
 * @property {AbortSignal} signal             fires when this screen is replaced
 * @property {(path: string) => void} navigate
 * @property {Route} route
 */

/**
 * @typedef {Object} Route
 * @property {string} id       the first fragment segment, e.g. `"models"`
 * @property {string} title    the screen header, and the window title
 * @property {string} [subtitle]
 * @property {string} [accessKey] digit for the Alt+N shortcut
 * @property {() => Promise<{mount: Function, unmount?: Function}>} load
 */

/**
 * Split a location fragment into `{id, params, query}`.
 *
 * `#/plan/Qwen%2FQwen3-4B-GGUF?profile=speed` becomes
 * `{id: "plan", params: {rest: "Qwen/Qwen3-4B-GGUF"}, query: URLSearchParams}`.
 *
 * `rest` is a single decoded string rather than an array of segments, because the one thing this
 * app puts in a route is a Hugging Face reference — which contains a slash. Splitting on `/` would
 * tear `Qwen/Qwen3-4B-GGUF` in half; taking everything after the screen id and decoding it once
 * keeps it whole. A screen that later needs genuinely structured parameters should use the query
 * string, which has an actual parser.
 *
 * @param {string} hash
 * @returns {{id: string, params: {rest: string}, query: URLSearchParams}}
 */
export function parseHash(hash) {
  const raw = String(hash || "").replace(/^#/, "");
  const [pathPart, queryPart = ""] = raw.split("?");
  const trimmed = pathPart.replace(/^\/+/, "");
  const slash = trimmed.indexOf("/");
  const id = slash === -1 ? trimmed : trimmed.slice(0, slash);
  const rest = slash === -1 ? "" : trimmed.slice(slash + 1);
  let decoded = rest;
  try {
    decoded = decodeURIComponent(rest);
  } catch {
    // A malformed percent-escape is a URL somebody typed or a log line somebody truncated. Keeping
    // the raw text lets the screen show what was asked for; throwing would blank the window.
  }
  return { id, params: { rest: decoded }, query: new URLSearchParams(queryPart) };
}

/** Build a fragment for a screen and an optional reference. The inverse of {@link parseHash}. */
export function hashFor(id, rest = "", query = null) {
  const q = query && [...query.keys()].length ? `?${query.toString()}` : "";
  return rest ? `#/${id}/${encodeURIComponent(rest)}${q}` : `#/${id}${q}`;
}

export class Router {
  /**
   * @param {{
   *   outlet: HTMLElement,
   *   routes: Route[],
   *   fallbackId: string,
   *   nav?: HTMLElement,
   *   scrollContainer?: () => HTMLElement | null,
   *   onChange?: (route: Route) => void,
   * }} opts
   *
   * `nav` is the element containing the sidebar links. The router only sets `aria-current` on
   * `[data-route]` children — it does not build the nav. The sidebar is static markup in
   * index.html, which is deliberate: persistent chrome that exists in the document is chrome that
   * is visible before a single line of JavaScript has run, and cannot be blanked by a screen's bug.
   */
  constructor({ outlet, routes, fallbackId, nav, scrollContainer, onChange }) {
    this.outlet = outlet;
    this.routes = new Map(routes.map((r) => [r.id, r]));
    this.fallbackId = fallbackId;
    this.nav = nav || null;
    this.scrollContainer = scrollContainer || (() => null);
    this.onChange = onChange || (() => {});

    /** Monotonic; every mount captures it and re-checks after each await. See the module note. */
    this.generation = 0;
    /** @type {AbortController|null} */
    this.controller = null;
    /** @type {null | (() => void)} */
    this.cleanup = null;
    /** @type {Map<string, number>} remembered scroll offsets, keyed by route id */
    this.scrollPositions = new Map();
    /** @type {Route|null} */
    this.current = null;

    this._onHashChange = () => this.render();
    this._onKeyDown = (ev) => this.handleShortcut(ev);
  }

  /** Attach listeners and render whatever the current fragment says. */
  start() {
    window.addEventListener("hashchange", this._onHashChange);
    window.addEventListener("keydown", this._onKeyDown);
    if (!window.location.hash) {
      // `replace`, not assign: the empty fragment should not become a history entry the user can go
      // Back to and land on nothing.
      window.location.replace(`${window.location.pathname}${hashFor(this.fallbackId)}`);
    }
    this.render();
    return this;
  }

  stop() {
    window.removeEventListener("hashchange", this._onHashChange);
    window.removeEventListener("keydown", this._onKeyDown);
    this.teardown();
  }

  /** Go to a fragment. A no-op when it is already the current one, so a re-click does not remount. */
  navigate(path) {
    const next = path.startsWith("#") ? path : `#${path}`;
    if (window.location.hash === next) return;
    window.location.hash = next;
  }

  /**
   * Alt+1..9 jumps to the route with that `accessKey`.
   *
   * Alt and not Ctrl: Ctrl+1..9 is tab switching in every browser-shaped thing, and the webview may
   * or may not claim it depending on platform. Alt+digit is unclaimed and is the Windows convention
   * for reaching a named region. Anything typed into a field is left alone — a shortcut that fires
   * while the user is typing a model name is a shortcut that loses their work.
   */
  handleShortcut(ev) {
    if (!ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
    const target = ev.target;
    if (target instanceof HTMLElement) {
      const tag = target.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || target.isContentEditable) return;
    }
    if (!/^[1-9]$/.test(ev.key)) return;
    for (const route of this.routes.values()) {
      if (route.accessKey === ev.key) {
        ev.preventDefault();
        this.navigate(hashFor(route.id));
        return;
      }
    }
  }

  /** Tear down the mounted screen: abort its signal, run its cleanup, empty the outlet. */
  teardown() {
    if (this.controller) this.controller.abort();
    this.controller = null;
    const cleanup = this.cleanup;
    this.cleanup = null;
    if (typeof cleanup === "function") {
      try {
        cleanup();
      } catch (error) {
        // A screen whose cleanup throws must not prevent the next screen from mounting — that
        // failure mode is a window that is stuck on a broken pane, which is strictly worse than a
        // leaked listener. It is logged rather than swallowed silently.
        console.error("[router] screen cleanup threw", error);
      }
    }
    this.outlet.replaceChildren();
  }

  /** Read the fragment and mount the screen it names. */
  async render() {
    const { id, params, query } = parseHash(window.location.hash);
    const route = this.routes.get(id);

    if (!route) {
      // An unknown fragment is nearly always a stale link or a typo, not an attack. Rewriting to
      // the fallback (with `replace`, so Back does not bounce between the two) is the least
      // surprising response, and the fallback screen is the one that explains what the app is.
      window.location.replace(`${window.location.pathname}${hashFor(this.fallbackId)}`);
      return;
    }

    // Remember where the outgoing screen was scrolled to before its DOM goes away.
    if (this.current) {
      const container = this.scrollContainer();
      if (container) this.scrollPositions.set(this.current.id, container.scrollTop);
    }

    const generation = ++this.generation;
    this.teardown();

    // Each screen gets its OWN container, appended to the outlet, rather than being handed the
    // outlet itself. That is not tidiness — it closes a race the generation counter alone cannot.
    //
    // A screen's `mount` is normally async (it asks Rust something) and appends incrementally: a
    // header, then an await, then the data. If the user navigates away during that await, teardown
    // has already emptied the outlet by the time the stale mount resumes — and its remaining
    // appends land on top of whatever screen is now on display. The generation check below catches
    // the stale mount *after* it has finished, which is too late to unpaint it.
    //
    // With a per-mount pane, `teardown`'s `replaceChildren()` detaches the old pane, and the stale
    // screen goes on appending into a node that is no longer in the document: invisible, and
    // collected as soon as it lets go. Appending the pane immediately (rather than after the mount
    // resolves) is what keeps incremental rendering visible — a slow screen should show its header
    // while it waits, not stay blank until it is complete.
    const pane = document.createElement("div");
    pane.className = "fl-pane";
    this.outlet.append(pane);

    this.controller = new AbortController();
    this.current = route;
    this.syncChrome(route);

    /** @type {RouteContext} */
    const ctx = {
      params,
      query,
      signal: this.controller.signal,
      navigate: (p) => this.navigate(p),
      route,
    };

    try {
      const module = await route.load();
      if (generation !== this.generation) return; // a newer navigation won while we were loading
      if (typeof module.mount !== "function") {
        throw new Error(`screen "${route.id}" has no mount() export`);
      }
      const cleanup = await module.mount(pane, ctx);
      if (generation !== this.generation) {
        // We finished last but are no longer current: undo our own work rather than leaving a
        // subscription running behind whatever is on screen now.
        if (typeof cleanup === "function") cleanup();
        return;
      }
      this.cleanup = typeof cleanup === "function" ? cleanup : null;
      this.restoreScroll(route.id);
    } catch (error) {
      if (generation !== this.generation) return;
      console.error(`[router] failed to mount "${route.id}"`, error);
      this.renderMountFailure(route, error);
    }
  }

  /**
   * The last-resort pane, shown when a screen module fails to load or its `mount` throws.
   *
   * Built with `createElement` and no imports so that it works even when the failure was the module
   * graph itself — a fallback that depends on components.js is a fallback that is unavailable in
   * exactly the case it exists for. It is deliberately plain: this is a programming error, not a
   * machine condition, and dressing it up as a normal empty state would hide a bug.
   */
  renderMountFailure(route, error) {
    const box = document.createElement("div");
    box.className = "fl-error";
    box.setAttribute("role", "alert");

    const message = document.createElement("p");
    message.className = "fl-error__message";
    message.textContent = `The "${route.title}" screen could not be opened.`;

    const hint = document.createElement("p");
    hint.className = "fl-error__hint";
    hint.textContent =
      "This is a fault in the app itself rather than something about this machine. " +
      "The other screens still work.";

    const details = document.createElement("details");
    details.className = "fl-error__details";
    const summary = document.createElement("summary");
    summary.textContent = "Technical detail";
    const pre = document.createElement("pre");
    pre.className = "fl-copy__value fl-copy__value--block";
    pre.textContent = String((error && error.stack) || error);
    details.append(summary, pre);

    box.append(message, hint, details);
    this.outlet.replaceChildren(box);
  }

  /**
   * Point the persistent chrome at the current route: nav highlight, window title, header text.
   *
   * Done from the route table rather than by each screen, so a screen cannot forget — and so the
   * header is correct during the async gap between navigating and the screen having any data.
   */
  syncChrome(route) {
    if (this.nav) {
      for (const link of this.nav.querySelectorAll("[data-route]")) {
        const active = link.dataset.route === route.id;
        if (active) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      }
    }
    document.title = `${route.title} — ForgeLoop`;
    const titleEl = document.querySelector("[data-screen-title]");
    if (titleEl) titleEl.textContent = route.title;
    const subtitleEl = document.querySelector("[data-screen-subtitle]");
    if (subtitleEl) subtitleEl.textContent = route.subtitle || "";
    this.onChange(route);
  }

  /**
   * Put the screen back where the user left it.
   *
   * `scrollTop = 0` for a screen never visited, which is not the same as "do nothing" — the
   * container is shared across screens, so without the reset a new screen inherits the previous
   * one's offset and opens halfway down.
   */
  restoreScroll(id) {
    const container = this.scrollContainer();
    if (!container) return;
    container.scrollTop = this.scrollPositions.get(id) || 0;
  }
}
