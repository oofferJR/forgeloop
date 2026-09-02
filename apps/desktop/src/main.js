/**
 * main.js — the entry point: the route table, the router, and the two pieces of chrome that are
 * true on every screen (the server indicator and the status bar).
 *
 * This file is deliberately small and deliberately boring. It owns no data and renders no screen;
 * it wires the shell together and gets out of the way. Everything it knows about a screen is in
 * {@link ROUTES}, which is the one place to look to answer "what screens are there".
 *
 * The screens themselves are lazily imported. Not for load performance — the whole app is a few
 * dozen kilobytes served from disk — but for **fault isolation**: a syntax error in one screen
 * module takes down that screen, where the router shows a failure pane, instead of taking down the
 * window before anything has rendered. On a desktop app that is the difference between "the Models
 * tab is broken" and "ForgeLoop does not start".
 */

import { Router, hashFor } from "./lib/router.js";
import {
  COMMANDS,
  EVENT_KINDS,
  invoke,
  isOk,
  isTauri,
  listenEvents,
  unsubscribeAll,
} from "./lib/ipc.js";

/**
 * The six screens, plus the styleguide.
 *
 * `accessKey` is the digit for Alt+N. The order here is the order in the sidebar and the order of
 * the shortcuts, and the sidebar markup in index.html repeats it — a duplication that is checked
 * at start-up by {@link assertNavMatchesRoutes} rather than trusted, because a sidebar link
 * pointing at a route that does not exist is a dead click with no error anywhere.
 *
 * The order is the order of the work: look at the machine, pick a model, run it, talk to it, point
 * a tool at it. `advanced` is last because it is where the things you should not need live.
 */
export const ROUTES = [
  {
    id: "home",
    title: "Home",
    subtitle: "What this machine is, and what ForgeLoop can do with it",
    accessKey: "1",
    load: () => import("./screens/home.js"),
  },
  {
    id: "models",
    title: "Models",
    subtitle: "Models this machine can run, and how well",
    accessKey: "2",
    load: () => import("./screens/models.js"),
  },
  {
    id: "run",
    title: "Run",
    subtitle: "Start a local endpoint and watch it come up",
    accessKey: "3",
    load: () => import("./screens/run.js"),
  },
  {
    id: "chat",
    title: "Chat",
    subtitle: "Talk to the model that is running here",
    accessKey: "4",
    load: () => import("./screens/chat.js"),
  },
  {
    id: "connect",
    title: "Connect",
    subtitle: "Point your editor or agent at this machine",
    accessKey: "5",
    load: () => import("./screens/connect.js"),
  },
  {
    id: "advanced",
    title: "Advanced",
    subtitle: "Cache, keys, versions, and the things you should not need",
    accessKey: "6",
    load: () => import("./screens/advanced.js"),
  },
  {
    id: "styleguide",
    title: "Styleguide",
    subtitle: "Every shared component, in every state it can be in",
    accessKey: "9",
    load: () => import("./screens/styleguide.js"),
  },
];

/**
 * Fail loudly at start-up if the static sidebar and the route table disagree.
 *
 * The sidebar lives in index.html so that the app's chrome is visible before any JavaScript runs
 * and cannot be blanked by a screen's bug (see router.js). The cost of that is a second list, and
 * the cost of a second list is drift — so it is checked. A missing route behind a link is a dead
 * click with no error; this turns it into a console error at start-up, on the first run after the
 * mistake, with both lists printed.
 */
function assertNavMatchesRoutes(nav) {
  if (!nav) return;
  const inNav = [...nav.querySelectorAll("[data-route]")].map((a) => a.dataset.route);
  const known = new Set(ROUTES.map((r) => r.id));
  const orphans = inNav.filter((id) => !known.has(id));
  if (orphans.length) {
    console.error(
      "[main] sidebar links point at routes that do not exist:",
      orphans,
      "\nknown routes:",
      [...known],
    );
  }
}

/**
 * The server indicator in the title strip and the endpoint line in the status bar.
 *
 * Lives here rather than in a screen because it is the one fact that stays true while you move
 * between screens: whether something is serving on this machine right now. A user who navigates
 * from Run to Connect must not lose sight of it.
 *
 * It renders a `SessionSnapshot` (`src-tauri/src/events.rs`) and reads nothing else. Note in
 * particular that the endpoint URL is shown as the bridge reports it rather than being assembled
 * here from a host and a port — the bridge got it from `serve --json`, and rebuilding it would be
 * a third place that has an opinion about what the base URL is.
 *
 * Outside the Tauri window there is nothing to ask, and the indicator says exactly that rather than
 * showing "nothing running" — which would be a claim about a machine we cannot see.
 */
function serverIndicator() {
  const label = document.querySelector("[data-server-label]");
  const wrap = document.querySelector("[data-server-state]");
  const statusModel = document.querySelector("[data-status-model]");

  // The words for each SessionState. Plain, lowercase, and about what the user can do — the TUI's
  // register. `stopped` and `idle` differ on the Rust side (never started vs died) and the
  // distinction is worth keeping: "stopped on its own" is a thing you would want to look into.
  const WORDS = {
    idle: "nothing running",
    starting: "starting",
    ready: "serving",
    stopping: "stopping",
    stopped: "stopped on its own",
    failed: "failed to start",
  };

  /** @param {{state?: string, phase?: string, endpoint?: object}} snapshot */
  const paint = (snapshot) => {
    const snap = snapshot || {};
    const state = String(snap.state || "idle");
    if (wrap) wrap.dataset.state = state;
    if (label) label.textContent = WORDS[state] || state;

    const endpoint = snap.endpoint || null;
    if (statusModel) {
      statusModel.textContent = endpoint
        ? `${endpoint.model || "a model"} — ${endpoint.openaiBaseUrl || ""}`.trim()
        : "";
    }
  };

  const paintUnknown = (text) => {
    if (wrap) wrap.dataset.state = "unknown";
    if (label) label.textContent = "not connected";
    if (statusModel) statusModel.textContent = text;
  };

  return { paint, paintUnknown };
}

async function boot() {
  const outlet = document.querySelector("[data-outlet]");
  const nav = document.querySelector("[data-nav]");
  const body = document.querySelector("[data-screen-body]");
  assertNavMatchesRoutes(nav);

  const indicator = serverIndicator();
  /** @type {Array<import("./lib/ipc.js").Result<() => void>>} */
  const subscriptions = [];

  if (isTauri()) {
    const status = await invoke(COMMANDS.SESSION_STATUS, {}, { timeoutMs: 4000 });
    // A failure here is not worth a dialog: the honest state is "we do not know", and the Run
    // screen is where a user goes to find out why. A red banner across every screen because one
    // status poll failed would be the app crying wolf — and this particular call can fail simply
    // because the command is not registered on the Rust side yet.
    if (isOk(status)) indicator.paint(status.value);
    else indicator.paintUnknown("");

    // ONE subscription to ONE channel, dispatching on `kind` — the shape the bridge actually has.
    // `status` events carry a whole snapshot, so painting the latest is always correct no matter
    // what was missed; there is nothing here to accumulate and therefore nothing to get wrong.
    subscriptions.push(
      await listenEvents({
        [EVENT_KINDS.STATUS]: (event) => indicator.paint(event.status),
      }),
    );
  } else {
    indicator.paintUnknown("opened outside the ForgeLoop window — nothing to ask");
  }
  window.addEventListener("beforeunload", () => unsubscribeAll(subscriptions));

  const router = new Router({
    outlet,
    routes: ROUTES,
    fallbackId: "home",
    nav,
    scrollContainer: () => body,
  });
  router.start();

  // The sidebar links are real anchors with real `href="#/..."` values, so navigation works with no
  // JavaScript involvement at all — clicks, middle-click, Tab+Enter, and the browser's own Back.
  // Nothing here intercepts them; `hashFor` is exported for screens that need to build a link to a
  // specific model.
  window.ForgeLoop = Object.freeze({ router, ROUTES, hashFor });
}

boot();
