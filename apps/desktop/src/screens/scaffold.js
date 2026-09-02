/**
 * scaffold.js — the "not built yet" screen, and the contract every screen module follows.
 *
 * Batch 17 delivers the shell: the six routes are reachable, the sidebar works, and the shared
 * components exist and are demonstrated on `#/styleguide`. The screens themselves are the next
 * pass. Rather than shipping six blank panes — which are indistinguishable from six broken ones —
 * each route renders a scaffold that says what will be there and, more usefully, **which `--json`
 * command feeds it**, so the person building it starts from the contract instead of from a guess.
 *
 * These files are meant to be deleted. A screen replaces its own module wholesale; the only thing
 * that must survive is the export shape:
 *
 *     export function mount(container, ctx) {
 *       // ctx: { params, query, signal, navigate, route }
 *       // return an optional cleanup function
 *     }
 *
 * `ctx.signal` aborts the moment the screen is replaced — pass it straight to `ipc.invoke`, and use
 * it to bail out of anything you started. See router.js for why that is not optional.
 */

import { caption, el, emptyState, panel } from "../lib/components.js";
import { isTauri } from "../lib/ipc.js";

/**
 * Render a placeholder for a screen that has not been built yet.
 *
 * @param {HTMLElement} container
 * @param {{
 *   what: string,          one sentence: what this screen is for, in the TUI's plain voice
 *   reads: string[],       the CLI invocations whose --json this screen renders
 *   shows: string[],       the facts it will put on the page
 * }} spec
 */
export function scaffold(container, { what, reads, shows }) {
  // Filtered rather than passed straight to append(): `ParentNode.append(null)` does not skip the
  // argument, it inserts the four-character string "null". Outside the Tauri window the last child
  // is a real element so the bug is invisible; inside it — the only place that matters — the word
  // would appear at the bottom of every unbuilt screen.
  const children = [
    caption(what),
    panel({
      title: "Not built yet",
      subtitle: "The shell, the palette and the shared components are in place; this pane is next.",
      children: [
        el(
          "div",
          {},
          el("p", { class: "fl-caption", text: "This screen will show:" }),
          el(
            "ul",
            { class: "fl-caption" },
            ...shows.map((line) => el("li", { text: line })),
          ),
        ),
        el(
          "div",
          {},
          el("p", {
            class: "fl-caption",
            text:
              "Every figure on it comes from these commands, which already emit strict JSON. " +
              "Nothing here recomputes what the fleet already decided:",
          }),
          el(
            "ul",
            { class: "fl-caption fl-mono" },
            ...reads.map((line) => el("li", { text: line })),
          ),
        ),
      ],
    }),
    isTauri()
      ? null
      : emptyState({
          compact: true,
          title: "Opened outside the ForgeLoop window.",
          body:
            "The layout and the components render fine here, which is what makes the styleguide " +
            "useful in a plain browser. Nothing can read this machine, though — there is no Rust " +
            "side to ask.",
        }),
  ];
  container.append(...children.filter(Boolean));
}
