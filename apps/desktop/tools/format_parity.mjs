/**
 * format_parity.mjs — run `src/lib/format.js` over a batch of cases fed in as JSON on stdin.
 *
 * This exists so that `tests/test_desktop_format_parity.py` can assert, character for character,
 * that the GUI's formatters agree with `forgeloop/fleet/util.py`'s. The Python test generates the
 * cases (from util.py itself, so the expected side is never typed by hand), pipes them here, and
 * diffs the two answer lists. A disagreement is a real defect — it means the window and the
 * terminal would print different numbers for the same bytes — and it fails the normal Python suite
 * rather than waiting to be noticed in a screenshot.
 *
 * Node is used only as a plain ES-module host: no packages, no config, no build. The app itself
 * never runs this; it is test scaffolding, and the Python test skips cleanly when node is absent.
 *
 * Protocol, kept trivial on purpose: stdin is `{"calls": [["fn", arg, ...], ...]}`, stdout is
 * `{"results": ["...", ...]}` in the same order. Anything thrown is reported as
 * `{"error": "..."}` with a non-zero exit, so a syntax error in format.js surfaces as a test
 * failure with a message instead of an empty diff.
 */
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const formatUrl = pathToFileURL(join(here, "..", "src", "lib", "format.js")).href;

async function main() {
  const fmt = await import(formatUrl);
  const raw = readFileSync(0, "utf8");
  const { calls } = JSON.parse(raw);
  const results = calls.map(([name, ...args]) => {
    const fn = fmt[name];
    if (typeof fn !== "function") throw new Error(`format.js exports no function named ${name}`);
    return fn(...args);
  });
  process.stdout.write(JSON.stringify({ results }));
}

main().catch((err) => {
  process.stdout.write(JSON.stringify({ error: String(err && err.stack ? err.stack : err) }));
  process.exitCode = 1;
});
