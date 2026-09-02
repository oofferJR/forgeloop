/**
 * render_probe.mjs — run the chat screen's markdown renderer over hostile input, on a DOM that
 * cannot produce HTML by accident.
 *
 * ## What this proves, and why the grep test is not enough
 *
 * `tests/test_desktop_shell.py::test_no_innerhtml_assignment_anywhere_in_the_frontend` asserts that
 * the string `innerHTML` does not appear in the frontend. That is a good check and it is a *static*
 * one: it holds until somebody reaches for a sink it does not know about — `insertAdjacentHTML`,
 * `Range.createContextualFragment`, `document.write`, a template literal handed to a helper that
 * parses it. This is the behavioural half. It takes a completion containing
 * `<img src=x onerror=...>`, `<script>`, a `javascript:` href and a `</pre>` inside a code fence,
 * renders it exactly the way `chat.js` does, and reports every element the renderer **created**.
 *
 * The shim below is what makes that a proof rather than an assertion about escaping. It implements
 * only `createElement`, `createElementNS`, `createTextNode` and `createDocumentFragment` — there is
 * no HTML parser anywhere in it, and no property that could invoke one. So an `img` element can
 * come into existence only if the renderer asked for one by name. If the report contains no `img`,
 * no `script` and no attribute whose name starts with `on`, then there was no path from the model's
 * bytes to an element, and there is nothing for a webview to execute.
 *
 * The stakes are the reason this is worth a harness rather than a code review. This page has Tauri
 * IPC in scope: `window.__TAURI__.core.invoke` is reachable from any script that runs here, and the
 * command surface includes `start_model` and `send_chat`. An XSS in this pane is arbitrary local
 * command execution, driven by whatever text a model can be talked into producing.
 *
 * ## Protocol
 *
 * stdin: `{"cases": [{"name": "...", "source": "..."}, ...]}`
 * stdout: `{"results": [{"name", "tags": [...], "attributes": [...], "text": "..."}, ...]}`
 *
 * `tags` is every element the renderer created, in order. `attributes` is every attribute name it
 * set. `text` is the concatenation of every text node, which is where the hostile markup is
 * expected to be found — a renderer that *dropped* the markup instead of showing it would also pass
 * a "no img element" check, and that is a different bug (the user cannot see what the model said).
 *
 * Anything thrown is `{"error": "..."}` with a non-zero exit, so a syntax error in chat.js reads as
 * a syntax error rather than as an empty result set. Same contract as `format_parity.mjs`.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const chatUrl = pathToFileURL(join(here, "..", "src", "screens", "chat.js")).href;

// =================================================================================================
// The DOM, in as few lines as will hold the renderer up
//
// Deliberately minimal. Every method here is one the components under test actually call; nothing
// is added "for completeness", because an unused method is a place a real browser behaviour could
// be assumed. In particular there is NO innerHTML, NO insertAdjacentHTML and NO parser: assigning
// `innerHTML` on one of these nodes sets an ordinary property that nothing ever reads, so a
// renderer that tried it would produce an empty element and fail the test loudly rather than
// quietly appearing to work.
// =================================================================================================

class ShimNode {
  constructor() {
    this.childNodes = [];
  }
  append(...children) {
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      this.childNodes.push(child instanceof ShimNode ? child : new ShimText(String(child)));
    }
  }
  replaceChildren(...children) {
    this.childNodes = [];
    this.append(...children);
  }
}

class ShimText extends ShimNode {
  constructor(data) {
    super();
    this.nodeName = "#text";
    this.data = String(data);
  }
}

class ShimFragment extends ShimNode {
  constructor() {
    super();
    this.nodeName = "#fragment";
  }
}

class ShimElement extends ShimNode {
  constructor(tag) {
    super();
    this.nodeName = String(tag).toLowerCase();
    this.attributes = new Map();
    this.dataset = {};
    this.classList = {
      _set: new Set(),
      add: (...c) => c.forEach((x) => this.classList._set.add(x)),
      remove: (...c) => c.forEach((x) => this.classList._set.delete(x)),
      toggle: (c, on) => (on ? this.classList._set.add(c) : this.classList._set.delete(c)),
    };
    // CSSOM, not the `style` attribute — the app's CSP blocks the attribute and `components.el()`
    // throws on a string, so this has to be the object form to exercise the same branch.
    this.style = { setProperty: (name, value) => this.attributes.set(`style:${name}`, value) };
    this._text = "";
  }
  set textContent(value) {
    this._text = String(value);
    this.childNodes = [new ShimText(value)];
  }
  get textContent() {
    return this._text;
  }
  set className(value) {
    this.attributes.set("class", String(value));
  }
  get className() {
    return this.attributes.get("class") || "";
  }
  setAttribute(name, value) {
    this.attributes.set(String(name), String(value));
  }
  addEventListener() {}
  removeEventListener() {}
  // `components.copyField` swaps the button glyph through this. Returning the first matching
  // descendant by tag is all it needs.
  querySelector(selector) {
    const want = String(selector).replace(/^[.#]/, "");
    const walk = (node) => {
      for (const child of node.childNodes) {
        if (child instanceof ShimElement && child.nodeName === want) return child;
        const found = walk(child);
        if (found) return found;
      }
      return null;
    };
    return walk(this);
  }
  replaceWith() {}
}

const created = [];

globalThis.document = {
  createElement(tag) {
    created.push(String(tag).toLowerCase());
    return new ShimElement(tag);
  },
  createElementNS(_ns, tag) {
    created.push(String(tag).toLowerCase());
    return new ShimElement(tag);
  },
  createTextNode(data) {
    return new ShimText(data);
  },
  createDocumentFragment() {
    return new ShimFragment();
  },
  adoptedStyleSheets: [],
  querySelector: () => null,
};
globalThis.window = globalThis;
globalThis.Node = ShimNode;
// Node 22 defines `navigator` as a getter-only global, so it is left alone; `ipc.js` reads
// `navigator.clipboard` only from inside a click handler, which nothing here fires.
globalThis.setTimeout = () => 0;
globalThis.clearTimeout = () => {};

// =================================================================================================
// Walking the result
// =================================================================================================

function collect(node, out) {
  if (node instanceof ShimText) {
    out.text.push(node.data);
    return out;
  }
  if (node instanceof ShimElement) {
    out.tags.push(node.nodeName);
    for (const name of node.attributes.keys()) out.attributes.push(name);
  }
  for (const child of node.childNodes) collect(child, out);
  return out;
}

async function main() {
  const { renderMarkdown } = await import(chatUrl);
  if (typeof renderMarkdown !== "function") {
    throw new Error("chat.js exports no renderMarkdown");
  }
  const { cases } = JSON.parse(readFileSync(0, "utf8"));
  const results = cases.map(({ name, source }) => {
    created.length = 0;
    const out = collect(renderMarkdown(source), { tags: [], attributes: [], text: [] });
    return {
      name,
      // `tags` is what survived into the tree; `created` is everything the renderer asked the
      // document for, including anything it then dropped. Both are reported, and the test asserts
      // on `created` — an element that was constructed and discarded would still prove a parser
      // ran, which is the thing being ruled out.
      tags: out.tags,
      created: [...created],
      attributes: out.attributes,
      text: out.text.join(""),
    };
  });
  process.stdout.write(JSON.stringify({ results }));
}

main().catch((err) => {
  process.stdout.write(JSON.stringify({ error: String(err && err.stack ? err.stack : err) }));
  process.exitCode = 1;
});
