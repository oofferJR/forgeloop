# The ForgeLoop desktop application

A native window over the ForgeLoop fleet. Not a console, not a web page: an application with a real
title bar that profiles this machine, ranks the models it can actually run, shows the plan before
anything is downloaded, starts the server, and talks to it.

It is the third face on the same machinery. `forgeloop fleet ...` is the command line,
`forgeloop-tui` is the full-screen terminal UI (see [TUI.md](TUI.md)), and this is the one you can
put a shortcut to on a desktop. All three read the same fleet.

---

## What it is — and why it is a view rather than a second implementation

**Every number the window shows comes out of `forgeloop fleet <command> --json`.** The Rust layer
starts that process, parses the document, and hands it to the page. That is the whole architecture,
and it is not a shortcut — it is the design decision this application is built around.

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│  ForgeLoop.exe                                                                            │
│                                                                                           │
│   ┌─────────────────────────────┐         ┌────────────────────────────────────────────┐  │
│   │  WebView2  (the window)     │         │  Rust  (the bridge)                        │  │
│   │                             │ invoke  │                                            │  │
│   │  index.html                 │ ──────► │  commands.rs   one wrapper per CLI call    │  │
│   │  main.js      router        │         │  cli.rs        THE ONLY PLACE THAT SPAWNS  │  │
│   │  screens/*.js six screens   │ ◄────── │  python.rs     finds the interpreter       │  │
│   │  lib/ipc.js   {ok, value}   │  event  │  session.rs    the managed `serve` child   │  │
│   │                             │         │  chat.rs       streams from the gateway    │  │
│   │  no bundler, no framework   │         │  #![forbid(unsafe_code)]                   │  │
│   └─────────────────────────────┘         └──────────────────┬─────────────────────────┘  │
└───────────────────────────────────────────────────────────────┼──────────────────────────┘
                                                                │  spawn, scrubbed env
                                                                ▼
                                       python -m forgeloop.cli fleet <cmd> --json
                                                                │
                                                    stdout: the JSON document
                                                    stderr: everything human
                                                                │
                                                                ▼
                                    ┌───────────────────────────────────────────┐
                                    │  forgeloop/fleet/   — where the thinking  │
                                    │    hardware · memory · placement · rank   │
                                    │    plan · keys · gateway · session        │
                                    └─────────────────────┬─────────────────────┘
                                                          │
                                             llama-server (127.0.0.1)
                                        OpenAI- and Anthropic-compatible
```

The Rust layer does **not** compute a memory footprint, decide a GPU/CPU split, rank a model, or
handle a key. It cannot: those live in `forgeloop/fleet/`, where they are owned, tested, and
documented, and where a change to them changes the window for free.

**Why that is worth a process spawn per screen.** This repository has been bitten four separate
times by duplicated logic drifting from its owner — a palette, an interpreter search order, a
constant, a table — and each time the drift was invisible until a user hit it. A second
implementation in a *second language* would be the worst possible place to start a fifth, because
Rust cannot import Python and no test can compare them without running both. The alternative to
paying an interpreter start is paying a divergence you find out about from a bug report.

So the rule is absolute: **if a screen needs something the CLI cannot say, the fix is a new `--json`
field in `forgeloop/fleet/cli.py`, never a calculation in Rust or JavaScript.** The GUI has no
arithmetic in it. `tests/test_desktop_contract.py` pins every JSON key the screens read, so a rename
in the Python package fails a fast Python test instead of silently blanking a pane.

**Estimated is not measured, and the window must not blur that.** The fleet is scrupulous about the
difference — `scan.measured` says whether memory bandwidth was measured or left `null`; every search
verdict carries `basis: "estimated-from-name"`; every recommendation carries `expected.basis` and a
`caveats` list. The screens render those markers. A GUI that shows a prior as a fact undoes the work
that made the prior honest.

---

## Running it in development

```
cd apps/desktop
npm run dev          # cargo tauri dev --features tauri-app
```

`npm install` is not required and installs nothing. There are **no npm dependencies, no bundler and
no frontend build step** — `src/` is plain HTML, CSS and ES modules that Tauri serves directly.
`package.json` exists so `npm run dev` works the way it does in every other desktop project; the
commands underneath are ordinary `cargo` invocations you can type yourself:

```
cargo tauri dev   --features tauri-app --manifest-path apps/desktop/src-tauri/Cargo.toml
cargo test        --manifest-path apps/desktop/src-tauri/Cargo.toml
cargo clippy      --manifest-path apps/desktop/src-tauri/Cargo.toml --all-targets --features tauri-app
```

`tauri-app` is an **off-by-default Cargo feature**, deliberately. With it off, `cargo test` exercises
the bridge — `cli.rs`, `python.rs`, `session.rs` — with no webview stack, no WebView2 and no
`tauri-build` step. That keeps the Rust tests fast and keeps them runnable on a machine that could
not build a window at all.

> The flip side, and it is a real trap: the binary target declares `required-features`, so **without
> `--features tauri-app` Cargo silently skips it and exits 0**. A build that "succeeds" and produces
> no application is exactly the failure mode described below, which is why the flag is baked into
> `build_desktop_gui.build_command()` rather than left to habit.

Changing a file in `src/` is picked up on reload; changing Rust triggers a recompile.

### The tests that need a real machine

Everything above runs against stubs and finishes in seconds. Two files do not, and they are the ones
that find the bugs a stub cannot have — a `--json` key that was renamed, a command that is spelled
differently on the two sides of the IPC boundary, a process that survives the stop that was supposed
to kill it. Every test in them is `#[ignore]`d, so `cargo test` never runs them by accident:

```
cargo test --features tauri-app --test live_commands -- --ignored --nocapture --test-threads 1
cargo test --test live_session                       -- --ignored --nocapture --test-threads 1
```

`live_commands.rs` drives all seventeen commands — every `#[tauri::command]` in
`generate_handler!` — against the real fleet CLI on the machine it runs on, and one of its tests
starts a real model server, chats with it and stops it. `live_session.rs` covers the supervisor and
the token stream in more depth. **`--test-threads 1` is not optional**: there is one keystore and
one managed session, so two of these at once would each be the other's violation.

They need a model already in the cache (`forgeloop fleet cache`) — nothing here downloads
gigabytes on somebody's behalf — and they hold VRAM for a couple of minutes while they run.

### The icon

One vector source, everything else generated:

```
cd apps/desktop && npm run icons        # python tools/make_icons.py
```

`src-tauri/icons/forgeloop.svg` is the mark — a loop with a break in it, and the verified result
sitting in the break, in the TUI's own Tokyo Night palette. The nineteen PNGs, the `.ico` and the
`.icns` beside it are rasterised from it by `cargo tauri icon` and **must never be edited by hand**.
The generator verifies what it produced (every name present, non-empty, correct pixel dimensions),
because `cargo tauri icon` 2.11.4 panics on malformed input *while exiting 0*.

---

## Building the installer

```
python packaging/build_desktop_gui.py                    # NSIS, the default
python packaging/build_desktop_gui.py --targets nsis,msi # both Windows formats
python packaging/build_desktop_gui.py --check-only       # prerequisites and versions, no build
```

One command. It checks prerequisites **first**, syncs the version, builds, and then verifies the
result. On a cold cargo cache expect around five minutes; warm, well under one.

Measured on the development machine (Windows 10, Rust 1.93.0 MSVC, tauri-cli 2.11.4):

| Artefact | Path (under `apps/desktop/src-tauri/target/release/`) | Size |
|---|---|---|
| Executable | `ForgeLoop.exe` | 10.2 MiB |
| NSIS installer | `bundle/nsis/ForgeLoop_0.1.0_x64-setup.exe` | 2.4 MiB |
| MSI installer | `bundle/msi/ForgeLoop_0.1.0_x64_en-US.msi` | 3.5 MiB |

NSIS is the default target because it needs nothing but the tauri CLI, which fetches its own
`makensis` on first use. MSI additionally needs the WiX 3.14 toolset, which the CLI downloads and
hash-checks on first use — so the first MSI build on a machine needs network, and an offline machine
should build `--targets nsis`. The NSIS installer is configured `installMode: "currentUser"`: it
installs under `%LOCALAPPDATA%` and raises **no UAC prompt**, which is the right default for a
developer tool that runs a CLI out of your own checkout.

### Why the build script does not trust the exit code

This repository has already shipped one installer that "succeeded" while producing a runtime that
could not see the GPU. Nothing in that pipeline lied; every command returned 0. The artefact was
simply not what the build believed it was, and no step ever looked.

A Tauri build has its own version of that, and it is worse than a crash because it looks fine:

* **The window opens blank.** `frontendDist` points at a directory. If that directory is empty or
  misspelled, `tauri-codegen` embeds an empty asset table, the compile succeeds, the installer is
  produced, the app starts, and the user gets a background colour. Exit code 0 throughout.
* **The bundler is skipped** while the previous run's installer sits in `bundle/` — so a script that
  checks "does the file exist" reports yesterday's build as today's.
* **The Windows resources did not compile in**, so the binary has a blank icon and no version block.
  It still links.

So the script verifies properties of the artefact:

| Check | What it proves | What it does not |
|---|---|---|
| **Freshness** — mtime at or after build start | the file came from *this* run | — (this is what makes the rest mean anything) |
| **64-bit PE** — parsed from the COFF header | a real Windows binary for this architecture | nothing about its contents |
| **Frontend embedded** — asset keys `/index.html`, `/main.js`, `/lib/ipc.js`, `/styles/tokens.css` found in the binary | the asset table is populated: **the check against the blank window** | that the JavaScript runs |
| **Version resource** — `ProductName`, `ForgeLoop`, the version, as UTF-16LE | the Windows resource step ran with this version | which field each string landed in |
| **Installer format** — `MZ` for NSIS, the OLE signature for MSI | not a truncated or half-written file | that it installs |
| **Version in the filename** | the version reached the *bundler*, not just the compiler | — |
| **Size floors** | not a stub | — |

Asset *contents* are brotli-compressed inside the binary, so searching it for HTML is pointless; the
asset **keys** are `&'static str` in a perfect-hash map and are stored as plain bytes, which is what
makes the blank-window check possible at all.

Those checks are themselves tested, in `tests/test_desktop_bundle.py`, by feeding
`verify_build()` deliberately broken builds — a binary with the asset keys scrubbed, a stale
installer, an MSI that is secretly a PE, a compile with no bundler run — and requiring it to say no.
A verifier that has only ever been run against a good build is a verifier with no evidence.

### What a green build still does not prove

Stated plainly, because a passing build should not imply more than it checked:

* **That the installer installs.** The script does not run it. Verifying that needs a clean machine.
* **That the installed application finds a Python interpreter.** See below — this is the single most
  likely thing to go wrong on somebody else's computer.
* **That the UI works.** Nothing short of opening the window tests that, and the build machine
  should not be opening windows.

  What *has* been checked by hand, on the development machine, and is worth recording because it is
  more than the build script can claim: the release `ForgeLoop.exe` starts, creates a window titled
  `ForgeLoop`, resolves `.venv\Scripts\python.exe` out of the checkout, and spawns
  `fleet scan` and `fleet recommend` within six seconds of launch — so the interpreter search, the
  bridge, the IPC surface and the CSP all work end to end, because the Home screen could not have
  issued those calls otherwise. Closing the window exits cleanly and leaves no child behind;
  force-killing it leaves no child behind either. What that does **not** cover is every screen, a
  real model start, or a chat turn — all of which need a downloaded model and are what
  `tests/live_session.rs` is for.

### The version cannot drift

The version is written in four files, because four different tools need to read it and none of them
can ask Python:

```
forgeloop/__init__.py                        __version__ = "0.1.0"   ← the source of truth
pyproject.toml                               version = "0.1.0"
apps/desktop/src-tauri/tauri.conf.json       "version": "0.1.0"      ← installer name, version block
apps/desktop/src-tauri/Cargo.toml            version = "0.1.0"
```

`build_desktop_gui.py` **syncs `tauri.conf.json`** to the Python package before building — a
one-line regex substitution, not a JSON round-trip, so a version bump stays a reviewable one-line
diff. It **checks `Cargo.toml` and refuses to write it**: that manifest belongs to the Rust crate,
and a build script that silently edits another owner's file is how a helpful tool becomes one nobody
trusts. A disagreement there is a hard error with the exact edit printed.

`tests/test_desktop_bundle.py` asserts all four agree, so a commit that never runs a build still
fails a fast test.

Two flags turn the correction back into an error, which is what a release pipeline wants:
`--no-sync-version` builds but refuses to write, and `--check-only` writes nothing and builds
nothing — a flag with "check" in its name that edits a tracked file would be a surprise.

---

## The window

Title **ForgeLoop**. Opens at **1120×720**, minimum **820×560**, centred, resizable.

Both numbers are chosen against a constraint rather than picked to look right, and both are pinned
by tests:

* **The default fits the smallest screen this app targets.** 1366×768 is the smallest laptop panel
  still in circulation and its *work area* is smaller — Windows keeps about 40 logical pixels for the
  taskbar, leaving roughly 728. A default taller than that opens centred and clipped at both edges.
  Tauri's `width`/`height` are logical pixels, so this holds at any display scale.
* **The minimum is one the layout survives.** `layout.css` has a narrow-window rule at
  `max-width: 860px` that tightens the sidebar and the content padding. The minimum sits *below* that
  breakpoint, so the rule is actually reachable at the smallest size a user can make the window —
  and the test enforces the relationship, which fails if someone raises the minimum past the
  breakpoint and turns that CSS into dead code. Measured in a browser at the frontend's own
  styleguide, nothing overflows or clips down to about 520px wide; 820 is a comfortable floor rather
  than an edge.

The window paints `#1a1b26` before the page loads, so a cold start does not flash white. That colour
is the TUI's own background, asserted against `forgeloop/tui/theme.py` rather than retyped.

---

## What it needs on a user's machine

| Requirement | Why | If it is missing |
|---|---|---|
| **Windows 10/11 x64** | the only tested target | see the limits below |
| **WebView2 runtime** | Tauri draws the window with it | ships with Windows 11 and with any installed Edge, so it is nearly always present; the build script checks the registry key and prints the download |
| **Python 3.10+ with ForgeLoop** | the app is a view over the CLI — the fleet itself is Python | the app starts and every screen reports the failure; see below |

There is no bundled interpreter. That is a real limitation and a later batch's problem, not a design
claim.

### When Python is missing

`src-tauri/src/python.rs` searches, in order — the same order as `packaging/launcher.py` and
`packaging/ForgeLoop.cmd`, with `tests/test_packaging.py` reading the list back out of all three so
the triplicate cannot drift:

1. `FORGELOOP_PYTHON` if set (an executable, optionally with arguments — `py -3` is legal). When set,
   nothing else is searched and failure is hard: silently using a different interpreter than the one
   you named would be worse.
2. `<root>\.venv\Scripts\python.exe`, then `<root>\venv\Scripts\python.exe`.
3. `py -3`, then `python`, on `PATH`.

Every candidate is **probed by running it**, never located with `where`. On Windows `where python`
succeeds on a machine whose only `python` is the Microsoft Store app-execution alias — a stub that
opens the Store instead of starting anything — and a launcher that trusted that answer would open the
Store on every click.

**The app does not print "python not found".** `PythonError` carries a headline, a paragraph, every
candidate that was tried with what happened to it, and remedies chosen from what the attempts
actually showed: "you have Python 3.9, it is too old" and "you have Python and it cannot see
ForgeLoop" need opposite instructions, and the app knows which one it is looking at.

> **That gap is closed, and it is worth recording what it was.** The interpreter is discovered once
> per process and cached, and `recheck_interpreter` throws that cache away and searches again. For a
> batch **no screen called it** — nor `versions`, the command that carries the whole diagnosis. Both
> were registered, both were in `COMMANDS`, and the test that checks the two lists agree passed the
> entire time, because two unused lists can agree perfectly. So the richest failure report in the
> application was rendered nowhere, and a user who installed Python while the window was open had to
> restart it.
>
> Both now have a caller: the **This app** panel at the top of the Advanced screen, which renders
> `attempts` and `remedies` and carries a "Look for Python again" button.
>
> **What is still missing** is a dedicated setup screen ahead of Home. A machine with no Python
> reaches Home first and sees the interpreter error repeated on each pane, with the panel that
> explains it one click away on Advanced rather than in front of them. That is a real rough edge.

An installed build in `%LOCALAPPDATA%` has no ForgeLoop checkout above it and needs `FORGELOOP_ROOT`
pointed at one. The failure screen says so.

---

## Security posture

**A locked Content Security Policy.**

```
default-src 'none';
script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self';
connect-src ipc: http://ipc.localhost;
base-uri 'none'; form-action 'none'; object-src 'none';
media-src 'none'; worker-src 'none'; frame-src 'none'; frame-ancestors 'none'
```

`default-src 'none'` and then only what is used. No `'unsafe-eval'`, no `'unsafe-inline'`.

Asserted in three places, each stronger than the last. `tests/test_desktop_bundle.py` checks the
policy in `tauri.conf.json`. `tests/test_desktop_shell.py` checks that the `<meta>` copy in
`index.html` — which exists for opening the frontend in a plain browser during design work — is not
*looser* than it, directive by directive, because a page that works in the browser and fails in the
window is the wrong way round to find that out. And the strings `unsafe-eval` and `unsafe-inline`
were grepped for in the **built `ForgeLoop.exe`** and are not in it: Tauri's `set_csp` only ever
adds nonces and hashes for inline content the frontend does not have, so what ships is the policy
above and nothing widened on the way through.

**No remote content of any kind.** No CDN, no web font, no analytics, no image host. Everything the
window renders is compiled into the executable. `connect-src` names the Tauri IPC endpoint and
nothing else, so the page cannot open a socket anywhere — the only way out of the window is a
`#[tauri::command]`.

**The binary cannot make an HTTPS request at all.** `reqwest` is built with
`default-features = false`, dropping every TLS backend, so the process is physically incapable of
reaching an `https://` URL. Everything it talks to is the fleet gateway on `127.0.0.1` over
plaintext. A chat client that holds an API key and *could* reach the open internet is one that could
exfiltrate it; one that cannot resolve the scheme cannot, whatever a model or a malformed base URL
asks for.

**A minimal capability set.** `capabilities/main.json` grants `core:event:allow-listen` and
`core:event:allow-unlisten`. That is the entire list. `core:default` is deliberately unused — it
bundles nine permission sets (app, event, image, menu, path, resources, tray, webview, window) and
adopting it because a scaffold generated it would hand the page reach over the window tree, the menu
bar, the tray and the asset protocol that no screen asks for.

**Keys never reach the frontend.** `fleet connect` output never carries a key. `key list` returns
metadata only — the keystore holds hashes. `key new` is the one document anywhere that carries a
key, and its Rust type redacts it in `Debug`, mirroring what
`forgeloop.fleet.cli.Endpoint.__repr__` does on the Python side; a derived `Debug` is exactly how a
credential ends up in a log line and a test diff. No wrapper ever puts a key on a command line, and
`reject_credentials` refuses any argument shaped like one.

**And every error path is masked**, which is the half that was missing. `CliError::NotJson` exists
to quote raw stdout back at the window when a document will not parse, and for `key new` that text
*is* the key; the Run screen then wrote a `Debug` of the whole error into an `ErrorPayload` detail,
which is rendered into a copy field. `reject_credentials` had the same shape of problem in miniature
— it reported "that argument looks like an API key" while quoting the argument. `src-tauri/src/redact.rs`
now masks key-shaped text out of every `CliError` string, every `ErrorPayload`, and the rendered
command line, mirroring `forgeloop.fleet.keys.redact_keys`; `tests/test_desktop_shell.py` compares
the two patterns. The parsed *success* document is deliberately not masked — reading the key out of
it is how the creation dialog works, and that dialog is the one place a plaintext key belongs.

**The environment is scrubbed** before every CLI spawn: `env_clear()`, then an allowlist — what the
OS and Python need, plus `FORGELOOP_*` and `HF_*` names that do not contain `KEY`, `TOKEN`, `SECRET`,
`PASSWORD` or `CREDENTIAL`. *The cost, stated:* `HF_TOKEN` is dropped, so a gated repository looks
gated to the GUI even for a user who can access it. Use the CLI for that model.

**The child process dies with the window.** `fleet serve` starts `llama-server`, which can hold many
gigabytes of model resident. On Windows the child is placed in a **job object** with
kill-on-job-close, so the whole tree dies even if the app is killed from Task Manager or crashes —
the one Windows mechanism that survives a parent that never got to run cleanup. **Measured**: the
release build was force-killed with `taskkill /F` (no `/T`) while holding a guarded child that had
itself spawned two grandchildren, and all four processes were gone within three seconds.

That measurement is the reason to be careful about the *graceful* path, because for a batch there
was not one. `ModelSupervisor::shutdown_blocking` was reachable only through `Drop`, and Tauri's
event loop (`tao::EventLoop::run -> !`) exits the process from inside the platform loop, so managed
state is never dropped and `Drop` never ran. The job object hid that completely on Windows. It is
now called from `RunEvent::ExitRequested` in `main.rs`, which matters most off Windows: there is no
job object there, so `guard::stop`'s `SIGINT` to the process group — which gives the CLI a
`KeyboardInterrupt` and lets its `finally: session.stop()` run — is the only thing that would stop a
model server on quit, and until this batch nothing invoked it. Still type-checked and untested on
Unix.

The bridge's own subprocesses go into a second, process-wide job object (`adopt_into_bridge_job` in
`cli.rs`). Those are `fleet scan`, `fleet recommend`, `fleet search` — bounded and GPU-free, and
they were measurably orphaned by a force-quit before that was added: two `python.exe` children
outlived the app and ran for about a minute. Long-running commands are refused outright by the
bridge (`serve`, `install`, `optimize`, `bench`, `setup`): `run_json` kills its direct child on
timeout, and killing `python` after it started `llama-server` would strand a multi-gigabyte process
with nothing holding its handle.

`#![forbid(unsafe_code)]` in both the binary and the library, with nothing exempted.

---

## Honest limits

* **Windows is the only tested target.** macOS and Linux *should* build — the crate has no
  Windows-only code outside `cfg` blocks and `python.rs` carries POSIX candidates — but nobody has
  run it on either. The Unix signal path type-checks under
  `cargo check --target x86_64-unknown-linux-gnu` and nothing more than that is claimed. That is a
  statement about what has been verified, not a prediction about what will happen.
* **The app is a front end to a local CLI. Anything the CLI cannot do, the app cannot either.** This
  is the direct cost of the architecture and it is worth naming: `cache_remove` has no button
  because `forgeloop fleet cache` reports and does not delete. The fix is a `--remove` flag in
  `forgeloop/fleet/cli.py`, where deletion policy belongs — not three lines of Rust.
* **Every screen pays an interpreter start.** Measured warm on the development machine,
  `forgeloop fleet key list` — the cheapest command in the whole surface — took **30.6 seconds**.
  The timeouts are sized for that (90–180 s), which looks absurd for work that is a file read and is
  not: a timeout picked by thinking about what the command *does* fires on a machine that is working
  correctly. Screens are built to show progress and stay responsive rather than to feel instant.
* **No bundled Python.** See above.
* **Nothing is code-signed.** SmartScreen will warn on first run of the installer. Signing is the
  actual fix and needs a certificate this repository does not have — the same caveat
  `packaging/README.md` records for `forgeloop.exe`.
* **No auto-update.** There is no update endpoint and no signing key, so there is nothing to trust
  an update from.
* **Not exercised in CI.** Building it needs a Rust toolchain and a WebView2 runtime. What protects
  it instead is Python-side: `tests/test_desktop_contract.py` pins the `--json` keys the screens
  read, `tests/test_desktop_bundle.py` pins the bundle config and tests the build verifier,
  `tests/test_desktop_shell.py` and `tests/test_desktop_theme.py` cover the frontend's structure and
  palette. A CLI change that would break the app fails the Python suite.

---

## Related

* [`apps/desktop/README.md`](../apps/desktop/README.md) — the code tour: every module, every bridge
  command, the CSP, the capability list, and the four `COMMANDS` names with no command behind them.
* [`docs/LOCAL_FLEET.md`](LOCAL_FLEET.md) — the fleet itself, which is what the app is a view of.
* [`docs/LOCAL_API.md`](LOCAL_API.md) — the keyed OpenAI/Anthropic-compatible endpoints the Chat
  screen and the Connect screen talk about.
* [`docs/TUI.md`](TUI.md) — the terminal UI, the same machinery without a window.
* [`packaging/README.md`](../packaging/README.md) — `forgeloop.exe`, the console build, and the
  antivirus/signing caveat that applies here too.
