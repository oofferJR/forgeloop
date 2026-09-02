# ForgeLoop — the desktop application

A native window over the ForgeLoop fleet. Not a terminal, not a web page: a real application with a
real title bar that profiles this machine, ranks the models it can actually run, and shows the plan
before anything is downloaded.

**The architecture, in one sentence: this is a VIEW.** Every number on every screen comes out of
`python -m forgeloop.cli fleet <command> --json`. The Rust layer starts that process, parses the
document, and hands it to the page. It does not compute memory footprints, rank models, decide
placement, or touch a key — all of that lives in `forgeloop/fleet/`, where it is owned and tested,
and where a change to it changes the GUI for free. If a screen needs something the CLI cannot say,
the fix is a new `--json` field in `forgeloop/fleet/cli.py`, never a calculation here. This
repository has been bitten four separate times by duplicated logic drifting from its owner; a whole
second language would be the worst possible place to start a fifth.

---

## What is here

```
apps/desktop/
  package.json          four commands and no dependencies — see the "//" note inside it
  README.md             this file
  tools/make_icons.py   draws the app icon; the icons are generated, not committed by hand
  src/                  the frontend: plain HTML, CSS and ES modules, served directly by Tauri
  src-tauri/
    tauri.conf.json     window, CSP, bundle
    capabilities/       what the webview is allowed to do (six lines, and that is the point)
    build.rs            runs tauri-build only for the app build, not for `cargo test`
    src/
      main.rs           the binary: build a Tauri app, register the commands, run, tear down
      commands.rs       the twelve bridge `invoke()` names the screens can call
      cli.rs            THE BRIDGE — the only place that starts a CLI process
      python.rs         finding the interpreter, which is where this app most often fails
      redact.rs         masking key-shaped text on its way to the window
      events.rs         events pushed at the window
      session.rs        the managed `fleet serve` child
      chat.rs           streaming chat against the running gateway
    tests/
      live_commands.rs  every `#[tauri::command]`, against the real fleet on this machine
      live_session.rs   the supervisor and the token stream, against a real model
  tools/
    format_parity.mjs   drives format.js for tests/test_desktop_format_parity.py
    render_probe.mjs    drives the chat renderer over hostile input, for tests/test_desktop_xss.py
```

**`main.rs` calls `build()` and `run()` separately, and that is load-bearing.** `Builder::run` is
`build(context)?.run(|_, _| {})`, and `App::run` hands the thread to `tao::EventLoop::run`, whose
return type is `!` — it exits the process from inside the platform loop. So nothing in `main` is
ever dropped and neither is anything in `app.manage(...)`: `ModelSupervisor`'s `Drop` does not run
in a real session. The teardown therefore hangs off `RunEvent::ExitRequested`, which is the last
point at which the managed state is alive. On Windows the job object in `session::guard` covers for
a missed teardown anyway (see below); off Windows there is no such backstop, so this is the only
thing that would stop a model server on quit.

Both files in `tests/` are `#[ignore]`d and are not part of `cargo test`: they run the real CLI, and
one test in each starts a real model server and holds VRAM for a couple of minutes. Run them
deliberately, and note that `--test-threads 1` is not optional — there is one keystore and one
managed session, and two of these at once would each be the other's violation:

```
cargo test --features tauri-app --test live_commands -- --ignored --nocapture --test-threads 1
cargo test --test live_session  -- --ignored --nocapture --test-threads 1
```

`live_commands.rs` needs the `tauri-app` feature because it calls the `commands::` functions
themselves rather than the `cli::` wrappers under them — the difference between exercising the
bridge and exercising the IPC surface. It is what catches a `--json` key rename, a working-directory
assumption, or a document that changed shape; the fast `cargo test` suite cannot, because it has no
CLI to ask.

## Versions

| Piece | Version | Note |
|---|---|---|
| `tauri` (crate) | **2.11.5** | Tauri v2, not v1 |
| `tauri-build` | 2.6.3 | build-dependency, invoked only under the `tauri-app` feature |
| `tauri-cli` (`cargo tauri`) | 2.11.4 | install with `cargo install tauri-cli --version "^2"` |
| `wry` / WebView2 | 0.55.1 / runtime 151.x | WebView2 ships with Windows 11 and with Edge |
| Rust | 1.93.0 (`x86_64-pc-windows-msvc`) | crate `rust-version` is 1.77 |

## Building and running

```
cd apps/desktop
npm run dev      # cargo tauri dev --features tauri-app
npm run build    # cargo tauri build --features tauri-app  -> an NSIS installer
npm run test     # cargo test --manifest-path src-tauri/Cargo.toml
npm run icons    # regenerate src-tauri/icons from tools/make_icons.py
```

`npm install` is not required and installs nothing: there are no npm dependencies, no bundler and no
frontend build step. `package.json` exists only so `npm run dev` works the way it does in every
other desktop project. The commands are ordinary `cargo` invocations and can be typed directly.

**To produce a release installer, use the build script rather than `npm run build`:**

```
python packaging/build_desktop_gui.py                     # NSIS  (the default)
python packaging/build_desktop_gui.py --targets nsis,msi  # both Windows formats
python packaging/build_desktop_gui.py --check-only        # prerequisites and versions, no build
```

It does three things `cargo tauri build` does not. It checks the toolchain **first**, so a missing
prerequisite is an error in a second rather than after five minutes of compiling. It syncs the
version from `forgeloop/__init__.py` into `tauri.conf.json`, so the installer cannot be labelled
with a stale number. And it **verifies the artefact instead of trusting the exit code** — a Tauri
build can compile cleanly, produce an installer, and ship a window that opens blank, because
`frontendDist` resolved to nothing. See [`docs/DESKTOP.md`](../../docs/DESKTOP.md) for the full list
of what is checked and, just as importantly, what a green build still does not prove.

Measured on the development machine: `ForgeLoop.exe` 10.2 MiB, the NSIS installer 2.4 MiB, the MSI
3.5 MiB, about five minutes on a cold cargo cache.

**`tauri-app` is an off-by-default feature**, and that is deliberate: `cargo test` then exercises
the bridge — `cli.rs`, `python.rs` — with no webview stack, no WebView2 and no `tauri-build` step,
which keeps the tests fast and keeps them runnable on a machine that could not build a window.

**Windows is the target and the development box.** macOS and Linux *should* build: the crate has no
Windows-only code outside `cfg` blocks, and `python.rs` carries POSIX interpreter candidates. Both
are **untested** — nobody has run this on either, and that is a statement about what has been
verified rather than a prediction about what will happen.

## The window

Title **ForgeLoop**, opens at 1120×720, minimum 820×560, centred, resizable. Background is painted
`#1a1b26` — the terminal UI's Tokyo Night background — before the page loads, so a cold start does
not flash white. That colour is asserted against `forgeloop/tui/theme.py` rather than retyped.

Both sizes are chosen against a constraint and pinned by `tests/test_desktop_bundle.py`:

* **The default fits the smallest screen this app targets.** 1366×768 is the smallest laptop panel
  still in circulation, and Windows keeps roughly 40 logical pixels of it for the taskbar — so the
  usable height is about 728. A default taller than that opens centred and clipped at both edges.
  Tauri's `width`/`height` are logical pixels, so this holds at any display scale.
* **The minimum is one the layout survives.** `src/styles/layout.css` has a narrow-window rule at
  `max-width: 860px`; the minimum sits *below* that breakpoint, so the rule is actually reachable at
  the smallest size a user can make the window. The test reads the breakpoint out of the stylesheet
  and enforces the relationship, which fails if someone raises `minWidth` past it and turns that CSS
  into dead code. Measured in a browser against `src/screens/styleguide.js` — which is the catalogue
  of every component — nothing overflows or clips down to about 520px wide, so 820 is a comfortable
  floor rather than an edge.

## The Content Security Policy

```
default-src 'none';
script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self';
connect-src ipc: http://ipc.localhost;
base-uri 'none'; form-action 'none'; object-src 'none';
media-src 'none'; worker-src 'none'; frame-src 'none'; frame-ancestors 'none'
```

`default-src 'none'` and then only what is used. There is **no remote content of any kind** — no
CDN, no web font, no analytics, no image host — and **no `'unsafe-eval'`**. `connect-src` names the
Tauri IPC endpoint and nothing else, so the page cannot open a socket to anywhere; the only way out
of this window is a `#[tauri::command]`, and there are seventeen of those. Tauri injects nonces for
scripts and styles in the HTML it serves, which is why `'self'` is enough without any `'unsafe-inline'`.

## Capabilities — what the webview is allowed to do

`src-tauri/capabilities/main.json`, in full:

| Permission | Why it is here |
|---|---|
| `core:event:allow-listen` | the frontend subscribes to server-state events pushed from Rust |
| `core:event:allow-unlisten` | ...and unsubscribes when a screen unmounts |

That is the whole list. **`core:default` is deliberately not used.** It bundles nine permission sets
— app, event, image, menu, path, resources, tray, webview, window — and adopting it because a
scaffold generated it would hand the page reach over the window tree, the menu bar, the tray and the
asset protocol that no screen asks for. A desktop app that ships the full permission set because it
was easier is a defect, so this file is short enough to read in one glance and each line has a
reason next to it.

Note what the list does *not* have to contain: the seventeen commands the screens call. Tauri v2 gates
*plugin* and *core* commands behind the ACL, not an application's own commands (`tauri-macros`:
"All application commands are allowed if we don't have an application ACL"). The real gate on those
is `generate_handler!` in `main.rs` — adding an eighteenth is a deliberate act with a name.

## Commands the screens can call

Twelve of the seventeen are bridge commands — one CLI call each. Every one is `async`, does its work
on the blocking pool so the window keeps painting, and returns either a `serde_json::Value` (the
CLI's own document, unaltered) or a structured `CliError`. The other five are below.

The names are the frontend's: `src/lib/ipc.js` publishes a frozen `COMMANDS` map and the Rust
functions are spelled to match it character for character. An IPC name is a string in two languages
with no compiler between them, so this table is where the two lists are checked against each other
by eye.

| `COMMANDS.*` | `invoke(...)` | runs | notes |
|---|---|---|---|
| `VERSIONS` | `versions` | *(plus `fleet cache`)* | which interpreter was found, whether the CLI answers, the cache root |
| `RECHECK_INTERPRETER` | `recheck_interpreter` | *(as above)* | throws away the cached interpreter and searches again |
| `SCAN` | `scan_machine` | `fleet scan [--bench]` | without `--bench` the bandwidth fields are `null`, not zero |
| `RECOMMEND` | `recommend_models` | `fleet recommend --top N [--use-case ...] [--make-it-run]` | |
| `SEARCH` | `search_models` | `fleet search <query> --limit N` | every verdict is `basis: estimated-from-name` |
| `MODEL` | `inspect_model` | `fleet model <reference>` | |
| `PLAN` | `plan_model` | `fleet plan <reference> [--version] [--context]` | |
| `CONNECT` | `connect_info` | `fleet connect [--tool]` | never carries a key; `reachable: false` is still a success |
| `CACHE` | `cache_status` | `fleet cache` | |
| `KEYS_LIST` | `keys_list` | `fleet key list` | metadata only — the keystore holds hashes |
| `KEY_NEW` | `key_new` | `fleet key new [--name] [--expires]` | the one document anywhere that carries a key |
| `KEY_REVOKE` | `key_revoke` | `fleet key revoke <id>` | takes the public id, never a key |

Five more commands are registered from `session.rs` and `chat.rs`, which own a long-running process
and a streaming connection rather than a request and a response. `main.rs` builds their shared state
in `setup()` — one `Emitter` for the whole process, because it owns the sequence counter that lets
the UI order a chat token against a server-died event — and puts both in Tauri's managed state.

| `COMMANDS.*` | `invoke(...)` | owns | notes |
|---|---|---|---|
| `START_MODEL` | `start_model` | `session.rs` | returns as soon as the child is spawned; progress arrives as events |
| `STOP_MODEL` | `stop_model` | `session.rs` | takes the whole process tree down, `llama-server` included |
| `SESSION_STATUS` | `session_status` | `session.rs` | a whole snapshot; safe to poll |
| `SEND_CHAT` | `send_chat` | `chat.rs` | returns a stream id; tokens arrive as events |
| `CANCEL_CHAT` | `cancel_chat` | `chat.rs` | by stream id |

These five were `serve_*` / `chat_*` on the frontend first, and that disagreement was recorded here
for a batch rather than resolved. The frontend moved: a name should be spelled the way its owner
spells it, and the owner of a long-running process is the module that holds it.

**The agreement is now a test, not a table.** These seventeen names are one list written twice in
two languages with no compiler between them, and a name that exists on only one side fails at
runtime as `Command <x> not found` the first time somebody clicks the control that calls it.
`tests/test_desktop_shell.py::test_the_ipc_names_agree_with_the_commands_rust_registers` reads
`COMMANDS` out of `src/lib/ipc.js` and `generate_handler![...]` out of `main.rs` and asserts the two
sets are equal. The by-eye version of that check is what let the paragraph above go stale in the
first place, in this file and in `main.rs` at the same time.

`serve`, `install`, `optimize`, `bench` and `setup` are in fact **refused** by `run_json` (see
`REFUSED_COMMANDS` in `cli.rs`). Each either launches a long-lived process or spends bandwidth, and
`run_json` kills its direct child on timeout — killing `python` after it started `llama-server`
would leave a multi-gigabyte model resident with nothing holding its handle.

### The two commands that had no caller

`versions` and `recheck_interpreter` were registered, listed in `COMMANDS`, spelled identically on
both sides and checked by a test — and **nothing invoked either**, for a whole batch. That is the
same shape of failure as a security module written, tested and called by nothing: everything the
check could see was green, because the check was that the two lists matched, and two lists can match
perfectly while neither is used.

What it cost is specific. `Health` carries `PythonError`'s `attempts` (every interpreter that was
tried and what happened to it) and `remedies` (what to do, most likely first) — the richest failure
report in the application, produced by the module whose own docs open by calling this "the single
most likely reason the desktop app fails on somebody else's machine". None of it was rendered
anywhere; it survived only as the hint line of whichever data call happened to fail first.
`rediscover()` exists so that a user who installs Python *because the app told them to* does not
have to restart the app, and nothing reached it. Neither did anything show which Python produced the
numbers on screen.

Both now have one caller: the **This app** panel at the top of the Advanced screen
(`appPanel` in `src/screens/advanced.js`), which renders the diagnosis and carries the
"Look for Python again" button. There is still no dedicated setup screen ahead of Home — a machine
with no Python reaches Home first and sees the interpreter error on each pane — and that remains a
real rough edge rather than a solved problem.

### Five names in `COMMANDS` with no command behind them

Not oversights. None of the five is a bridge call, and the frontend's `invoke()` wrapper turns a
missing command into a reported error rather than a silent failure, so each degrades in a way a user
can see and act on. Two of them (`cache_remove`, `doctor`) are read as `undefined` and *checked*
rather than called, which is why they show as an honest "not available yet" pane instead of an error
about a command that does not exist.

| Name | Why it is absent | What adding it would cost |
|---|---|---|
| `clipboard_write` | `copyText()` tries `navigator.clipboard` first and it works inside the webview — `http://tauri.localhost` is a trustworthy origin, so `isSecureContext` is true. The fallback path has not been observed to be taken. | `tauri-plugin-clipboard-manager` plus a permission in `capabilities/main.json`, or a native clipboard crate. |
| `reveal_path` | An operating-system action, not a fleet question. | `tauri-plugin-opener` plus a permission, scoped to the cache root. |
| `open_external` | Same. It must open the user's real browser and never this webview, which is exactly what the plugin is for. | As above. |
| `cache_remove` | **There is no CLI for it.** `forgeloop fleet cache` reports; it does not delete. | A `--remove` flag on the fleet command — in `forgeloop/fleet/cli.py`, where deletion policy belongs — and then three lines here. Doing it in Rust instead would be the fifth duplicated decision this project has been bitten by. |
| `doctor` | **There is no `--json` on it.** `doctor_checks()` in `forgeloop/fleet/cli.py` already produces pass/warn/fail, but `forgeloop doctor` renders it for a terminal and there is no document to parse. | `--json` on the fleet command emitting `checks: [{state, label}]`, a wrapper in `cli.rs`, a `#[tauri::command]`, then the name here and a `GUI_JSON_KEYS` entry. The Advanced screen's Diagnostics pane renders it the moment it exists and will not work the checks out for itself. |

## Where the numbers come from, and how they stay right

`tests/test_desktop_contract.py` holds **`GUI_JSON_KEYS`** — every `--json` key any screen reads, in
one constant — and asserts each is present in the document the CLI actually produces, driving
`fleet_cli.main` with injected fakes (no network, no GPU, no window). The desktop app is not
exercised by anything in CI and could not be without a Rust toolchain and a WebView2 runtime, so a
rename in `forgeloop/fleet/cli.py` would otherwise be green everywhere and break a shipped
application that nobody notices until a user opens a blank pane. It now fails a fast Python test
that names the command and the missing key. When a screen starts reading a new field, add it to
`GUI_JSON_KEYS` first.

That file also asserts the reverse: the set of wrappers in `cli.rs` and the set of commands in
`GUI_JSON_KEYS` must be equal, read out of the Rust source rather than restated.

**Estimated is not measured.** The fleet is scrupulous about the difference and the GUI must not
undo it. `scan.measured` says whether memory bandwidth was measured or left `null`; every
`search` verdict carries `basis: "estimated-from-name"` and `assumed_format`; every recommendation
carries `expected.basis` and a `caveats` list saying which of the numbers above it are priors. All
of those are on the contract for that reason, and a screen that renders a prior as a fact is a bug.

## Finding Python — the part that breaks on other people's machines

`src-tauri/src/python.rs`. The search order is a **third copy** of the one in
`packaging/launcher.py` and `packaging/ForgeLoop.cmd`, and it exists three times for the same
unavoidable reason: a native binary has no interpreter available to ask which interpreter to use.
`tests/test_packaging.py` now reads the constants back out of all three files and asserts they
match, so the duplicate cannot drift in silence.

1. `FORGELOOP_PYTHON`, if set — an executable, optionally with arguments (`py -3` is legal). When it
   is set nothing else is searched, and a failure is a hard error: silently using a different
   interpreter than the one you named would be worse.
2. `<root>\.venv\Scripts\python.exe`, then `<root>\venv\Scripts\python.exe`. (On POSIX,
   `.venv/bin/python3` and `venv/bin/python3` are appended — those are outside the mirror and say so.)
3. `py -3`, then `python`, on `PATH`. (`python3` is appended on POSIX.)

Every candidate is **probed by running it**, never located with `where`. On Windows `where python`
succeeds on a machine whose only `python` is the Microsoft Store app-execution alias — a stub that
opens the Store instead of starting anything — and a launcher that trusted that answer would open
the Store on every click. The probe requires a sentinel back on stdout, so a candidate that starts,
exits 0 and prints nothing is correctly rejected. It also reports the version and whether the
interpreter can see the `forgeloop` package.

**The honest limits.**

* Reaching bare `python` on a machine where the alias is the only `python` still flashes the Store
  once, because the alias reacts to being executed at all. `py -3` comes first precisely to make
  that rare, and it is the same exposure `ForgeLoop.cmd` has carried since Batch 16.
* The probe uses `importlib.util.find_spec("forgeloop")`, which locates the package without
  importing it. A checkout whose *third-party* dependencies were never installed passes and then
  fails on the first real command — as a `NonZeroExit` carrying the `ImportError` on stderr, which
  the UI renders. Diagnosable, just later. Importing for real would cost seconds of pydantic at
  every startup.

**The repository root** is found from the executable's own location, walking up for
`forgeloop/fleet/cli.py`; the documented fallback is the working directory and its ancestors, last,
because it is the source that can be wrong without anyone noticing. `FORGELOOP_ROOT` overrides both.
An installed build in `Program Files` has no checkout above it and needs that variable — shipping an
interpreter alongside the binary is a later batch's problem, and the failure screen says so.

**When nothing is found** the app does not print "python not found". `PythonError` carries a
headline, a paragraph, every candidate that was tried with what happened to it, and a list of
remedies chosen from what the attempts showed — "you have Python 3.9, it is too old" and "you have
Python and it cannot see ForgeLoop" need opposite instructions, and the app knows which one it is
looking at.

## The bridge, in detail

`src-tauri/src/cli.rs`. One function starts a process:

```rust
run_json(args: &[&str]) -> Result<serde_json::Value, CliError>
```

It spawns `<python> -m forgeloop.cli fleet <args...> --json` and:

* **splits the streams the way the CLI documents them.** stdout is the document, stderr is the
  human chatter (in `--json` mode `forgeloop.fleet.cli.Out` sends even the readable result to stderr
  so it cannot corrupt the document). Both are captured, only stdout is parsed, and stderr is
  attached to every error — it is where the CLI writes the reason it failed.
* **distinguishes three failures**, because the UI shows different things for each: `TimedOut`,
  `NonZeroExit` (with the CLI's own `{"ok": false, ...}` payload when there is one), and `NotJson`
  (with the head of what was actually on stdout, which is how you find the thing that printed there
  and should not have). Plus `NoInterpreter` and `Refused`.
* **enforces a timeout per call**, sized per command family: 90 s for a keystore read, 120 s for the
  cache walk and for a hardware scan, 180 s for anything that reaches the Hub. Those look absurdly
  generous for work that is a file read, and they are not: *every* call pays a Python interpreter
  start, and that term dominates. Measured warm on the development machine, `forgeloop fleet key
  list` — the cheapest command in the whole surface — took **30.6 s**. A timeout picked by thinking
  about what the command does is a timeout that fires on a machine that is working correctly, and
  the first version of this file proved it by failing `key new` during a normal start.
* **sets `CREATE_NO_WINDOW` on Windows**, so no console flashes behind the GUI. A black rectangle
  blinking several times a minute is the classic tell of a shelled-out desktop app, and it is one
  flag.
* **scrubs the environment.** `env_clear()`, then an allowlist: the names the OS and Python need to
  function, plus any `FORGELOOP_*` or `HF_*` whose name does not contain `KEY`, `TOKEN`, `SECRET`,
  `PASSWORD` or `CREDENTIAL`, plus `PYTHONPATH` pointed at the checkout and UTF-8 forced. *The cost,
  stated:* `HF_TOKEN` is dropped, so a gated repository looks gated to the GUI even for a user who
  can access it. Use the CLI for that model.
* **never puts a key on a command line.** No wrapper constructs one, and `reject_credentials`
  refuses any argument matching `fl-` + 32 token characters (the same shape as
  `forgeloop.fleet.keys.BARE_KEY_RE`) while leaving 12-character public key ids working, because
  `key revoke` takes one.

The wrappers return `serde_json::Value` and that is on purpose: modelling `Plan`, `HardwareProfile`,
`Recommendation`, `MemoryEstimate` and `Candidate` in Rust structs would be hundreds of fields whose
owner is Python, and they would drift — showing up as a missing number on a screen rather than a
failing test. The one exception is `key_new`, which returns a small `MintedKey` whose `Debug` impl
redacts the key, mirroring what `forgeloop.fleet.cli.Endpoint.__repr__` does on the Python side: a
derived `Debug` is exactly how a credential ends up in a log line and a test diff.

## Safety and style

`#![forbid(unsafe_code)]` in both the binary and the library, with nothing exempted. The one Win32
mechanism the app needs (`CREATE_NO_WINDOW`) is safe std API — `CommandExt::creation_flags` — and
the job-object handling in `session.rs` goes through a safe wrapper crate for the same reason.

`cargo fmt` clean. `cargo clippy` clean except one lint, allowed at the top of `python.rs` with its
reason written out: `result_large_err`, because `PythonError` is large *because* it carries the
whole diagnosis, and discovery runs once per process and is then cached.

### Not leaving a model server behind

An orphaned `llama-server` holds several gigabytes of VRAM until the machine is rebooted, and the
user has no way to connect a full GPU back to an app they closed an hour ago. Two mechanisms,
because the graceful and the ungraceful cases are genuinely different:

* **Ungraceful — force-quit, crash, End Task.** A Windows job object with `KILL_ON_JOB_CLOSE`, held
  for the life of the session (`session::guard`). The operating system closes the handle when the
  process dies however it dies, and the whole tree goes with it. **Measured**: the app was
  force-killed with `taskkill /F` (no `/T`) while it held a guarded child that had itself spawned
  two grandchildren; parent, child and both grandchildren were gone within three seconds. It works
  because the OS fires the limit, not because any code ran.
* **Graceful — the window closed.** `RunEvent::ExitRequested` in `main.rs` calls
  `ModelSupervisor::shutdown_blocking`. See the note under *What is here* for why this cannot be
  `Drop`.

The bridge's own subprocesses get a second, process-wide job object of their own
(`adopt_into_bridge_job` in `cli.rs`) — `fleet scan`, `fleet recommend`, `fleet search`, one per
screen refresh. They hold no GPU and exit on their own, so this is the small half of the problem;
it was added because it was **measured** rather than assumed harmless. Force-quitting the release
build six seconds after launch left two `python.exe` children running, one of them benchmarking
memory bandwidth and shelling out to `nvidia-smi`, for about a minute. After the change, the same
test leaves nothing.

One known gap remains, stated rather than left to be found:

* **Off Windows there is no job object.** `guard::stop` sends SIGINT to the process group, so the
  graceful path works and the ungraceful path does not: a crashed app on macOS or Linux leaves the
  server running. `nix` is in the manifest and the code type-checks under
  `cargo check --target x86_64-unknown-linux-gnu`; nothing more than that is claimed.

### Where a key can and cannot appear

The plaintext of an API key exists in exactly one struct in this process (`cli::MintedKey`, whose
hand-written `Debug` renders `<redacted>`) and in the chat client it is copied into. It is never in
an event, never in a `SessionSnapshot`, never written to a file, and the app writes no log.

The residual risk is not the happy path, it is the **error** path, because `CliError::NotJson`
exists to quote raw stdout back at the window and `fleet key new --json` is the one document in
ForgeLoop that carries a credential. So `redact.rs` masks key-shaped text out of every `CliError`
string, every `ErrorPayload`, and the rendered command line itself — the last of those because
`reject_credentials` refuses a key on a command line and used to report the violation by quoting
it. The pattern mirrors `forgeloop.fleet.keys.KEYISH_RE` and `tests/test_desktop_shell.py` compares
the two. The parsed *success* document is deliberately not masked: reading the key out of it is how
the creation dialog works, and that dialog is the one place a plaintext key is meant to be visible.

`CliError`'s free-text fields are a `Masked` newtype, so the masking is a property of the type and
not of every call site remembering — which matters because `commands.rs` builds a `CliError::Spawn`
by hand, outside `cli.rs`, so the second construction site already exists. **Checked against a real
minted key**, not a literal: with the masking applied only inside `run_json_with`, a hand-built
`NotJson` handed the key straight back out of `serde_json::to_string`; with the newtype it does not,
and the old shape no longer compiles. `ErrorPayload` masks in its two constructors instead, which is
weaker (its fields are `pub`, so a struct literal would bypass it — there is none in this crate);
`src-tauri/src/redact.rs` says so rather than leaving the two looking equivalent.
