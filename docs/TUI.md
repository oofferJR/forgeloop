# The ForgeLoop TUI — the full-screen window, and how it gets onto a machine

`forgeloop/tui/` is ForgeLoop's terminal UI: a wordmark, a command list, a chat pane and a status
bar that says what is actually running. `packaging/` is how a person who does not own a terminal
habit starts it — a batch file they double-click, or a single `.exe` with no Python behind it.

This document describes what is in the tree today. Where something is designed but not wired, it
says so; where something is broken, it says that too. Every rendered block below is real captured
output, not a hand-drawn approximation.

---

## The layering, in one paragraph

Five modules, each of which is allowed to know less than the one above it.
`theme.py` owns colour and — more importantly — owns *width*: `visible_len` is the only function in
the package permitted to answer "how many columns will this print", because `len()` on a styled
string counts escape bytes and `str.ljust` on a CJK character under-counts, and either one produces
the ragged border that only ever shows up on somebody else's terminal. `logo.py` owns the
block-letter wordmark and its ASCII fallback. `screen.py` is a **pure function** —
`render_home(state, theme, size) -> str` — that never asks the terminal anything, which is what
lets the layout be swept across 60, 80, 100 and 200 columns in a test loop instead of tested at
whatever size CI happens to have. `commands.py` is data only: ten commands, their chords, their
handler *names*. `input.py` turns characters into `Key` values. `app.py` is the only module that
owns a terminal, a clock or a socket.

The test suite for those five is **629 tests, all passing**:

```
$ python -m pytest tests/test_tui_theme.py tests/test_tui_logo.py tests/test_tui_screen.py \
                   tests/test_tui_input.py tests/test_tui_app.py -q
629 passed in 13.20s
```

---

## Starting it — three routes

### 1. `python -m forgeloop.tui.app` — the developer route

```bash
cd /path/to/forgeloop
python -m forgeloop.tui.app
```

The module is importable from the checkout root without installing anything (the working directory
is on `sys.path`). If you start it from anywhere else, either `pip install -e .` first or set
`PYTHONPATH` to the checkout — this is the failure the `.cmd` launcher exists to prevent, and it
sets `PYTHONPATH` itself for exactly that reason.

`pyproject.toml` also declares a console script, so an installed checkout gets a second spelling:

```toml
[project.scripts]
forgeloop-tui = "forgeloop.tui.app:main"
```

**There is no `forgeloop tui` subcommand.** `forgeloop/cli.py` contains no reference to the TUI;
`app.py` says in its own docstring that wiring it in "is a later pass by someone else", and
`build_parser()` sets `prog="forgeloop tui"` in anticipation of that pass rather than as a
description of today. Until it lands, the module route and the console script are the two Python
spellings that work.

The flags, from `build_parser()`:

| Flag | What it does |
|---|---|
| `--plain` | no colour, ASCII glyphs, no alternate screen — the conhost/log-safe path |
| `--no-color` | keep the layout, drop the colour |
| `--ascii` | ASCII wordmark, borders and cursor even where unicode would encode |
| `--no-alt-screen` | draw in the normal buffer; the frames stay in your scrollback |
| `--once` | render one frame to stdout and exit |
| `--columns N`, `--lines N` | render at this size instead of the terminal's (for `--once`) |
| `--base-url URL` | OpenAI-compatible endpoint ending in `/v1` (env `FORGELOOP_TUI_BASE_URL`) |
| `--model NAME` | the model name to show and to send (env `FORGELOOP_TUI_MODEL`) |
| `--api-key KEY` | bearer token for a gateway that requires one. **Prefer the env var** — see below (env `FORGELOOP_TUI_API_KEY`) |
| `--version-label S` | the dim string under the wordmark's right edge |

**`--api-key` here takes the KEY, and `forgeloop fleet serve --api-key` takes a key ID.**
Same name, opposite meaning, same credential — worth knowing before you type either. `serve`
*refuses* a key on its command line, because a command line is public: every process running
as you can read `/proc/<pid>/cmdline`, one WMI call shows it on Windows, and your shell has
already written it to its history. The TUI is a client and has to have the value, so it
accepts it and **warns on stderr** when what you passed is key-shaped. Set
`FORGELOOP_TUI_API_KEY` instead, and if you have already typed a key into a shell, revoke it
(`forgeloop fleet key revoke <id>`) and mint another.

Three ways it returns without entering the loop, and all three exit 0: `--once`, **stdout is not a
TTY**, and **stdin is not a TTY**. The last two matter — a full-screen UI on a pipe would otherwise
write escapes nobody can see and then block forever on a stdin that will never produce a keystroke,
which is the classic way a CLI hangs a build. `ctrl+c` out of a live session exits **130**, the
shell's convention for SIGINT.

**"Is this a TTY" is not `isatty()` on Windows.** Windows' C runtime answers `_isatty` with "is this
a character device", and `NUL` — the Windows `/dev/null` — is one. So `forgeloop.exe > NUL < NUL`,
which is what a scheduled task, a service wrapper, a CI step or `start /b` writes, reports a
terminal on *both* streams. Trusting that answer put the app in the interactive loop waiting for a
keystroke that could not arrive, and because the Windows key read goes to the console rather than to
the redirected stdin it never even got an EOF to stop on: the process hung until it was killed.
`theme.is_interactive_stream()` therefore asks a second question — `GetConsoleMode` on the stream's
handle, which succeeds for a real console and fails for `NUL`, a pipe and a file — and every step of
it resolves failure towards *non-interactive*. Calling a real terminal a pipe costs one printed
frame; calling `NUL` a terminal costs a process that never exits.

The `FORGELOOP_TUI_*` prefix is deliberate: these belong to *this window*, so the later pass that
hands the app a live fleet session stays free to define `FORGELOOP_BASE_URL` to mean something
broader without silently changing what this window connects to.

### 2. `packaging\ForgeLoop.cmd` — the double-click route

No build, no install step, no terminal required. Double-click it in Explorer, or run it:

```
> packaging\ForgeLoop.cmd
```

Arguments pass straight through (`packaging\ForgeLoop.cmd --once --plain` works). What it does, in
order, and why each step is there:

1. **Anchors everything to `%~dp0`, never to the working directory.** Explorer *usually* starts a
   double-clicked `.cmd` in its own folder, but a shortcut can set any "Start in" directory and a
   file opened from a network location can start in `C:\Windows\system32`. If it cannot find
   `forgeloop\tui\app.py` next to itself it says so, tells you to paste a *shortcut* rather than a
   copy, and exits 2.
2. **Switches the console to UTF-8** (`chcp 65001` plus `PYTHONIOENCODING`/`PYTHONUTF8`) so the
   block wordmark encodes, and puts the old code page back on the way out — but only if it parsed
   the old one as a number, because `chcp` prints a localised sentence and restoring garbage would
   be worse than leaving the console in UTF-8. The **font** is a separate problem it cannot solve;
   see [the wordmark](#the-wordmark-and-what-happens-without-block-characters).
3. **Finds an interpreter.** The checkout's `.venv\Scripts\python.exe` wins unconditionally, then
   `venv\`, then `py -3`, then `python`. The `PATH` fallbacks are **probed by running them**, not
   located with `where`, because `where python` finds the Microsoft Store app-execution stub on a
   machine with no real Python and running that stub opens the Store instead of starting anything.
4. Runs `-m forgeloop.tui.app` with `PYTHONPATH` pointed at the checkout.
5. **Pauses on failure, never on success.** That pause is the entire reason the file is comfortable
   to double-click: without it, a failure is a window that appears and vanishes in 200 ms. On
   success, quitting closes the window the way quitting any other program does.

That search order lives in two places — the batch file, and `VENV_CANDIDATES` / `FALLBACK_COMMANDS`
in `packaging/launcher.py` — because a batch file has to find Python before any Python can run. The
batch file marks the two blocks with `FL-CANDIDATES-BEGIN` / `FL-FALLBACKS-BEGIN` comments, and
`tests/test_packaging.py` reads them back out and asserts they still match the Python copy. Edit
one, edit the other, or the test fails.

Verified working from this checkout:

```
> packaging\ForgeLoop.cmd --once --plain --columns 74 --lines 20
          #####  ###  ####   #### ##### #      ###   ###  ####
          #     #   # #   # #     #     #     #   # #   # #   #
          ####  #   # ####  #  ## ####  #     #   # #   # ####
          #     #   # #  #  #   # #     #     #   # #   # #
          #      ###  #   #  #### ##### #####  ###   ###  #
          /help      show every command and its key     ctrl+x h
          ...
```

`resolve_interpreter()` in `launcher.py` is the same decision as a pure function over an injected
filesystem, so it can be tested against machines nobody has ("a checkout with a `.venv` and no
`py`", "nothing at all"). It is not called at launch — nothing Python is running yet — it is the
executable specification the batch file is measured against.

**Its honest limit, stated in its own docstring:** it answers "which interpreter", not "which
interpreter can import ForgeLoop's dependencies". A `.venv` that exists but was never
`pip install`-ed resolves happily and then fails at `import pydantic`. The batch file's failure
message names the fix (`pip install -e`) rather than pretending the case cannot happen.

### 3. `forgeloop.exe` — the built executable

A one-file PyInstaller build. Build it with the wrapper, never with PyInstaller directly:

```bash
pip install -e ".[build]"          # pyinstaller is a BUILD-time extra, not a runtime dependency
python packaging/build_desktop.py  # builds, then runs the binary and proves it works
```

| Flag | What it does |
|---|---|
| `--dist DIR` | where the executable is written (default `dist/`) |
| `--work DIR` | PyInstaller's scratch directory (default `build/pyinstaller`) |
| `--clean` | discard the analysis cache first — the right thing after editing the spec's import list |
| `--skip-verify` | build without running it. "A build nobody ran is not a build anybody should ship" |
| `--write-terminal-profile` | regenerate the Windows Terminal fragment from the theme, and exit |

`build_desktop.py` exists because **PyInstaller almost never fails.** It emits
`WARNING: Hidden import "x" not found`, writes a perfectly valid executable, and exits 0 — and that
executable then dies with `ModuleNotFoundError` the first time a user reaches a code path whose
module was never bundled. So "build succeeded" is defined here as: PyInstaller exited 0 **and** the
binary was executed and passed two probes.

* **Probe 1 renders a frame.** `--once --plain --columns 100 --lines 30`, checked for four
  structural landmarks from four parts of the layout (a run of `#` from the wordmark, `/help` from
  the command list, the version string, `enter send` from the status bar) plus a minimum line count.
  Deliberately structural rather than a golden file: a golden file fails every time somebody
  legitimately edits a command description, and the habit of regenerating it on failure is how a
  verification stops verifying anything.
* **Probe 2 is `self-check`**, which catches the thing probe 1 cannot — a bundle with no catalogue
  draws a flawless home screen.

Both probes run with `PYTHONPATH` and `PYTHONHOME` **removed** from the environment. Without that, a
build run inside the checkout could import `forgeloop` from the source tree sitting right there and
pass a verification that says nothing whatsoever about the bundle.

The entry script is `packaging/launcher.py`, three branches and no logic of its own:

| Invocation | Goes to |
|---|---|
| `forgeloop.exe self-check` | `launcher._self_check` — prove the bundle is intact, exit 0/1 |
| `forgeloop.exe fleet ...` | `forgeloop.fleet.cli.main(args[1:])` |
| anything else | `forgeloop.tui.app.main(args)`, argv passed through untouched |

Passing argv through untouched is what makes `forgeloop.exe --once` behave identically to
`python -m forgeloop.tui.app --once`.

This build was run for this document, on Windows 10 with the checkout's own `.venv`:

```
built       C:\...\forgeloop\dist\forgeloop.exe
size        25.9 MiB  (27,119,696 bytes)
build time  472.6 s
verify      running the executable...
========================================================================================
ok          render: --once --plain --columns 100 --lines 30  (exit 0, 11.9 s)
ok          self-check: self-check  (exit 0, 8.8 s)

PASS. C:\...\forgeloop\dist\forgeloop.exe works.
```

and the binary itself renders the same frame as the source route and reports its own bundle:

```
> dist\forgeloop.exe self-check
ok    forgeloop 0.1.0
ok    frozen=True bundle=C:\Users\...\AppData\Local\Temp\_MEI413042
ok    model catalog: 30 entries from C:\Users\...\Temp\_MEI413042\data\fleet\models.json
ok    theme: tokyonight
self-check: PASS
```

Note the probe timings — 11.9 s and 8.8 s to draw one frame and exit. That is not build-machine
slowness; see [the startup cost](#limitations).

`self-check` runs from source too, and does:

```
$ PYTHONPATH=. python packaging/launcher.py self-check
ok    forgeloop 0.1.0
ok    frozen=False bundle=(running from source)
ok    model catalog: 30 entries from C:\...\forgeloop\data\fleet\models.json
ok    theme: tokyonight
self-check: PASS
```

It exists because of one specific failure mode. A one-file build that omits `data/fleet/models.json`
still starts, still draws the home screen and still exits 0 — the breakage surfaces days later, on a
user's machine, the first time they ask which models it can run. So the check runs *inside* the
frozen process, which is the only place where "can `catalog.builtin_catalog_path()` find the file
from a `__file__` that points into `sys._MEIPASS`?" is a question with a real answer.

None of the above is maintained by good intentions. `tests/test_packaging.py` — **41 tests, all
passing** — reads the batch file and asserts its candidate list still matches `VENV_CANDIDATES` and
`FALLBACK_COMMANDS`, independently AST-scans `fleet/cli.py` and `providers/registry.py` for
function-scoped imports and fails if `HIDDEN_IMPORTS` has fallen behind, checks that no module is
both bundled and excluded, checks the catalogue destination against where the code actually looks,
asserts `upx`/`strip` are off, and regenerates the terminal profile to compare it byte-for-byte
with the committed file. It runs no real build — `test_no_test_in_this_file_runs_a_real_build`
enforces that — so it costs seconds.

```
$ python -m pytest tests/test_packaging.py -q
41 passed in 4.71s
```

> **`packaging/README.md` does not exist yet**, though `build_desktop.py` points the user at it on
> every successful build ("Read packaging/README.md before handing it to anyone") and
> `forgeloop.spec` cites it for the signing caveat. Everything it would say about antivirus is
> [below](#the-unsigned-exe-antivirus-caveat); the one thing that has no other home is which line of
> the terminal profile to edit, which is `commandline`.

### The Windows Terminal fragment

`packaging/windows_terminal_profile.json` is a profile plus a colour scheme named
**"ForgeLoop Tokyo Night"** — namespaced on purpose, because a bare "Tokyo Night" would collide with
the several tokyonight schemes users already have installed and a collision means one of them
silently wins. It sets `Cascadia Mono` (which has the block glyphs), `filledBox` cursor, hidden
scrollbar, and `closeOnExit: graceful`.

Its colours are **derived from `forgeloop/tui/theme.py`, never typed by hand** — `terminal_scheme()`
in `build_desktop.py` generates them, `--write-terminal-profile` rewrites the file, and the test
asserts the committed JSON matches. Verified here:

```
$ python -c "...; print(render_terminal_profile().strip() == committed.strip())"
True
```

A palette is the worst possible thing to duplicate: a drifted hex code produces a window that is
*almost* the right colour, which nobody reports as a bug and everybody finds slightly wrong.

One line needs editing after you copy it into your `settings.json` — `commandline`, which ships with
the placeholder `C:\path\to\forgeloop\packaging\ForgeLoop.cmd` because a shared static fragment
cannot know where your checkout is.

---

## What you see

Real output. This is `--once --plain` at 80x24, pasted verbatim:

```
$ python -m forgeloop.tui.app --once --plain --columns 80 --lines 24


             #####  ###  ####   #### ##### #      ###   ###  ####
             #     #   # #   # #     #     #     #   # #   # #   #
             ####  #   # ####  #  ## ####  #     #   # #   # ####
             #     #   # #  #  #   # #     #     #   # #   # #
             #      ###  #   #  #### ##### #####  ###   ###  #
                                                            v0.1.0

             /help      show every command and its key     ctrl+x h
             /models    models this machine can run well   ctrl+x m
             /serve     launch a local model endpoint      ctrl+x s
             /setup     walk from bare machine to running  ctrl+x e
             /status    what is running right now          ctrl+x t
             /doctor    check this machine and its deps    ctrl+x d
             /sessions  local servers ForgeLoop started    ctrl+x i
             /connect   API keys and client recipes        ctrl+x c
             /compact   summarise and free the context     ctrl+x o
             /quit      leave; the server keeps running    ctrl+x q

  +--------------------------------------------------------------------------+
  | > _                                                                      |
  +--------------------------------------------------------------------------+
enter send   ctrl+x h help                                      no model running
```

Exactly 24 rows, no row wider than 80 columns, no trailing whitespace, no trailing newline. The
missing newline is not fussiness: a full-screen frame is written after a cursor-home, and a trailing
newline scrolls the terminal by one row, which walks the whole frame up the screen one line per
redraw.

On a terminal that can encode `█` you get the same frame with real block letters and real box
borders — the geometry is identical because the ASCII fallback is a 1:1 character substitution:

```
             █████ ▄███▄ ████▄ ▄████ █████ █     ▄███▄ ▄███▄ ████▄
             █     █   █ █   █ █     █     █     █   █ █   █ █   █
             ████  █   █ ████▀ █  ██ ████  █     █   █ █   █ ████▀
             █     █   █ █  █  █   █ █     █     █   █ █   █ █
             █     ▀███▀ █   █ ▀████ █████ █████ ▀███▀ ▀███▀ █
                                                            v0.1.0
             ...
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ > █                                                                      │
  └──────────────────────────────────────────────────────────────────────────┘
enter send   ctrl+x h help                                      no model running
```

Two mechanisms in that frame are worth naming, because the obvious implementation of each is wrong:

* **The wordmark is centred as a rigid object.** `logo.rows()` returns rows already padded to the
  block width; `screen.py` computes **one** left pad and applies it to every row, the version line
  included. Centring each row by its own content staggers the block, because the last row of `P` is
  one column of ink followed by four of air.
* **The command list is centred as a block; the three columns inside it are not centred at all.**
  Slash left-aligned, description left-aligned, chord **right-aligned**. That is what gives the
  chords a clean right edge and the descriptions a clean left one. Centring the three columns
  independently produces three ragged edges and reads as a mistake.

The status bar's right-hand side never lies. `NO_MODEL` is the literal string `no model running`,
and when something *is* serving the bar shows up to three segments — key count, endpoint, model —
dropped from the left as the terminal narrows, because the model is what the bar is for:

```
enter send   ctrl+x h help              1 key  127.0.0.1:64513  qwen2.5-coder-7b
```

---

## Commands and keybindings

Ten commands. The first three columns below are **generated from `forgeloop/tui/commands.py`** — the
one tuple that the home screen *draws* and the app *dispatches*, so a command renamed in the drawing
but not in the dispatch is unrepresentable rather than merely unlikely. Regenerate them, and this
table cannot drift from the code:

```bash
python -c "from forgeloop.tui.commands import COMMANDS
for c in COMMANDS: print(f'| \`{c.slash}\` | \`{c.keybinding}\` | {c.description} |')"
```

The fourth column is added by hand from `App._dispatch` and `app._DEFERRED`; it is not in the
registry, because `Command.handler` is a *name*, not a function. That indirection is what keeps
`commands.py` importable by a test, a docs generator or a shell-completion script without dragging a
terminal application into the process — and it makes an unwired command a `RuntimeError` at
construction rather than a slash command that does nothing when typed.

| Command | Key | What it does | Wired to |
|---|---|---|---|
| `/help` | `ctrl+x h` | show every command and its key | `App._cmd_help` |
| `/models` | `ctrl+x m` | models this machine can run well | deferred → `forgeloop fleet recommend` |
| `/serve` | `ctrl+x s` | launch a local model endpoint | deferred → `forgeloop fleet serve <model>` |
| `/setup` | `ctrl+x e` | walk from bare machine to running | deferred → `forgeloop fleet setup` |
| `/status` | `ctrl+x t` | what is running right now | `App._cmd_status` |
| `/doctor` | `ctrl+x d` | check this machine and its deps | deferred → `forgeloop doctor` |
| `/sessions` | `ctrl+x i` | local servers ForgeLoop started | `App._cmd_sessions` |
| `/connect` | `ctrl+x c` | API keys and client recipes | `App._cmd_connect` |
| `/compact` | `ctrl+x o` | summarise and free the context | `App._cmd_compact` |
| `/quit` | `ctrl+x q` | leave; the server keeps running | `App._cmd_quit` |

**Four of the ten are deferred**, and they say so rather than pretending. They print the shell
command that does the job today:

```
    not wired into this window yet — run `forgeloop fleet recommend` in a
    shell. when it is serving, restart with --base-url to chat with it here.
```

All four shell commands exist (`forgeloop fleet recommend`, `serve`, `setup`, and
`forgeloop doctor`) — see [LOCAL_FLEET.md](./LOCAL_FLEET.md).

### The chord shape, and the rule that assigns the letters

Every binding is `ctrl+x <letter>` — a **leader chord**. Single `ctrl+` keys are heavily spoken for
(`ctrl+c`, `ctrl+d`, `ctrl+z`, `ctrl+s` flow control, `ctrl+w` word-erase) and stealing one breaks a
habit the user has had for twenty years. A leader costs one keystroke and buys the whole alphabet.

The letter is not chosen by taste. **Scan the command's own name left to right and take the first
letter no earlier command has claimed.** `/serve` takes `s`; `/setup` arrives later, finds `s`
taken, takes `e`; `/status` finds `s` and `t` taken, takes `t`; `/sessions` walks `s-e-s-s-i` and
takes `i`; `/compact` finds `c` claimed by `/connect` and takes `o`. That rule is mechanical, so
`commands._self_check()` *checks* it at import — along with duplicate slashes, duplicate chords,
duplicate handlers, malformed chords and over-long descriptions — and turns a violation into an
`ImportError` on the developer's machine rather than a key the user discovers does nothing.

It is order-dependent by construction, and that is the honest limit: **reordering `COMMANDS` can
change a keybinding.** The self-check fails loudly when it does. Registry order is also display
order, so the two facts are the same fact.

The chord is a two-state machine with a **timeout, not a block** (`CHORD_TIMEOUT = 1.0 s`). If no
second key arrives, the leader resolves to a plain `ctrl+x` — the UI does not sit there looking dead
while someone works out why their keyboard stopped. If a *non-letter* arrives, the leader resolves
and the second key is pushed back and re-parsed, so `ctrl+x` then an arrow gives you `ctrl+x` and
then an arrow, not a swallowed arrow.

### Editing keys

These come from `App.handle_key` and `App._control_char` — the readline chords a terminal user
already has in their fingers.

| Key | Effect |
|---|---|
| `enter` | send: a slash command, or a chat turn |
| `tab` | complete a slash command (longest common prefix; lists on ambiguity) |
| `up` / `down` | history, with the in-progress draft stashed and restored |
| `left` / `right`, `ctrl+b` / `ctrl+f` | move one character |
| `home` / `end`, `ctrl+a` / `ctrl+e` | start / end of line |
| `backspace`, `delete` | the obvious |
| `ctrl+k` / `ctrl+u` | kill to end / to start |
| `ctrl+w` | kill the previous word |
| `esc` | clear the line |
| `ctrl+l` | redraw (already the effect — the loop redraws after every key) |
| `ctrl+c` | clear a non-empty line; **quit** when the line is already empty |
| `ctrl+d` | delete forward; **quit** on an empty line |

`ctrl+c` and `ctrl+d` ending the program *differently* is not a guess — it is what the shell does,
and it is what someone's hands will do without being told. Tab completion is deliberately limited to
slash commands: it does not complete file paths or model names, because a completion that guesses at
a filesystem it has not read is a completion that inserts a path which does not exist.

`pageup`, `pagedown` and `insert` are parsed by `input.py` but have **no binding** — they are
consumed and ignored, rather than inserted as text, which is the failure that turns an unhandled F5
into a stray character.

---

## The look

### Where it comes from

**The layout and the palette follow the OpenCode TUI's tokyonight style**: a large block wordmark on
a dark field, a dim version tucked under its right edge, a centred three-column command list, a
single-line-bordered input box with a `>` prompt and a block cursor, and a status bar pinned to the
bottom with a hint on the left and the live model on the right. That shape is borrowed, and the
theme is the published tokyonight "night" palette.

**The wordmark is ForgeLoop's own.** `logo.py` draws the string `FORGELOOP` from its own glyph
table; the constant is named `WORDMARK` specifically so that "never draw somebody else's name" has
exactly one place it could be violated. The content of the command list is ForgeLoop's too — there
is no `/editor` here, because ForgeLoop does not open editors.

### The palette

Eight of the eleven roles are the published tokyonight values. `prompt` and `cursor` introduce no
new numbers — they are role *assignments* of two of the eight. `selection` (`#283457`) is the one
value that is **not** canonical tokyonight: it is a chosen-by-eye prior, a desaturated navy between
`background` and `border`, documented as a prior precisely so nobody cites it back as canonical.

Screens never name a colour; they name a **role** (`theme.accent`, `theme.dim`, `theme.error`). A
screen module that writes `\x1b[38;2;122;162;247m` inline has welded one palette and one colour
depth into the layout code.

### The three colour tiers

Terminals do not have a capability spectrum; they have three usefully-different behaviours, and code
that models more than three is modelling noise.

**Tier 1 — truecolor (24-bit).** `COLORTERM` is `truecolor` or `24bit`, or we recognise the terminal
another way: `WT_SESSION` (Windows Terminal), or `TERM_PROGRAM` in {vscode, iTerm.app, WezTerm,
Hyper, Ghostty}. The palette is emitted exactly — `ESC[38;2;122;162;247m`. **This is the only tier
where the reference look is reproduced faithfully**, because tokyonight is a set of specific 24-bit
values.

**Tier 2 — 256-colour.** `ESC[38;5;Nm` with `N` *computed* by `nearest_xterm256()` from the
palette's geometry, not looked up in a hand-typed table that would rot the moment the theme changed.
The search space is the 6×6×6 cube (16–231) and the 24-step grey ramp (232–255); the 16 ANSI system
colours are **deliberately excluded**, because their RGB values are whatever the user's terminal
profile says they are, so "nearest" is undefined for them.

Here is what the palette actually becomes at this tier — real output, not an estimate:

| Role | truecolor | → xterm-256 | what that index really is |
|---|---|---|---|
| `background` | `#1a1b26` | 234 | `#1c1c1c` |
| `foreground` | `#c0caf5` | 153 | `#afd7ff` |
| `dim` | `#565f89` | 60 | `#5f5f87` |
| `accent` / `prompt` | `#7aa2f7` | 111 | `#87afff` |
| `border` | `#3b4261` | **239** | `#4e4e4e` — **a neutral grey** |
| `cursor` | `#c0caf5` | 153 | `#afd7ff` |
| `success` | `#9ece6a` | 149 | `#afd75f` |
| `warning` | `#e0af68` | 179 | `#d7af5f` |
| `error` | `#f7768e` | 210 | `#ff8787` |
| `selection` | `#283457` | 237 | `#3a3a3a` — **also neutral** |

So the concrete degradation at tier 2 is: **the two dark navies lose their blue.** The xterm cube is
coarse in dark, desaturated blues — its lowest non-zero channel level is 95 — so the input box's
border and the selection background both quantise to neutral grey. Everything else lands close
enough to read as the same theme. That is the xterm palette's limitation faithfully reported, not an
approximation bug, and the test asserts index 239 specifically so that the day it changes, someone
has to look at it.

**Tier 3 — no colour.** `NO_COLOR` is set, `TERM=dumb`, the stream is not a TTY, or Windows refused
virtual-terminal processing. **Not one escape byte is emitted** — and critically, *the layout is
still right*, because every width comes from `visible_len`, which returns the same number whether or
not the string was styled. The plain render is the coloured render with the colour removed and
nothing else moved. That property is what makes `forgeloop-tui | tee log.txt` produce a readable
file, and it is what makes `--once --plain` a legitimate golden-file target rather than a degraded
one.

Precedence when detecting: **`FORCE_COLOR` wins over everything, `NO_COLOR` included** — an escape
hatch that can be vetoed by an unrelated environment variable is not an escape hatch. Then
`NO_COLOR`, then `TERM=dumb`, then not-a-TTY, then tier selection. Anything that gets past those and
is not recognised as truecolor gets **256** rather than nothing: a terminal that only speaks 16 maps
the index down to its nearest system colour on its own, so the failure is a slightly-off shade, not
garbage on screen.

**Windows gets one extra step**, because emitting a correct escape is not sufficient there.
`conhost.exe` ignores ANSI unless the process opts in per-handle via
`SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)` (`0x0004`), which the stdlib does not
wrap, so `enable_windows_vt()` calls it through `ctypes`. It reads the current mode and OR-s the bit
in rather than clobbering it — writing a bare `0x0004` would switch off line input, echo and wrap
for the rest of the process. If the call fails and nothing else in the environment (`WT_SESSION`,
`ANSICON`, `ConEmuANSI`, an explicit `TERM`) says ANSI already works, detection returns **NONE**. A
wrong guess in the optimistic direction sprays `←[38;2;122;162;247m` across the screen; a wrong
guess in the pessimistic direction is merely plain. It takes the pessimistic one.

### The wordmark, and what happens without block characters

The glyphs are drawn with `█` (U+2588), `▀` (U+2580) and `▄` (U+2584). Half blocks are used *only*
where they buy a real curve — the shoulders of `O`, `S`, `G`, the bowl of `P` — because a wordmark
of pure full blocks reads as a grid of rectangles and one mostly of half blocks reads as noise.

**Detection is by capability, not by name.** `use_ascii()` asks whether `sys.stdout.encoding` can
actually encode the three characters, evaluated live against the *current* stdout rather than frozen
at import. That distinction is load-bearing on Windows and gets the intuitive answer backwards on
purpose: **codepage 437 — the oldest console encoding still in the wild — can encode them**
(`█`/`▀`/`▄` are 0xDB/0xDF/0xDC), so a genuinely old console gets the real wordmark, while the much
more modern **cp1252 cannot** and gets ASCII. Any name-based heuristic would have those two exactly
reversed. A stream reporting no encoding at all is treated as incapable, which is the safe
direction — the alternative is a `UnicodeEncodeError` in the middle of a frame.

The fallback is a mechanical per-character substitution: `█` → `#`, and **both half blocks →
space**. That looks backwards until you render it. In this glyph set the half blocks are never mass;
they are the cut corner that turns a rectangle into an `O`. There is no one-column ASCII character
that reads as a half-height bar, so substituting `#` fills the corner back in — `O` becomes a solid
rectangle indistinguishable from `D`, and `S` (whose waist is `▀███▄`) reads as an `E`. Dropping
them keeps every silhouette correct at the cost of some weight.

Because the substitution is 1:1 on characters that are all one column wide, **the ASCII wordmark is
provably the same width as the unicode one**. There is no second glyph table to drift, and no way
for the fallback to produce rows of differing length. The box borders behave identically:
`┌─┐│└┘` → `+-+|+`, one column for one column, so only the texture changes. The block cursor `█`
becomes `_`.

A module-level `_self_check()` proves the glyph table's shape at **import** time — every glyph has 5
rows, all of one length, containing only the three block characters and spaces — so a data-entry
typo is a hard failure before a single frame is drawn, rather than a ragged banner in a screenshot.

**One thing neither the code nor the launcher can fix:** a Windows console still set to *Raster
Fonts* has no glyph for a full block and draws a hollow rectangle, even though the code page encodes
it fine. Encoding and font are separate questions and only the first is answerable from inside the
process. `ForgeLoop.cmd` says so in its own comments. Switch the console font to Consolas or use
Windows Terminal.

### The shrink order

A TUI that corrupts below 80×24 is a broken TUI, so the frame gives things up in a fixed, *ordinal*
sequence — being at a rung means every rung below it is already gone.

| Rung | What goes | Why it goes here |
|---|---|---|
| 1 `NO_VERSION` | the dim version line | the least informative thing on screen; `--version` still has it |
| 2 `NO_BLANKS` | the reserved vertical rhythm | blank rows buy the most height for the least information |
| 3 `NO_DESCRIPTIONS` | descriptions; the list reflows into a multi-column `/command  chord` grid | buys the most rows without losing a single command — ten rows become three at 100 columns |
| 4 `TEXT_TITLE` | the 5-row block wordmark collapses to one row of plain text | four rows recovered, still identifiably ForgeLoop |
| 5 `TRIM_COMMANDS` | the grid is truncated from the end, one entry at a time | five visible commands beat none |
| 6 `BARE` | the input box loses its border, becoming one prompt row | the box is decoration around the thing that must never vanish |

Rung 2 is not a ban, it is a suspended *reservation*: if a rung above frees more rows than it needed
— rung 3 reflowing ten rows into three — the first two go back into the rhythm before any becomes
headroom. Giving up a reservation under pressure is thrift; refusing to spend the windfall on the
thing you gave up is dogma.

Below even rung 6, a final clamp keeps the **bottom** of the frame, because the bottom is the
functional half. At one row you get the status bar and nothing else.

Two constraints sit **outside** that ladder, because they are *width* constraints and the ladder
orders height. The block wordmark is replaced by the text title whenever it is wider than the
terminal (`logo.width("FORGELOOP")` is 53, so this fires below 53 columns), and the descriptions are
dropped whenever the block cannot hold at least `MIN_DESCRIPTION_WIDTH` = 8 columns of description.
Treating those as rungs would mean a narrow-but-tall terminal losing its version string for no
reason at all.

Real captures of the ladder in motion:

```
$ ... --columns 80 --lines 16          # rung 3: descriptions gone, list is a grid
             #####  ###  ####   #### ##### #      ###   ###  ####
             ...
       /help      ctrl+x h    /models    ctrl+x m    /serve     ctrl+x s
       /setup     ctrl+x e    /status    ctrl+x t    /doctor    ctrl+x d
       /sessions  ctrl+x i    /connect   ctrl+x c    /compact   ctrl+x o
       /quit      ctrl+x q

  +--------------------------------------------------------------------------+
  | > _                                                                      |
  +--------------------------------------------------------------------------+
enter send   ctrl+x h help                                      no model running

$ ... --columns 60 --lines 12          # rung 4: block wordmark -> text title
                         FORGELOOP

         /help      ctrl+x h    /models    ctrl+x m
         /serve     ctrl+x s    /setup     ctrl+x e
         /status    ctrl+x t    /doctor    ctrl+x d
         /sessions  ctrl+x i    /connect   ctrl+x c
         /compact   ctrl+x o    /quit      ctrl+x q

  +------------------------------------------------------+
  | > _                                                  |
  +------------------------------------------------------+
enter send   ctrl+x h help                  no model running

$ ... --columns 40 --lines 6           # rung 5: grid trimmed to one entry
               FORGELOOP
          /help      ctrl+x h
  +----------------------------------+
  | > _                              |
  +----------------------------------+
                        no model running

$ ... --columns 30 --lines 3           # rung 6: BARE — no box, just a prompt
          FORGELOOP
> _
              no model running
```

The last thing `render_home` does is check every row against the width and, for any row still too
wide, replace it with a truncated **unstyled** copy. That net should never fire. When it does it
trades one row's colour for the guarantee that nothing wraps — a wrapped row corrupts every row
below it; a grey row does not.

---

## Chat

Type anything that does not start with `/` and press enter. The transcript replaces the splash, and
the frame becomes: scrollback on top, input box, status bar. Roles are marked in a two-column
gutter, always exactly two columns so the prose stays in one column: `> ` for what you typed (in the
accent, matching the prompt), two spaces for the model and for system notes, `! ` for errors.

### When a fleet model is serving

> **Read this first: as of this commit a live chat turn fails on the first request**, because
> `StreamingChatClient.stream` passes its timeout to `urlopen` positionally, where the parameter is
> `data`. Details and the fix are in [Limitations](#limitations). Everything described in this
> section is otherwise correct and verified — the capture below was produced against a real local
> SSE server with that one argument corrected.

Point the window at an OpenAI-compatible endpoint — `--base-url http://127.0.0.1:8080/v1`, or
`FORGELOOP_TUI_BASE_URL` — and the answer streams in:

```
  > what is 2 + 2?
    Four. Two plus two is four in every base above four.
  +--------------------------------------------------------------------------+
  | > _                                                                      |
  +--------------------------------------------------------------------------+
enter send   ctrl+x h help              1 key  127.0.0.1:64513  qwen2.5-coder-7b
```

The client is `StreamingChatClient`, a **subclass** of the repo's existing
`OpenAICompatibleProvider` rather than a third HTTP client, so the three rules that must have one
owner — the endpoint is `{base_url}/chat/completions`, the trailing slash is normalised away, the
key becomes `Authorization: Bearer` — cannot drift between the blocking and streaming paths. It
parses server-sent events (`data: {json}` lines, terminated by `data: [DONE]`), tolerating three
delta shapes that are all in the wild (`choices[0].delta.content`, `choices[0].text`,
`choices[0].message.content`) and **skipping** a malformed `data:` line rather than raising — one
corrupt frame in the middle of a good answer should cost that frame, not the answer.

There is a non-guessed fallback: some OpenAI-compatible servers ignore `"stream": true` and answer
with an ordinary JSON body. Because that body contains no `data:` lines the SSE path yields nothing,
and the whole body is then parsed and yielded as one fragment. The user sees a reply that arrives
all at once instead of an empty pane and a mystery — and because the fallback only runs when the SSE
path produced nothing, it can never double-emit a stream that did work.

Ordering is deliberate: the question is added and the frame drawn **before** the request is made, so
the screen shows what was asked while the model thinks. Redraws are throttled to
`STREAM_REDRAW_INTERVAL` = 0.05 s (20 fps), with one forced redraw at the end so the last token
never waits for a tick. `CONTEXT_MESSAGES` = 20 messages of history are replayed, with the system
prompt prepended each turn rather than stored in the history — so trimming the tail can never trim
the system prompt away.

There are **no retries**, on purpose. A stream that failed halfway has already yielded fragments the
user has already seen, and replaying it would print them twice.

Two failure messages you will actually see. An empty reply:

```
  ! the endpoint accepted the request and returned no text —
    check that a model is actually loaded behind it
```

and a transport failure, which is reported with the exception's own class and text rather than
swallowed — a chat pane that silently shows nothing after a question is one the user retypes into
twice before concluding the program is broken.

### When one is not

The status bar says `no model running`, and a chat turn gets this and nothing else:

```
  > what is 2+2?
  ! no model is running, so there is nothing to answer you. start one with
    /serve, or run `forgeloop fleet serve <model>` in a shell, then point this
    window at it with --base-url.
```

**It never answers the question.** `build_chat_client()` returns `None` — rather than a client that
would fail on first use — precisely so the absence of an endpoint is a state the UI *reports*
before someone types and waits, not an error it discovers afterward. A chat UI that produces text
when no model is attached is a chat UI that will eventually produce a confident answer from nowhere.

`/status`, `/sessions` and `/connect` hold the same line:

* `/status` reports the endpoint it was pointed at and whether a client exists for it. It does
  **not** probe the endpoint's health — a status command that blocks for a TCP timeout is a status
  command that makes the UI look hung.
* `/sessions` says `ForgeLoop keeps no registry of running servers — a fleet session lives and dies
  with the process that started it, so there is nothing else to list.` Listing "sessions" by
  scanning for listening ports would report anything on the machine that answers, which is a
  different and much less true statement.
* `/connect` prints the base URL and the environment variables, and **never a key**: the fleet
  keystore holds digests and cannot hand one back. It shows the key *count* so that "the endpoint is
  up and nothing can reach it" is visible rather than mysterious.
* `/compact` does **not** summarise, despite its description. It drops the replayed history and the
  pane and says exactly how much went: `context cleared: N messages and M lines dropped. nothing was
  summarised — the history is gone, not compressed.` Summarising needs a model, costs a round trip,
  and produces a summary whose fidelity nobody checked — which would then be replayed as if it were
  what was said.

---

## Packaging: the two paths

|  | `packaging\ForgeLoop.cmd` | `forgeloop.exe` |
|---|---|---|
| **Needs on the target** | a Python ≥ 3.10, and the checkout | nothing |
| **Ships as** | one 7 KB text file inside the repo | one binary, tens of megabytes |
| **Build step** | none | `pip install -e ".[build]"`, then `python packaging/build_desktop.py` — minutes, and per platform (PyInstaller cannot cross-compile) |
| **Updates** | `git pull` and it is current | rebuild and redistribute |
| **Startup** | as fast as your Python (~3 s here) | ~8 s **every launch**, measured — see Limitations |
| **Failure mode** | prints why, and pauses so you can read it | `ModuleNotFoundError` from inside a frozen archive |
| **Antivirus** | none — it is a batch file | unsigned binary; see below |
| **Platforms** | Windows only (it is `cmd.exe`) | one build per OS/arch |

**The `.cmd` launcher is the reliable one. The `.exe` is the convenient one.** That is the honest
summary and it should not be softened. The batch file has no build step to go wrong, no bundle whose
contents can be incomplete, no signature to be missing, and its whole error surface is text it
prints and then pauses on. What it cannot do is remove the Python requirement, and removing the
Python requirement is the entire reason the executable exists.

### Why the exe's import list is hand-written

PyInstaller builds its bundle by statically walking `import` statements from the entry script. That
is sound for a program whose imports are at module scope, and ForgeLoop is not that program:
`forgeloop/fleet/cli.py` imports nearly every fleet module from *inside* the function that needs it,
deliberately, so `forgeloop --help` does not pay for the hardware profiler. `providers/registry.py`
does the same per backend. The static walk sees none of it.

If the list is wrong, the failure is specific and nasty: **the executable builds, starts, and draws
the home screen perfectly**, then fails days later on a user's machine the first time they type a
command whose module was never bundled. So `HIDDEN_IMPORTS` in `forgeloop.spec` is explicit — 33
entries in three groups — rather than a `collect_submodules('forgeloop')` wildcard, because a
wildcard hides the fact that a decision is being made. Group 3 is the interesting one: three modules
reached by *name* through `importlib`, so neither PyInstaller nor an AST scan can see them
(`fleet.gateway`, `fleet.gateway.anthropic`, `fleet.runtimes.llamacpp` — the last imported purely
for its registry side effect).

`EXCLUDES` is the mirror image, and it exists so "we forgot it" and "we decided against it" cannot
be confused. `rich` is excluded because `fleet/cli.py` falls through to an aligned plain-text table
with identical columns, and bundling a rendering library to make a table marginally nicer is not
worth the megabytes in a binary whose whole selling point is that a non-developer downloads one
file. The provider SDKs and the local-inference stack (`torch`, `transformers`, and everything they
drag in) are excluded for the same reason and a stronger one — gigabytes, and every entry point into
them is already behind an `ImportError` guard with an actionable message.

`data/fleet/models.json` is bundled to `data/fleet` inside the archive, which is exactly where
`catalog.builtin_catalog_path()`'s existing `parents[2]` lookup will find it from a `__file__`
pointing into `sys._MEIPASS`. **Nothing in `forgeloop/` is changed to accommodate the bundle.**

### The unsigned-exe antivirus caveat

Read this before shipping the binary to anyone.

`forgeloop.exe` is **unsigned**. A freshly-built, unsigned, one-file PyInstaller executable is a
shape that heuristic scanners are suspicious of by construction: it is a small bootloader that
unpacks an archive into a temp directory at runtime and executes Python from it, which is a
behavioural fingerprint it shares with actual packers. SmartScreen will warn on first run
("Windows protected your PC" → *More info* → *Run anyway*), and some scanners will quarantine it
outright. Expect false positives; they are not evidence that anything is wrong, and they are also
not something you can argue with on a user's machine.

The spec makes the two choices that keep this as small as it can be made without a certificate, and
both are decisions rather than defaults:

* **`upx=False`.** UPX compression is the single most reliable way to turn an unsigned executable
  into an antivirus false positive — a packed entry point is exactly what heuristic scanners look
  for. A few extra megabytes is a much better trade than a binary Defender quarantines.
* **`strip=False`**, because `strip` needs binutils, which a Windows box does not have.

`console=True` is likewise mandatory rather than a default: this program *is* a terminal UI, and a
windowed build would have no stdout to draw on and no stdin to read keys from.

The real fix is an Authenticode certificate and enough downloads to build SmartScreen reputation.
Neither is in this repo. **Until then, the `.cmd` launcher is the path to hand someone who cannot
afford a scary dialog**, and that is why it exists alongside a build that does more.

---

## Limitations

Everything here is a real property of the code as it stands, not a caveat added for safety. Most
would otherwise be reported as bugs.

**A live chat turn currently fails on the first request.** `StreamingChatClient.stream` calls
`open_it(request, self.timeout)`, and with the default opener that is
`urllib.request.urlopen(request, 120)` — whose second *positional* parameter is `data`, not
`timeout`. Every real chat turn therefore dies with:

```
  ! the model endpoint failed: TypeError: message_body should be a bytes-like
    object or an iterable, got <class 'int'>
```

The 629 tests pass because they inject a fake `opener` and never exercise `urlopen`. The SSE parser,
the transcript, the wrapping and the status bar are all correct — with the call written as
`urlopen(request, timeout=self.timeout)` the streamed frame shown in [Chat](#chat) is what you get.
This is a one-word fix in `forgeloop/tui/app.py` and it is not made here, because this pass owns
documentation only.

**The one-file exe takes about eight seconds to start — every launch, not just the first.**
Measured on the machine that built it (Windows 10, Defender on, warm disk), three runs each:

```
dist\forgeloop.exe --once --plain          8.9 s, 7.8 s, 7.8 s
python -m forgeloop.tui.app --once --plain  3.01 s, 3.00 s, 2.77 s
```

This is inherent to a one-file build, not a mistake in the spec: the bootloader extracts the whole
26 MB archive to a fresh `%TEMP%\_MEI<pid>` directory on **every** run — `self-check` prints the
path it is running from — and on Windows an on-access antivirus scan of those freshly-written files
is charged to the same launch. A user who double-clicks and waits eight seconds for a wordmark will
report that as a hang. The mitigations, none of which is applied today, are a one-*folder* build
(`--onedir`: extracts once at install time, starts in well under a second, but is a folder rather
than the single file that makes the exe worth having), a `runtime_tmpdir` pinned to a stable
location so the extraction is cached, or an AV exclusion. **The `.cmd` launcher does not have this
problem at all**, which is one more reason it is the one to hand somebody.

**No mouse support at all.** No SGR mouse reporting is enabled and no mouse sequence is parsed.
Clicking does whatever your terminal emulator does on its own (usually a text selection). There is
no click-to-place-cursor and no click-to-run-a-command.

**No scrollback search, and no scrollback paging.** The transcript pane always shows the **tail** —
which is where a streaming reply is — and there is no way to scroll up inside the app. `pageup` and
`pagedown` are parsed and then ignored. `MAX_TRANSCRIPT_LINES` = 2000 lines are kept, dropped from
the front. Saying so is better than a scrollbar that does not move. With `--no-alt-screen` the
frames land in your terminal's own scrollback, which is the workaround available today.

**Full redraws, no damage tracking.** Every frame rebuilds the entire screen as one string and
writes it with a single `write()` and `flush()`. There is no dirty-rectangle model and no cell
diffing. At this size that is the right trade — an 80×24 frame is under 2 KB plain and about 6 KB
coloured — and the single write buys atomicity unconditionally: a frame cannot be interleaved with
anything else writing to the terminal, so there is no state where half the old screen and half the
new one are visible. The cost is bytes on a slow link: on a laggy SSH session, per-keystroke full
redraws are noticeably heavier than a damage model would be.

**A generation cannot be interrupted from the keyboard.** The loop is single-threaded, and while a
reply streams it is not reading keys. The only ways out are the endpoint finishing or the timeout
(120 s default) expiring. The fix is a reader thread and a cancellation token, which is a different
design with its own failure modes (a half-written frame from two writers, a torn transcript).

**Pasting multiple lines on Windows sends multiple turns.** Where the terminal supports bracketed
paste, a multi-line paste arrives as one event and the newlines become spaces, with a system note
saying so. The `msvcrt` path **never sees the bracketing sequence** — `getwch` reads the console's
translated key stream — so a paste arrives as ordinary characters: three pasted lines type line one,
press Enter, type line two, press Enter. That is a property of the console API, not of the parser;
the honest fix is a source built on `ReadConsoleInputW` with `ENABLE_VIRTUAL_TERMINAL_INPUT`.

**The input is one line.** No multi-line composition, no soft wrap in the box. Long lines scroll
horizontally with the caret; newlines in a paste are flattened to spaces.

**Four of the ten commands are not wired.** `/models`, `/serve`, `/setup` and `/doctor` print the
shell command that does the job. This is stated in the UI itself rather than being a silent no-op,
but it is still four keys out of ten that do not do the thing their description says.

**`HomeState.notice` is dead in the interactive path.** `screen.py` renders a one-line notice above
the input box; `App.home_state()` never populates it. Transient messages go into the transcript
instead. The field is exercised by tests and by direct `render_home` callers, and by nothing a user
can reach.

**Resize is polled on Windows.** POSIX has `SIGWINCH` and gets an immediate redraw; Windows has no
such signal, so the size is polled every `RESIZE_POLL_SECONDS` = 0.25 s by giving the key read that
deadline. A Windows resize can therefore be up to a quarter second late. The poll runs on both
platforms as a backstop for a `SIGWINCH` that arrives while blocked inside a read.

**Ambiguous-width characters are counted as one column.** `visible_len` uses
`unicodedata.east_asian_width` and treats `A` (ambiguous) as one column, which is correct in a
Western locale and wrong in a CJK one. The block-element characters the wordmark and cursor are made
of are ambiguous-width, so **in a CJK locale a terminal may render them double-width and the
centring will be wrong by a factor of two on those rows**. There is no in-process fix; it is stated
so the failure is recognisable rather than mysterious.

**`ctrl+x` is not free everywhere.** Some terminal multiplexers and IDE-embedded terminals intercept
it. Nothing in the process can detect that, and there is no user-configurable leader yet.

**Over a slow link, an arrow key can be read as three keys.** `ESCAPE_TIMEOUT` is 50 ms — comfortably
above the microseconds between the bytes of a real `ESC [ A` burst, comfortably below the tenth of a
second a human needs between `Esc` and `a`. On a congested SSH or serial connection a sequence's
bytes can straddle that window. Every terminal application reading raw escapes has this failure
mode; the alternative makes a bare `Esc` unusable.

**The frame does not paint the background.** The dark field is *your terminal's* background in a
tokyonight profile. Emitting a background colour on every row would fight with a terminal configured
differently and leave a coloured rectangle where the frame is shorter than the scrollback. The
`background` and `selection` roles are consequently unused by the renderer.

**Only ten commands fit the scheme.** The single-letter chord space is 26 wide; a registry that grows
past the alphabet needs a second leader or two-letter chords. `_self_check` raises rather than
silently reusing a letter, so this becomes an `ImportError`, not a collision.

**`resolve_interpreter` cannot tell a populated venv from an empty one.** A `.venv` that exists but
was never installed into resolves happily and then fails at `import pydantic`. Detecting it would
mean *running* the candidate, which the batch file does for the `PATH` fallbacks (where a Store stub
would otherwise be picked) and deliberately not for the venv, where a slow probe on the happy path
buys nothing.

**`packaging/README.md` is referenced but absent.** `build_desktop.py` prints "Read
packaging/README.md before handing it to anyone" after every successful build, and
`forgeloop.spec` cites it for the signing caveat. The file is not in the tree.

**`dist/` and `build/` are not in `.gitignore`.** A build leaves a 26 MB untracked `dist/` and a
PyInstaller work tree in `build/`, both of which `git status` will offer to commit.

**The build cannot cross-compile, and does not sign.** PyInstaller builds for the platform it runs
on, so a Windows `.exe` needs a Windows machine and each platform needs its own build. Nothing in
the repo signs the artefact; see the antivirus caveat above.

---

## See also

* **[LOCAL_FLEET.md](./LOCAL_FLEET.md)** — how a model gets running on this machine in the first
  place, which is what `/serve` and `/models` defer to.
* **[SETUP_ASSISTANT.md](./SETUP_ASSISTANT.md)** — `forgeloop fleet setup`, the guided conversation
  `/setup` defers to.
