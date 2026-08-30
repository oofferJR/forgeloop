# Packaging ForgeLoop for someone who does not open terminals

Two ways to start ForgeLoop's terminal UI without typing a command. They are independent on
purpose: one of them cannot break the other, and the fragile one is not the one you have to use.

| | `ForgeLoop.cmd` | `forgeloop.exe` |
|---|---|---|
| Build step | none | ~5 minutes, needs PyInstaller |
| Needs Python on the machine | yes | no |
| Starts in | ~4 s (measured, see below) | ~12 s (measured, see below) |
| Ships as | the whole checkout | one 26 MB file |
| Antivirus opinion | none | see [the caveat](#the-antivirus-caveat-read-this-one) |

**If you are not sure which you want, use `ForgeLoop.cmd`.** It works right now, it starts three
times faster, and nothing about it can fail in a way that needs a rebuild to diagnose. The `.exe`
exists for the one case the batch file cannot serve: handing ForgeLoop to somebody who does not have
Python and is not going to install it.

Everything here is Windows-first because Windows is the target. On Linux and macOS there is no
discovery problem to solve — run `python -m forgeloop.tui.app` and you are done.

---

## 1. `ForgeLoop.cmd` — double-click it

Open the `packaging` folder in Explorer and double-click **ForgeLoop.cmd**. That is the whole
procedure. If you want it somewhere more convenient, right-click it → **Copy**, then
**Paste shortcut** onto your desktop or into your Start menu — a *shortcut*, not a copy. The file
finds the rest of ForgeLoop by looking one folder up from itself, so a copy sitting on its own on
the desktop has nothing to find. (It notices, and says so, rather than failing mysteriously.)

**What it does, in order.** Works out the checkout's location from its own path — never from the
working directory, which Explorer does not guarantee. Switches the console to UTF-8 (code page
65001 plus `PYTHONIOENCODING`) so the block-letter wordmark renders as blocks instead of raising
`UnicodeEncodeError` halfway through the first frame. Finds a Python interpreter. Runs
`python -m forgeloop.tui.app`. Puts the code page back on the way out.

**Which Python it picks**, in order, stopping at the first hit:

1. `.venv\Scripts\python.exe` inside the checkout
2. `venv\Scripts\python.exe` inside the checkout
3. `py -3` on `PATH`
4. `python` on `PATH`

The checkout's own virtual environment wins over anything on `PATH` unconditionally, because a
system Python that happens to be first on `PATH` is very unlikely to be the one ForgeLoop's
dependencies were installed into — and picking it turns a working checkout into
`ModuleNotFoundError: pydantic`, which from the user's side reads as "I double-clicked it and it
broke". The two `PATH` fallbacks are probed by *running* them rather than located with `where`,
because `where python` succeeds on a machine whose only "python" is the Microsoft Store's
app-execution stub, and running that stub opens the Store.

That search order lives in two places — this batch file, and `VENV_CANDIDATES` /
`FALLBACK_COMMANDS` in [`launcher.py`](launcher.py) — because the batch file has to find Python
before any Python can run. `tests/test_packaging.py` reads the list back out of the `.cmd` and
fails if the two have drifted.

**If something goes wrong, the window stays open.** Three failure paths end in `pause`: the file was
copied out of the checkout, no Python was found, and ForgeLoop exited non-zero. The success path
does not pause — quitting a program should close its window. Without that distinction a failure is a
console window that appears and vanishes in a fifth of a second.

**Requirements.** Python 3.10 or newer, with ForgeLoop's dependencies (`pydantic`, `pyyaml`)
installed into whichever interpreter gets picked. From the checkout:
`.venv\Scripts\python.exe -m pip install -e .`

**Arguments are forwarded.** `ForgeLoop.cmd --plain` runs the accessible/legacy path (no colour,
ASCII glyphs, no alternate screen). `ForgeLoop.cmd --help` lists the rest.

**Uninstall.** Delete any shortcuts you made. There is nothing else — the file writes nothing,
installs nothing, and changes no setting that outlives the window.

---

## 2. `forgeloop.exe` — one file, no Python needed

```
pip install -e ".[build]"
python packaging/build_desktop.py
```

Run it from anywhere; every path is derived from the script's own location. PyInstaller is in the
`build` extra and nowhere else — it is a build-time tool, ForgeLoop's runtime dependencies stay
`pydantic` + `pyyaml`, and nothing under `forgeloop/` imports it. Without it the script prints the
install line above and exits 2, having changed nothing.

**Measured on the development machine** (Intel i7-10750H, 32 GB, Windows 10, Python 3.12.2,
PyInstaller 6.13.0, real-time antivirus on). Your numbers will differ; these are here so you know
what "normal" looks like rather than as a promise.

| | |
|---|---|
| Output | `dist\forgeloop.exe` |
| Size | 25.9 MiB (27,118,747 bytes) |
| Build time | 316 s warm, 372 s from a cold cache |
| Launch time | median 12.0 s (8.6–12.5 s over five runs) |

**"Built" means "verified".** PyInstaller almost never fails: it emits warnings into a build log
thousands of lines long, writes a valid executable, and exits 0. That executable then starts, draws
a flawless home screen, and dies with `ModuleNotFoundError` the first time a user reaches a lazily
imported code path — days later, on their machine. So the build script runs the binary it just
produced and only reports success if both of these pass:

* `forgeloop.exe --once --plain --columns 100 --lines 30` exits 0 and the frame contains the
  wordmark, the command list, the version string and the status bar. Four landmarks from four parts
  of the layout, rather than a golden file that would need regenerating every time somebody edits a
  command description.
* `forgeloop.exe self-check` exits 0, having imported the fleet and loaded
  `data/fleet/models.json` **from inside the bundle**. This is the probe that catches a missing data
  file, which the frame render cannot: a bundle with no catalogue renders perfectly.

Both probes run with `PYTHONPATH` and `PYTHONHOME` stripped, so a build run inside the checkout
cannot accidentally satisfy `import forgeloop` from the source sitting next to it and report a
passing verification for a bundle containing none of it.

If a probe fails, the script prints the failing output and points at the two likely causes: a lazy
import missing from `HIDDEN_IMPORTS` in [`forgeloop.spec`](forgeloop.spec), or a data file that did
not make it in. `pytest tests/test_packaging.py` checks the first of those against a live scan of
the source, in four seconds, without building anything.

**Using it.** Double-click `dist\forgeloop.exe`, or run it from a terminal. It also carries the
fleet:

```
forgeloop.exe                      the terminal UI
forgeloop.exe --plain              conhost-safe: no colour, ASCII glyphs
forgeloop.exe fleet scan           profile this machine
forgeloop.exe fleet recommend      models this machine can actually run
forgeloop.exe self-check           prove the bundle is intact; prints the stdout encoding
```

`self-check` is worth knowing about. It reports the stdout encoding and the wordmark decision that
follows from it, which turns "why is my logo made of hashes" — the most common and least obvious
Windows problem here — into one command.

**Re-running the build is safe.** `--noconfirm` overwrites `dist\forgeloop.exe`, and PyInstaller's
analysis cache in `build\pyinstaller` makes the second build faster. Pass `--clean` after editing
the spec's import list if you want to be certain the change took. The one thing a re-run cannot
survive is Windows file locking: close any running `forgeloop.exe` first.

### The antivirus caveat (read this one)

An unsigned one-file PyInstaller executable **does** get flagged, and not rarely. This is not a
hypothetical.

* **SmartScreen** will show "Windows protected your PC" on first run for a binary with no reputation
  and no publisher. The user has to click *More info* → *Run anyway*. Many will not.
* **Defender and third-party scanners** sometimes quarantine PyInstaller output outright. The
  bootloader's unpack-and-execute shape is genuinely similar to a malware dropper, so the heuristics
  are not being unreasonable — they are recognising a real pattern that ForgeLoop happens to share.
* The build deliberately does **not** use UPX compression (`upx=False` in the spec), because a
  packed entry point is the single strongest trigger for those heuristics. Several megabytes is a
  much better trade than a binary that gets deleted.

**The actual fix is code signing** — an Authenticode certificate from a CA, applied with
`signtool`. This repository has no certificate and this script does not sign anything. Until then,
if you are handing the file to someone: tell them in advance that they will see the SmartScreen
prompt, or send them the checkout and `ForgeLoop.cmd` instead.

### The other caveats

* **Every launch unpacks the archive**, not just the first one. A one-file build extracts ~26 MB
  into a fresh `%TEMP%\_MEIxxxxxx` on each run and deletes it on exit — the directory has a
  different name every time, which is how you can tell. That is where the ~12 s goes, and it does
  not improve with repetition: across five consecutive runs the times were 8.6, 9.3, 12.4, 12.5 and
  12.0 seconds, so if anything it got slower. The source path starts in ~4 s on the same machine,
  which is most of why `ForgeLoop.cmd` is the recommended route. A `--onedir` build avoids the
  per-launch extraction entirely at the cost of shipping a folder instead of a single file; that is
  a change to the `EXE(...)` call in the spec, and it has not been built or measured here, so no
  number for it is quoted.
* **The executable ignores every `PYTHON*` environment variable.** PyInstaller initialises CPython
  from an isolated configuration, so `PYTHONIOENCODING=utf-8` in front of `forgeloop.exe` does
  nothing — unlike the batch-file path, which relies on it. The frozen entry point therefore forces
  UTF-8 on stdout itself, so both paths produce identical output. Mentioned because it is
  surprising, and because it is the first thing you would reach for if the wordmark looked wrong.
* **PyInstaller cannot cross-compile.** A Windows `.exe` must be built on Windows, a macOS binary on
  macOS. There is no flag for this.
* **`configs/models.yaml` is not bundled**, only `data/fleet/models.json`. The `forgeloop.exe fleet`
  subcommands work fully; a `provider: fleet` entry resolved through a `models.yaml` needs the
  checkout. If you need that from the executable, add the file to `DATA_FILES` in the spec — the
  test that checks the data list will tell you if the destination is wrong.
* **Launch time varies more than you would expect.** The spread above (8.6 s to 12.5 s for the same
  command on the same machine, minutes apart) is real-time antivirus inspecting 26 MB of freshly
  extracted files, and it is not something the build can control. Quoted as a range rather than an
  average because a user who was told "9 seconds" and waits 12 concludes something is wrong.

**Uninstall.** Delete `dist\forgeloop.exe`. Delete `build\pyinstaller` to reclaim the analysis
cache. Stray `%TEMP%\_MEIxxxxxx` folders are left behind only by a run that was killed rather than
closed, and are safe to delete. Nothing is written to the registry, nothing is added to `PATH`, and
no service is installed.

---

## 3. `windows_terminal_profile.json` — optional polish

**Be clear about what this does and does not do.** The TUI sets its own colour for every cell it
draws, so this fragment does **not** change how ForgeLoop looks. What it changes is the window
*around* ForgeLoop: the default background behind the frame, the title-bar tint, the tab colour, the
font, the padding, and the colours any *other* program in that tab uses. It is polish. ForgeLoop
looks correct without it.

**Install it.** Copy the file to:

```
%LOCALAPPDATA%\Microsoft\Windows Terminal\Fragments\ForgeLoop\forgeloop.json
```

Create the `Fragments\ForgeLoop` folders if they are not there. Restart Windows Terminal. A new
**ForgeLoop** profile appears in the new-tab dropdown.

**Edit one line first.** The profile's `commandline` ships as a deliberately fake placeholder:

```json
"commandline": "cmd.exe /k \"C:\\path\\to\\forgeloop\\packaging\\ForgeLoop.cmd\""
```

Replace that path with your actual one, keeping the doubled backslashes (JSON escaping). It is a
visibly fake placeholder rather than a plausible-looking guess so that forgetting to edit it fails
obviously, and so no real machine's directory layout ends up committed to the repository.

**The palette is generated, not typed.** Every colour comes from `forgeloop/tui/theme.py` —
`tests/test_packaging.py` imports `TOKYONIGHT`, rebuilds the scheme, and fails if the committed JSON
differs by a single digit. Regenerate it after a theme change with:

```
python packaging/build_desktop.py --write-terminal-profile
```

**One honest gap.** The theme has eleven semantic roles; a Windows Terminal scheme needs eighteen
values or it is silently discarded and the profile falls back to Campbell. The mapping is documented
in `terminal_scheme()` in [`build_desktop.py`](build_desktop.py). The visible consequence: the theme
has no magenta or cyan role, so both are assigned the accent blue rather than being invented, and a
program run in this profile that emits ANSI magenta or cyan — `git diff`, a colourised `ls` — will
render those as blue. If that bothers you, install a full tokyonight scheme from upstream; this
fragment exists to match ForgeLoop, not to be a general-purpose terminal theme.

The font is **Cascadia Mono**, which ships with Windows Terminal and has real glyphs for `U+2588
FULL BLOCK` and the box-drawing range the input frame is made of. That is the entire font
requirement — the wordmark and the border are the only characters here a font can get wrong.

**Uninstall.** Delete the file and restart Windows Terminal. Because it is a *fragment* rather than
a settings edit, your own `settings.json` was never touched and there is nothing to undo in it.

---

## What is in this folder

| File | |
|---|---|
| `ForgeLoop.cmd` | the double-click launcher; no build required |
| `launcher.py` | the interpreter-search specification the `.cmd` is tested against, and the frozen executable's entry point |
| `build_desktop.py` | builds `forgeloop.exe`, verifies it, and regenerates the terminal profile |
| `forgeloop.spec` | the PyInstaller recipe: hidden imports, exclusions, data files |
| `windows_terminal_profile.json` | generated Windows Terminal fragment |
| `README.md` | this file |

Nothing here is installed as part of the `forgeloop` package — `[tool.setuptools.packages.find]`
includes `forgeloop*` only, and none of this runs at ForgeLoop runtime.

## Tests

```
.venv\Scripts\python.exe -m pytest tests/test_packaging.py -q -p no:anchorpy
```

44 tests, about four seconds. **They never run PyInstaller** — a real build takes five minutes and
would make the suite unusable. What they check instead is everything that decides whether a build
will be correct, and everything that goes stale silently: the interpreter search across
present/absent cases, the batch file against its Python specification, the spec's hidden-import list
against a live AST scan of `forgeloop/fleet/cli.py` and `forgeloop/providers/registry.py`, the
terminal palette against the imported theme, and that `build_desktop.py` refuses politely with no
PyInstaller installed.

The real build is the separate command in section 2, and it verifies itself.
