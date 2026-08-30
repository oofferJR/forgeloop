"""ForgeLoop's friendly front-end — a branded home screen, live status dashboard, a discoverable
command guide, an interactive menu, and an environment ``doctor``.

ForgeLoop has a deep subcommand surface (run / generate / loop / bench / verify-verifier / assess /
train / format-data / process-data / replay / ingest ...). Power users love a flag-rich CLI; new
users bounce off it. This module is the approachable layer on top — it never replaces a subcommand,
it just makes the whole surface visible and inviting (inspired by the polish of modern terminal
agents like opencode).

Design constraints (match the rest of the repo):
  * PURE orchestration — imports nothing heavy (no torch/transformers). ``rich`` is used when present
    (it already ships in this env) and the whole module DEGRADES GRACEFULLY to clean plain text when
    rich is absent or the output is not a TTY. Windows-safe (rich auto-inits colorama).
  * ADDITIVE — every existing subcommand behaves exactly as before. The only new surface is the
    no-argument home screen and the ``ui`` / ``status`` / ``doctor`` subcommands.
  * Fast — the home screen imports nothing slow. Dependency presence is probed with
    ``importlib.util.find_spec`` (never imported), so ``forgeloop`` renders instantly even though a
    real ``import torch`` would take seconds.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from forgeloop import __version__
from forgeloop.config import DATASET_DIR, PROJECT_ROOT, RUNS_DIR

# Amber/orange accent — ForgeLoop = a forge. Secondary text is dim; states use green/yellow/red.
ACCENT = "dark_orange"
DIM = "grey58"

# ASCII figlet wordmark — the FALLBACK used on a legacy/non-utf8 console (pure ASCII, always aligns).
_BANNER = r"""
 _____ ___  ____   ____ _____ _     ___   ___  ____
|  ___/ _ \|  _ \ / ___| ____| |   / _ \ / _ \|  _ \
| |_ | | | | |_) | |  _|  _| | |  | | | | | | | |_) |
|  _|| |_| |  _ <| |_| | |___| |__| |_| | |_| |  __/
|_|   \___/|_| \_\\____|_____|_____\___/ \___/|_|
""".strip("\n")

# Chunky BLOCK wordmark for utf-8 terminals (the "hot" look). Each glyph is 5 rows x 4 cols of full
# blocks; rows are assembled in code so alignment is guaranteed. Rendered TWO-TONE: FORGE dim, LOOP
# bright accent (like opencode's dim->bright wordmark).
_BLOCK = {
    "F": ("████", "█   ", "███ ", "█   ", "█   "),
    "O": ("████", "█  █", "█  █", "█  █", "████"),
    "R": ("███ ", "█  █", "███ ", "█ █ ", "█  █"),
    "G": ("████", "█   ", "█ ██", "█  █", "████"),
    "E": ("████", "█   ", "███ ", "█   ", "████"),
    "L": ("█   ", "█   ", "█   ", "█   ", "████"),
    "P": ("███ ", "█  █", "███ ", "█   ", "█   "),
}


def _block_word(word: str) -> list[str]:
    """Assemble one word into 5 EQUAL-WIDTH block-rows (letters separated by a 2-col gap).

    Every row is padded to the same width so the caller can center the block as a rigid unit —
    Rich's per-line center-justify strips trailing spaces and would misalign the rows otherwise."""
    rows = ["  ".join(_BLOCK[c][r] for c in word) for r in range(5)]
    w = max(len(r) for r in rows)
    return [r.ljust(w) for r in rows]


def _supports_unicode() -> bool:
    """True iff the ACTIVE stdout can encode our decorative glyphs. Evaluated LIVE (per render), not
    frozen at import — the stdout at import time can differ from the render sink (a captured StringIO
    reports no encoding, a redirected pipe may be cp1252, a real terminal is utf-8). A sink that can't
    encode the glyphs (encoding None or non-utf) gets clean ASCII, so we never emit a replacement char.
    """
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in enc


# Charset-aware decorations, chosen LIVE against the active stdout (see _supports_unicode): nice
# glyphs on a UTF-8 terminal, clean ASCII everywhere else (so a legacy/cp1252 console — or a captured
# sink with no encoding — never prints replacement chars).
def _mid() -> str:
    return " · " if _supports_unicode() else " - "   # middle-dot separator


def _dash() -> str:
    return "—" if _supports_unicode() else "-"        # em dash


def _tagline() -> str:
    return f"reward = reality {_dash()} a self-improving code-RL gym judged by the real toolchain"


# --- rich detection -------------------------------------------------------------------------------

def _console(force_plain: bool = False):
    """Return a rich Console, or None when rich is absent (caller falls back to plain print).

    rich is imported LAZILY so importing this module stays cheap and dep-free. Cached on the function.
    """
    if force_plain:
        return None
    cached = getattr(_console, "_cached", False)
    if cached is not False:
        return cached
    try:
        from rich.console import Console

        con = Console()
    except Exception:  # noqa: BLE001 — rich absent/broken -> plain text path
        con = None
    _console._cached = con  # type: ignore[attr-defined]
    return con


# --- status: cheap facts about the current project ------------------------------------------------

def _count_lines(path: Path) -> int:
    try:
        if not path.exists():
            return 0
        n = 0
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    n += 1
        return n
    except OSError:
        return 0


def _has(mod: str) -> bool:
    """True if a module is importable WITHOUT importing it (fast — never triggers torch's load)."""
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def collect_status(root: Path | None = None) -> dict:
    """Gather a cheap snapshot of the project for the status panel. No heavy imports, no network."""
    root = Path(root) if root else PROJECT_ROOT
    tasks_dir = root / "examples" / "tasks"
    example_tasks = sorted(tasks_dir.glob("*.yaml")) if tasks_dir.exists() else []
    ingested = tasks_dir / "ingested"
    ingested_tasks = sorted(ingested.glob("*.yaml")) if ingested.exists() else []

    runs = [p for p in RUNS_DIR.glob("*") if p.is_dir()] if RUNS_DIR.exists() else []

    dataset = DATASET_DIR
    sft = _count_lines(dataset / "sft.jsonl")
    dpo = _count_lines(dataset / "dpo.jsonl")
    repair = _count_lines(dataset / "repair.jsonl")

    is_git = (root / ".git").exists()
    torch_present = _has("torch")
    return {
        "version": __version__,
        "root": str(root),
        "is_git": is_git,
        "example_tasks": [p.name for p in example_tasks],
        "ingested_tasks": len(ingested_tasks),
        "runs": len(runs),
        "sft_rows": sft,
        "dpo_rows": dpo,
        "repair_rows": repair,
        "dataset_ready": (sft + dpo + repair) > 0,
        "models_cfg": (root / "configs" / "models.yaml").exists(),
        "deps": {
            "rich": _has("rich"),
            "torch": torch_present,
            "trl": _has("trl"),
            "peft": _has("peft"),
            "datasets": _has("datasets"),
            "e2b": _has("e2b"),
            "coverage": _has("coverage"),
        },
    }


# --- command guide: the whole subcommand surface, grouped by what you're trying to do -------------

# Each item: (command, one-line description, a copy-pasteable example).
COMMAND_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("Solve & measure", [
        ("run", "Solve one task through the agent loop (real verifier judges it)",
         "forgeloop run examples/tasks/python_empty_input.yaml"),
        ("run --best-of-n N", "Sample N candidate patches, keep the one the real verifier likes best",
         "forgeloop run <task.yaml> --best-of-n 4 --select-mode signature"),
        ("bench", "pass@1 / pass@k / best-of-N lift over a task set (the honest scoreboard)",
         "forgeloop bench --tasks <task.yaml> --k 3 --best-of-n 4"),
    ]),
    ("Grow the task pool", [
        ("generate", "Inject bugs into a PASSING repo to mint verified fix tasks",
         "forgeloop generate --repo examples/passing_repo --language python "
         "--checks \"python test_parser.py\" --out out/tasks"),
        ("loop", "Continuous gym: generate -> solve -> harvest [-> train]",
         "forgeloop loop --repo examples/passing_repo --checks \"python test_parser.py\" --out out/loop"),
        ("ingest", "Build tasks from SWE-bench instances or a GitHub issue",
         "forgeloop ingest --swebench instances.jsonl --out examples/tasks/ingested"),
    ]),
    ("Audit the judge (reward = reality)", [
        ("verify-verifier", "Fuzz a task's verifier with cheats it MUST fail + mutation kill-rate",
         "forgeloop verify-verifier --task examples/tasks/python_empty_input.yaml"),
        ("assess", "Graded oracle-strength score + admission verdict for a task",
         "forgeloop assess --task <task.yaml>"),
        ("verify-isolation", "Prove the sandbox seals git history + blocks network egress",
         "forgeloop verify-isolation --task <task.yaml>"),
    ]),
    ("Prep training data (offline)", [
        ("format-data", "Turn harvested runs into SFT + DPO training files",
         "forgeloop format-data --dedup"),
        ("process-data", "Per-attempt PROCESS credit from real per-check deltas (repair chains)",
         "forgeloop process-data"),
        ("replay", "Prioritized experience-replay buffer from the harvest (verified value first)",
         "forgeloop replay --alpha 1.0"),
    ]),
    # `setup` leads this group deliberately: it is the only entry that assumes you know nothing, and
    # it drives every other entry below it. Somebody who reads only the first line of this panel
    # still gets to a running model.
    ("Local fleet — run models on this machine", [
        ("fleet setup", "Talk to ForgeLoop and be walked to a running local model — start here "
                        "(the short spelling is `forgeloop setup`)",
         "forgeloop fleet setup"),
        ("fleet install", "Install the program that runs models — ForgeLoop picks the right build",
         "forgeloop fleet install"),
        ("fleet scan", "Profile this machine: processor, memory, graphics card, local server",
         "forgeloop fleet scan"),
        ("fleet recommend", "Which local models this machine can actually run well",
         "forgeloop fleet recommend --use-case code --top 3"),
        ("fleet search <query>", "Search the model hub, most trustworthy publisher first",
         "forgeloop fleet search \"qwen3 coder\""),
        ("fleet model <model>", "Which versions a model ships, how big each is, which ones fit",
         "forgeloop fleet model Qwen/Qwen3-8B-GGUF"),
        ("fleet plan <model>", "Exactly how ForgeLoop would run a model here — before downloading",
         "forgeloop fleet plan Qwen/Qwen3-8B-GGUF --version v2"),
        ("fleet serve <model>", "Download if needed, launch it, hand ForgeLoop a local endpoint",
         "forgeloop fleet serve Qwen/Qwen3-8B-GGUF --yes"),
        ("fleet serve --api-key", "Same, behind an API key, speaking BOTH the OpenAI and the "
                                  "Anthropic shapes — so other software can use it",
         "forgeloop fleet serve Qwen/Qwen3-8B-GGUF --api-key --yes"),
        ("fleet key new", "Mint a key for that endpoint — shown once, stored only as a hash",
         "forgeloop fleet key new --name \"opencode on this laptop\""),
        ("fleet key list", "Which keys exist, when they were last used, which are revoked",
         "forgeloop fleet key list"),
        ("fleet connect", "Copy-pasteable setup: OpenAI SDK, Anthropic SDK, curl, env vars",
         "forgeloop fleet connect --tool curl"),
        ("fleet optimize <model>", "Measure several settings and keep the fastest for this box",
         "forgeloop fleet optimize Qwen/Qwen3-8B-GGUF --budget 180"),
    ]),
    ("Train a specialist (needs a GPU box)", [
        ("train --dry-run", "Validate the training plan with NO torch (works anywhere)",
         "forgeloop train --dry-run"),
        ("train --grpo / --cipo", "RL against the verifier-grounded reward (trl>=0.14 + CUDA)",
         "forgeloop train --grpo --rl-task <task.yaml> --config configs/training.24gb.yaml"),
        ("train-verifier", "Train the ORM that ranks best-of-N candidates without executing",
         "forgeloop train-verifier --dry-run"),
    ]),
]


# --- rendering ------------------------------------------------------------------------------------

def _banner_lines() -> list[str]:
    return _BANNER.splitlines()


def _state_dot(ok: bool, con) -> str:
    mark = "*" if not _supports_unicode() else "●"  # ● when utf-8
    if con is None:
        return ("[on] " if ok else "[--] ")
    color = "green" if ok else DIM
    return f"[{color}]{mark}[/{color}] "


def render_home(root: Path | None = None, force_plain: bool = False) -> None:
    """The no-argument landing screen: wordmark, live status, a few headline commands, a hint."""
    con = _console(force_plain)
    st = collect_status(root)

    if con is None:
        _render_home_plain(st)
        return

    from rich.align import Align
    from rich.table import Table
    from rich.text import Text

    # --- wordmark: two-tone BLOCK on utf-8 (FORGE dim, LOOP bright), figlet fallback otherwise ---
    # Centered MANUALLY (identical left pad on every row) — Rich's per-line center-justify strips
    # trailing spaces and would stagger the block rows, so the wordmark must be positioned as a unit.
    width = con.width
    wm = Text()
    if _supports_unicode():
        forge, loop = _block_word("FORGE"), _block_word("LOOP")
        fw, lw = len(forge[0]), len(loop[0])
        pad = " " * max(0, (width - (fw + 3 + lw)) // 2)
        for i in range(5):
            wm.append(pad)
            wm.append(forge[i], style=f"bold {DIM}")
            wm.append("   ")
            wm.append(loop[i], style=f"bold {ACCENT}")
            wm.append("\n")
    else:
        lines = _banner_lines()
        bw = max(len(ln) for ln in lines)
        pad = " " * max(0, (width - bw) // 2)
        for ln in lines:
            wm.append(pad + ln + "\n", style=f"bold {ACCENT}")

    ver = Text(f"v{st['version']}   {_tagline()}", style=DIM, justify="center")

    # --- command list, opencode-style: command in accent, description dim ---
    cmds = Table.grid(padding=(0, 2))
    cmds.add_column(justify="right", style=f"bold {ACCENT}", no_wrap=True)
    cmds.add_column(style=DIM)
    # `forgeloop setup` is FIRST, and that ordering is the point of this list rather than an
    # accident of it. Everything else here assumes you already have a model to run tasks against;
    # setup is the one line that gets a person from "I just installed this" to a model running on
    # their own machine, and it is the only entry that needs no prior knowledge to type.
    for cmd, desc in (
        ("forgeloop setup", f"get a model running on this computer {_dash()} guided, start here"),
        ("forgeloop run <task>", f"solve a task {_dash()} the real verifier judges it"),
        ("forgeloop generate", "mint verified bug-fix tasks from a passing repo"),
        ("forgeloop bench", "pass@1 / pass@k scoreboard"),
        ("forgeloop verify-verifier", "audit a task's judge before you trust it"),
        ("forgeloop ui", "browse every command, grouped by goal"),
        ("forgeloop doctor", "check your environment"),
    ):
        cmds.add_row(cmd, desc)

    con.print("")
    con.print(wm)                      # already centered as a rigid unit (see above)
    con.print(Align.center(ver))
    con.print("")
    con.print(Align.center(cmds))
    con.print("")

    # --- footer status bar (full width): left hint, right live status ---
    d = st["deps"]
    rows = st["sft_rows"] + st["dpo_rows"] + st["repair_rows"]
    left = Text.assemble(("  forgeloop setup", ACCENT),
                         ("  to run a model on this machine", DIM))
    right = Text(
        f"{len(st['example_tasks'])} tasks{_mid()}{st['runs']} runs{_mid()}{rows} rows"
        f"{_mid()}train {'ready' if d['torch'] else 'GPU-gated'}  ",
        style=DIM)
    bar = Table.grid(expand=True)
    bar.add_column(justify="left")
    bar.add_column(justify="right")
    bar.add_row(left, right)
    con.print(bar, style="on grey15")


def _render_home_plain(st: dict) -> None:
    print("\n".join(_banner_lines()))
    print(f"  {_tagline()}")
    print(f"  v{st['version']}\n")
    print("status")
    print(f"  project : {st['root']} " + ("(git)" if st["is_git"] else "(no git)"))
    print(f"  tasks   : {len(st['example_tasks'])} example, {st['ingested_tasks']} ingested")
    print(f"  harvest : {st['runs']} runs; dataset rows sft={st['sft_rows']} dpo={st['dpo_rows']} "
          f"repair={st['repair_rows']}")
    print(f"  training: {'torch ready' if st['deps']['torch'] else 'torch not installed (GPU-gated)'}")
    print("\nquick start")
    print("  forgeloop setup            get a model running on this computer (start here)")
    print("  forgeloop ui               browse every command by goal")
    print("  forgeloop run <task.yaml>  solve a task (real verifier judges it)")
    print("  forgeloop bench --tasks <t>  score pass@1 / pass@k")
    print("  forgeloop doctor           check your environment")
    print("\n  tip: forgeloop <command> --help for any command.")


def render_status(root: Path | None = None, force_plain: bool = False) -> dict:
    """Print the status panel and return the raw dict (scriptable)."""
    con = _console(force_plain)
    st = collect_status(root)
    if con is None:
        _render_home_plain(st)
        return st
    from rich.panel import Panel
    from rich.table import Table

    grid = Table.grid(padding=(0, 2))
    grid.add_column(justify="right", style=DIM)
    grid.add_column()
    grid.add_row("version", st["version"])
    grid.add_row("project", st["root"])
    grid.add_row("git", "yes" if st["is_git"] else "no")
    grid.add_row("example tasks", str(len(st["example_tasks"])))
    grid.add_row("ingested tasks", str(st["ingested_tasks"]))
    grid.add_row("runs harvested", str(st["runs"]))
    grid.add_row("dataset rows",
                 f"sft {st['sft_rows']}{_mid()}dpo {st['dpo_rows']}{_mid()}repair {st['repair_rows']}")
    con.print(Panel(grid, title="[b]forgeloop status[/b]", title_align="left", border_style=ACCENT))

    dep = Table.grid(padding=(0, 2))
    dep.add_column()
    for name, ok in st["deps"].items():
        dep.add_row(_state_dot(ok, con) + name + ("" if ok else "  [grey58](absent)[/grey58]"))
    con.print(Panel(dep, title="[b]optional deps[/b]", title_align="left", border_style=DIM))
    return st


def render_guide(force_plain: bool = False) -> None:
    """Print the full grouped command guide (non-interactive)."""
    con = _console(force_plain)
    if con is None:
        for group, items in COMMAND_GROUPS:
            print(f"\n{group}")
            for cmd, desc, ex in items:
                print(f"  {cmd}\n      {desc}\n      $ {ex}")
        return
    from rich.panel import Panel
    from rich.table import Table

    for group, items in COMMAND_GROUPS:
        tbl = Table.grid(padding=(0, 2))
        tbl.add_column(style=f"bold {ACCENT}", no_wrap=True, justify="left")
        tbl.add_column()
        for cmd, desc, ex in items:
            tbl.add_row(cmd, f"{desc}\n[grey58]$ {ex}[/grey58]")
        con.print(Panel(tbl, title=f"[b]{group}[/b]", title_align="left", border_style=DIM,
                        padding=(1, 2)))


def interactive_menu(force_plain: bool = False, _input=input) -> int:
    """A simple numbered menu that guides users to the right command.

    On a real TTY this loops: pick a group -> pick a command -> print a focused help card (what it
    does + the exact command + example), then return to the menu. When stdout is NOT a TTY (piped,
    captured, or CI), it degrades to printing the full static guide once and returns — never blocks."""
    con = _console(force_plain)
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not interactive:
        # Non-interactive context: show the whole guide as a static reference instead of blocking.
        render_home(force_plain=force_plain)
        render_guide(force_plain=force_plain)
        return 0

    flat = [(g, cmd, desc, ex) for g, items in COMMAND_GROUPS for (cmd, desc, ex) in items]
    while True:
        render_guide(force_plain=force_plain)
        prompt = "\nPick a number for details, or q to quit: "
        try:
            choice = _input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice in ("q", "quit", "exit", ""):
            return 0
        # Number the flat list so a user can drill into one command.
        try:
            idx = int(choice) - 1
        except ValueError:
            continue
        if 0 <= idx < len(flat):
            g, cmd, desc, ex = flat[idx]
            if con is None:
                print(f"\n{cmd}\n  {desc}\n  $ {ex}\n")
            else:
                from rich.panel import Panel
                from rich.text import Text
                body = Text.assemble((desc + "\n\n", ""), ("$ " + ex, ACCENT))
                con.print(Panel(body, title=f"[b]{cmd}[/b]", subtitle=f"[grey58]{g}[/grey58]",
                                title_align="left", border_style=ACCENT, padding=(1, 2)))


def render_doctor(force_plain: bool = False) -> int:
    """Environment diagnostics — python, terminal, optional deps, and the known project quirks.

    Returns 0 when the core (offline) path is usable, 1 if something core is broken. Optional deps
    being absent is informational (they gate GPU training / live E2B), not a failure."""
    con = _console(force_plain)
    st = collect_status()
    d = st["deps"]

    py_ok = sys.version_info[:2] >= (3, 9)
    core_ok = py_ok  # the offline path needs only stdlib + pyyaml + pydantic (assumed by import)

    lines: list[tuple[bool, str]] = [
        (py_ok, f"python {sys.version.split()[0]} (need >= 3.9)"),
        (bool(shutil.which("git")), "git on PATH (needed to prepare sandboxes)"),
        (d["rich"], "rich (pretty output; falls back to plain if absent)"),
        (d["torch"], "torch (SFT/DPO/verifier smokes; ABSENT = train is GPU-gated)"),
        (d["trl"], "trl (GRPO needs trl>=0.14; 0.12.x runs SFT/DPO only)"),
        (d["datasets"], "datasets (formatting + training)"),
        (d["e2b"], "e2b (optional microVM sandbox; needs an API key)"),
        (d["coverage"], "coverage (optional patch-coverage gate)"),
    ]

    if con is None:
        print("forgeloop doctor\n")
        for ok, label in lines:
            print(f"  [{'ok' if ok else '  '}] {label}")
        print("\n  note: run tests with  python -m pytest -q -p no:anchorpy tests/  "
              "(a 3rd-party anchorpy plugin otherwise breaks collection).")
        return 0 if core_ok else 1

    from rich.panel import Panel
    from rich.table import Table

    tbl = Table.grid(padding=(0, 1))
    tbl.add_column()
    for ok, label in lines:
        tbl.add_row(_state_dot(ok, con) + label)
    con.print(Panel(tbl, title="[b]forgeloop doctor[/b]", title_align="left",
                    border_style=(ACCENT if core_ok else "red"), padding=(1, 2)))
    con.print(f"[{DIM}]  note: run tests with  python -m pytest -q -p no:anchorpy tests/  "
              f"(a 3rd-party anchorpy plugin otherwise breaks collection).[/{DIM}]")
    return 0 if core_ok else 1
