# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for ``forgeloop.exe`` — one file, no Python required on the target machine.

Run it with ``python packaging/build_desktop.py`` (which checks prerequisites and, more importantly,
VERIFIES the result) or directly with ``pyinstaller packaging/forgeloop.spec`` if you know what you
are doing and accept that PyInstaller reporting success is not evidence that the executable works.

--------------------------------------------------------------------------------------------------
WHY THIS FILE HAS A HAND-WRITTEN IMPORT LIST
--------------------------------------------------------------------------------------------------
PyInstaller builds its bundle by statically walking ``import`` statements from the entry script.
That is a sound strategy for a program whose imports are all at module scope, and ForgeLoop is not
that program: ``forgeloop/fleet/cli.py`` imports nearly every fleet module from *inside* the function
that needs it, deliberately, so that ``forgeloop --help`` does not pay for the hardware profiler and
so that a broken optional module cannot take down the whole CLI. ``forgeloop/providers/registry.py``
does the same for every provider backend. The static walk cannot see any of it.

The consequence, if this list is wrong, is specific and nasty: the executable builds, starts, and
draws the home screen perfectly. It fails days later, on a user's machine, the first time they type
a command whose module was never bundled — as ``ModuleNotFoundError`` from inside a frozen archive,
which is about the least debuggable error surface there is.

So the list below is EXPLICIT rather than a ``collect_submodules('forgeloop')`` wildcard, because a
wildcard hides the fact that a decision is being made, and it is CHECKED rather than trusted:
``tests/test_packaging.py`` parses this file, independently re-scans
``forgeloop/fleet/cli.py`` and ``forgeloop/providers/registry.py`` for function-scoped imports, and
fails if the scan finds anything :data:`HIDDEN_IMPORTS` does not cover. A lazy import added in a
later batch breaks the test, not the shipped executable.

--------------------------------------------------------------------------------------------------
WHAT IS DELIBERATELY LEFT OUT
--------------------------------------------------------------------------------------------------
``rich`` is imported lazily by ``forgeloop/fleet/cli.py`` for prettier tables, behind a ``try``
that falls through to an aligned plain-text table with identical columns. It is in
:data:`EXCLUDES`, not :data:`HIDDEN_IMPORTS`: the fallback is a first-class path, and bundling a
rendering library to make a table marginally nicer is not worth the megabytes in a binary whose
whole selling point is that a non-developer can download one file. The test asserts this is a
CHOICE — every optional module the scan finds must appear in one list or the other, so "we forgot
it" and "we decided against it" cannot be confused.

The provider SDKs (``anthropic``, ``openai``, ``mistralai``) and the local-inference stack
(``torch``, ``transformers``, and everything they drag in) are excluded for the same reason and a
stronger one: they are optional extras that a user installs when they want them, they would add
gigabytes, and every one of them is already behind an ``ImportError`` guard that produces an
actionable message.

``forgeloop.providers.hf_local`` and ``forgeloop.providers.anthropic_provider`` are still bundled —
they are a few kilobytes each and their SDK imports are inside methods — but be clear about what
that buys, because the optimistic reading is wrong: a frozen application runs with an isolated
interpreter configuration and does NOT see the user's ``site-packages``, so installing
``transformers`` on the machine will not make ``forgeloop.exe`` able to import it. Those modules are
bundled so the executable produces their *own* "this backend needs X installed" message instead of
``ModuleNotFoundError: forgeloop.providers.hf_local``, which would send the user looking for a
missing ForgeLoop file. Anyone who actually wants those backends wants the checkout and
``ForgeLoop.cmd``.

--------------------------------------------------------------------------------------------------
THE DATA FILE
--------------------------------------------------------------------------------------------------
``data/fleet/models.json`` is the hand-curated capability catalogue that answers "what can this
machine actually run". :func:`forgeloop.fleet.catalog.builtin_catalog_path` looks for it at
``Path(catalog.__file__).resolve().parents[2] / "data" / "fleet" / "models.json"``. Inside a frozen
bundle PyInstaller sets ``__file__`` to ``<sys._MEIPASS>/forgeloop/fleet/catalog.pyc``, so
``parents[2]`` is the extraction root and the destination below — ``data/fleet`` — puts the file
exactly where the existing, unmodified lookup will find it. Nothing in ``forgeloop/`` is changed to
accommodate the bundle.

That reasoning is checked rather than asserted: ``forgeloop.exe self-check`` loads the catalogue
from inside the frozen process and ``build_desktop.py`` fails the build if it comes back empty.
"""
import os

# SPECPATH is injected by PyInstaller and is the directory holding this file. Used instead of
# __file__, which a spec file does not reliably have, and instead of os.getcwd(), which is wherever
# the user happened to be standing when they typed the command.
SPEC_DIR = os.path.abspath(SPECPATH)  # noqa: F821 - PyInstaller global
REPO_ROOT = os.path.dirname(SPEC_DIR)

# The entry script. `packaging/launcher.py` is a three-branch dispatcher (self-check / fleet / TUI)
# and nothing else; see its docstring. Pointing PyInstaller at it rather than straight at
# forgeloop/tui/app.py means the executable can also run `forgeloop.exe fleet ...`, which is what
# makes the hidden imports below load-bearing rather than speculative.
ENTRY_SCRIPT = os.path.join(SPEC_DIR, "launcher.py")


# =================================================================================================
# Hidden imports
# =================================================================================================
#
# GROUP 1 — function-scoped imports in forgeloop/fleet/cli.py. Enumerated from an AST scan of that
# file, not from reading it by eye; tests/test_packaging.py re-runs the same scan and fails if this
# list has fallen behind.
#
# GROUP 2 — function-scoped imports in forgeloop/providers/registry.py, the module that turns a
# models.yaml entry into a live provider. Every backend branch imports its own module.
#
# GROUP 3 — modules reached by NAME rather than by an import statement, so neither PyInstaller nor
# the AST scan can see them. These were found by reading the string literals that feed
# importlib.import_module:
#   * forgeloop/fleet/gateway/__init__.py `_OPTIONAL_SUBMODULES = ("anthropic",)`, resolved through
#     a module-level __getattr__ when someone touches an Anthropic-surface symbol.
#   * forgeloop/fleet/runtimes/__init__.py imports .llamacpp for its REGISTRY side effect; listing
#     it explicitly documents that the adapter registry is populated by import, so nobody "cleans
#     up" the apparently-unused import later.
#   * forgeloop/fleet/recommend.py and forgeloop/fleet/assistant/tools.py also resolve hooks by
#     name, but their candidate lists are ("forgeloop.fleet.planner", "forgeloop.fleet.estimate")
#     and ("forgeloop.fleet.install",) — the first two modules do not exist yet (the code degrades
#     to "no hook available", by design) and the third is already in group 1.
#
# Stdlib names that the scan finds (socket, urllib.parse) are omitted: PyInstaller bundles the
# standard library wholesale, so listing them would add noise and protect against nothing. The test
# knows to ignore them by the same rule.

HIDDEN_IMPORTS = [
    # -- group 1: forgeloop/fleet/cli.py -----------------------------------------------------
    "forgeloop.fleet",
    "forgeloop.fleet.assistant",
    "forgeloop.fleet.assistant.backends",
    "forgeloop.fleet.assistant.loop",
    "forgeloop.fleet.assistant.tools",
    "forgeloop.fleet.assistant.transcript",
    "forgeloop.fleet.autotune",
    "forgeloop.fleet.bench",
    "forgeloop.fleet.cache",
    "forgeloop.fleet.candidates",
    "forgeloop.fleet.catalog",
    "forgeloop.fleet.feasibility",
    "forgeloop.fleet.gateway.server",
    "forgeloop.fleet.hardware",
    "forgeloop.fleet.hub",
    "forgeloop.fleet.install",
    "forgeloop.fleet.keys",
    "forgeloop.fleet.plan",
    "forgeloop.fleet.quant",
    "forgeloop.fleet.recommend",
    "forgeloop.fleet.runtimes",
    "forgeloop.fleet.runtimes.base",
    "forgeloop.fleet.session",
    # Batch 15, the two modules reached only through FUNCTION-LOCAL imports.
    #
    # `speculative`: `cli._forced_draft` / `cli._spec_for` import it inside the function to resolve
    # `--draft MODEL` and to run the speculative-decoding gate. It cannot be imported at module
    # scope anywhere on this path -- `speculative` imports `predict`, which imports `candidates`, so
    # a top-level import here would be one edge of a cycle.
    #
    # `quantpref`: `plan._quant_scheme_line` imports it inside the function to name the quantization
    # recipe of the chosen file in the `--advanced` view. That is its ONLY caller in the package, so
    # nothing else can pull it in if this scan misses the local import.
    #
    # `placement`, `residency` and `promptcache` are NOT listed: they are reached through ordinary
    # module-level imports in `candidates`, which PyInstaller's own scan follows.
    "forgeloop.fleet.quantpref",
    "forgeloop.fleet.speculative",
    "forgeloop.fleet.types",
    "forgeloop.fleet.util",
    # -- group 2: forgeloop/providers/registry.py --------------------------------------------
    "forgeloop.providers.anthropic_provider",
    "forgeloop.providers.hf_local",
    "forgeloop.providers.mistral",
    "forgeloop.providers.openai_compatible",
    "forgeloop.providers.registry",
    # -- group 3: reached by name, invisible to any import scan -------------------------------
    "forgeloop.fleet.gateway",
    "forgeloop.fleet.gateway.anthropic",
    "forgeloop.fleet.runtimes.llamacpp",
]

# Optional third-party modules that the source imports lazily and that we are choosing NOT to
# bundle. Every one of them sits behind an ImportError guard with a working fallback; see the file
# docstring. tests/test_packaging.py requires that anything the lazy-import scan turns up is in
# HIDDEN_IMPORTS or here, so a forgotten module cannot masquerade as a considered omission.
EXCLUDES = [
    # optional pretty-printing; forgeloop/fleet/cli.py falls back to plain aligned tables
    "rich",
    "rich.console",
    "rich.table",
    # provider SDKs — installed by the user as extras when they want them
    "anthropic",
    "openai",
    "mistralai",
    # local-inference stack: gigabytes, and every entry point into it is behind a guard
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "accelerate",
    "peft",
    "trl",
    "datasets",
    "huggingface_hub",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "sympy",
    "networkx",
    "PIL",
    # developer tooling that has no business in a shipped binary
    "pytest",
    "IPython",
    "tkinter",
]

# The shipped data files, as (path relative to the repo root, destination directory inside the
# bundle). Kept as a literal of plain strings — rather than folded into the os.path.join call below
# — so tests/test_packaging.py can read it out of this file with ast.literal_eval and check that
# each source actually exists and each destination is where the code will look. See the file
# docstring for why the destination is `data/fleet` and not somewhere under `forgeloop/`.
DATA_FILES = [
    ("data/fleet/models.json", "data/fleet"),
]

DATAS = [
    (os.path.join(REPO_ROOT, *src.split("/")), os.path.join(*dest.split("/")))
    for src, dest in DATA_FILES
]


a = Analysis(  # noqa: F821 - PyInstaller global
    [ENTRY_SCRIPT],
    pathex=[REPO_ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821 - PyInstaller global

exe = EXE(  # noqa: F821 - PyInstaller global
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="forgeloop",
    debug=False,
    bootloader_ignore_signals=False,
    # strip=False and upx=False are not laziness. `strip` needs binutils, which a Windows box does
    # not have, and UPX compression is the single most reliable way to turn an unsigned executable
    # into an antivirus false positive — packed entry points are exactly what heuristic scanners
    # look for. A few extra megabytes is a much better trade than a binary Defender quarantines.
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    # console=True is mandatory, not a default: this program IS a terminal UI. A windowed build
    # would have no stdout to draw on and no stdin to read keys from.
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
