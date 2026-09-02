"""Batch-17: the `--json` keys the desktop application reads, pinned from the Python side.

``apps/desktop/`` is a Tauri application whose Rust layer does nothing but shell out to
``python -m forgeloop.cli fleet <command> --json`` and render what comes back. That is the whole
architecture and it is a good one — the fleet's memory arithmetic, placement, ranking and key
handling stay in the module that owns them, and there is no second implementation in a second
language to drift.

It leaves one gap, and this file is the plug.

**The gap.** The desktop app is not exercised by anything in CI. It needs a Rust toolchain, a
WebView2 runtime and a window; the Python suite has none of those and should not grow them for
this. So a perfectly ordinary change to ``forgeloop/fleet/cli.py`` — renaming a key, moving a field
one level deeper, dropping something nothing in Python reads any more — would be green here, green
in the fleet's own tests, and would break a shipped application. Nobody would find out until a user
opened a window and found a blank pane.

**The plug.** :data:`GUI_JSON_KEYS` is the list of every key the GUI reads, in one place, and the
tests below assert every one of them is present in the ``--json`` document the CLI actually
produces. A change that would break the app fails here instead, with a message naming the command
and the missing key. The Rust side's doc comments point at this constant by name
(``apps/desktop/src-tauri/src/cli.rs``, module docstring); when a screen starts reading a new field,
it is added here first.

**What this file does NOT claim.** It is a presence check, not a semantic one. It asserts that
``recommendations[].expected.decode_tps`` exists, not that the number is right — the fleet's own
suites do that, at length, and duplicating a single assertion of theirs here would be the same
mistake this file exists to prevent. Nor does it pin the human-readable views: the GUI never parses
prose.

Hermetic in the way ``tests/test_fleet_cli.py`` is, and by the same mechanism: every external effect
is a field on :class:`forgeloop.fleet.cli.Deps`, so the whole file drives ``fleet_cli.main`` with
fakes. No network, no GPU, no subprocess, no window. ``urllib.request.urlopen`` and ``socket.socket``
are poisoned, so a test that reaches for either fails loudly rather than hanging on somebody's CI.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import pytest

from forgeloop.fleet import cli as fleet_cli
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.types import (
    BenchmarkResult,
    Candidate,
    ExecutionMode,
    Feasibility,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    Recommendation,
    RuntimeProfile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
DESKTOP_FIXTURE = "rtx3060-12gb-32gb"

#: The Rust bridge lives here. Named so the cross-reference in the docstring above is checkable —
#: :func:`test_the_rust_bridge_points_at_this_constant_by_name` reads the file and asserts the
#: pointer still exists, because a doc comment aimed at a renamed constant is worse than none.
BRIDGE_RS = REPO_ROOT / "apps" / "desktop" / "src-tauri" / "src" / "cli.rs"

REFERENCE = "org/Qwen3-8B"


# =================================================================================================
# THE CONTRACT
#
# One constant. Every key any screen in apps/desktop/ reads out of a `--json` document, addressed by
# path:
#
#   ""            the document root
#   "a"           the object at document["a"]
#   "a.b"         the object at document["a"]["b"]
#   "a[]"         every element of the list at document["a"]
#   "a[].b"       the object at ["b"] of every element of the list at document["a"]
#
# A path whose object is absent or null is skipped rather than failed, because several of these are
# legitimately null in a legitimate document -- `plan.config` is null on a plan that could not be
# made, `connect.endpoint` exists only when something was recorded. The tests below pair each
# command with a fixture where the interesting objects ARE present, so "skipped because null" never
# silently empties out a whole check; see `test_every_contract_path_was_actually_exercised`, which
# is what stops this from becoming a list nobody proves anything about.
# =================================================================================================

GUI_JSON_KEYS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    # --- scan: the "This machine" screen ---------------------------------------------------------
    # `measured` is on this list for a reason bigger than rendering: it is how the screen knows
    # whether the bandwidth fields are a measurement or an absence. Without it a null would be
    # indistinguishable from a zero and the GUI would either invent a number or omit a real one.
    "scan": {
        "": ("command", "ok", "fingerprint", "measured", "hardware", "runtime", "cache_root"),
        "hardware": ("os_name", "os_version", "cpu", "memory", "gpus", "storage"),
        "hardware.cpu": ("model", "vendor", "physical_cores", "logical_cores", "arch"),
        "hardware.memory": (
            "total_bytes", "available_bytes", "measured_read_gbps", "measured_copy_gbps",
        ),
        "hardware.gpus[]": (
            "index", "name", "vendor", "backend", "vram_total_bytes", "vram_available_bytes",
        ),
        "hardware.storage[]": ("path", "free_bytes", "total_bytes"),
        "runtime": ("name", "version", "available", "backends"),
    },

    # --- search: the model-hub screen ------------------------------------------------------------
    # `fit.basis` is not optional decoration. Every verdict here is inferred from the parameter
    # count in the repository NAME at one assumed format; the screen has to label it as a guess, and
    # `basis` plus `assumed_format` are what it labels it with.
    "search": {
        "": ("command", "ok", "query", "count", "results"),
        "results[]": (
            "repo_id", "tier", "score", "downloads", "likes", "gated", "reasons", "fit",
        ),
        "results[].fit": (
            "verdict", "basis", "estimated_bytes", "params_total", "assumed_format", "words",
        ),
    },

    # --- model: one model's versions -------------------------------------------------------------
    # `size_measured` separates a size read off a file listing from one derived from bits-per-weight.
    # `why_not` is the sentence for a version the planner never evaluated, and without it the screen
    # can say a row was skipped but not why.
    "model": {
        "": ("command", "ok", "reference", "display_name", "source", "model", "options", "notes"),
        "model": ("repo_id", "architecture", "params_total", "context_native", "quant", "source"),
        "options[]": (
            "version", "quant", "label", "size_bytes", "size_measured", "files", "evaluated",
            "fits", "reason", "why_not", "margin_bytes", "chosen",
        ),
    },

    # --- plan: the decision screen ---------------------------------------------------------------
    # `prediction.basis` and `prediction.confidence` travel with `decode_tps` on purpose: the screen
    # renders the speed as an estimate and says what kind of estimate it is.
    "plan": {
        "": (
            "command", "ok", "stage", "error", "next_step", "offline", "display_name", "model",
            "runtime", "config", "estimate", "prediction", "download_bytes", "alternatives",
            "rejected", "notes", "levers",
        ),
        "config": (
            "model_path", "context", "gpu_layers", "layers_total", "batch", "threads",
            "flash_attn", "mode", "host", "port",
        ),
        "estimate": ("weights_bytes", "kv_bytes", "total_bytes", "vram_bytes", "ram_bytes"),
        "prediction": ("decode_tps", "basis", "confidence"),
        "rejected[]": ("config", "reason", "short_by_bytes"),
        "levers[]": ("name", "applies", "reason", "plain", "detail", "notes"),
    },

    # --- recommend: the "what can this machine run" screen ---------------------------------------
    # `caveats` is read and rendered in full rather than truncated. It is where the fleet says which
    # of the numbers above it are priors rather than measurements, and a screen that drops it turns
    # a labelled estimate into an apparent fact.
    "recommend": {
        "": ("command", "ok", "profile", "use_cases", "count", "recommendations"),
        "recommendations[]": (
            "model_id", "display_name", "reference", "quant", "score", "capability", "expected",
            "estimate", "why", "caveats",
        ),
        "recommendations[].expected": ("decode_tps", "basis"),
        "recommendations[].estimate": ("vram_bytes", "ram_bytes"),
    },

    # --- connect: the "point your editor at it" screen -------------------------------------------
    # `reachable` is separate from `ok` because a recorded endpoint that has stopped answering is
    # still a success: the recipes are correct either way. The screen shows them and a note.
    "connect": {
        "": ("command", "ok", "endpoint", "recipes", "reachable", "recorded_at"),
        "endpoint": (
            "openai_base_url", "anthropic_base_url", "model", "host", "port", "auth_required",
            "key_ids", "exposure",
        ),
        "recipes[]": ("tool", "title", "body", "note"),
    },

    # --- cache: the "what is on this disk" screen ------------------------------------------------
    "cache": {
        "": ("command", "ok", "root", "writable", "models", "total_bytes", "configs", "benchmarks"),
        "models[]": ("name", "path", "bytes"),
        "configs[]": ("key", "model_key", "runtime_name", "runtime_version", "saved_at", "decode_tps"),
    },

    # --- key list / new / revoke: the keys screen ------------------------------------------------
    # Three separate entries because they are three separate documents that happen to share a
    # `command`. `key_new` is the only one anywhere in ForgeLoop that carries a credential, and
    # `warning` is the CLI's own sentence about that, rendered verbatim by the dialog that shows it.
    "key_list": {
        "": ("command", "ok", "action", "keys", "note"),
        "keys[]": ("id", "name", "created_at", "last_used_at", "expires_at", "revoked", "revoked_at"),
    },
    "key_new": {
        "": ("command", "ok", "action", "key_id", "name", "created_at", "expires_at", "key",
             "warning"),
    },
    "key_revoke": {
        "": ("command", "ok", "action", "key_id", "revoked_at"),
    },
}

#: Keys that must NEVER appear in a document a screen renders, at any depth. A GUI is a place where
#: a leaked credential ends up in a screenshot in a bug report; the CLI is already careful about
#: this (``Endpoint.to_dict`` lists its keys one at a time precisely so a new field cannot slip in),
#: and this asserts the property from the consumer's side. ``key_new`` is the documented exception
#: and is excluded by name.
FORBIDDEN_ANYWHERE: Tuple[str, ...] = ("api_key", "plaintext", "secret", "token")


# =================================================================================================
# Reading a document by path
# =================================================================================================

def resolve(document: Any, path: str) -> Iterator[Mapping[str, Any]]:
    """Yield every mapping a contract path addresses. See the header for the syntax.

    Yields nothing rather than raising when a step is missing or null, which is what makes the
    paired coverage test necessary — a typo in a path would otherwise make its whole key list
    vacuous, and vacuous is the failure mode a contract file cannot afford."""
    nodes: List[Any] = [document]
    if path:
        for step in path.split("."):
            listed = step.endswith("[]")
            name = step[:-2] if listed else step
            nxt: List[Any] = []
            for node in nodes:
                if not isinstance(node, Mapping):
                    continue
                value = node.get(name)
                if value is None:
                    continue
                if listed:
                    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                        nxt.extend(value)
                else:
                    nxt.append(value)
            nodes = nxt
    for node in nodes:
        if isinstance(node, Mapping):
            yield node


def assert_contract(command: str, document: Any) -> Dict[str, int]:
    """Assert every path in ``GUI_JSON_KEYS[command]`` carries its keys.

    Returns how many objects each path matched. A zero is not a failure here — several paths are
    legitimately absent in a legitimate document — but it IS a failure in
    :func:`test_every_contract_path_was_actually_exercised`, which runs the same commands against
    fixtures chosen so that every path has something to match."""
    matched: Dict[str, int] = {}
    for path, keys in GUI_JSON_KEYS[command].items():
        matched[path] = 0
        for node in resolve(document, path):
            matched[path] += 1
            missing = [key for key in keys if key not in node]
            assert not missing, (
                f"`forgeloop fleet {command.replace('_', ' ')} --json` no longer carries "
                f"{missing} at {path or '<root>'!r}. The ForgeLoop desktop app reads those keys; "
                f"see GUI_JSON_KEYS in {Path(__file__).name} and the module docstring of "
                f"apps/desktop/src-tauri/src/cli.rs. Either restore the key, or change both."
            )
    return matched


def walk_keys(node: Any) -> Iterator[str]:
    """Every key name anywhere in a document, at any depth."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield str(key)
            yield from walk_keys(value)
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        for item in node:
            yield from walk_keys(item)


# =================================================================================================
# The world, faked. Same shape as tests/test_fleet_cli.py's, and for the same reason: the plan under
# test is a REAL Plan, so the JSON asserted on is the renderer's real output rather than a stub
# agreeing with itself.
# =================================================================================================

@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_world(monkeypatch):
    import socket
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_desktop_contract attempted to touch the world")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def hardware() -> HardwareProfile:
    return HardwareProfile.from_json((HW_DIR / f"{DESKTOP_FIXTURE}.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id=REFERENCE, architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                         backends=["cuda", "cpu"], features={"flash_attn", "kv_quant"})

FILES = [
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q4_K_M.gguf",
              size_bytes=5_027_782_400, quant="Q4_K_M"),
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q8_0.gguf",
              size_bytes=8_700_000_000, quant="Q8_0"),
]


def _candidate(filename: str, *, feasible: bool, margin: int, weights: int,
               tps: float = 31.5) -> Candidate:
    config = InferenceConfig(
        runtime="llama.cpp", model_path=filename, context=16384, gpu_layers=36, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=6,
        flash_attn=True, mode=ExecutionMode.FULL_GPU, host="127.0.0.1", port=11455,
    )
    estimate = MemoryEstimate(weights_bytes=weights, kv_bytes=1 << 30, compute_bytes=1 << 28,
                              runtime_bytes=1 << 28, total_bytes=weights + (1 << 31),
                              vram_bytes=weights + (1 << 31), ram_bytes=1 << 28)
    return Candidate(
        config=config, model=MODEL, estimate=estimate,
        prediction=PerfPrediction(decode_tps=tps, basis="analytic", confidence=0.5),
        feasibility=Feasibility(
            feasible,
            "fits in graphics memory" if feasible else "needs more graphics memory than there is",
            margin,
        ),
        score=1.0 if feasible else 0.0,
        reasons=["largest format that fits entirely on the graphics card"],
        quality_prior=0.93,
    )


def good_plan() -> Plan:
    """A plan with a winner AND a rejected option, so ``rejected[]`` is a populated list rather
    than an empty one the contract check would skip over."""
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=REFERENCE,
        ref=HubRef(kind="repo", repo_id=REFERENCE, revision="main"),
        hardware=hardware(), model=MODEL, runtime=RUNTIME, model_files=list(FILES),
        chosen=_candidate("Qwen3-8B-Q4_K_M.gguf", feasible=True, margin=3 << 30,
                          weights=5_027_782_400),
        alternatives=[],
        rejected=[_candidate("Qwen3-8B-Q8_0.gguf", feasible=False, margin=-(2 << 30),
                             weights=8_700_000_000, tps=18.0)],
        stage="done",
    )


class FakeHub:
    HITS = [
        {"id": "Qwen/Qwen3-8B-GGUF", "downloads": 120_000, "likes": 400, "gated": False,
         "tags": ["gguf"]},
    ]

    def search_models(self, query, *, limit=20, **kwargs):
        return list(self.HITS)[:limit]


class FakeConfigStore:
    def __init__(self, entries=()) -> None:
        self._entries = list(entries)

    def get(self, hardware_profile, model, runtime_name, runtime_version=""):
        return None

    def entries(self):
        return list(self._entries)


class FakeBenchStore:
    def __init__(self, records=()) -> None:
        self._records = list(records)

    def records(self):
        return list(self._records)


RECOMMENDATIONS = [
    Recommendation(
        model_id="qwen3-8b", display_name="Qwen3-8B", reference="org/Qwen3-8B-GGUF",
        quant="Q4_K_M", score=0.81,
        capability={"code": 0.72}, expected=PerfPrediction(decode_tps=31.5, basis="analytic"),
        estimate=MemoryEstimate(vram_bytes=7 << 30, ram_bytes=1 << 28),
        why=["Qwen3-8B at Q4_K_M — scores 0.72 on your requested mix (code)"],
        caveats=["capability numbers are hand-set priors, not measured benchmark results"],
    ),
]


def deps(tmp_path: Path, **overrides) -> fleet_cli.Deps:
    """Every external effect, faked, rooted in ``tmp_path``."""
    base: Dict[str, Any] = dict(
        detect=lambda quick=True: hardware(),
        plan=lambda reference, **kw: good_plan(),
        hub=lambda: FakeHub(),
        recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
        adapter=lambda name: None,
        config_store=lambda: FakeConfigStore(),
        bench_store=lambda: FakeBenchStore(),
        is_offline=lambda: False,
        confirm=lambda question: True,
        wait=lambda session: None,
        cache_root=lambda: tmp_path / "fleet",
        locate_model=lambda config, the_plan, **kw: config,
        lan_address=lambda: "192.168.7.31",
        probe=lambda host, port: True,
    )
    base.update(overrides)
    return fleet_cli.Deps(**base)


def run_json(argv: Sequence[str], tmp_path: Path, capsys, *, expect: int = 0, **overrides) -> Any:
    """Drive one command in ``--json`` mode and return the parsed document.

    Asserts the exit code first: a document that happens to be well-formed while the command failed
    would be a confusing thing to run a key check against."""
    code = fleet_cli.main(list(argv) + ["--json"], deps=deps(tmp_path, **overrides))
    captured = capsys.readouterr()
    assert code == expect, (
        f"`fleet {' '.join(argv)} --json` exited {code}, expected {expect}. stderr:\n{captured.err}"
    )
    assert captured.out.strip(), "the command produced no document on stdout at all"
    return json.loads(captured.out)


# =================================================================================================
# 1. The contract, one command at a time
# =================================================================================================

def test_scan_carries_the_keys_the_machine_screen_reads(tmp_path, capsys):
    assert_contract("scan", run_json(["scan"], tmp_path, capsys))


def test_scan_reports_unmeasured_bandwidth_as_absent_and_not_as_zero(tmp_path, capsys):
    """The GUI must be able to tell "not measured" from "measured as nothing".

    ``measured`` is false and the bandwidth fields are ``null`` — not 0.0, and not a spec-sheet
    figure. A screen that rendered a null as ``0.0 GB/s`` would be reporting a measurement that was
    never taken, which is exactly the confusion the fleet refuses to create on the terminal."""
    document = run_json(["scan"], tmp_path, capsys)
    assert document["measured"] is False
    memory = document["hardware"]["memory"]
    assert memory["measured_read_gbps"] is None
    assert memory["measured_copy_gbps"] is None


def test_search_carries_the_keys_the_hub_screen_reads(tmp_path, capsys):
    assert_contract("search", run_json(["search", "qwen3", "--limit", "5"], tmp_path, capsys))


def test_every_search_verdict_is_labelled_as_a_guess(tmp_path, capsys):
    """``basis`` is on the contract because the screen has to print the word "estimated".

    The fit verdict comes from the parameter count in the repository's NAME at one assumed format.
    A GUI that showed it as a fact would undo the fleet's whole estimated-versus-measured
    discipline, and the field that keeps it honest is this one."""
    document = run_json(["search", "qwen3"], tmp_path, capsys)
    for hit in document["results"]:
        assert hit["fit"]["basis"] == "estimated-from-name"
        assert hit["fit"]["assumed_format"]


def test_model_carries_the_keys_the_versions_screen_reads(tmp_path, capsys):
    assert_contract("model", run_json(["model", REFERENCE], tmp_path, capsys))


def test_model_marks_which_sizes_were_read_and_which_were_derived(tmp_path, capsys):
    """``size_measured`` separates a size from a file listing from one computed from
    bits-per-weight. Both are legitimate; showing them identically is not."""
    document = run_json(["model", REFERENCE], tmp_path, capsys)
    by_quant = {option["quant"]: option for option in document["options"]}
    assert by_quant["Q4_K_M"]["size_measured"] is True
    assert by_quant["Q4_K_M"]["size_bytes"] == 5_027_782_400
    assert by_quant["Q4_K_M"]["chosen"] is True


def test_plan_carries_the_keys_the_decision_screen_reads(tmp_path, capsys):
    assert_contract("plan", run_json(["plan", REFERENCE], tmp_path, capsys))


def test_a_plan_that_cannot_run_still_answers_in_the_documented_shape(tmp_path, capsys):
    """The failure path is a screen too, and it reads the same document.

    ``ok`` false with ``error`` and ``next_step`` populated is what the "this will not run here"
    pane renders. A refusal that dropped the shape would leave the GUI with an exit code and
    nothing to show."""
    failed = Plan(reference=REFERENCE, hardware=hardware(), model=MODEL, runtime=RUNTIME,
                  error="every option needs more memory than this machine has",
                  next_step="try a smaller model, or `forgeloop fleet recommend`", stage="screen")
    document = run_json(["plan", REFERENCE], tmp_path, capsys, expect=fleet_cli.EXIT_FAILED,
                        plan=lambda reference, **kw: failed)
    assert document["ok"] is False
    assert document["error"]
    assert document["next_step"]
    # `config` is legitimately null here — there is no chosen candidate — and the screen has to
    # handle that rather than assume an object. Asserted so the null is a promise, not an accident.
    assert document["config"] is None


def test_recommend_carries_the_keys_the_suggestions_screen_reads(tmp_path, capsys):
    assert_contract("recommend",
                    run_json(["recommend", "--use-case", "code", "--top", "1"], tmp_path, capsys))


def test_every_recommendation_says_what_its_speed_number_is_worth(tmp_path, capsys):
    """``expected.basis`` and ``caveats`` are the two fields that keep a prior from reading as a
    measurement, and both are on the contract for that reason alone."""
    document = run_json(["recommend", "--top", "1"], tmp_path, capsys)
    for rec in document["recommendations"]:
        assert rec["expected"]["basis"], "a speed with no stated basis is a fabricated measurement"
        assert isinstance(rec["caveats"], list)


def test_cache_carries_the_keys_the_disk_screen_reads(tmp_path, capsys):
    root = tmp_path / "fleet"
    (root / "models").mkdir(parents=True)
    (root / "models" / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x" * 2048)
    config = good_plan().config
    entry = _config_entry(config)
    assert_contract("cache", run_json(["cache"], tmp_path, capsys,
                                      config_store=lambda: FakeConfigStore(entries=[entry]),
                                      bench_store=lambda: FakeBenchStore(records=[1, 2, 3])))


def test_connect_carries_the_keys_the_setup_screen_reads(tmp_path, capsys):
    write_endpoint(tmp_path)
    assert_contract("connect", run_json(["connect"], tmp_path, capsys))


def test_key_list_carries_the_keys_the_keys_screen_reads(tmp_path, capsys):
    _mint(tmp_path, "laptop")
    assert_contract("key_list", run_json(["key", "list"], tmp_path, capsys))


def test_key_new_carries_the_plaintext_because_that_is_the_only_time_it_exists(tmp_path, capsys):
    """The one document in ForgeLoop that carries a credential, and the GUI depends on it.

    ``key new`` is the only command that can ever produce a key — the keystore holds a SHA-256
    digest — so the dialog that shows it has exactly one chance. ``warning`` is on the contract
    because the dialog renders the CLI's own sentence about that rather than inventing its own."""
    document = run_json(["key", "new", "--name", "the desktop app"], tmp_path, capsys)
    assert_contract("key_new", document)
    assert document["key"].startswith("fl-")
    assert "only time" in document["warning"]


def test_key_revoke_carries_the_keys_the_keys_screen_reads(tmp_path, capsys):
    record_id = _mint(tmp_path, "doomed")[0].id
    assert_contract("key_revoke", run_json(["key", "revoke", record_id], tmp_path, capsys))


# =================================================================================================
# 2. The checks that stop this file from being decorative
# =================================================================================================

def test_every_contract_path_was_actually_exercised(tmp_path, capsys):
    """Every command's contract must have been checked against a real document with real objects.

    Without this, a typo in a path — ``recommendations[].expcted`` — makes that key list silently
    vacuous, and a contract file that passes while checking nothing is worse than no contract file,
    because it is believed. Each command is re-run here against a fixture chosen so that every one
    of its paths has something to match, and a path that matched nothing is the failure."""
    for command in GUI_JSON_KEYS:
        matched = _run_for_coverage(command, tmp_path, capsys)
        empty = sorted(path for path, count in matched.items() if count == 0)
        assert not empty, (
            f"GUI_JSON_KEYS[{command!r}] declares {empty}, and nothing in the document matched. "
            f"Either the path has a typo, or the field it addresses is gone — both make that key "
            f"list check nothing at all."
        )


@pytest.mark.parametrize("command", sorted(GUI_JSON_KEYS))
def test_no_document_the_gui_renders_carries_a_credential(command, tmp_path, capsys):
    """No key material anywhere in anything a screen displays, at any depth.

    ``key new`` is the documented exception — it is the only command that can produce a key at all —
    and it is excluded by name rather than by the check being loosened. Everything else is checked
    for a plaintext-shaped value as well as for a suspicious field name, because a leak that shows
    up in a GUI ends up in a screenshot attached to a bug report."""
    document = _document_for(command, tmp_path, capsys)
    names = {name.lower() for name in walk_keys(document)}
    if command != "key_new":
        leaked = sorted(names & set(FORBIDDEN_ANYWHERE))
        assert not leaked, f"`fleet {command}` --json carries {leaked}, which a screen would render"
        assert "fl-" not in json.dumps(document), "a key-shaped value reached a rendered document"


def test_the_rust_bridge_points_at_this_constant_by_name():
    """The Rust side must name :data:`GUI_JSON_KEYS`, or the two halves of this contract are only
    connected by somebody remembering.

    Cheap and worth it: the bridge's whole justification for not modelling the fleet's schema is
    that this file pins the keys instead, and a reader arriving at ``cli.rs`` has to be able to find
    the pin. A rename here that did not update the doc comment leaves that reader with a dead
    pointer, which is how a discipline quietly stops being followed."""
    if not BRIDGE_RS.is_file():  # pragma: no cover - the desktop app is optional in a checkout
        pytest.skip(f"{BRIDGE_RS} is not present in this checkout")
    text = BRIDGE_RS.read_text(encoding="utf-8")
    assert "GUI_JSON_KEYS" in text, (
        f"{BRIDGE_RS} no longer names GUI_JSON_KEYS. The bridge's module docs are the only place "
        f"that tells a Rust reader where the JSON contract is pinned."
    )
    assert Path(__file__).name in text, (
        f"{BRIDGE_RS} no longer names {Path(__file__).name}."
    )


def test_the_commands_the_gui_can_call_are_the_commands_this_file_pins():
    """The contract's command list and the bridge's wrapper list must be the same set.

    A wrapper added to ``cli.rs`` without an entry here is a screen reading keys nothing checks —
    the exact gap this file exists to close — and an entry here with no wrapper is a contract for a
    call that cannot happen. Read out of the Rust source rather than restated, so it cannot drift."""
    if not BRIDGE_RS.is_file():  # pragma: no cover
        pytest.skip(f"{BRIDGE_RS} is not present in this checkout")
    import re

    text = BRIDGE_RS.read_text(encoding="utf-8")
    # The wrappers are the `pub fn`s in cli.rs that are not the plumbing. `run_json*` is the entry
    # point they all share and `interpreter`/`rediscover` are about this app rather than the fleet.
    plumbing = {"run_json", "run_json_timeout", "run_json_with", "interpreter", "rediscover"}
    wrappers = {
        name for name in re.findall(r"^pub fn ([a-z_0-9]+)\s*\(", text, flags=re.MULTILINE)
    } - plumbing
    assert wrappers == set(GUI_JSON_KEYS), (
        f"cli.rs exposes {sorted(wrappers)} but GUI_JSON_KEYS pins {sorted(GUI_JSON_KEYS)}. "
        f"Every command the desktop app can call needs its keys pinned here."
    )


# =================================================================================================
# Fixtures the commands above need on disk
# =================================================================================================

def _mint(tmp_path: Path, name: str):
    """Mint a real key in the store the CLI will read, so ``key list`` has something to list."""
    from forgeloop.fleet.keys import KeyStore

    return KeyStore(root=tmp_path / "fleet").create(name)


def _config_entry(config: InferenceConfig):
    """A cache entry shaped the way ``fleet cache`` reads one. Built with the cache module's own
    type rather than a dict, so a change to that type is a failure here rather than a fixture that
    quietly stops resembling the real thing."""
    from forgeloop.fleet.cache import ConfigEntry

    return ConfigEntry(
        key="cfgkey", hardware_fingerprint="abc123def456", model_key="Qwen3-8B-Q4_K_M.gguf",
        runtime_name="llama.cpp", runtime_version="b4500", config=config,
        # `decode_tps` in the JSON comes off the entry's BENCHMARK, not off the entry. Building the
        # fixture the way the store builds one is what makes that visible here rather than in the
        # app.
        benchmark=BenchmarkResult(config_key="cfgkey", decode_tps=31.5, ok=True, sane=True),
        saved_at="2026-01-01T00:00:00Z",
    )


def write_endpoint(tmp_path: Path) -> None:
    """Leave the note ``fleet serve`` leaves, using the CLI's own writer.

    Going through ``_write_endpoint_record`` rather than writing the file by hand is the point: the
    record's shape belongs to ``cli.py``, and a test that hand-rolled it would be asserting against
    its own idea of that shape."""
    endpoint = fleet_cli.Endpoint(
        openai_base_url="http://127.0.0.1:53411/v1",
        anthropic_base_url="http://127.0.0.1:53411",
        model="Qwen3-8B-Q4_K_M", host="127.0.0.1", port=53411,
        auth_required=True, key_ids=("abc123def456",),
        exposure="listening on 127.0.0.1 only - reachable from this machine and nothing else.",
    )
    written = fleet_cli._write_endpoint_record(deps(tmp_path), endpoint, pid=4242)
    assert written is not None, "the endpoint record could not be written"


def _document_for(command: str, tmp_path: Path, capsys) -> Any:
    """One document per contract entry, with whatever that command needs on disk first."""
    if command == "scan":
        return run_json(["scan"], tmp_path, capsys)
    if command == "search":
        return run_json(["search", "qwen3"], tmp_path, capsys)
    if command == "model":
        return run_json(["model", REFERENCE], tmp_path, capsys)
    if command == "plan":
        return run_json(["plan", REFERENCE], tmp_path, capsys)
    if command == "recommend":
        return run_json(["recommend", "--top", "1"], tmp_path, capsys)
    if command == "connect":
        write_endpoint(tmp_path)
        return run_json(["connect"], tmp_path, capsys)
    if command == "cache":
        root = tmp_path / "fleet"
        (root / "models").mkdir(parents=True, exist_ok=True)
        (root / "models" / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x" * 2048)
        return run_json(["cache"], tmp_path, capsys,
                        config_store=lambda: FakeConfigStore(
                            entries=[_config_entry(good_plan().config)]),
                        bench_store=lambda: FakeBenchStore(records=[1, 2, 3]))
    if command == "key_list":
        _mint(tmp_path, "laptop")
        return run_json(["key", "list"], tmp_path, capsys)
    if command == "key_new":
        return run_json(["key", "new", "--name", "the desktop app"], tmp_path, capsys)
    if command == "key_revoke":
        key_id = _mint(tmp_path, "doomed")[0].id
        return run_json(["key", "revoke", key_id], tmp_path, capsys)
    raise AssertionError(f"no fixture for {command!r} — add one when adding a contract entry")


def _run_for_coverage(command: str, tmp_path: Path, capsys) -> Dict[str, int]:
    """One command's document, run in its own subdirectory so the disk fixtures do not collide."""
    scratch = tmp_path / command
    scratch.mkdir(parents=True, exist_ok=True)
    return assert_contract(command, _document_for(command, scratch, capsys))
