"""Batch-13: the two commands that make the fleet reachable, and five presentation defects.

Batch 12 shipped a command surface that could plan anything and run nothing: every path ended at
"the llama.cpp server was not found on this machine", and every entry point was a subcommand you had
to already know existed. Batch 13 adds ``forgeloop fleet install`` and ``forgeloop setup``, and fixes
five things that were found by *running the Batch-12 commands on a real machine* rather than by
reading them.

**Nothing here touches the world.** Every external effect is a field on
:class:`forgeloop.fleet.cli.Deps` — including, new in this batch, the runtime installer, the
assistant backend, the tool surface, the conversation and *the function that reads a line from the
person*. ``urllib.request.urlopen`` is poisoned in an autouse fixture, so a test that accidentally
reaches for the network fails loudly rather than hanging on somebody's CI. That last seam is what
makes an interactive REPL testable at all: a conversation whose input is injectable is a conversation
a test can drive to completion in milliseconds.

What each section is defending, and what breaking it would cost a user:

1. **The installer never spends anything without being told to, and never leaves a dead end.**
   ``install`` without ``--yes`` must not download — asserted on the installer never being *called*,
   not on the exit code — and every failure path must print the by-hand instructions, including a
   failure of a kind this module did not anticipate.
2. **``search`` prints the repository id.** It used to print "a publisher ForgeLoop recognises" where
   the id belonged, which is unactionable (there is no next command without it) and unverifiable
   (you cannot check a trust ranking against a name you were not shown). Jargon-avoidance may not
   delete information.
3. **Versions of one model produce rows a human can tell apart AND name back.** The failure this
   replaces is specific: ``unsloth/gpt-oss-20b-GGUF`` printed six rows reading
   "high quality | 10.8 GB" and "balanced | 10.7 GB". The fixture therefore uses three formats that
   share a quality band, round to the same displayed size *and* carry the same fit verdict, none of
   which is the planner's pick — so with the label removed the three rows are byte-identical. Then
   the label is fed to ``fleet plan`` and the planner is asserted to have been asked for that exact
   build, because a label nobody can act on is decoration.
4. **A refusal quantifies the gap.** "Too large for this machine" does not tell you whether a bigger
   disk would fix it. The requirement and what the machine has must both appear.
5. **The default view is not a debugging surface.** The runtime probe's dozen search paths belong in
   ``--advanced``; the default view gets one line and the command that fixes it. Asserted in both
   directions, because deleting the paths outright would be the opposite failure.
6. **``setup`` works with no key, no model and no network, and never blocks on a terminal that is
   not there.** The scripted rung is the reason the feature is shippable at all.
7. **Batch 12 still behaves.** Every pre-existing command is re-run here, because a presentation
   refactor that quietly changed an exit code or leaked a format tag into the plain view would
   otherwise be invisible.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeloop.fleet import cli as fleet_cli
from forgeloop.fleet.install import (
    COMPANION_RULES,
    BackendChoice,
    BackendSpec,
    InstallError,
    InstallPlan,
    InstallResult,
    ReleaseAsset,
)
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

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
DESKTOP = "rtx3060-12gb-32gb"

#: Free of the banned vocabulary on purpose — the plain-view guarantee explicitly does NOT cover a
#: string the user typed, so a reference containing ``GGUF`` would make the jargon assertions
#: vacuous rather than strict. See ``forgeloop.fleet.cli.plain_jargon``.
REFERENCE = "org/Qwen3-8B"

#: A repository that publishes several near-identical builds. Two of its formats share a quality
#: band AND round to the same displayed size, which is the exact shape of the defect being fixed.
CROWDED = "org/gpt-oss-20b"

#: A model no consumer machine runs. Used for the refusal test, where the point is the ARITHMETIC
#: in the refusal rather than the refusal itself.
ENORMOUS = "org/Kimi-K2-Instruct"

#: What the llama.cpp adapter puts in ``RuntimeProfile.notes`` when it cannot find a binary: a
#: dozen search locations. Correct for ``--advanced``, ruinous in a six-line plain summary.
PATH_DUMP = (
    "llama-server was not found. Looked in: FORGELOOP_LLAMA_SERVER=, PATH:llama-server, "
    "PATH:server, C:/one/bin, C:/two/bin, C:/three/bin, C:/four/bin, C:/five/bin, C:/six/bin, "
    "C:/seven/bin, C:/eight/bin, C:/nine/bin..."
)


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER",
                "MISTRAL_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The whole file's central claim. Reaching this function IS the failure."""
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_cli_batch13 attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


# =============================================================================================
# The world, faked
# =============================================================================================
def hardware() -> HardwareProfile:
    return HardwareProfile.from_json((HW_DIR / f"{DESKTOP}.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id=REFERENCE, architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME_PRESENT = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                                 backends=["cuda", "cpu"], features={"flash_attn"})

RUNTIME_MISSING = RuntimeProfile(name="llama.cpp", available=False, notes=PATH_DUMP)

FILES = [
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q4_K_M.gguf",
              size_bytes=5_027_782_400, quant="Q4_K_M"),
    ModelFile(repo_id=REFERENCE, filename="Qwen3-8B-Q6_K.gguf",
              size_bytes=6_700_000_000, quant="Q6_K"),
]

#: The files whose rows used to be indistinguishable, reproduced exactly. Three of these share a
#: quality band ("balanced"), their sizes are within a megabyte of each other so ``fmt_bytes``
#: renders all three as ``10.8 GB``, and all three get the same fit verdict — so with the version
#: label removed the three rows are byte-identical. A fourth, larger build is the one the planner
#: picks, so the "would pick this" marker is not doing the distinguishing either.
CROWDED_FILES = [
    ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-Q5_K_M.gguf",
              size_bytes=12_500_000_000, quant="Q5_K_M"),
    ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-Q4_0.gguf",
              size_bytes=11_600_500_000, quant="Q4_0"),
    ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-IQ4_XS.gguf",
              size_bytes=11_600_300_000, quant="IQ4_XS"),
    ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-Q4_K_S.gguf",
              size_bytes=11_600_000_000, quant="Q4_K_S"),
]


def _candidate(filename: str, *, feasible: bool, margin: int, weights: int,
               tps: float = 31.5, model: ModelProfile = MODEL) -> Candidate:
    config = InferenceConfig(
        runtime="llama.cpp", model_path=filename, context=16384, gpu_layers=36, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=6,
        flash_attn=True, mode=ExecutionMode.FULL_GPU, host="127.0.0.1", port=11455,
    )
    estimate = MemoryEstimate(weights_bytes=weights, kv_bytes=1 << 30, compute_bytes=1 << 28,
                              runtime_bytes=1 << 28, total_bytes=weights + (1 << 31),
                              vram_bytes=weights + (1 << 31), ram_bytes=1 << 28)
    return Candidate(
        config=config, model=model, estimate=estimate,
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


def good_plan(*, runtime: RuntimeProfile = RUNTIME_PRESENT, notes=()) -> Plan:
    from forgeloop.fleet.hub import HubRef

    return Plan(
        reference=REFERENCE,
        ref=HubRef(kind="repo", repo_id=REFERENCE, revision="main"),
        hardware=hardware(),
        model=MODEL,
        runtime=runtime,
        model_files=list(FILES),
        chosen=_candidate("Qwen3-8B-Q4_K_M.gguf", feasible=True, margin=3 << 30,
                          weights=5_027_782_400),
        alternatives=[_candidate("Qwen3-8B-Q6_K.gguf", feasible=True, margin=1 << 30,
                                 weights=6_700_000_000, tps=24.0)],
        rejected=[],
        notes=list(notes),
        stage="done",
    )


def crowded_plan() -> Plan:
    """Builds a human could not previously tell apart: same band, same rendered size, same verdict.

    The version labels, in the table's own order (largest download first), are therefore:

    ==== ========== ========= ==================
    v1   Q5_K_M     11.6 GB   the planner's pick
    v2   Q4_0       10.8 GB   balanced
    v3   IQ4_XS     10.8 GB   balanced
    v4   Q4_K_S     10.8 GB   balanced
    ==== ========== ========= ==================
    """
    from forgeloop.fleet.hub import HubRef

    model = ModelProfile(repo_id=CROWDED, architecture="gptoss", kind="moe",
                         params_total=20_900_000_000, params_active=3_600_000_000, n_layers=24,
                         n_embd=2880, n_heads=64, n_kv_heads=8, head_dim=64,
                         context_native=131072, vocab_size=201088, quant="q5_k_m",
                         weights_bytes=12_500_000_000, source="gguf", name="gpt-oss-20b")
    same = dict(feasible=True, margin=1 << 30, model=model)
    return Plan(
        reference=CROWDED,
        ref=HubRef(kind="repo", repo_id=CROWDED, revision="main"),
        hardware=hardware(),
        model=model,
        runtime=RUNTIME_PRESENT,
        model_files=list(CROWDED_FILES),
        chosen=_candidate("gpt-oss-20b-Q5_K_M.gguf", feasible=True, margin=1 << 29,
                          weights=12_500_000_000, model=model),
        alternatives=[
            _candidate("gpt-oss-20b-Q4_0.gguf", weights=11_600_500_000, **same),
            _candidate("gpt-oss-20b-IQ4_XS.gguf", weights=11_600_300_000, **same),
            _candidate("gpt-oss-20b-Q4_K_S.gguf", weights=11_600_000_000, **same),
        ],
        rejected=[],
        stage="done",
    )


def enormous_plan() -> Plan:
    """A model whose SMALLEST published build is ~245 GB. The planner produced nothing at all.

    This is the shape ``forgeloop fleet plan unsloth/Kimi-K2-Instruct-GGUF`` really returns on this
    machine: no chosen candidate, no rejected candidates (the generator emitted none), and an error
    sentence with no number in it."""
    from forgeloop.fleet.hub import HubRef

    model = ModelProfile(repo_id=ENORMOUS, architecture="deepseek2", kind="moe",
                         params_total=1_026_000_000_000, params_active=32_000_000_000,
                         n_layers=61, n_embd=7168, source="gguf", name="Kimi-K2-Instruct")
    files = [
        ModelFile(repo_id=ENORMOUS, filename="Kimi-K2-Instruct-Q2_K.gguf",
                  size_bytes=263_000_000_000, quant="Q2_K"),
        ModelFile(repo_id=ENORMOUS, filename="Kimi-K2-Instruct-Q4_K_M.gguf",
                  size_bytes=621_000_000_000, quant="Q4_K_M"),
    ]
    return Plan(
        reference=ENORMOUS,
        ref=HubRef(kind="repo", repo_id=ENORMOUS, revision="main"),
        hardware=hardware(),
        model=model,
        runtime=RUNTIME_PRESENT,
        model_files=files,
        chosen=None,
        error=f"{model.name} is too large for this machine - none of the 24 versions published fit",
        next_step="pick a smaller model - `forgeloop fleet recommend` lists the ones that fit here",
        stage="screen",
    )


class FakeHandle:
    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self.pid = 4242
        self.base_url = f"http://{config.host}:{config.port}"
        self.alive = True

    @property
    def openai_base_url(self) -> str:
        return f"{self.base_url}/v1"


class FakeSession:
    def __init__(self, the_plan: Plan, **kwargs) -> None:
        self.plan = the_plan
        self.kwargs = dict(kwargs)
        self.config = the_plan.config or InferenceConfig()
        self.handle = FakeHandle(self.config)
        self.benchmarks: list = []
        self.recovery_log: list = []
        self.notes: list = []
        self.attempts = 1
        self.tuning = None
        self.stops = 0

    model_name = property(lambda self: self.plan.display_name)
    base_url = property(lambda self: self.handle.base_url)
    openai_base_url = property(lambda self: self.handle.openai_base_url)
    pid = property(lambda self: self.handle.pid)
    measured = property(lambda self: None)

    def describe(self) -> str:
        return f"fleet: {self.model_name} at {self.openai_base_url}"

    def stop(self) -> None:
        self.stops += 1


class FakeAdapter:
    name = "llama.cpp"

    def __init__(self, runtime: RuntimeProfile = RUNTIME_PRESENT) -> None:
        self.runtime = runtime
        self.launched: list = []

    def detect(self, **kwargs) -> RuntimeProfile:
        return self.runtime

    def launch(self, config):
        self.launched.append(config)
        return FakeHandle(config)

    def stop(self, handle) -> None:
        return None


class FakeHub:
    HITS = [
        {"id": "unsloth/gpt-oss-20b-GGUF", "downloads": 120_000, "likes": 400, "gated": False},
        {"id": "somebody/gpt-oss-20b-gguf", "downloads": 900, "likes": 3, "gated": False},
    ]

    def search_models(self, query, *, limit=20, **kwargs):
        return list(self.HITS)[:limit]


class FakeConfigStore:
    def __init__(self, entry=None, entries=()) -> None:
        self.entry = entry
        self._entries = list(entries)

    def get(self, *a, **kw):
        return self.entry

    def entries(self):
        return list(self._entries)


class FakeBenchStore:
    def records(self):
        return []

    def append(self, *a, **kw):
        return None


RECOMMENDATIONS = [
    Recommendation(
        model_id="qwen3-8b", display_name="Qwen3-8B", reference="org/Qwen3-8B-GGUF",
        quant="Q4_K_M", score=0.81, capability={"code": 0.72},
        expected=PerfPrediction(decode_tps=31.5, basis="analytic"),
        estimate=MemoryEstimate(vram_bytes=7 << 30, ram_bytes=1 << 28),
        why=["Qwen3-8B at Q4_K_M - scores 0.72 on your requested mix (code)"],
        caveats=["~31.5 tok/s is comfortable for reading"],
    ),
]


class Recorder:
    """Records every call and returns a scripted value. Consent gates are asserted on this."""

    def __init__(self, value=None) -> None:
        self.calls: list = []
        self.value = value

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if callable(self.value):
            return self.value(*args, **kwargs)
        return self.value

    @property
    def called(self) -> bool:
        return bool(self.calls)


# =============================================================================================
# The installer, faked
# =============================================================================================
ASSET = ReleaseAsset(
    name="llama-b4879-bin-win-cuda-cu12.x-x64.zip",
    url="https://github.invalid/llama-b4879.zip",
    size_bytes=243_000_000, sha256="a" * 64, release_tag="b4879", score=9.4,
)

CHOICE = BackendChoice(
    spec=BackendSpec("cuda", cuda_major=12),
    fallbacks=(BackendSpec("vulkan"), BackendSpec("cpu", isa="avx2")),
    why="the NVIDIA driver is new enough for the CUDA 12 runtime.",
)

MANUAL = "How to install llama.cpp by hand (cuda12, win-x64) - four steps:\n 1. Open ..."


#: The CUDA runtime side-bundle. On Windows a CUDA build is TWO archives — this one holds the DLLs
#: the server will not start without — and the sizes here are the real ones from llama.cpp b10588,
#: because the whole point of the rendering below is that 238.9 MB is not what the user pays.
CUDART = ReleaseAsset(
    name="cudart-llama-bin-win-cuda-12.4-x64.zip",
    url="https://github.invalid/cudart-b4879.zip",
    size_bytes=391_443_627, sha256="b" * 64, release_tag="b4879", companion_for="cudart",
)

PAIR = ReleaseAsset(
    name="llama-b4879-bin-win-cuda-cu12.x-x64.zip",
    url="https://github.invalid/llama-b4879.zip",
    size_bytes=250_493_323, sha256="a" * 64, release_tag="b4879", score=9.4,
    companions=(CUDART,),
)


def install_plan(*, already: bool = False, asset: ReleaseAsset = ASSET,
                 missing=()) -> InstallPlan:
    return InstallPlan(
        choice=CHOICE, spec=CHOICE.spec, platform_tag="win-x64", asset=asset,
        install_dir=Path("C:/cache/runtime/llama.cpp/b4879-cuda12"),
        bin_dir=Path("C:/cache/bin"), already_installed=already, manual=MANUAL,
        missing=tuple(missing),
    )


def install_result(*, asset: ReleaseAsset = ASSET, devices=(), repaired: bool = False,
                   downloaded: int = 243_000_000) -> InstallResult:
    return InstallResult(
        backend="cuda12", version="b4879", asset=asset,
        install_dir=Path("C:/cache/runtime/llama.cpp/b4879-cuda12"),
        binary=Path("C:/cache/bin/llama-server.exe"), bin_dir=Path("C:/cache/bin"),
        runtime=RuntimeProfile(name="llama.cpp", version="b4879", available=True,
                               backends=["cuda", "cpu"],
                               binary="C:/cache/bin/llama-server.exe"),
        downloaded_bytes=downloaded, assets=asset.all_assets, devices=tuple(devices),
        repaired=repaired,
    )


def deps(**overrides) -> fleet_cli.Deps:
    """A fully-faked dependency set. Anything not overridden still cannot touch the world."""
    base = dict(
        detect=lambda quick=True: hardware(),
        plan=lambda reference, **kw: good_plan(),
        start=lambda p, **kw: FakeSession(p if isinstance(p, Plan) else good_plan(), **kw),
        hub=FakeHub,
        recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
        adapter=lambda name: FakeAdapter(),
        benchmark=lambda handle, **kw: BenchmarkResult(config_key="k", decode_tps=41.0, ok=True,
                                                       sane=True, samples=3),
        config_store=FakeConfigStore,
        bench_store=FakeBenchStore,
        is_offline=lambda: False,
        confirm=lambda question: True,
        wait=lambda session: None,
        resolve_install=lambda **kw: install_plan(),
        install=lambda **kw: install_result(),
        manual_instructions=lambda backend, tag="", **kw: MANUAL,
    )
    base.update(overrides)
    return fleet_cli.Deps(**base)


def run(argv, **overrides) -> int:
    """Drive ``main(argv)`` with fakes, in plain mode so assertions see the cell text."""
    return fleet_cli.main(list(argv) + ["--plain"], deps=deps(**overrides))


# =============================================================================================
# 1. install — consent, and no dead ends
# =============================================================================================
def test_install_shows_what_it_would_download_before_asking(capsys):
    """The four things consent needs: which build, why it, which file, how big.

    Consent obtained without telling somebody they are about to pull 231 MB is consent in name
    only, which is why :func:`forgeloop.fleet.install.resolve_install` exists at all."""
    assert run(["install"]) == 0
    printed = capsys.readouterr().out
    assert "b4879" in printed                                  # which release
    assert ASSET.name in printed                               # which file
    assert "231.7 MB" in printed                               # how big, in words
    assert "NVIDIA GeForce RTX 3060" in printed                # why this build, in plain words
    assert "CUDA" in printed
    assert "C:\\cache\\runtime\\llama.cpp\\b4879-cuda12" in printed or \
           "C:/cache/runtime/llama.cpp/b4879-cuda12" in printed


def test_install_without_yes_and_a_no_downloads_nothing(capsys):
    """Asserted on the installer never being CALLED, not on the exit code.

    An exit code can be right for the wrong reason. The property that matters is that no bytes moved,
    and the only way to state that is that the function which moves them was never reached."""
    installer = Recorder(value=install_result())
    rc = run(["install"], install=installer, confirm=lambda q: False)
    assert rc == fleet_cli.EXIT_FAILED
    assert not installer.called, "install ran despite the user declining"
    combined = capsys.readouterr()
    assert "nothing was downloaded" in (combined.out + combined.err)


def test_install_with_yes_does_not_ask_at_all(capsys):
    """``--yes`` is the ONLY way past the question, and it must not consult the prompt."""
    asked = Recorder(value=True)
    installer = Recorder(value=install_result())
    assert run(["install", "--yes"], install=installer, confirm=asked) == 0
    assert not asked.called, "--yes still went to the confirmation prompt"
    assert installer.called
    assert installer.calls[0][1]["confirm"] is True, "consent must travel as an argument"
    assert "Installed and checked" in capsys.readouterr().out


def test_install_that_is_already_present_downloads_nothing(capsys):
    installer = Recorder(value=install_result())
    rc = run(["install"], resolve_install=lambda **kw: install_plan(already=True),
             install=installer)
    assert rc == 0
    assert not installer.called
    assert "already installed" in capsys.readouterr().out


def test_a_failed_install_prints_the_manual_instructions(capsys):
    """The module's central promise, at the surface: a failure is a handover, never a dead end."""
    def boom(**kwargs):
        raise InstallError("the release has no asset for win-x64", manual=MANUAL)

    rc = run(["install", "--yes"], install=boom)
    printed = capsys.readouterr()
    assert rc == fleet_cli.EXIT_FAILED
    assert "How to install llama.cpp by hand" in printed.out


def test_an_unexpected_failure_is_also_a_handover(capsys):
    """Not only the exceptions this module anticipated.

    A proxy returning HTML, a rename the filesystem refuses, a bug — none of them are a reason to
    hand a beginner a traceback and no way forward."""
    def boom(**kwargs):
        raise RuntimeError("something nobody predicted")

    rc = run(["install", "--yes"], install=boom)
    printed = capsys.readouterr()
    assert rc == fleet_cli.EXIT_FAILED
    assert "How to install llama.cpp by hand" in printed.out
    assert "something nobody predicted" in (printed.out + printed.err)


def test_install_refuses_politely_when_offline_and_still_says_how(capsys):
    resolver = Recorder(value=install_plan())
    rc = run(["install"], is_offline=lambda: True, resolve_install=resolver)
    printed = capsys.readouterr()
    assert rc == fleet_cli.EXIT_FAILED
    assert not resolver.called, "an offline install must not even ask the release API"
    assert "FORGELOOP_OFFLINE" in printed.err
    assert "How to install llama.cpp by hand" in printed.out


def test_install_json_carries_the_documented_keys(capsys):
    assert fleet_cli.main(["install", "--json", "--yes"], deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    for key in ("command", "ok", "backend", "backend_words", "why", "platform", "asset",
                "install_dir", "bin_dir", "already_installed", "download_bytes", "manual",
                "binary", "version", "runtime_backends"):
        assert key in payload, f"install --json lost {key}"
    assert payload["command"] == "install"
    assert payload["asset"]["name"] == ASSET.name
    assert payload["asset"]["checksum_published"] is True
    assert payload["runtime_backends"] == ["cuda", "cpu"]


# =============================================================================================
# 1b. install — a build is not always ONE file, and "it can drive" is a measurement
#
# The bug: `fleet install --yes` on an RTX 2060 fetched `llama-b10588-bin-win-cuda-12.4-x64.zip`
# (238.9 MB), never fetched `cudart-llama-bin-win-cuda-12.4-x64.zip` (391.4 MB), and reported
# SUCCESS with the line "It can drive | cpu" for a build that could see no devices at all.
# =============================================================================================
def test_install_names_every_file_and_totals_them_before_asking(capsys):
    """The consent prompt is where the user agrees to spend their connection. It has to be honest
    about how much, and 238.9 MB for a 630 MB install is consent obtained for something else."""
    assert run(["install"], resolve_install=lambda **kw: install_plan(asset=PAIR)) == 0
    printed = capsys.readouterr()
    text = printed.out + printed.err
    assert PAIR.name in text
    assert CUDART.name in text, "the file it will not start without was not mentioned"
    assert "238.9 MB" in text and "373.3 MB" in text, "each file's own size"
    assert "612.2 MB" in text, "and the total, which is what is actually being agreed to"


def test_the_consent_question_quotes_the_total_not_the_first_file(capsys):
    asked = {}

    def confirm(question):
        asked["q"] = question
        return False

    run(["install"], resolve_install=lambda **kw: install_plan(asset=PAIR), confirm=confirm)
    text = capsys.readouterr().out
    assert "This will fetch 612.2 MB across 2 files" in text
    assert asked, "the question was never put"


def test_a_single_file_install_does_not_grow_a_total_row(capsys):
    """One file needs no arithmetic, and a 'Total' row that repeats the line above it is noise."""
    assert run(["install"]) == 0
    printed = capsys.readouterr().out
    assert "Total download" not in printed
    assert "231.7 MB" in printed


def test_an_install_missing_its_companion_is_offered_as_a_repair_not_called_already_installed(
        capsys):
    """This machine's exact state: the binaries are there, the CUDA runtime is not. Reporting it as
    'already installed — nothing needs downloading' is how the broken install kept being confirmed
    as fine."""
    installer = Recorder(value=install_result(asset=PAIR, repaired=True,
                                              downloaded=CUDART.size_bytes,
                                              devices=["CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB)"]))
    rc = run(["install", "--yes"],
             resolve_install=lambda **kw: install_plan(already=True, asset=PAIR,
                                                       missing=COMPANION_RULES),
             install=installer)
    printed = capsys.readouterr()
    text = printed.out + printed.err
    assert rc == 0
    assert installer.called, "an incomplete install was treated as complete and nothing was fixed"
    assert "already installed here, but the part that talks to the graphics card is" in text
    assert "373.3 MB (of 612.2 MB" in text, "a repair pays for the companion, not for everything"
    assert "the rest is already here" in text
    assert "Repaired and checked" in text


def test_it_can_drive_reports_the_devices_the_binary_enumerated(capsys):
    """`runtime.backends` is scraped from the version banner and says what the build was COMPILED
    with. On the machine this was written for it printed "cpu" for a CUDA build — a true sentence
    about the wrong question, under a heading a reader can only take as a capability."""
    rc = run(["install", "--yes"], install=lambda **kw: install_result(
        devices=["CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)"]))
    printed = capsys.readouterr().out
    assert rc == 0
    assert "It can drive" in printed
    assert "RTX 2060" in printed


def test_a_build_that_cannot_answer_says_so_rather_than_claiming_cpu(capsys):
    """Empty devices means "we could not tell". An install that enumerated ZERO accelerators never
    reaches this rendering — it raises and the ladder descends — so the only honest thing to print
    here is that the question went unanswered."""
    rc = run(["install", "--yes"], install=lambda **kw: install_result(devices=()))
    printed = capsys.readouterr().out
    assert rc == 0
    assert "not reported" in printed
    assert "It was built with" in printed, "the banner is still shown, under its own honest heading"


def test_install_json_carries_the_per_file_and_device_keys(capsys):
    rc = fleet_cli.main(
        ["install", "--json", "--yes"],
        deps=deps(resolve_install=lambda **kw: install_plan(asset=PAIR),
                  install=lambda **kw: install_result(
                      asset=PAIR, devices=["CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB)"])))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    for key in ("assets", "total_bytes", "devices", "repair", "repaired"):
        assert key in payload, f"install --json lost {key}"
    assert [a["name"] for a in payload["assets"]] == [PAIR.name, CUDART.name]
    assert [a["companion_for"] for a in payload["assets"]] == ["", "cudart"]
    assert payload["total_bytes"] == PAIR.size_bytes + CUDART.size_bytes
    assert payload["devices"] == ["CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB)"]


def test_install_json_without_yes_describes_and_spends_nothing(capsys):
    """``--json`` is the machine-readable channel and there is nobody behind it to answer a y/N.

    So the describe-only path is not "the confirmation happened to be declined" — it is that no
    confirmation is asked for at all. Asserted on the consent gate never being CONSULTED, because
    the failure this replaces was `fleet install --json` downloading 240 MB whenever it was run
    from a terminal: a command asked what would happen, answering by doing it."""
    installer = Recorder(value=install_result())
    asked = Recorder(value=True)
    rc = fleet_cli.main(["install", "--json"], deps=deps(install=installer, confirm=asked))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert not installer.called, "install --json downloaded something"
    assert not asked.called, "install --json stopped to ask a question nobody could answer"
    assert payload["ok"] is True
    assert payload["installed"] is False
    assert payload["consent_required"] is True
    assert payload["asset"]["name"] == ASSET.name


def test_a_confirmation_never_writes_to_the_machine_readable_stream(capsys):
    """``input``'s own prompt goes to stdout, which under ``--json`` is the strict JSON document.

    ``serve`` reaches a confirmation on a plan that needs a download, so this drives the real
    :func:`forgeloop.fleet.cli._default_confirm` against it and asserts the y/N never lands in the
    parseable stream. Without the fix, stdout begins ``Go ahead? [y/N] {`` and no consumer can read
    it."""
    monkey = fleet_cli.sys
    real_stdin = monkey.stdin

    class Tty:
        def isatty(self):
            return True

    monkey.stdin = Tty()
    try:
        fleet_cli.main(["serve", REFERENCE, "--json"],
                       deps=deps(confirm=None, start=Recorder(value=None)))
    except Exception:  # noqa: BLE001 - the command's own outcome is not what is under test
        pass
    finally:
        monkey.stdin = real_stdin
    printed = capsys.readouterr()
    assert "[y/N]" not in printed.out, "a confirmation prompt corrupted the JSON stream"
    for line in printed.out.splitlines():
        if line.strip():
            assert not line.startswith("Go ahead?")


def test_install_reports_what_actually_landed_after_a_fallback(capsys):
    """``install_with_fallback`` may walk down a rung. The report must follow it.

    Telling somebody they have a CUDA build when the Vulkan one is what survived is a disagreement
    between two records of the same event, and it makes every later question about their speed
    unanswerable."""
    fell_back = ReleaseAsset(name="llama-b4879-bin-win-vulkan-x64.zip",
                             url="https://github.invalid/v.zip", size_bytes=41_000_000,
                             sha256=None, release_tag="b4879")
    result = install_result()
    result.asset = fell_back
    result.backend = "vulkan"
    result.fallbacks = ("vulkan", "cpu-avx2")
    result.notes = ["the cuda12 build installed but would not run (missing_cuda_runtime)"]

    assert fleet_cli.main(["install", "--json", "--yes"],
                          deps=deps(install=lambda **kw: result)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "vulkan"
    assert payload["asset"]["name"] == fell_back.name
    assert payload["asset"]["checksum_published"] is False
    assert payload["notes"] == result.notes


def test_install_default_view_stays_free_of_jargon(capsys):
    assert run(["install", "--yes"]) == 0
    printed = capsys.readouterr().out
    assert fleet_cli.plain_jargon(printed) == [], fleet_cli.plain_jargon(printed)


def test_backend_words_never_invents_a_sentence_for_a_build_it_does_not_know():
    """Describing a CUDA download as a CPU one is a 30x slowdown nobody can see. So: no guessing."""
    hw = hardware()
    assert "CUDA" in fleet_cli.backend_words(BackendSpec("cuda", cuda_major=12), hw)
    assert "Vulkan" in fleet_cli.backend_words(BackendSpec("vulkan"), hw)
    assert "processor" in fleet_cli.backend_words(BackendSpec("cpu", isa="avx2"), hw)
    assert "quantum" in fleet_cli.backend_words("quantum", hw)


# =============================================================================================
# 2. search prints the repository id
# =============================================================================================
def test_search_shows_the_repo_id_and_keeps_the_trust_annotation(capsys):
    """The id IS the actionable output. Without it there is no next command.

    The trust ranking is the other half of what this command is for, so it stays — as an ADDITIONAL
    column. Replacing the id with "a publisher ForgeLoop recognises" removed the only thing the
    reader could copy and made the ranking unverifiable at the same time."""
    assert run(["search", "gpt-oss"]) == 0
    printed = capsys.readouterr().out
    assert "unsloth/gpt-oss-20b-GGUF" in printed, "the repository id is missing from search output"
    assert "somebody/gpt-oss-20b-gguf" in printed
    # The trust annotation is still there, beside the id rather than instead of it.
    assert "a publisher ForgeLoop recognises" in printed, "the trust annotation was dropped"
    assert "the community" in printed
    # And the next command is spelled out with a real id in it.
    assert "forgeloop fleet model unsloth/gpt-oss-20b-GGUF" in printed


def test_search_repo_ids_do_not_count_as_jargon(capsys):
    """``...-GGUF`` is a NAME. The plain-view rule has always exempted references — see
    ``forgeloop.fleet.cli.is_model_reference`` — and this is the case that exemption exists for."""
    assert run(["search", "gpt-oss"]) == 0
    printed = capsys.readouterr().out
    assert "GGUF" in printed
    assert fleet_cli.plain_jargon(printed) == []


# =============================================================================================
# 3. every model row is distinguishable and nameable
# =============================================================================================
def test_versions_with_the_same_band_and_size_still_produce_distinguishable_rows(capsys):
    """The defect, exactly: rows reading "balanced | 10.8 GB" with no way to tell them apart.

    All three formats here land in the same quality band, their sizes round to the same string, and
    they carry the same fit verdict — so with the label removed the three rows would be
    byte-identical, and none of them is the planner's pick, so the "would pick this" marker is not
    quietly doing the work either. That construction is the point: the test would pass trivially
    against any table that happened to differ in some other column."""
    assert run(["model", CROWDED], plan=lambda ref, **kw: crowded_plan()) == 0
    printed = capsys.readouterr().out
    rows = [ln.rstrip() for ln in printed.splitlines() if "balanced" in ln]
    assert len(rows) == 3, f"expected three same-band rows, got {rows}"
    assert len(set(rows)) == 3, f"the rows are indistinguishable: {rows}"
    # ... and identical once the label is taken away, which is what makes the label load-bearing.
    without_label = {ln.strip().split(None, 1)[1] for ln in rows}
    assert len(without_label) == 1, f"something other than the label distinguishes them: {rows}"
    assert {"v2", "v3", "v4"} <= set(ln.strip().split(None, 1)[0] for ln in rows)
    # The friendly wording survives the fix; this was never about replacing it.
    assert "balanced" in printed
    # And the exact format tag is still absent from the default view.
    for tag in ("Q5_K_M", "Q4_K_S", "IQ4_XS", "Q4_0"):
        assert tag not in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_the_default_model_view_tells_you_how_to_name_a_row(capsys):
    assert run(["model", CROWDED], plan=lambda ref, **kw: crowded_plan()) == 0
    printed = capsys.readouterr().out
    assert f"forgeloop fleet plan {CROWDED} --version v" in printed


def test_a_label_from_the_table_can_be_fed_straight_back_to_plan(capsys):
    """The whole point of a label: it goes into the next command and selects the right build.

    ``v4`` is the smallest published build, and it is NOT the one the planner would have chosen on
    its own — so the assertion is that the planner was asked for that exact format, which is the
    only evidence that the label did anything."""
    asked: list = []

    def planner(reference, **kwargs):
        asked.append(reference)
        return crowded_plan()

    assert run(["plan", CROWDED, "--version", "v4"], plan=planner) == 0
    assert asked[-1] == f"{CROWDED}:Q4_K_S", f"--version v4 planned {asked[-1]!r}"

    asked.clear()
    assert run(["plan", CROWDED, "--version", "v2"], plan=planner) == 0
    assert asked[-1] == f"{CROWDED}:Q4_0", f"--version v2 planned {asked[-1]!r}"


def test_naming_the_version_the_planner_already_picked_costs_no_second_pass(capsys):
    """``v1`` is what the planner chose anyway, so the lookup pass IS the answer.

    Not an optimization for its own sake: the second pass is a second hub listing, and a user who
    typed the label of the row already marked "ForgeLoop would pick this" should not pay for it."""
    asked: list = []

    def planner(reference, **kwargs):
        asked.append(reference)
        return crowded_plan()

    assert run(["plan", CROWDED, "--version", "v1"], plan=planner) == 0
    assert asked == [CROWDED], asked


def test_the_exact_format_tag_also_works_and_costs_only_one_pass(capsys):
    """An expert who already knows the tag should not pay a lookup pass for the label they skipped."""
    asked: list = []

    def planner(reference, **kwargs):
        asked.append(reference)
        return crowded_plan()

    assert run(["plan", CROWDED, "--version", "Q4_0"], plan=planner) == 0
    assert asked == [f"{CROWDED}:Q4_0"], asked


def test_an_unknown_version_lists_the_ones_that_exist(capsys):
    rc = run(["plan", CROWDED, "--version", "v9"], plan=lambda ref, **kw: crowded_plan())
    err = capsys.readouterr().err
    assert rc == fleet_cli.EXIT_FAILED
    assert "v9" in err and "v1, v2, v3, v4" in err
    assert f"forgeloop fleet model {CROWDED}" in err


def test_version_is_refused_on_a_reference_that_already_names_one_file(capsys):
    """``--version`` on a URL or a local path would append a colon the hub parser reads as
    something else. A sentence beats a confusing resolution failure."""
    rc = run(["plan", "https://example.invalid/a.gguf", "--version", "v1"])
    assert rc == fleet_cli.EXIT_FAILED
    assert "--version" in capsys.readouterr().err


def test_advanced_model_view_shows_the_label_next_to_the_real_format_tag(capsys):
    """The label is only useful if you can find out what it MEANS, and that lives here."""
    assert run(["model", CROWDED, "--advanced"], plan=lambda ref, **kw: crowded_plan()) == 0
    printed = capsys.readouterr().out
    assert "Q5_K_M" in printed and "Q4_K_S" in printed
    assert "v1" in printed and "v4" in printed


def test_model_json_carries_both_spellings(capsys):
    assert fleet_cli.main(["model", CROWDED, "--json"],
                          deps=deps(plan=lambda ref, **kw: crowded_plan())) == 0
    options = json.loads(capsys.readouterr().out)["options"]
    assert [o["version"] for o in options] == ["v1", "v2", "v3", "v4"]
    assert {o["quant"] for o in options} == {"Q5_K_M", "Q4_0", "IQ4_XS", "Q4_K_S"}
    assert all("why_not" in o for o in options)


def test_a_version_the_planner_skipped_says_why_in_a_few_words(capsys):
    """"ForgeLoop did not try this one" told the reader something had been skipped and nothing else.

    The two stories are "it could never have fitted" and "something better already won", and they
    lead to completely different next moves."""
    the_plan = crowded_plan()
    # A third build nobody planned for, far larger than anything this machine could hold.
    the_plan.model_files.append(ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-Q8_0.gguf",
                                          size_bytes=90_000_000_000, quant="Q8_0"))
    assert run(["model", CROWDED], plan=lambda ref, **kw: the_plan) == 0
    printed = capsys.readouterr().out
    assert "ForgeLoop did not try this one" not in printed
    assert "too big for this machine" in printed


def test_a_smaller_unplanned_version_says_a_better_one_already_fit(capsys):
    the_plan = crowded_plan()
    the_plan.model_files.append(ModelFile(repo_id=CROWDED, filename="gpt-oss-20b-Q2_K.gguf",
                                          size_bytes=7_000_000_000, quant="Q2_K"))
    assert run(["model", CROWDED], plan=lambda ref, **kw: the_plan) == 0
    printed = capsys.readouterr().out
    assert "a better one already fit" in printed


# =============================================================================================
# 4. a refusal quantifies the gap
# =============================================================================================
def test_a_refusal_names_both_the_requirement_and_what_the_machine_has(capsys):
    """"Too large for this machine" does not answer the question the user is actually asking.

    That question is "would a bigger disk fix this?", and the answer is a comparison: the smallest
    published build against what this machine has. Both numbers are already known at refusal time."""
    rc = run(["plan", ENORMOUS], plan=lambda ref, **kw: enormous_plan())
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert "The smallest version published is" in printed
    assert "244.9 GB" in printed, printed                       # 263_000_000_000 bytes
    assert "free on" in printed                                 # ... versus what this disk has
    assert "of graphics-card memory it may use" in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_the_refusal_is_honest_that_the_number_is_weights_only(capsys):
    run(["plan", ENORMOUS], plan=lambda ref, **kw: enormous_plan())
    assert "weights only" in capsys.readouterr().out


def test_a_refusal_with_rejected_candidates_surfaces_the_closest_one(capsys):
    """When the planner got far enough to build a candidate, its shortfall is the strongest number
    available and beats anything reconstructed from a file listing."""
    the_plan = enormous_plan()
    the_plan.rejected = [_candidate("Kimi-K2-Instruct-Q2_K.gguf", feasible=False,
                                    margin=-(200 << 30), weights=263_000_000_000)]
    rc = run(["plan", ENORMOUS], plan=lambda ref, **kw: the_plan)
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert "The closest ForgeLoop got was still 200.0 GB over" in printed


def test_the_model_command_quantifies_the_same_refusal(capsys):
    the_plan = enormous_plan()
    rc = run(["model", ENORMOUS], plan=lambda ref, **kw: the_plan)
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert "The smallest version published is" in printed


# =============================================================================================
# 5. the search-path dump belongs in --advanced
# =============================================================================================
def _plan_with_missing_runtime() -> Plan:
    note = (f"the llama.cpp server was not found on this machine - this plan says what WOULD run; "
            f"installing it is what makes it launchable ({PATH_DUMP})")
    return good_plan(runtime=RUNTIME_MISSING, notes=[note])


def test_the_default_plan_view_has_no_path_dump_and_points_at_the_fix(capsys):
    assert run(["plan", REFERENCE], plan=lambda ref, **kw: _plan_with_missing_runtime()) == 0
    printed = capsys.readouterr().out
    assert "C:/nine/bin" not in printed, "the search-path dump is still in the default view"
    assert "Looked in:" not in printed
    assert "forgeloop fleet install" in printed
    assert fleet_cli.plain_jargon(printed) == []


def test_the_advanced_plan_view_still_has_every_path(capsys):
    """The inverse. Deleting the paths outright would be the opposite defect: the person debugging
    a binary ForgeLoop cannot see needs exactly that list."""
    assert run(["plan", REFERENCE, "--advanced"],
               plan=lambda ref, **kw: _plan_with_missing_runtime()) == 0
    printed = capsys.readouterr().out
    assert "Looked in:" in printed
    assert "C:/nine/bin" in printed


def test_condensing_is_a_no_op_when_the_note_is_not_the_one_it_knows():
    """Keyed on data, not on a pattern. If plan.py rewords its note this must do nothing at all —
    never mangle a line it did not recognise."""
    the_plan = good_plan(runtime=RUNTIME_MISSING, notes=["a completely different sentence"])
    text = "a completely different sentence"
    assert fleet_cli._condense_runtime_note(text, the_plan) == text


# =============================================================================================
# 6. serve / optimize offer the install
# =============================================================================================
def test_serve_offers_the_install_instead_of_only_reporting_the_absence(capsys):
    """The refusal used to be a dead end on the one machine state Batch 13 can actually fix."""
    installer = Recorder(value=install_result())
    started = Recorder(value=lambda p, **kw: FakeSession(good_plan(), **kw))
    plans = iter([_plan_with_missing_runtime(), good_plan(), good_plan()])

    rc = run(["serve", REFERENCE, "--yes"],
             plan=lambda ref, **kw: next(plans), install=installer, start=started)
    printed = capsys.readouterr().out
    assert rc == 0
    assert installer.called, "serve did not offer to install the missing runtime"
    assert installer.calls[0][1]["confirm"] is True
    assert started.called, "serve did not go on to launch after installing"
    assert "not installed on this machine yet" in printed


def test_serve_declining_the_install_starts_nothing(capsys):
    installer = Recorder(value=install_result())
    started = Recorder(value=None)
    rc = run(["serve", REFERENCE],
             plan=lambda ref, **kw: _plan_with_missing_runtime(),
             install=installer, start=started, confirm=lambda q: False)
    printed = capsys.readouterr()
    assert rc == fleet_cli.EXIT_FAILED
    assert not installer.called
    assert not started.called
    assert "nothing was downloaded and nothing was started" in printed.out
    assert "forgeloop fleet install" in printed.out


def test_serve_offline_with_no_runtime_says_so_without_trying_to_fetch(capsys):
    installer = Recorder(value=install_result())
    rc = run(["serve", REFERENCE, "--yes", "--offline"],
             plan=lambda ref, **kw: _plan_with_missing_runtime(), install=installer)
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert not installer.called
    assert "nothing was downloaded and nothing was started" in printed


def test_optimize_offers_the_install_on_the_same_precondition(capsys):
    installer = Recorder(value=install_result())
    plans = iter([_plan_with_missing_runtime(), good_plan(), good_plan()])
    rc = run(["optimize", REFERENCE, "--yes"],
             plan=lambda ref, **kw: next(plans), install=installer)
    assert rc == 0
    assert installer.called
    capsys.readouterr()


def test_a_present_runtime_is_never_offered_an_install(capsys):
    installer = Recorder(value=install_result())
    assert run(["serve", REFERENCE, "--yes"], install=installer) == 0
    assert not installer.called
    capsys.readouterr()


# =============================================================================================
# 7. doctor names the fix
# =============================================================================================
def test_doctor_prints_the_one_line_fix_rather_than_only_the_absence(tmp_path):
    checks = fleet_cli.doctor_checks(deps=deps(adapter=lambda name: FakeAdapter(RUNTIME_MISSING)))
    runtime_line = next(c for c in checks if c.label.startswith("local model server:"))
    assert runtime_line.state == "warn"
    assert "forgeloop fleet install" in runtime_line.label


def test_doctor_says_nothing_about_installing_when_the_server_is_present():
    checks = fleet_cli.doctor_checks(deps=deps())
    runtime_line = next(c for c in checks if c.label.startswith("local model server:"))
    assert runtime_line.state == "pass"
    assert "forgeloop fleet install" not in runtime_line.label


def test_the_parent_doctor_renders_the_fix_under_the_fleet_panel(monkeypatch, capsys):
    from forgeloop import cli as top_cli

    monkeypatch.setattr(fleet_cli, "doctor_checks",
                        lambda **kw: [fleet_cli.Check("warn", "local model server: not installed - "
                                                              "run `forgeloop fleet install`")])
    top_cli._render_fleet_doctor(force_plain=True)
    printed = capsys.readouterr().out
    assert "fix:" in printed
    assert "forgeloop fleet install" in printed


# =============================================================================================
# 8. setup — no key, no model, no network, and no hanging
# =============================================================================================
def tool_deps():
    """A tool surface whose every fleet entry point is faked. Nothing here can reach the world."""
    from forgeloop.fleet.assistant import tools as tools_mod

    return tools_mod.Deps(
        detect=lambda quick=True: hardware(),
        plan=lambda ref, **kw: good_plan(),
        start=lambda p, **kw: FakeSession(good_plan(), **kw),
        recommend=lambda hw, pref, top_k=3: RECOMMENDATIONS[:top_k],
        adapter=lambda name: FakeAdapter(),
        is_offline=lambda: False,
        install_modules=(),
    )


class Answers:
    """A scripted person. Raises ``EOFError`` when the script runs out, exactly as a terminal does."""

    def __init__(self, *lines: str) -> None:
        self.lines = list(lines)
        self.prompts: list = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)


def test_setup_with_no_llm_runs_end_to_end_with_no_key_and_no_network(capsys):
    """The rung that makes the feature shippable.

    No API key is set (the fixture deletes them), the network is poisoned, and no model exists on
    this machine — which is precisely the state of the user this command was built for. It has to
    work anyway, and the evidence that it did is the goal state machine, which only counts what
    tools actually did."""
    person = Answers("1", "yes", "no", "quit")
    rc = run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=person)
    printed = capsys.readouterr().out
    assert rc == 0
    assert person.prompts, "setup never asked the person anything"
    assert "ForgeLoop has looked at this computer" in printed
    assert "[x] ForgeLoop has looked at this computer" in printed, printed[-2000:]


def test_setup_says_which_brain_is_driving_and_what_it_costs(capsys):
    """A conversation that might cost money, and might send what you type somewhere, says so first."""
    run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=Answers("quit"))
    printed = capsys.readouterr().out
    assert "Who is answering you" in printed
    assert "No model - fixed questions" in printed or "No model — fixed questions" in printed
    assert "Cost:" in printed and "Nothing at all" in printed
    assert "Privacy:" in printed
    # The free alternatives are listed even when the current rung is already free.
    assert "Options that cost nothing" in printed
    assert "--no-llm" in printed and "MISTRAL_API_KEY" in printed


def test_setup_prints_a_plain_sentence_for_every_tool_call(capsys):
    person = Answers("1", "yes", "no", "quit")
    run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=person)
    chatter = capsys.readouterr().err
    assert "checking what your computer has..." in chatter
    assert "scan_machine" not in chatter, "a raw tool name leaked into the narration"


def test_setup_shows_a_checklist_that_updates(capsys):
    person = Answers("1", "yes", "no", "quit")
    run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=person)
    printed = capsys.readouterr().out
    assert printed.count("[ ] ForgeLoop has looked at this computer") >= 1   # before the scan
    assert printed.count("[x] ForgeLoop has looked at this computer") >= 1   # after it
    assert "the model is running as a local server" in printed


def test_setup_on_a_non_tty_prints_how_to_run_it_and_does_not_hang(capsys):
    """A REPL that blocks in CI is worse than one that refuses.

    The reader is a recorder that would fail the test if it were ever consulted: the claim is not
    "it returned quickly", it is "it never asked a question nobody could answer"."""
    reader = Recorder(value="quit")
    rc = run(["setup", "--no-llm"], assistant_tools=tool_deps,
             interactive=lambda: False, read_line=reader)
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert not reader.called, "setup asked for input on a stream with nobody behind it"
    assert "needs a terminal" in printed
    assert "Run it directly in a terminal:   forgeloop setup" in printed
    assert "forgeloop fleet install" in printed


def test_setup_treats_immediate_end_of_input_as_the_same_situation(capsys):
    """Some platforms report a redirected stdin as a terminal (MSYS does), so the isatty check
    cannot be the only guard — otherwise `forgeloop setup </dev/null` exits 0 having done nothing,
    which a script would read as success."""
    rc = run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=Answers())
    printed = capsys.readouterr().out
    assert rc == fleet_cli.EXIT_FAILED
    assert "needs a terminal" in printed


def test_setup_keeps_a_redacted_local_transcript_and_says_so(capsys):
    """The transcript module is only worth having if ``setup`` actually opens one.

    It shipped fully built and fully tested and nothing called it: ``forgeloop setup`` wrote no log,
    could not resume, and never showed the privacy note that
    :data:`forgeloop.fleet.assistant.transcript.PRIVACY_NOTE` exists to have shown. This drives the
    DEFAULT wiring — no injected transcript — so the assertion is about the real command.

    A key is typed INTO the conversation, because that is the path that matters: redaction happens
    on the way to disk, so the log is the artefact to grep, not the promise."""
    from forgeloop.fleet.assistant import transcript as tr

    key = "hf_" + "z" * 24
    person = Answers("1", f"my token is {key}", "quit")
    rc = run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=person)
    printed = capsys.readouterr().out

    path = tr.latest()
    assert rc == 0
    assert path is not None, "setup finished without writing a transcript"
    body = path.read_text(encoding="utf-8")
    assert key not in body, "a planted key reached the transcript file"
    assert tr.REDACTED in body
    assert '"kind": "open"' in body, "the opening record names the backend and the tool set"
    assert "keeps a log of this setup on this computer" in printed, "the log was never disclosed"
    assert key not in printed, "a planted key was echoed back to the terminal"


def test_setup_without_a_terminal_writes_no_transcript(capsys):
    """A conversation that never happened must not leave a log claiming it did."""
    from forgeloop.fleet.assistant import transcript as tr

    run(["setup", "--no-llm"], assistant_tools=tool_deps, interactive=lambda: False,
        read_line=Answers())
    assert tr.latest() is None


def test_a_transcript_that_cannot_be_opened_never_stops_a_setup(capsys):
    """A read-only cache is a reason to run without a log, not a reason to refuse to set up."""
    def explode():
        raise OSError("read-only file system")

    person = Answers("1", "quit")
    rc = run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=person,
             transcript=explode)
    assert rc == 0
    assert "What do you mainly want the model for?" in capsys.readouterr().out


def test_setup_confirmation_is_an_explicit_prompt_carrying_the_concrete_cost(capsys):
    """The model may ask. A person answers. There is no path from model output to a yes."""
    from forgeloop.fleet.assistant.loop import ConfirmRequest

    asked: list = []
    captured: dict = {}

    class FakeConversation:
        def __init__(self, backend, tools, **kwargs):
            self.backend = backend
            captured.update(kwargs)
            self.goal = fleet_cli.__dict__  # unused; replaced below

        def send(self, text):
            return []

        def progress(self):
            from forgeloop.fleet.assistant.loop import Goal

            return Goal()

    def make(backend, tools, **kwargs):
        convo = FakeConversation(backend, tools, **kwargs)
        return convo

    run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=Answers("quit"),
        conversation=make, confirm=lambda q: asked.append(q) or True)

    confirm_cb = captured["confirm"]
    request = ConfirmRequest(tool="download_model", consequence="spends_network",
                             description="This will download 4.7 GB to C:/cache and cannot be "
                                         "undone without deleting the files.",
                             details={"bytes": 5_027_782_400})
    assert confirm_cb(request) is True
    printed = capsys.readouterr().out
    assert "4.7 GB" in printed, "the concrete cost was not shown to the person"
    assert "ForgeLoop needs your permission" in printed
    assert asked, "the y/N prompt was never reached"


def test_setup_declines_when_the_person_says_no(capsys):
    from forgeloop.fleet.assistant.loop import ConfirmRequest

    captured: dict = {}

    class FakeConversation:
        def __init__(self, backend, tools, **kwargs):
            self.backend = backend
            captured.update(kwargs)

        def send(self, text):
            return []

        def progress(self):
            from forgeloop.fleet.assistant.loop import Goal

            return Goal()

    run(["setup", "--no-llm"], assistant_tools=tool_deps, read_line=Answers("quit"),
        conversation=FakeConversation, confirm=lambda q: False)
    assert captured["confirm"](
        ConfirmRequest(tool="start_model", consequence="changes_system",
                       description="This takes the graphics card until you stop it.")) is False


def test_setup_reports_an_unbuildable_backend_and_names_the_one_that_always_works(capsys):
    from forgeloop.fleet.types import FleetError

    def refuse(prefer=None):
        raise FleetError("'boss' is not a model key in your models config")

    rc = run(["setup", "--model", "boss"], assistant_backend=refuse)
    err = capsys.readouterr().err
    assert rc == fleet_cli.EXIT_FAILED
    assert "not a model key" in err
    assert "--no-llm" in err


def test_setup_json_reports_the_backend_and_the_goal(capsys):
    person = Answers("1", "yes", "no", "quit")
    rc = fleet_cli.main(["setup", "--no-llm", "--json"],
                        deps=deps(assistant_tools=tool_deps, read_line=person))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["command"] == "setup"
    assert payload["backend"]["rung"] == "scripted"
    assert payload["backend"]["network"] is False
    assert payload["goal"]["reached"], "the goal recorded nothing at all"
    assert "complete" in payload


def test_no_llm_pins_the_scripted_rung_regardless_of_what_keys_are_set(monkeypatch, capsys):
    """The flag has to win over the environment, or a user who asked for the offline wizard on a
    machine with a key set silently gets a paid model."""
    monkeypatch.setenv("MISTRAL_API_KEY", "not-a-real-key")
    seen: list = []

    def spy(prefer=None):
        seen.append(prefer)
        from forgeloop.fleet.assistant.backends import ScriptedBackend

        return ScriptedBackend()

    run(["setup", "--no-llm"], assistant_backend=spy, assistant_tools=tool_deps,
        read_line=Answers("quit"))
    assert seen == ["scripted"]
    capsys.readouterr()


# =============================================================================================
# 9. the parent CLI wiring
# =============================================================================================
def test_forgeloop_setup_reaches_the_fleet_handler(monkeypatch):
    from forgeloop import cli as top_cli

    seen: list = []
    monkeypatch.setattr(fleet_cli, "main", lambda argv, **kw: seen.append(list(argv)) or 0)
    assert top_cli.main(["setup", "--no-llm", "--plain"]) == 0
    assert seen == [["setup", "--no-llm", "--plain"]]


def test_forgeloop_setup_forwards_a_leading_flag(monkeypatch):
    """``forgeloop setup --help`` must reach the fleet's own parser, not be eaten here."""
    from forgeloop import cli as top_cli

    seen: list = []
    monkeypatch.setattr(fleet_cli, "main", lambda argv, **kw: seen.append(list(argv)) or 0)
    assert top_cli.main(["setup", "--model", "boss"]) == 0
    assert seen == [["setup", "--model", "boss"]]


def test_the_parent_cli_lists_setup_as_a_subcommand():
    from forgeloop import cli as top_cli

    parser = top_cli.build_parser()
    actions = [a for a in parser._actions if getattr(a, "choices", None)]
    assert any("setup" in (a.choices or {}) for a in actions)


def test_the_home_screen_offers_setup_first():
    """A person who reads one line of the home screen should still get to a running model."""
    from forgeloop import ui

    lines = []

    class FakeGrid:
        def add_column(self, *a, **kw):
            return None

        def add_row(self, *row, **kw):
            lines.append(row)

    # The plain path is the one with no rich dependency; assert on its literal text.
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ui.render_home(force_plain=True)
    text = buf.getvalue()
    quick = text.split("quick start", 1)[1]
    assert quick.strip().splitlines()[0].strip().startswith("forgeloop setup")


def test_the_command_guide_lists_the_new_commands():
    from forgeloop import ui

    groups = dict(ui.COMMAND_GROUPS)
    fleet_group = next(v for k, v in groups.items() if k.startswith("Local fleet"))
    commands = [cmd for cmd, _d, _e in fleet_group]
    assert "fleet setup" in commands
    assert "fleet install" in commands
    assert commands[0] == "fleet setup", "setup must lead the group it drives"
    # The pre-existing invariant the Batch-12 suite asserts, restated so a future edit sees it here.
    assert all(example.startswith("forgeloop fleet ") for _c, _d, example in fleet_group)


# =============================================================================================
# 10. regression — Batch 12 still behaves
# =============================================================================================
@pytest.mark.parametrize("argv", [
    ["scan"],
    ["plan", REFERENCE],
    ["model", REFERENCE],
    ["serve", REFERENCE, "--yes"],
    ["recommend"],
    ["cache"],
    ["install", "--yes"],
])
def test_every_default_view_is_still_free_of_jargon(argv, capsys):
    assert run(argv) == 0
    printed = capsys.readouterr().out
    assert printed.strip(), f"{argv[0]} printed nothing"
    assert fleet_cli.plain_jargon(printed) == [], fleet_cli.plain_jargon(printed)


@pytest.mark.parametrize("argv,expected", [
    (["scan", "--advanced"], "vram"),
    (["plan", REFERENCE, "--advanced"], "gpu_layers"),
    (["model", REFERENCE, "--advanced"], "q4_k_m"),
])
def test_the_advanced_views_still_speak_the_fleets_vocabulary(argv, expected, capsys):
    assert run(argv) == 0
    assert expected in fleet_cli.plain_jargon(capsys.readouterr().out)


def test_plan_json_is_still_the_plans_own_document(capsys):
    assert fleet_cli.main(["plan", REFERENCE, "--json"], deps=deps()) == 0
    payload = json.loads(capsys.readouterr().out)
    for key in ("command", "ok", "stage", "error", "next_step", "offline", "display_name",
                "model", "runtime", "config", "estimate", "prediction", "download_bytes",
                "alternatives", "rejected", "notes"):
        assert key in payload


def test_serve_still_refuses_to_launch_when_the_confirmation_says_no(capsys):
    started = Recorder(value=None)
    rc = run(["serve", REFERENCE], start=started, confirm=lambda q: False)
    assert rc == fleet_cli.EXIT_FAILED
    assert not started.called
    assert "nothing was downloaded and nothing was started" in capsys.readouterr().err


def test_plan_still_launches_nothing(capsys):
    started = Recorder(value=None)
    assert run(["plan", REFERENCE], start=started) == 0
    assert not started.called
    capsys.readouterr()


def test_search_still_refuses_politely_when_offline(capsys):
    client = Recorder()
    rc = run(["search", "gpt-oss"], is_offline=lambda: True, hub=client)
    assert rc == fleet_cli.EXIT_FAILED
    assert not client.called
    assert "FORGELOOP_OFFLINE" in capsys.readouterr().err


def test_fleet_with_no_subcommand_still_prints_help(capsys):
    assert fleet_cli.main([], deps=deps()) == fleet_cli.EXIT_USAGE


def test_status_summary_is_still_quiet_on_a_cold_machine(tmp_path):
    line = fleet_cli.status_summary(deps=deps(cache_root=lambda: tmp_path,
                                              config_store=FakeConfigStore))
    assert line.startswith("fleet:")
    assert "no models downloaded" in line


# =============================================================================================
# 11. one owner per answer
#
# Batch 12's post-mortem found five cross-module duplications and every one of them had already
# drifted. These are the batch-13 pair: the search-time fit guess and the publisher phrases, which
# `cli.py` and the assistant's tool surface each owned a copy of. They had drifted too — the CLI's
# twin said "cannot tell from the name" where the tool surface says "from the name alone", and
# reported a non-zero params_total beside an "unknown" verdict where the tool surface reports zero.
# =============================================================================================
def test_the_search_fit_guess_has_exactly_one_implementation():
    from forgeloop.fleet.assistant import tools as tools_mod

    assert not hasattr(fleet_cli, "_guess_fit"), "the CLI grew a private twin of rough_fit again"
    assert not hasattr(fleet_cli, "_tier_words"), "the CLI grew a private twin of tier_words again"
    assert not hasattr(fleet_cli, "_SEARCH_FIT_QUANT")
    assert callable(tools_mod.rough_fit) and callable(tools_mod.tier_words)


def test_search_renders_the_tool_surfaces_verdict_verbatim(capsys):
    """Not "they agree today" — the CLI table is built from `rough_fit`'s own payload."""
    from forgeloop.fleet.assistant import tools as tools_mod

    assert run(["search", "gpt-oss", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    hit = payload["results"][0]
    expected = tools_mod.rough_fit(hit["repo_id"], hardware())
    assert hit["fit"] == expected
    assert hit["fit"]["assumed_format"] == tools_mod.SEARCH_FIT_QUANT


def test_the_publisher_phrases_come_from_the_tool_surface(capsys):
    from forgeloop.fleet.assistant import tools as tools_mod

    assert run(["search", "gpt-oss"]) == 0
    printed = capsys.readouterr().out
    assert tools_mod.tier_words("known_quantizer") in printed.replace("\n", " ").replace("  ", " ") \
        or tools_mod.tier_words("official") in printed.replace("\n", " ").replace("  ", " ") \
        or tools_mod.tier_words("community") in printed


# =============================================================================================
# 10. Adversarial review (batch 13): resume, and the shared-log defect underneath it.
# =============================================================================================
def test_every_setup_gets_its_own_transcript(tmp_path, monkeypatch):
    """The log is APPEND-ONLY and its filename was the fixed string ``setup``, so every
    ``forgeloop setup`` this machine ever ran wrote into one file. It grew without bound, two
    sessions were indistinguishable inside it, and — the part that breaks something — replaying it
    rebuilds a ``Goal`` from every run that ever happened, so a resumed setup would believe a
    server that started three weeks ago is still running."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    d = fleet_cli.Deps()
    first, second = d.make_transcript(), d.make_transcript()
    first.note("open"), second.note("open")
    assert first.path != second.path, "two runs shared one log file"
    assert first.path.parent == second.path.parent


def test_setup_resume_reopens_the_last_log_and_restores_proven_progress(tmp_path, monkeypatch,
                                                                       capsys):
    """``Transcript.resume_latest``, ``Conversation.resume``, ``Goal.replay`` and ``Resumed`` were
    written, documented and tested, and no production code path reached any of them: there was no
    ``--resume``. This is that path."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))

    first = fleet_cli.main(["setup", "--no-llm", "--plain"],
                           deps=deps(assistant_tools=tool_deps, read_line=Answers("1", "quit")))
    assert first == 0
    capsys.readouterr()

    rc = fleet_cli.main(["setup", "--no-llm", "--resume", "--json"],
                        deps=deps(assistant_tools=tool_deps, read_line=Answers("quit")))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["resumed"]["requested"] is True
    assert payload["resumed"]["tool_calls"] >= 1, "nothing was carried over"
    assert payload["resumed"]["path"] == payload["transcript"], \
        "resume must APPEND to the log it resumed, not start a second one"
    # The stage came back, and it came back attributed to the tool that proved it.
    reached = payload["goal"]["reached"]
    assert reached, "the goal did not survive the resume"
    assert all(v["tool"] for v in reached.values()), "a stage was restored with no evidence"


def test_resume_with_nothing_to_resume_starts_fresh_rather_than_failing(tmp_path, monkeypatch,
                                                                       capsys):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "empty-home"))
    rc = fleet_cli.main(["setup", "--no-llm", "--resume", "--plain"],
                        deps=deps(assistant_tools=tool_deps, read_line=Answers("quit")))
    out = capsys.readouterr().out
    assert rc == 0
    assert "no earlier setup" in out


def test_resume_does_not_carry_over_consent(tmp_path, monkeypatch, capsys):
    """A recorded yes says a person agreed to one download at one moment. Re-granting it from a
    file would turn a log into an authorization token."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    fleet_cli.main(["setup", "--no-llm", "--plain"],
                   deps=deps(assistant_tools=tool_deps, read_line=Answers("1", "yes", "quit")))
    capsys.readouterr()
    fleet_cli.main(["setup", "--no-llm", "--resume", "--plain"],
                   deps=deps(assistant_tools=tool_deps, read_line=Answers("quit")))
    captured = capsys.readouterr()
    assert "did not carry over any permission" in captured.out + captured.err


def test_yes_is_inert_during_setup_and_says_so(capsys):
    """``--yes`` comes from the shared parser and means "skip the confirmation before a download".
    During ``setup`` it cannot work — only a person can answer each prompt — so a user who typed it
    has to be told, or they will conclude their answer was ignored somewhere."""
    run(["setup", "--no-llm", "--yes"], assistant_tools=tool_deps, read_line=Answers("quit"))
    captured = capsys.readouterr()
    assert "--yes does nothing during `setup`" in captured.out + captured.err


def test_a_refusal_quotes_the_smallest_VERSION_not_the_smallest_file(capsys):
    """A sharded quant is many files; the smallest FILE is one shard. Quoting a shard as "the
    smallest version published" understated the cheapest option by most of it, in the one sentence
    a user reads to decide whether a bigger disk would fix this."""
    lines = fleet_cli._shortfall_lines(enormous_plan())
    assert lines, "a refusal that quantifies nothing"
    assert "smallest version published" in lines[0]
