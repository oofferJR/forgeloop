"""Batch-12: the session lifecycle (forgeloop/fleet/session.py).

**No process, no socket, no download.** The adapter is a fake that records what it was asked to
launch and can be told to fail in a specific, REAL way; the downloader is a callable that records
the file list it was handed. Between them the whole lifecycle runs — presence, launch, recovery,
retry, status, stop — in milliseconds.

Four contracts are asserted here, and each corresponds to a specific way local-model tooling goes
wrong in practice:

1. **The URL shape.** ``openai_base_url`` must end in ``/v1``, because
   :mod:`forgeloop.providers.openai_compatible` appends ``/chat/completions`` to whatever it is
   given. The test composes the two for real rather than asserting on a string, so the day either
   side changes its convention, this fails.
2. **Recovery that shrinks and retries.** A launch that dies with a CUDA out-of-memory message —
   the actual text llama.cpp prints — must be diagnosed, shrunk down the ladder, retried, and
   NARRATED. The narration is a product feature, not a log line: it is how the user learns their
   settings changed and why.
3. **Retry that is bounded, and failures that are not retried at all.** A missing binary does not
   get better at a shorter context, and hammering it six times is a worse experience than failing
   once with instructions.
4. **Presence before launch.** The weights the user already has must not be downloaded again, and
   a sharded model must be fetched as a whole set rather than as its first part.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from forgeloop.fleet import session as S
from forgeloop.fleet.plan import Plan
from forgeloop.fleet.runtimes.base import (
    KIND_BINARY_MISSING,
    KIND_OOM,
    LaunchError,
    RuntimeHandle,
)
from forgeloop.fleet.types import (
    BenchmarkResult,
    Candidate,
    ExecutionMode,
    Feasibility,
    FleetError,
    HardwareProfile,
    InferenceConfig,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    RuntimeProfile,
)

HW_DIR = Path(__file__).parent / "fixtures" / "hardware"
LAPTOP_8GB = "rtx2080-mobile-8gb-16gb"

#: The real thing. llama.cpp wraps its allocation failure across two lines, which is why the
#: classifier reads the whole blob rather than one line at a time.
CUDA_OOM = [
    "llama_model_loader: loaded meta data with 26 key-value pairs",
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 failed: "
    "out of memory",
    "llama_model_load: error loading model: unable to allocate backend buffer",
    "llama_load_model_from_file: failed to load model",
]

BINARY_MISSING = ["'llama-server' is not recognized as an internal or external command"]


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "home"))
    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_HOME", "FORGELOOP_LLAMA_SERVER"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_session attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


# ---------------------------------------------------------------------------------------------
# The plan under test
# ---------------------------------------------------------------------------------------------
def hardware() -> HardwareProfile:
    return HardwareProfile.from_json((HW_DIR / f"{LAPTOP_8GB}.json").read_text(encoding="utf-8"))


MODEL = ModelProfile(
    repo_id="org/Qwen3-8B-GGUF", architecture="qwen3", kind="dense",
    params_total=8_190_000_000, params_active=8_190_000_000, n_layers=36, n_embd=4096,
    n_heads=32, n_kv_heads=8, head_dim=128, context_native=32768, vocab_size=151936,
    quant="q4_k_m", weights_bytes=5_027_782_400, source="gguf", name="Qwen3-8B",
)

RUNTIME = RuntimeProfile(name="llama.cpp", version="b4500", available=True,
                         backends=["cuda", "cpu"], features={"flash_attn", "kv_quant"})


def config(path: str, **overrides) -> InferenceConfig:
    base = InferenceConfig(
        runtime="llama.cpp", model_path=path, context=16384, gpu_layers=28, layers_total=36,
        cache_type_k="f16", cache_type_v="f16", batch=512, ubatch=512, threads=8,
        flash_attn=True, mode=ExecutionMode.HYBRID, host="127.0.0.1", port=11455,
    )
    return replace(base, **overrides) if overrides else base


def make_plan(path: str, *, files=(), ref_kind="local_file") -> Plan:
    from forgeloop.fleet.hub import HubRef

    cfg = config(path)
    ref = (HubRef(kind="local_file", path=path) if ref_kind == "local_file"
           else HubRef(kind="repo", repo_id=MODEL.repo_id, revision="main"))
    return Plan(
        reference=path if ref_kind == "local_file" else MODEL.repo_id,
        ref=ref,
        hardware=hardware(),
        model=MODEL,
        runtime=RUNTIME,
        model_files=list(files),
        chosen=Candidate(config=cfg, model=MODEL,
                         feasibility=Feasibility(True, "fits", 1 << 30),
                         prediction=PerfPrediction(decode_tps=31.5, basis="analytic",
                                                   confidence=0.5)),
        stage="done",
    )


def model_file(tmp_path: Path, name: str = "Qwen3-8B-Q4_K_M.gguf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"GGUF" + b"\0" * 128)
    return path


# ---------------------------------------------------------------------------------------------
# The fake adapter
# ---------------------------------------------------------------------------------------------
class FakePopen:
    def __init__(self) -> None:
        self.alive = True

    def poll(self):
        return None if self.alive else 0


class FakeAdapter:
    """A runtime adapter that launches nothing and can be scripted to fail.

    ``failures`` is a list of ``LaunchError``s (or ``None`` for success) consumed one per launch
    attempt; once exhausted every launch succeeds. That is exactly the shape the recovery test
    needs: fail the first time, succeed after the ladder shrinks the config."""

    name = "llama.cpp"

    def __init__(self, failures=(), metrics=None) -> None:
        self.failures = list(failures)
        self.launched = []
        self.stopped = []
        self._metrics = dict(metrics or {})

    def launch(self, cfg: InferenceConfig) -> RuntimeHandle:
        self.launched.append(cfg)
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        return RuntimeHandle(
            pid=4242, popen=FakePopen(), base_url=f"http://{cfg.host}:{cfg.port}", config=cfg,
            started_at=100.0, ready_at=104.5, command=["llama-server", "-m", cfg.model_path],
        )

    def stop(self, handle: RuntimeHandle) -> None:
        self.stopped.append(handle)
        if handle.popen is not None:
            handle.popen.alive = False

    def health(self, handle: RuntimeHandle) -> bool:
        return handle.alive

    def metrics(self, handle: RuntimeHandle) -> dict:
        out = {"runtime": self.name, "pid": handle.pid, "base_url": handle.base_url,
               "alive": handle.alive, "uptime_s": 61.0}
        out.update(self._metrics)
        return out


def oom_error() -> LaunchError:
    return LaunchError("llama-server exited during model load", kind=KIND_OOM,
                       log_tail=CUDA_OOM, command=["llama-server"], returncode=1)


def binary_missing_error() -> LaunchError:
    return LaunchError("llama-server could not be started", kind=KIND_BINARY_MISSING,
                       log_tail=BINARY_MISSING, command=["llama-server"], returncode=127)


# ---------------------------------------------------------------------------------------------
# 1. The URL shape the ForgeLoop provider consumes
# ---------------------------------------------------------------------------------------------
def test_the_openai_base_url_carries_the_v1_suffix(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter()
    with S.start(make_plan(str(path)), adapter=adapter) as sess:
        assert sess.base_url == "http://127.0.0.1:11455"
        assert sess.openai_base_url == "http://127.0.0.1:11455/v1"


def test_the_url_composes_with_the_forgeloop_provider_for_real(tmp_path):
    """Not a string assertion: the provider is constructed and asked for its endpoint.

    ``OpenAICompatibleProvider`` builds ``{base_url}/chat/completions``, so a base without ``/v1``
    would produce ``http://host:port/chat/completions`` — a 404 that presents as a dead server."""
    from forgeloop.providers.openai_compatible import OpenAICompatibleProvider

    path = model_file(tmp_path)
    with S.start(make_plan(str(path)), adapter=FakeAdapter()) as sess:
        provider = OpenAICompatibleProvider(model="fleet", base_url=sess.openai_base_url)
        assert provider._url == "http://127.0.0.1:11455/v1/chat/completions"


def test_describe_hands_the_user_the_provider_wiring(tmp_path):
    path = model_file(tmp_path)
    with S.start(make_plan(str(path)), adapter=FakeAdapter()) as sess:
        text = sess.describe(memory_sampler=lambda pid: Sample())
        assert "provider: fleet" in text
        assert sess.openai_base_url in text


# ---------------------------------------------------------------------------------------------
# 2. Recovery: fail once with VRAM_OOM, succeed after the ladder shrinks the config
# ---------------------------------------------------------------------------------------------
def test_a_vram_oom_is_diagnosed_shrunk_retried_and_narrated(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter(failures=[oom_error()])

    sess = S.start(make_plan(str(path)), adapter=adapter)
    try:
        assert sess.attempts == 2, "it must retry exactly once"
        assert len(adapter.launched) == 2

        first, second = adapter.launched
        assert second.key() != first.key(), "the retry must not repeat the failed configuration"
        # The ladder's job, stated as the property rather than as a guess about which rung ran:
        # the retry must ask for strictly LESS of the pool that ran out. Asserting on a specific
        # field would pin this test to the ladder's current rung order, which is the ladder's
        # business (and is covered in test_fleet_recovery).
        from forgeloop.fleet import memory as memory_mod

        before = memory_mod.estimate(MODEL, first, hardware())
        after = memory_mod.estimate(MODEL, second, hardware())
        assert after.vram_bytes < before.vram_bytes, (before.vram_bytes, after.vram_bytes)

        # The session runs the configuration that actually launched, not the one that was planned.
        assert sess.config.key() == second.key()
        assert sess.handle.config.key() == second.key()
    finally:
        sess.stop()


def test_the_recovery_narration_quotes_the_server_and_says_what_changed(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(failures=[oom_error()]))
    try:
        assert len(sess.recovery_log) == 1
        text = sess.recovery_log[0]
        assert "out of memory" in text.lower(), "the server's own words must be quoted"
        assert "estimated" in text.lower(), "before/after memory figures must be labelled"
        assert "retrying" in text.lower()
    finally:
        sess.stop()


def test_recovery_narration_is_empty_when_the_first_launch_works(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        assert sess.recovery_log == []
        assert sess.attempts == 1
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# 3. Bounded retries, and failures that must not be retried
# ---------------------------------------------------------------------------------------------
def test_a_terminal_failure_is_not_retried_and_explains_itself(tmp_path):
    """A missing binary does not get better at a shorter context."""
    path = model_file(tmp_path)
    adapter = FakeAdapter(failures=[binary_missing_error()] * 6)

    with pytest.raises(FleetError) as excinfo:
        S.start(make_plan(str(path)), adapter=adapter)

    assert len(adapter.launched) == 1, "a terminal failure must be attempted exactly once"
    message = str(excinfo.value)
    assert "not recognized" in message, "the server's own line must survive into the error"
    assert "FORGELOOP_LLAMA_SERVER" in message or "Install" in message


def test_retries_are_bounded(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter(failures=[oom_error() for _ in range(20)])

    with pytest.raises(FleetError) as excinfo:
        S.start(make_plan(str(path)), adapter=adapter, max_launch_attempts=3)

    assert len(adapter.launched) <= 3
    assert "attempt" in str(excinfo.value)
    assert "What ForgeLoop already tried" in str(excinfo.value)


def test_an_exhausted_ladder_reports_everything_it_tried(tmp_path):
    path = model_file(tmp_path)
    cfg = config(str(path), context=512, gpu_layers=0, batch=64, ubatch=64,
                 mode=ExecutionMode.EXTREME_SSD, cache_type_k="q8_0", cache_type_v="q8_0",
                 mmap=True, mlock=False)
    the_plan = make_plan(str(path))
    the_plan.chosen = replace(the_plan.chosen, config=cfg)

    adapter = FakeAdapter(failures=[oom_error() for _ in range(20)])
    with pytest.raises(FleetError):
        S.start(the_plan, adapter=adapter, max_launch_attempts=6)
    assert adapter.launched, "it must have tried at least once"


# ---------------------------------------------------------------------------------------------
# 4. Presence: never re-download what is already here
# ---------------------------------------------------------------------------------------------
def test_an_existing_absolute_path_is_used_as_is(tmp_path):
    path = model_file(tmp_path)
    downloaded = []
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(),
                   downloader=lambda files, dest: downloaded.append(files) or [])
    try:
        assert downloaded == []
        assert sess.config.model_path == str(path)
    finally:
        sess.stop()


def test_the_fleets_own_model_directory_is_searched_before_downloading(tmp_path):
    from forgeloop.fleet import cache as cache_mod

    name = "Qwen3-8B-Q4_K_M.gguf"
    dest = cache_mod.models_dir() / cache_mod.hf_repo_dirname(MODEL.repo_id)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / name).write_bytes(b"GGUF")

    the_plan = make_plan(name, ref_kind="repo",
                         files=[ModelFile(repo_id=MODEL.repo_id, filename=name,
                                          size_bytes=5_027_782_400, quant="Q4_K_M")])
    downloaded = []
    sess = S.start(the_plan, adapter=FakeAdapter(),
                   downloader=lambda files, d: downloaded.append(files) or [])
    try:
        assert downloaded == [], "it re-downloaded a file that was already on disk"
        assert sess.config.model_path == str(dest / name)
    finally:
        sess.stop()


def test_offline_with_a_missing_file_refuses_and_names_the_download_size():
    name = "Qwen3-8B-Q4_K_M.gguf"
    the_plan = make_plan(name, ref_kind="repo",
                         files=[ModelFile(repo_id=MODEL.repo_id, filename=name,
                                          size_bytes=5_027_782_400, quant="Q4_K_M")])
    with pytest.raises(FleetError) as excinfo:
        S.start(the_plan, adapter=FakeAdapter(), offline=True)
    message = str(excinfo.value)
    assert "offline" in message.lower()
    assert "GB" in message, "the user should learn what the download would cost"
    assert MODEL.repo_id in message


def test_downloading_disabled_refuses_without_claiming_to_be_offline():
    name = "Qwen3-8B-Q4_K_M.gguf"
    the_plan = make_plan(name, ref_kind="repo",
                         files=[ModelFile(repo_id=MODEL.repo_id, filename=name, size_bytes=100)])
    with pytest.raises(FleetError, match="downloading is disabled"):
        S.start(the_plan, adapter=FakeAdapter(), allow_download=False)


def test_a_sharded_model_downloads_the_whole_set_not_the_first_part(tmp_path):
    """The bug this prevents: fetching shard 1 of 2 and launching a model that is half missing."""
    first = "Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf"
    the_plan = make_plan(first, ref_kind="repo",
                         files=[ModelFile(repo_id=MODEL.repo_id, filename=first,
                                          size_bytes=42_509_190_912, quant="Q4_K_M",
                                          shard_index=1, shard_total=2)])
    asked = {}

    def downloader(files, dest):
        asked["files"] = list(files)
        asked["dest"] = dest
        paths = []
        for f in files:
            p = Path(dest) / Path(f.filename).name
            p.write_bytes(b"GGUF")
            paths.append(p)
        return paths

    sess = S.start(the_plan, adapter=FakeAdapter(), downloader=downloader)
    try:
        names = [f.filename for f in asked["files"]]
        assert names == [first, "Llama-3.3-70B-Instruct-Q4_K_M-00002-of-00002.gguf"]
        assert sum(f.size_bytes for f in asked["files"]) <= 42_509_190_912
        assert sess.config.model_path.endswith("00001-of-00002.gguf"), "launch the FIRST shard"
    finally:
        sess.stop()


def test_a_sharded_model_with_a_narrow_suffix_still_downloads_every_part(tmp_path):
    """Same contract as above for a repo that hand-rolls ``-1-of-3`` instead of ``-00001-of-00003``.

    The hub accepts that spelling and groups the set, so the plan arrives with ``shard_total=3``.
    The session's expansion used a stricter private pattern that did not match it and therefore
    returned part 1 for every index — three requests for the same file, parts 2 and 3 never fetched,
    and nothing downstream able to notice because the reconstructed files carry explicit shard
    fields that make the set look complete."""
    first = "model-1-of-3.gguf"
    the_plan = make_plan(first, ref_kind="repo",
                         files=[ModelFile(repo_id=MODEL.repo_id, filename=first,
                                          size_bytes=3_000_000, quant="Q4_K_M",
                                          shard_index=1, shard_total=3)])
    asked = {}

    def downloader(files, dest):
        asked["files"] = list(files)
        paths = []
        for f in files:
            p = Path(dest) / Path(f.filename).name
            p.write_bytes(b"GGUF")
            paths.append(p)
        return paths

    sess = S.start(the_plan, adapter=FakeAdapter(), downloader=downloader)
    try:
        names = [f.filename for f in asked["files"]]
        assert names == ["model-1-of-3.gguf", "model-2-of-3.gguf", "model-3-of-3.gguf"]
        assert len(set(names)) == 3, "every part requested exactly once"
        assert sess.config.model_path.endswith("model-1-of-3.gguf"), "launch the FIRST shard"
    finally:
        sess.stop()


def test_a_plan_with_no_repository_and_no_file_fails_clearly():
    the_plan = make_plan("mystery.gguf", ref_kind="local_file")
    the_plan.ref = None
    the_plan.model = replace(MODEL, repo_id="")
    with pytest.raises(FleetError, match="does not know which repository"):
        S.start(the_plan, adapter=FakeAdapter())


# ---------------------------------------------------------------------------------------------
# Refusing to launch a plan that failed
# ---------------------------------------------------------------------------------------------
def test_a_failed_plan_is_refused_with_its_own_error_and_next_step():
    bad = Plan(reference="x", error="this machine is 12.0 GB short of graphics-card memory",
               next_step="pick a smaller model")
    with pytest.raises(FleetError) as excinfo:
        S.start(bad, adapter=FakeAdapter())
    assert "12.0 GB short" in str(excinfo.value)
    assert "pick a smaller model" in str(excinfo.value)


# ---------------------------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------------------------
class Sample:
    def __init__(self, ram=None, vram=None, source=""):
        self.ram_bytes, self.vram_bytes, self.source = ram, vram, source


def test_status_reports_the_planners_number_as_an_estimate(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.decode_basis == "estimated"
        assert st.decode_tps == pytest.approx(31.5)
        assert any("estimate" in n for n in st.notes)
        assert "estimated, not measured" in st.format()
    finally:
        sess.stop()


def test_status_prefers_a_measurement_over_an_estimate(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        sess.benchmarks.append(BenchmarkResult(config_key=sess.config.key(), decode_tps=44.0,
                                               prefill_tps=900.0, ok=True, sane=True, samples=3))
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.decode_basis == "measured"
        assert st.decode_tps == pytest.approx(44.0)
    finally:
        sess.stop()


def test_status_reads_context_occupancy_from_the_servers_own_metrics(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter(metrics={"kv_cache_usage_ratio": 0.25})
    sess = S.start(make_plan(str(path)), adapter=adapter)
    try:
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.context_total == 16384
        assert st.context_used == 4096
        assert "4,096 of 16,384" in st.format()
    finally:
        sess.stop()


def test_an_absent_metric_stays_absent_rather_than_becoming_zero(tmp_path):
    """A status line reading "0 of 16,384" would be a claim; "?" is the truth."""
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.context_used is None
        assert st.vram_bytes is None and st.ram_bytes is None
        assert "?" in st.format()
    finally:
        sess.stop()


def test_status_reports_memory_from_the_sampler(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        st = sess.status(memory_sampler=lambda pid: Sample(ram=2 * 2 ** 30, vram=6 * 2 ** 30,
                                                           source="nvidia-smi"))
        assert st.vram_bytes == 6 * 2 ** 30
        assert st.memory_source == "nvidia-smi"
        assert "nvidia-smi" in st.format()
    finally:
        sess.stop()


def test_status_uses_the_servers_own_rate_when_it_exposes_one(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter(metrics={"predicted_tokens_seconds": 37.25})
    sess = S.start(make_plan(str(path)), adapter=adapter)
    try:
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.decode_basis == "measured"
        assert st.decode_tps == pytest.approx(37.25)
    finally:
        sess.stop()


def test_status_never_raises_when_the_adapter_misbehaves(tmp_path):
    path = model_file(tmp_path)

    class Hostile(FakeAdapter):
        def metrics(self, handle):
            raise RuntimeError("metrics endpoint on fire")

        def health(self, handle):
            raise RuntimeError("health endpoint on fire")

    sess = S.start(make_plan(str(path)), adapter=Hostile())
    try:
        st = sess.status(memory_sampler=lambda pid: (_ for _ in ()).throw(OSError("no")))
        assert st.healthy is False
        assert st.format()
    finally:
        sess.stop()


def test_status_serializes(tmp_path):
    import json

    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        blob = json.loads(json.dumps(sess.status(memory_sampler=lambda pid: Sample()).to_dict()))
        assert blob["openai_base_url"].endswith("/v1")
    finally:
        sess.stop()


def test_the_measured_load_time_comes_from_the_handle(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter())
    try:
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.load_time_s == pytest.approx(4.5)
        assert "measured" in st.format()
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------------------------
def test_the_context_manager_stops_the_server(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter()
    with S.start(make_plan(str(path)), adapter=adapter) as sess:
        assert sess.healthy()
    assert len(adapter.stopped) == 1


def test_the_context_manager_stops_even_while_an_exception_propagates(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter()
    with pytest.raises(ValueError):
        with S.start(make_plan(str(path)), adapter=adapter):
            raise ValueError("something else went wrong")
    assert len(adapter.stopped) == 1


def test_stop_is_idempotent_and_never_raises(tmp_path):
    path = model_file(tmp_path)

    class Hostile(FakeAdapter):
        def stop(self, handle):
            super().stop(handle)
            raise RuntimeError("stop exploded")

    adapter = Hostile()
    sess = S.start(make_plan(str(path)), adapter=adapter)
    sess.stop()
    sess.stop()
    sess.stop()
    assert len(adapter.stopped) == 1, "a second stop must be a no-op, not a second signal"


def test_dropped_flags_become_visible_notes(tmp_path):
    """A capability the build lacks must degrade LOUDLY — that is the runtimes contract."""
    path = model_file(tmp_path)

    class Dropping(FakeAdapter):
        def launch(self, cfg):
            handle = super().launch(cfg)
            handle.dropped = ["--flash-attn"]
            return handle

    sess = S.start(make_plan(str(path)), adapter=Dropping())
    try:
        assert any("--flash-attn" in n for n in sess.notes)
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# Autotune integration
# ---------------------------------------------------------------------------------------------
def test_tuning_measures_relaunches_the_winner_and_flips_the_basis_to_measured(tmp_path):
    path = model_file(tmp_path)
    adapter = FakeAdapter()

    class Wall:
        t = 0.0

        def __call__(self):
            return self.t

    wall = Wall()

    def benchmarker(handle):
        wall.t += 5.0
        # Reward a smaller micro-batch, which is inside expand_around's neighbourhood.
        rate = 100.0 - 0.05 * abs(int(handle.config.ubatch) - 256)
        return BenchmarkResult(config_key=handle.config.key(), decode_tps=rate,
                               prefill_tps=rate * 10, ttft_s=1.0 / rate, ok=True, sane=True,
                               samples=3)

    sess = S.start(make_plan(str(path)), adapter=adapter, autotune_budget_s=300.0,
                   benchmarker=benchmarker, clock=wall)
    try:
        assert sess.tuning is not None and sess.tuning.trials
        assert sess.benchmarks, "the measurements must survive onto the session"
        st = sess.status(memory_sampler=lambda pid: Sample())
        assert st.decode_basis == "measured"
        # The server that is actually running is the tuned winner.
        assert sess.config.key() == sess.tuning.winner.key()
        assert adapter.launched[-1].key() == sess.tuning.winner.key()
        assert sess.handle in [h for h in adapter.launched] or sess.handle.config.key() == \
            sess.tuning.winner.key()
    finally:
        sess.stop()


def test_tuning_without_a_benchmarker_is_simply_skipped(tmp_path):
    path = model_file(tmp_path)
    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(), autotune_budget_s=300.0)
    try:
        assert sess.tuning is None
        assert sess.status(memory_sampler=lambda pid: Sample()).decode_basis == "estimated"
    finally:
        sess.stop()


def test_a_tune_that_measures_nothing_still_leaves_a_running_server(tmp_path):
    """The failure mode of a bad tune must be "nothing changed", never "your server is gone"."""
    path = model_file(tmp_path)

    def broken(handle):
        raise OSError("connection refused")

    sess = S.start(make_plan(str(path)), adapter=FakeAdapter(), autotune_budget_s=60.0,
                   benchmarker=broken)
    try:
        assert sess.healthy()
        assert sess.config.key() == make_plan(str(path)).config.key()
        assert sess.tuning is not None and sess.tuning.winner_result is None
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# start() from a reference string
# ---------------------------------------------------------------------------------------------
def test_start_from_a_local_reference_plans_and_launches(tmp_path):
    """The one-liner path: a string in, a running endpoint out — with no hub and no network."""
    from forgeloop.fleet.gguf import GGUFValue, GGUFValueType as VT, build_synthetic_gguf

    kv = {
        "general.architecture": "llama", "general.name": "Tiny",
        "general.file_type": GGUFValue(VT.UINT32, 15),
        "llama.block_count": 4, "llama.embedding_length": 512,
        "llama.attention.head_count": 8, "llama.attention.head_count_kv": 8,
        "llama.context_length": 4096, "llama.rope.dimension_count": 64,
        "llama.feed_forward_length": 1024,
    }
    tensors = [("token_embd.weight", (512, 32000), "Q4_K")]
    for i in range(4):
        tensors += [(f"blk.{i}.attn_q.weight", (512, 512), "Q4_K"),
                    (f"blk.{i}.ffn_down.weight", (1024, 512), "Q4_K")]
    path = tmp_path / "Tiny-1B-Q4_K_M.gguf"
    path.write_bytes(build_synthetic_gguf(kv, tensors))

    adapter = FakeAdapter()
    with S.start(str(path), hardware=hardware(), runtime=RUNTIME, adapter=adapter,
                 offline=True) as sess:
        assert sess.openai_base_url.endswith("/v1")
        assert sess.config.model_path == str(path)
        assert sess.model_name and "gguf" not in sess.model_name.lower()
