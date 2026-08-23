"""Batch-12: failure classification and the recovery ladder (forgeloop/fleet/recovery.py).

The error strings below are the real thing — llama.cpp, CUDA, ROCm, Vulkan, Metal, Windows sockets
and the shells' own "not found" messages, as they actually appear in a terminal. That is the point
of the suite: a classifier tested against invented strings classifies invented strings.

The other two properties asserted here are the ones that make the ladder safe to put in a loop:
it TERMINATES (structurally, not by luck), and every step it takes shrinks the memory pool that is
under pressure rather than growing it."""
from __future__ import annotations

from dataclasses import replace

import pytest

from forgeloop.fleet import recovery as rec
from forgeloop.fleet.types import (
    CpuInfo,
    ExecutionMode,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    MemoryEstimate,
    MemoryInfo,
    ModelProfile,
)
from forgeloop.fleet.util import GIB


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------
def _model() -> ModelProfile:
    """A populated 7B profile — the KV/weights terms in ``pressure`` need real numbers to order."""
    return ModelProfile(repo_id="org/m", architecture="llama", params_total=7_600_000_000,
                        params_active=7_600_000_000, n_layers=32, n_embd=4096, n_heads=32,
                        n_kv_heads=8, context_native=32768, vocab_size=152064, quant="q4_k_m",
                        weights_bytes=4 * GIB + 500 * 1024 * 1024, source="gguf")


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        cpu=CpuInfo(model="Intel i7-13700K", physical_cores=16, logical_cores=24, flags={"avx2"}),
        memory=MemoryInfo(total_bytes=32 * GIB, available_bytes=20 * GIB),
        gpus=[GpuInfo(index=0, name="GeForce RTX 4070", backend="cuda",
                      vram_total_bytes=12 * GIB, vram_available_bytes=11 * GIB,
                      driver_version="551.86")],
        os_name="Windows")


def _config(**overrides) -> InferenceConfig:
    base = InferenceConfig(runtime="llama.cpp", model_path="C:/models/m.gguf", context=16384,
                           gpu_layers=32, layers_total=32, batch=512, ubatch=512,
                           mode=ExecutionMode.FULL_GPU)
    return replace(base, **overrides) if overrides else base


# ---------------------------------------------------------------------------------------------
# classify_failure — real strings
# ---------------------------------------------------------------------------------------------
REAL_ERRORS = {
    rec.FailureKind.VRAM_OOM: [
        "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 failed: "
        "out of memory\nllama_model_load: error loading model: unable to allocate backend buffer",
        "CUDA error: out of memory\n  current device: 0, in function ggml_cuda_pool_malloc_vmm",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total "
        "capacity of 11.99 GiB of which 512.00 MiB is free.",
        "ROCm error: out of memory\n  in function ggml_cuda_set_device at ggml-cuda.cu:112",
        "ggml_vulkan: Device memory allocation of 5033164800 bytes failed.",
        "ggml_metal_graph_compute: failed to allocate buffer of size 4096",
        "llama_kv_cache_init: failed to allocate buffer for kv cache",
    ],
    rec.FailureKind.RAM_OOM: [
        "terminate called after throwing an instance of 'std::bad_alloc'\n  what():  std::bad_alloc",
        "llama_model_load: error loading model: failed to allocate buffer of 15032385536 bytes",
        "mmap of 7000000000 bytes failed: Cannot allocate memory",
        "Out of memory: Killed process 41883 (llama-server) total-vm:39511024kB",
    ],
    rec.FailureKind.UNSUPPORTED_ARCH: [
        "llama_model_load: error loading model: unknown model architecture: 'bitnet-25'",
        "error loading model: unsupported model architecture: 'deepseek3'",
        "ValueError: The model type qwen3_next is not supported by this build",
    ],
    rec.FailureKind.UNSUPPORTED_QUANT: [
        "llama_model_loader: unsupported quantization type 38",
        "ggml: unknown ggml type 31",
        "error: type IQ4_XS is not supported by this build",
        "GGML_ASSERT: invalid ftype 1029",
    ],
    rec.FailureKind.MISSING_FILE: [
        "llama_model_load: error loading model: failed to open C:/models/m.gguf: "
        "No such file or directory",
        "gguf_init_from_file: failed to open 'model.gguf': The system cannot find the file "
        "specified",
    ],
    rec.FailureKind.CORRUPT_MODEL: [
        "gguf_init_from_file: invalid magic characters 'ttri'",
        "llama_model_load: error loading model: unexpected end of file",
        "llama_model_loader: tensor 'blk.0.attn_q.weight' has invalid shape",
        "error loading model: failed to read tensor data",
    ],
    rec.FailureKind.PORT_IN_USE: [
        "error: bind: Address already in use\nsrv    load_model: failed to start HTTP server",
        "OSError: [Errno 48] Address already in use",
        "[WinError 10048] Only one usage of each socket address (protocol/network address/port) "
        "is normally permitted",
    ],
    rec.FailureKind.BINARY_MISSING: [
        "/bin/sh: 1: llama-server: not found",
        "'llama-server' is not recognized as an internal or external command, operable program or "
        "batch file.",
        "llama-server: error while loading shared libraries: libcudart.so.12: cannot open shared "
        "object file: No such file or directory",
        "The term 'llama-server.exe' is not recognized as a name of a cmdlet, function, script "
        "file, or executable program.",
    ],
    rec.FailureKind.TIMEOUT: [
        "subprocess.TimeoutExpired: Command '['llama-server', '-m', 'm.gguf']' timed out after "
        "120 seconds",
        "server did not become ready within 180s; giving up",
    ],
}


@pytest.mark.parametrize("kind,text", [(k, t) for k, texts in REAL_ERRORS.items() for t in texts])
def test_classify_real_runtime_errors(kind, text):
    assert rec.classify_failure(text) is kind


def test_unrecognised_text_is_unknown_not_a_guess():
    assert rec.classify_failure("the model made a noise like a fax machine") is \
        rec.FailureKind.UNKNOWN


def test_empty_input_is_unknown_not_an_exception():
    """A process that died without writing anything is a real thing that happens."""
    assert rec.classify_failure(None) is rec.FailureKind.UNKNOWN
    assert rec.classify_failure("") is rec.FailureKind.UNKNOWN
    assert rec.classify_failure("   \n\n ") is rec.FailureKind.UNKNOWN


def test_a_cuda_oom_is_not_read_as_a_host_oom():
    """The CUDA message contains the host rule's own marker; the device evidence must win."""
    text = ("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 "
            "failed: out of memory")
    assert rec.classify_failure(text) is rec.FailureKind.VRAM_OOM


def test_a_timeout_after_an_oom_is_classified_as_the_oom():
    """The timeout is the symptom; the allocation failure is the cause and the actionable one."""
    text = ("CUDA error: out of memory\n"
            "srv load_model: failed to load model\n"
            "health check timed out after 120s\n")
    assert rec.classify_failure(text) is rec.FailureKind.VRAM_OOM


def test_a_missing_binary_is_not_read_as_a_missing_model():
    """The OS says 'no such file or directory' about both; only the binary rule can tell them
    apart, so it has to run first."""
    assert rec.classify_failure("/bin/sh: 1: llama-server: not found") is \
        rec.FailureKind.BINARY_MISSING
    assert rec.classify_failure("failed to open /models/m.gguf: No such file or directory") is \
        rec.FailureKind.MISSING_FILE


def test_diagnose_quotes_the_line_that_matched():
    text = ("llama_model_loader: loaded meta data with 26 key-value pairs\n"
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 "
            "failed: out of memory\n"
            "llama_init_from_gpt_params: error: failed to create context\n")
    diagnosis = rec.diagnose(text)
    assert diagnosis.kind is rec.FailureKind.VRAM_OOM
    assert diagnosis.evidence.startswith("ggml_backend_cuda_buffer_type_alloc_buffer")
    assert "\n" not in diagnosis.evidence
    assert diagnosis.pattern


def test_every_kind_has_a_plain_language_summary():
    for kind in rec.FailureKind:
        assert rec.FAILURE_SUMMARY[kind]
        assert "CUDA" not in rec.FAILURE_SUMMARY[kind]  # no jargon in the translation


def test_terminal_kinds_carry_advice_and_recoverable_ones_do_not():
    for kind in (rec.FailureKind.UNSUPPORTED_ARCH, rec.FailureKind.UNSUPPORTED_QUANT,
                 rec.FailureKind.MISSING_FILE, rec.FailureKind.CORRUPT_MODEL,
                 rec.FailureKind.BINARY_MISSING):
        assert rec.terminal_advice(kind)
    for kind in (rec.FailureKind.VRAM_OOM, rec.FailureKind.RAM_OOM, rec.FailureKind.PORT_IN_USE):
        assert rec.terminal_advice(kind) == ""


# ---------------------------------------------------------------------------------------------
# The individual transforms
# ---------------------------------------------------------------------------------------------
def test_reduce_batch_halves_and_stops_at_the_floor():
    out = rec.reduce_batch(_config(batch=512, ubatch=512))
    assert (out.batch, out.ubatch) == (256, 256)
    assert rec.reduce_batch(_config(batch=rec.MIN_BATCH, ubatch=rec.MIN_BATCH)) is None


def test_reduce_batch_keeps_ubatch_below_batch():
    out = rec.reduce_batch(_config(batch=128, ubatch=128))
    assert out.ubatch <= out.batch


def test_quantize_kv_is_a_single_step():
    out = rec.quantize_kv(_config())
    assert (out.cache_type_k, out.cache_type_v) == ("q8_0", "q8_0")
    assert rec.quantize_kv(out) is None  # never q4_0: the ladder gives up context instead


def test_reduce_context_halves_to_a_round_number_and_floors():
    assert rec.reduce_context(_config(context=16384)).context == 8192
    assert rec.reduce_context(_config(context=3000)).context == 1280
    assert rec.reduce_context(_config(context=rec.MIN_CONTEXT)) is None


def test_shed_gpu_layers_always_removes_at_least_one_and_fixes_the_mode():
    out = rec.shed_gpu_layers(_config(gpu_layers=32, layers_total=32))
    assert out.gpu_layers == 24 and out.mode is ExecutionMode.HYBRID
    assert rec.shed_gpu_layers(_config(gpu_layers=1, layers_total=32)).gpu_layers == 0
    assert rec.shed_gpu_layers(_config(gpu_layers=1, layers_total=32)).mode is \
        ExecutionMode.CPU_RAM
    assert rec.shed_gpu_layers(_config(gpu_layers=0)) is None


def test_mlock_and_mmap_transforms_are_no_ops_when_already_set():
    assert rec.disable_mlock(_config(mlock=True)).mlock is False
    assert rec.disable_mlock(_config(mlock=False)) is None
    assert rec.enable_mmap(_config(mmap=False)).mmap is True
    assert rec.enable_mmap(_config(mmap=True)) is None


def test_bump_port_moves_and_stops_at_the_top():
    assert rec.bump_port(_config(port=8080)).port == 8081
    assert rec.bump_port(_config(port=65535)) is None


def test_cpu_fallback_asks_the_machine_for_the_least_of_everything():
    out = rec.cpu_fallback(_config(context=32768, gpu_layers=32, mlock=True, mmap=False))
    assert out.gpu_layers == 0 and out.mode is ExecutionMode.CPU_RAM
    assert out.context <= 4096 and out.mmap is True and out.mlock is False
    assert rec.cpu_fallback(out) is None  # never offered twice


# ---------------------------------------------------------------------------------------------
# pressure — the ordering proxy
# ---------------------------------------------------------------------------------------------
def test_pressure_is_zero_for_an_unpopulated_model():
    """Honest rather than invented: with no model facts there is nothing to compare."""
    assert rec.pressure(_config(), ModelProfile()) == (0.0, 0.0)


def test_pressure_falls_with_context_and_kv_quantization():
    model = _model()
    big = rec.pressure(_config(context=16384), model)
    small = rec.pressure(_config(context=4096), model)
    assert small[0] < big[0] and small[1] <= big[1]
    quantized = rec.pressure(_config(cache_type_k="q8_0", cache_type_v="q8_0"), model)
    assert quantized[0] < big[0]


def test_pressure_shows_the_vram_ram_trade_when_layers_move():
    """The invariant is per-pool for a reason, and this is the reason."""
    model = _model()
    on_gpu = rec.pressure(_config(gpu_layers=32, layers_total=32), model)
    on_cpu = rec.pressure(_config(gpu_layers=0, layers_total=32, mode=ExecutionMode.CPU_RAM), model)
    assert on_cpu[0] < on_gpu[0]   # VRAM freed
    assert on_cpu[1] > on_gpu[1]   # RAM grown


# ---------------------------------------------------------------------------------------------
# RecoveryLadder
# ---------------------------------------------------------------------------------------------
def _run_ladder(kind, config=None, ladder=None, model=None, limit=50):
    """Drive the ladder to exhaustion, returning every step it produced."""
    model = model if model is not None else _model()
    ladder = ladder or rec.RecoveryLadder(model, _hardware(), use_feasibility=False)
    current = config if config is not None else _config()
    steps = []
    for _ in range(limit):
        step = ladder.next(current, kind)
        if step is None:
            break
        steps.append(step)
        current = step.config
    else:                                             # pragma: no cover - the bug this guards
        pytest.fail("the ladder did not terminate")
    return steps


def test_the_vram_ladder_terminates_and_never_repeats_itself():
    steps = _run_ladder(rec.FailureKind.VRAM_OOM)
    assert steps
    assert len(steps) <= rec.MAX_RECOVERY_ATTEMPTS
    keys = [s.config.key() for s in steps]
    assert len(set(keys)) == len(keys)


def test_the_vram_ladder_spends_the_cheapest_thing_first():
    """Documented ordering: batch, then KV quantization, then context, then the GPU itself."""
    actions = [s.action for s in _run_ladder(rec.FailureKind.VRAM_OOM)]
    assert actions[:3] == ["reduce_batch", "quantize_kv", "reduce_context"]
    assert "shed_gpu_layers" in actions
    assert actions.index("reduce_batch") < actions.index("shed_gpu_layers")


def test_the_vram_ladder_ends_using_no_vram_at_all():
    """Not merely bounded — bounded by an outcome that cannot fail for the reason we started."""
    steps = _run_ladder(rec.FailureKind.VRAM_OOM)
    assert steps[-1].config.gpu_layers == 0
    assert steps[-1].config.mode is ExecutionMode.CPU_RAM


def test_vram_recovery_never_grows_vram_demand():
    model = _model()
    current, previous = _config(), None
    for step in _run_ladder(rec.FailureKind.VRAM_OOM, model=model):
        previous = current
        current = step.config
        assert rec.pressure(current, model)[0] <= rec.pressure(previous, model)[0] + 1.0


def test_ram_recovery_never_grows_ram_demand():
    model = _model()
    start = _config(mlock=True, mmap=False, gpu_layers=0, mode=ExecutionMode.CPU_RAM)
    current = start
    for step in _run_ladder(rec.FailureKind.RAM_OOM, config=start, model=model):
        previous, current = current, step.config
        assert rec.pressure(current, model)[1] <= rec.pressure(previous, model)[1] + 1.0
    assert rec.pressure(current, model)[1] < rec.pressure(start, model)[1]


def test_the_ram_ladder_never_pushes_layers_onto_the_gpu():
    """That would free RAM by growing VRAM — trading the failure we have for one we do not."""
    start = _config(gpu_layers=8, layers_total=32, mode=ExecutionMode.HYBRID, mlock=True)
    for step in _run_ladder(rec.FailureKind.RAM_OOM, config=start):
        assert step.config.gpu_layers <= start.gpu_layers


def test_the_ram_ladder_unpins_before_it_shrinks_anything():
    steps = _run_ladder(rec.FailureKind.RAM_OOM,
                        config=_config(mlock=True, mmap=False, gpu_layers=0))
    assert steps[0].action == "disable_mlock"
    assert steps[1].action == "enable_mmap"


def test_terminal_kinds_get_no_configuration_at_all():
    ladder = rec.RecoveryLadder(_model(), _hardware(), use_feasibility=False)
    for kind in (rec.FailureKind.UNSUPPORTED_ARCH, rec.FailureKind.UNSUPPORTED_QUANT,
                 rec.FailureKind.MISSING_FILE, rec.FailureKind.CORRUPT_MODEL,
                 rec.FailureKind.BINARY_MISSING):
        assert ladder.next(_config(), kind) is None


def test_port_in_use_moves_the_port_a_bounded_number_of_times():
    steps = _run_ladder(rec.FailureKind.PORT_IN_USE, config=_config(port=8080))
    assert [s.config.port for s in steps] == [8081, 8082, 8083]


def test_a_port_change_touches_nothing_else():
    steps = _run_ladder(rec.FailureKind.PORT_IN_USE, config=_config(port=8080))
    before, after = _config(port=8080), steps[0].config
    assert replace(after, port=before.port) == before


def test_unknown_gets_exactly_one_conservative_retry():
    steps = _run_ladder(rec.FailureKind.UNKNOWN)
    assert len(steps) == 1
    assert steps[0].action == "cpu_fallback"


def test_the_timeout_ladder_shrinks_then_stops():
    steps = _run_ladder(rec.FailureKind.TIMEOUT, config=_config(mlock=True))
    assert [s.action for s in steps] == ["reduce_context", "reduce_batch", "disable_mlock"]


def test_the_attempt_budget_caps_everything():
    ladder = rec.RecoveryLadder(_model(), _hardware(), max_attempts=2, use_feasibility=False)
    steps = _run_ladder(rec.FailureKind.VRAM_OOM, ladder=ladder)
    assert len(steps) == 2
    assert ladder.exhausted()


def test_a_config_already_tried_is_never_proposed_again():
    ladder = rec.RecoveryLadder(_model(), _hardware(), use_feasibility=False)
    already = rec.reduce_batch(_config())
    ladder.mark_tried(already)
    step = ladder.next(_config(), rec.FailureKind.VRAM_OOM)
    assert step is not None and step.config.key() != already.key()


def test_a_ladder_that_starts_at_the_bottom_gives_up_cleanly():
    """Already CPU-only at the minimum context: there is nothing left to shrink, and saying so is
    better than proposing a no-op."""
    floor = _config(gpu_layers=0, layers_total=32, mode=ExecutionMode.CPU_RAM,
                    context=rec.MIN_CONTEXT, batch=rec.MIN_BATCH, ubatch=rec.MIN_BATCH,
                    cache_type_k="q8_0", cache_type_v="q8_0", mmap=True, mlock=False,
                    tensor_split=[])
    ladder = rec.RecoveryLadder(_model(), _hardware(), use_feasibility=False)
    assert ladder.next(floor, rec.FailureKind.VRAM_OOM) is None


# ---------------------------------------------------------------------------------------------
# The feasibility.repair hook
# ---------------------------------------------------------------------------------------------
def test_the_repair_hook_is_preferred_for_an_oom():
    def repair(config, model, hardware):
        return replace(config, gpu_layers=12, context=4096, mode=ExecutionMode.HYBRID)

    ladder = rec.RecoveryLadder(_model(), _hardware(), repair=repair)
    step = ladder.next(_config(), rec.FailureKind.VRAM_OOM)
    assert step is not None
    assert step.source == "feasibility.repair"
    assert step.config.gpu_layers == 12


def test_a_repair_that_would_grow_the_pool_is_rejected():
    """A sibling module's suggestion is still subject to the invariant."""
    def repair(config, model, hardware):
        return replace(config, context=65536)  # bigger, not smaller

    ladder = rec.RecoveryLadder(_model(), _hardware(), repair=repair)
    step = ladder.next(_config(), rec.FailureKind.VRAM_OOM)
    assert step is not None
    assert step.source == "ladder"
    assert step.config.context <= _config().context


def test_a_repair_that_raises_downgrades_to_the_built_in_ladder():
    """A bug in a sibling stage must not turn a recoverable OOM into a crash."""
    def repair(config, model, hardware):
        raise RuntimeError("feasibility exploded")

    ladder = rec.RecoveryLadder(_model(), _hardware(), repair=repair)
    step = ladder.next(_config(), rec.FailureKind.VRAM_OOM)
    assert step is not None and step.source == "ladder"


def test_the_repair_hook_is_offered_once_not_every_round():
    calls = []

    def repair(config, model, hardware):
        calls.append(config)
        return None

    ladder = rec.RecoveryLadder(_model(), _hardware(), repair=repair)
    _run_ladder(rec.FailureKind.VRAM_OOM, ladder=ladder)
    assert len(calls) == 1


def test_the_ladder_works_whether_or_not_feasibility_is_installed():
    """recovery.py must be useful on its own: with the sibling module present the hook is used,
    without it the built-in rungs are, and the caller cannot tell the difference at this level."""
    ladder = rec.RecoveryLadder(_model(), _hardware())
    step = ladder.next(_config(), rec.FailureKind.VRAM_OOM)
    assert step is not None
    assert step.source in ("ladder", "feasibility.repair")


def test_the_resolved_hook_matches_the_call_shape_we_use():
    """Guards against signature drift in the sibling module: a hook whose second parameter means
    something other than 'model' would produce a wrong config instead of an exception."""
    import inspect

    hook = rec._load_feasibility_repair()
    if hook is None:
        pytest.skip("forgeloop.fleet.feasibility exposes no repair hook")
    inspect.signature(hook).bind(_config(), _model(), _hardware())


# ---------------------------------------------------------------------------------------------
# format_recovery
# ---------------------------------------------------------------------------------------------
def test_describe_changes_lists_the_important_field_first():
    before = _config()
    after = replace(before, gpu_layers=24, cache_type_k="q8_0", cache_type_v="q8_0")
    changes = rec.describe_changes(before, after)
    assert changes[0] == "GPU layers 32 -> 24"
    assert "KV cache (keys) f16 -> q8_0" in changes
    assert rec.describe_changes(before, before) == []


def test_format_recovery_says_all_five_things():
    before = _config()
    after = replace(before, gpu_layers=24, context=8192)
    text = rec.format_recovery(
        before, after, rec.FailureKind.VRAM_OOM,
        evidence="CUDA error: out of memory",
        before_estimate=MemoryEstimate(vram_bytes=13 * GIB, ram_bytes=2 * GIB),
        after_estimate=MemoryEstimate(vram_bytes=10 * GIB, ram_bytes=3 * GIB),
        result="started, 34.2 tok/s")
    assert "CUDA error: out of memory" in text                 # what the runtime said
    assert "ran out of video memory" in text                   # what it means
    assert "GPU layers 32 -> 24" in text                       # what changed
    assert "13.0 GB -> 10.0 GB" in text                        # the old and new estimate
    assert "estimated VRAM" in text                            # ...labelled as an estimate
    assert "started, 34.2 tok/s" in text                       # the result


def test_format_recovery_omits_what_it_does_not_know():
    text = rec.format_recovery(_config(), replace(_config(), context=8192),
                               rec.FailureKind.RAM_OOM)
    assert "estimated VRAM" not in text
    assert "result" not in text
    assert "context 16384 -> 8192" in text


def test_format_recovery_admits_when_nothing_changed():
    text = rec.format_recovery(_config(), _config(), rec.FailureKind.UNKNOWN)
    assert "nothing" in text


def test_format_terminal_does_not_pretend_to_have_changed_anything():
    text = rec.format_terminal(rec.FailureKind.CORRUPT_MODEL,
                               evidence="gguf_init_from_file: invalid magic characters 'ttri'")
    assert "ForgeLoop changed" not in text
    assert "damaged" in text
    assert "download it again" in text


def test_no_raw_driver_string_reaches_the_user_unexplained():
    """The whole point of the module: the runtime's words never appear without a translation."""
    diagnosis = rec.diagnose("CUDA error: out of memory")
    text = rec.format_recovery(_config(), rec.shed_gpu_layers(_config()), diagnosis.kind,
                               evidence=diagnosis.evidence)
    for line in text.splitlines():
        if "CUDA" in line:
            assert "the runtime said" in line
    assert rec.FAILURE_SUMMARY[diagnosis.kind] in text
