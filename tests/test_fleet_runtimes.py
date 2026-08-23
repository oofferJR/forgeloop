"""Batch-12: fleet runtime adapters (forgeloop/fleet/runtimes/) — the interface, the registry, and
the llama.cpp adapter's pure text-processing core.

HERMETIC BY CONSTRUCTION. Nothing here spawns a process, downloads a model, opens a network socket
or requires a GPU: the adapter takes an injectable subprocess runner and an injectable HTTP fetcher,
and every test supplies both. The one exception is a single loopback ``bind()`` in the port-picker
test, which is a local-only kernel call with no network involved, and even that path is additionally
exercised through an injected binder.

The suite's centre of gravity is the claim the module makes about itself: *a flag this llama.cpp
build does not support is never emitted, and always lands in ``dropped``*. That is asserted both
specifically (flash attention on an old build) and universally (every ``-``-prefixed token in the
generated argv must appear in the capability set)."""
from __future__ import annotations

from pathlib import Path

import pytest

from forgeloop.fleet.runtimes import base as rb
from forgeloop.fleet.runtimes import llamacpp as lc
from forgeloop.fleet.runtimes.base import (
    KIND_BINARY_MISSING,
    KIND_CRASHED,
    KIND_LOAD_FAILED,
    KIND_MODEL_MISSING,
    KIND_NOT_IMPLEMENTED,
    KIND_OOM,
    KIND_PORT_IN_USE,
    KIND_TIMEOUT,
    KIND_UNKNOWN,
    KIND_UNKNOWN_ARCH,
    KIND_UNSUPPORTED_QUANT,
    LaunchError,
    RuntimeHandle,
)
from forgeloop.fleet.types import ExecutionMode, FleetError, InferenceConfig, ModelProfile

# =============================================================================================
# Canned --help text for two build vintages.
#
# These are trimmed but structurally faithful reproductions of llama.cpp's own help output. The
# 2024 vintage uses the old `-t N, --threads N` layout with no flash attention, no KV cache types
# and no ubatch; the modern one uses the aligned two-column layout with `(env: ...)` continuation
# lines, a VALUED --flash-attn, and the newer serving flags. The difference between them is exactly
# the thing capability detection exists to absorb.
# =============================================================================================
HELP_2024 = """usage: ./server [options]

options:
  -h, --help                show this help message and exit
  -v, --verbose             verbose output (default: disabled)
  -t N, --threads N         number of threads to use during computation (default: 8)
  -c N, --ctx-size N        size of the prompt context (default: 512)
  -b N, --batch-size N      batch size for prompt processing (default: 512)
  --memory-f32              use f32 instead of f16 for memory key+value (default: disabled)
  --mlock                   force system to keep model in RAM rather than swapping or compressing
  --no-mmap                 do not memory-map model (slower load but may reduce pageouts)
  -ngl N, --n-gpu-layers N  number of layers to store in VRAM
  -ts SPLIT, --tensor-split SPLIT
                            how to split tensors across multiple GPUs, comma-separated list
  -m FNAME, --model FNAME   model path (default: models/7B/ggml-model-f16.gguf)
  -a ALIAS, --alias ALIAS   set an alias for the model
  --host                    ip address to listen (default: 127.0.0.1)
  --port PORT               port to listen (default: 8080)
"""

HELP_MODERN = """----- common params -----

-h,    --help, --usage                  print usage and exit
--version                               show version and build info
-t,    --threads N                      number of threads to use during generation (default: -1)
                                        (env: LLAMA_ARG_THREADS)
-c,    --ctx-size N                     size of the prompt context (default: 4096)
                                        (env: LLAMA_ARG_CTX_SIZE)
-b,    --batch-size N                   logical maximum batch size (default: 2048)
-ub,   --ubatch-size N                  physical maximum batch size (default: 512)
-fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto')
--no-mmap                               do not memory-map model (slower load but may reduce pageouts)
--mlock                                 force system to keep model in RAM rather than swapping
-ngl,  --gpu-layers, --n-gpu-layers N   number of layers to store in VRAM
-sm,   --split-mode {none,layer,row}    how to split the model across multiple GPUs
-ts,   --tensor-split N0,N1,N2,...      fraction of the model to offload to each GPU
-ctk,  --cache-type-k TYPE              KV cache data type for K (default: f16)
-ctv,  --cache-type-v TYPE              KV cache data type for V (default: f16)
-m,    --model FNAME                    model path (default: `models/$filename`)
-md,   --model-draft FNAME              draft model for speculative decoding
--fit  [on|off]                         automatically fit the model to available memory
--jinja                                 use the model's embedded jinja chat template
-np,   --parallel N                     number of parallel sequences to decode (default: 1)
--host HOST                             ip address to listen (default: 127.0.0.1)
--port PORT                             port to listen (default: 8080)
-a,    --alias STRING                   set alias for model name
--no-webui                              disable the Web UI (default: enabled)
--metrics                               enable prometheus compatible metrics endpoint
"""

VERSION_MODERN = """load_backend: loaded CUDA backend from C:\\llama\\ggml-cuda.dll
version: 6412 (a1b2c3d4)
built with MSVC 19.40.33811.0 for x64
"""


def _tuned_config(**over) -> InferenceConfig:
    """A configuration that asks for everything, so drops are visible on an old build."""
    data = dict(
        model_path="/models/qwen3-coder-30b-q4_k_m.gguf",
        context=32768,
        gpu_layers=40,
        layers_total=48,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        batch=2048,
        ubatch=512,
        threads=12,
        flash_attn=True,
        mmap=True,
        mlock=False,
        mode=ExecutionMode.HYBRID,
        host="127.0.0.1",
        port=11455,
    )
    data.update(over)
    return InferenceConfig(**data)


# =============================================================================================
# Help parsing — two vintages
# =============================================================================================
class TestParseHelp:
    def test_2024_vintage_reports_only_what_it_had(self):
        caps = lc.parse_help(HELP_2024)
        assert caps.known
        for flag in ("--model", "-m", "--ctx-size", "-c", "--n-gpu-layers", "-ngl",
                     "--tensor-split", "-ts", "--threads", "--batch-size", "--mlock", "--no-mmap"):
            assert flag in caps.flags, flag
        # The whole point: these did not exist in this vintage and must not be claimed.
        for absent in ("--flash-attn", "-fa", "--cache-type-k", "-ctk", "--ubatch-size",
                       "--jinja", "--fit", "--parallel", "--no-webui", "--metrics"):
            assert absent not in caps.flags, absent

    def test_modern_vintage_reports_the_new_flags(self):
        caps = lc.parse_help(HELP_MODERN)
        for flag in ("--flash-attn", "-fa", "--cache-type-k", "-ctk", "--cache-type-v", "-ctv",
                     "--ubatch-size", "-ub", "--split-mode", "-sm", "--model-draft", "-md",
                     "--jinja", "--fit", "--parallel", "--no-webui", "--metrics", "--gpu-layers"):
            assert flag in caps.flags, flag

    def test_flash_attn_valued_in_modern_and_absent_in_2024(self):
        """The vintage difference the builder must absorb without a version comparison."""
        modern = lc.parse_help(HELP_MODERN)
        assert modern.takes_value("--flash-attn") is True
        assert modern.placeholders["--flash-attn"] == "[on|off|auto]"
        assert lc.parse_help(HELP_2024).has("--flash-attn", "-fa") is False

    def test_boolean_switches_have_no_placeholder(self):
        caps = lc.parse_help(HELP_MODERN)
        assert caps.takes_value("--mlock") is False
        assert caps.takes_value("--no-mmap") is False
        assert caps.takes_value("--jinja") is False
        assert caps.takes_value("--ctx-size") is True

    def test_section_rules_and_prose_are_not_flags(self):
        caps = lc.parse_help(HELP_MODERN)
        assert not any(f.strip("-") == "" for f in caps.flags)
        # Description words must never be captured as flags or placeholders.
        assert "--print" not in caps.flags
        assert all(not f.startswith("---") for f in caps.flags)

    def test_features_are_normalized_tokens_not_spellings(self):
        modern = lc.parse_help(HELP_MODERN).features
        assert {"flash_attn", "kv_quant", "tensor_split", "draft_model", "gpu_offload"} <= modern
        old = lc.parse_help(HELP_2024).features
        assert "tensor_split" in old
        assert "flash_attn" not in old
        assert "kv_quant" not in old

    def test_empty_or_garbage_help_yields_an_unknown_capability_set(self):
        for text in ("", "   ", "Segmentation fault", "this is not a help page"):
            caps = lc.parse_help(text)
            assert caps.known is False
            assert caps.features == set()

    def test_parser_is_pure_and_repeatable(self):
        a, b = lc.parse_help(HELP_MODERN), lc.parse_help(HELP_MODERN)
        assert a.flags == b.flags and a.placeholders == b.placeholders


class TestParseVersionAndBackends:
    def test_build_number_and_sha(self):
        assert lc.parse_version(VERSION_MODERN) == "6412 (a1b2c3d4)"

    def test_missing_version_is_empty_string_not_zero(self):
        assert lc.parse_version("") == ""
        assert lc.parse_version("some distro build with no banner") == ""

    def test_backends_from_the_version_banner_only(self):
        assert "cuda" in lc.parse_backends(VERSION_MODERN)
        assert "cpu" in lc.parse_backends(VERSION_MODERN)
        # Unknown is CPU-only-looking, and the module documents that as "we could not tell".
        assert lc.parse_backends("version: 100 (abcdef)") == ["cpu"]


# =============================================================================================
# Command building — the never-emit-an-unsupported-flag invariant
# =============================================================================================
class TestBuildArgv:
    def test_modern_build_uses_every_tuning_flag(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(), caps, binary="llama-server")
        argv = res.argv
        assert argv[0] == "llama-server"
        assert "--model" in argv and "/models/qwen3-coder-30b-q4_k_m.gguf" in argv
        assert argv[argv.index("--ctx-size") + 1] == "32768"
        assert argv[argv.index("--n-gpu-layers") + 1] == "40"
        assert argv[argv.index("--cache-type-k") + 1] == "q8_0"
        assert argv[argv.index("--cache-type-v") + 1] == "q8_0"
        assert argv[argv.index("--ubatch-size") + 1] == "512"
        # Valued flash attention on this vintage.
        assert argv[argv.index("--flash-attn") + 1] == "on"
        assert "--no-webui" in argv and "--metrics" in argv
        assert res.dropped == []

    def test_2024_build_drops_what_it_cannot_do_and_says_so(self):
        caps = lc.parse_help(HELP_2024)
        res = lc.build_argv(_tuned_config(), caps, binary="server")
        argv = res.argv
        for absent in ("--flash-attn", "-fa", "--cache-type-k", "--cache-type-v",
                       "--ubatch-size", "--no-webui", "--metrics"):
            assert absent not in argv, absent
        blob = " ".join(res.dropped)
        assert "--flash-attn" in blob
        assert "--cache-type-k" in blob
        assert "--ubatch-size" in blob
        # The still-supported parts survive.
        assert argv[argv.index("--ctx-size") + 1] == "32768"
        assert argv[argv.index("--n-gpu-layers") + 1] == "40"

    def test_universal_invariant_no_argv_flag_outside_the_capability_set(self):
        """Every ``-``-prefixed token emitted must be a flag this build's --help listed."""
        for help_text in (HELP_2024, HELP_MODERN):
            caps = lc.parse_help(help_text)
            for cfg in (_tuned_config(),
                        _tuned_config(mmap=False, mlock=True, tensor_split=[0.6, 0.4]),
                        _tuned_config(draft_model="/models/draft.gguf", gpu_layers=0,
                                      cache_type_k="f16", cache_type_v="f16", flash_attn=False),
                        _tuned_config(extra={"jinja": "1", "parallel": "4", "split_mode": "row"})):
                res = lc.build_argv(cfg, caps, binary="llama-server")
                for token in res.argv[1:]:
                    if token.startswith("-") and not _looks_like_negative_number(token):
                        assert token in caps.flags, f"{token} emitted but not in {help_text[:20]!r} caps"

    def test_gpu_layers_zero_is_still_emitted(self):
        """Recent builds auto-offload when -ngl is absent, so a CPU plan must say 0 out loud."""
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(gpu_layers=0), caps)
        assert res.argv[res.argv.index("--n-gpu-layers") + 1] == "0"

    def test_default_kv_types_are_not_emitted(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(cache_type_k="f16", cache_type_v="f16"), caps)
        assert "--cache-type-k" not in res.argv
        assert "--cache-type-v" not in res.argv
        assert res.dropped == []

    def test_quantized_v_cache_without_flash_attention_is_dropped_loudly(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(flash_attn=False, cache_type_v="q8_0"), caps)
        assert "--cache-type-v" not in res.argv
        assert any("--cache-type-v" in d and "flash attention" in d for d in res.dropped)

    def test_tensor_split_is_joined_deterministically(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(tensor_split=[0.75, 0.25]), caps)
        assert res.argv[res.argv.index("--tensor-split") + 1] == "0.75,0.25"

    def test_fit_is_turned_off_when_the_build_supports_it(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(), caps)
        assert res.argv[res.argv.index("--fit") + 1] == "off"
        assert any("--fit" in n for n in res.notes)

    def test_jinja_is_opt_in_only(self):
        caps = lc.parse_help(HELP_MODERN)
        assert "--jinja" not in lc.build_argv(_tuned_config(), caps).argv
        assert "--jinja" in lc.build_argv(_tuned_config(extra={"jinja": "1"}), caps).argv

    def test_non_loopback_host_produces_a_security_note(self):
        caps = lc.parse_help(HELP_MODERN)
        quiet = lc.build_argv(_tuned_config(host="127.0.0.1"), caps)
        assert not any("loopback" in n for n in quiet.notes)
        loud = lc.build_argv(_tuned_config(host="0.0.0.0"), caps)
        assert any("authentication" in n.lower() for n in loud.notes)

    def test_unknown_capability_set_falls_back_to_the_baseline(self):
        res = lc.build_argv(_tuned_config(), lc.parse_help("garbage"))
        assert "--model" in res.argv and "--ctx-size" in res.argv
        assert "--flash-attn" not in res.argv
        assert any("baseline" in n for n in res.notes)

    def test_extra_passthrough_is_gated_and_sorted(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(extra={"--metrics": "", "--nope": "1", "bare": "x"}), caps)
        assert any("--nope" in d for d in res.dropped)
        assert any("bare" in n for n in res.notes)
        # A flag ForgeLoop already sets is not emitted twice.
        assert res.argv.count("--metrics") == 1
        assert any("already sets it" in n for n in res.notes)

    def test_a_supported_passthrough_flag_is_emitted_with_its_value(self):
        caps = lc.parse_help(HELP_MODERN)
        res = lc.build_argv(_tuned_config(extra={"--parallel": "8"}), caps)
        assert res.argv[res.argv.index("--parallel") + 1] == "8"

    def test_empty_model_path_is_a_fleet_error(self):
        with pytest.raises(FleetError):
            lc.build_argv(_tuned_config(model_path=""), lc.parse_help(HELP_MODERN))

    def test_build_is_deterministic(self):
        caps = lc.parse_help(HELP_MODERN)
        cfg = _tuned_config(extra={"parallel": "2", "split_mode": "layer"})
        assert lc.build_argv(cfg, caps).argv == lc.build_argv(cfg, caps).argv


def _looks_like_negative_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


# =============================================================================================
# Failure classification
# =============================================================================================
class TestClassifyFailure:
    def test_cuda_oom_beats_the_generic_load_failure_that_follows_it(self):
        log = (
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4096.00 MiB on device 0: "
            "cudaMalloc failed: out of memory\n"
            "llama_model_load: error loading model: unable to allocate CUDA0 buffer\n"
            "llama_load_model_from_file: failed to load model\n"
        )
        assert lc.classify_failure(log) == KIND_OOM

    def test_unknown_architecture(self):
        log = ("llama_model_load: error loading model: unknown model architecture: 'newarch'\n"
               "llama_load_model_from_file: failed to load model\n")
        assert lc.classify_failure(log) == KIND_UNKNOWN_ARCH

    def test_unsupported_quantization(self):
        assert lc.classify_failure("llama_model_loader: unknown ftype 39") == KIND_UNSUPPORTED_QUANT

    def test_plain_load_failure(self):
        assert lc.classify_failure(
            "gguf_init_from_file failed\nfailed to load model") == KIND_LOAD_FAILED

    def test_port_in_use(self):
        assert lc.classify_failure(
            "error: bind: Address already in use") == KIND_PORT_IN_USE
        assert lc.classify_failure(
            "Only one usage of each socket address is normally permitted") == KIND_PORT_IN_USE

    def test_host_ram_oom(self):
        assert lc.classify_failure("terminate called: std::bad_alloc") == KIND_OOM

    def test_unclassifiable_text_is_unknown_not_a_guess(self):
        assert lc.classify_failure("") == KIND_UNKNOWN
        assert lc.classify_failure("the moon is made of cheese") == KIND_UNKNOWN

    def test_classification_is_case_insensitive(self):
        assert lc.classify_failure("CUDA error: OUT OF MEMORY") == KIND_OOM


# =============================================================================================
# Port picking
# =============================================================================================
class TestPickPort:
    def test_prefers_the_default_when_free(self):
        calls = []

        def binder(host, port):
            calls.append((host, port))
            return port or 54321

        assert lc.pick_port(bind=binder) == lc.DEFAULT_PORT
        assert calls == [("127.0.0.1", lc.DEFAULT_PORT)]

    def test_falls_back_to_an_os_assigned_port_when_taken(self):
        def binder(host, port):
            if port == lc.DEFAULT_PORT:
                raise OSError("in use")
            assert port == 0, "the fallback must ask the OS to choose"
            return 54321

        assert lc.pick_port(bind=binder) == 54321

    def test_explicit_preference_is_honoured(self):
        assert lc.pick_port(9999, bind=lambda h, p: p or 1) == 9999

    def test_port_is_free_never_raises(self):
        assert lc.port_is_free(1, bind=lambda h, p: (_ for _ in ()).throw(OSError("denied"))) is False

    def test_no_port_available_at_all_is_a_fleet_error(self):
        def binder(host, port):
            raise OSError("network stack unavailable")

        with pytest.raises(FleetError):
            lc.pick_port(bind=binder)

    def test_real_loopback_bind_returns_a_usable_port(self):
        """The only syscall in this suite: a loopback bind. No network, no listener, no traffic."""
        port = lc.pick_port(0)
        assert 1 <= port <= 65535


# =============================================================================================
# Binary discovery
# =============================================================================================
class TestFindBinary:
    def test_env_override_wins_over_path(self, tmp_path):
        target = tmp_path / "llama-server"
        target.write_text("#!/bin/sh\n", encoding="utf-8")
        found, searched = lc.find_binary(
            env={lc.BINARY_ENV_VAR: str(target)},
            which=lambda name: "/usr/bin/llama-server",
            is_exe=lambda p: p == target,
        )
        assert found == str(target)
        assert any(lc.BINARY_ENV_VAR in s for s in searched)

    def test_env_override_may_be_a_directory(self, tmp_path):
        (tmp_path / "llama-server").write_text("x", encoding="utf-8")
        found, _ = lc.find_binary(
            env={lc.BINARY_ENV_VAR: str(tmp_path)},
            which=lambda name: None,
            is_exe=lambda p: p.name == "llama-server" and p.parent == tmp_path,
        )
        assert found == str(tmp_path / "llama-server")

    def test_path_is_searched_newest_name_first(self):
        seen = []

        def which(name):
            seen.append(name)
            return "/usr/bin/server" if name == "server" else None

        found, _ = lc.find_binary(env={}, which=which, is_exe=lambda p: False)
        assert found == "/usr/bin/server"
        assert seen[0] == "llama-server", "the modern name must be tried first"

    def test_missing_binary_reports_where_it_looked(self):
        found, searched = lc.find_binary(env={}, which=lambda n: None, is_exe=lambda p: False)
        assert found is None
        assert searched, "a not-found result must be able to tell the user where we looked"


# =============================================================================================
# Registry and stubs
# =============================================================================================
class TestRegistry:
    def test_llamacpp_and_the_four_stubs_are_registered(self):
        names = rb.available_adapters()
        assert "llama.cpp" in names
        for stub in ("mlx", "ollama", "vllm", "exllama"):
            assert stub in names

    def test_aliases_resolve(self):
        for alias in ("llamacpp", "llama_cpp", "llama-cpp", "LlamaCpp", "gguf"):
            assert isinstance(rb.get_adapter(alias), lc.LlamaCppAdapter)

    def test_unknown_runtime_raises_and_names_the_known_ones(self):
        with pytest.raises(FleetError) as exc:
            rb.get_adapter("tensorrt-llm")
        assert "llama.cpp" in str(exc.value)

    def test_stubs_are_honest_and_inert(self):
        for name in ("mlx", "ollama", "vllm", "exllama"):
            adapter = rb.get_adapter(name)
            profile = adapter.detect()
            assert profile.available is False
            assert profile.notes == "not implemented yet"
            ok, reason = adapter.supports(ModelProfile(), InferenceConfig())
            assert ok is False and reason
            with pytest.raises(LaunchError) as exc:
                adapter.launch(InferenceConfig(model_path="/m/x.gguf"))
            assert exc.value.kind == KIND_NOT_IMPLEMENTED
            # stop() is the one method that must always be safe.
            adapter.stop(RuntimeHandle())
            assert adapter.health(RuntimeHandle()) is False
            assert adapter.metrics(RuntimeHandle()) == {}

    def test_detect_all_survives_a_broken_adapter(self):
        class Broken(rb._StubAdapter):
            name = "broken-test-adapter"

            def detect(self):
                raise RuntimeError("driver on fire")

        rb.register_adapter(Broken)
        try:
            profiles = {p.name: p for p in rb.detect_all()}
            assert profiles["broken-test-adapter"].available is False
            assert "driver on fire" in profiles["broken-test-adapter"].notes
            assert "llama.cpp" in profiles
        finally:
            rb.REGISTRY.pop("broken-test-adapter", None)

    def test_register_requires_a_name(self):
        class Nameless(rb._StubAdapter):
            name = ""

        with pytest.raises(FleetError):
            rb.register_adapter(Nameless)


class TestFleetHome:
    def test_forgeloop_home_is_honoured(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
        assert rb.fleet_home() == tmp_path / "fleet"
        assert rb.fleet_cache_dir("logs").is_dir()

    def test_default_lands_in_the_packages_own_cache_root(self, monkeypatch):
        """No FORGELOOP_HOME: the layout owned by forgeloop.fleet.cache decides, and launch logs
        must land beside the rest of the fleet's state rather than in a second location."""
        monkeypatch.delenv("FORGELOOP_HOME", raising=False)
        from forgeloop.fleet.cache import cache_root

        assert rb.fleet_home() == cache_root()
        assert rb.fleet_home().name == "fleet"


# =============================================================================================
# Detection with an injected runner
# =============================================================================================
def _runner_for(help_text: str, version_text: str = VERSION_MODERN, *, fail: bool = False):
    def runner(argv, timeout_s):
        if fail:
            return lc.CommandResult(argv=list(argv), error="not executable")
        if "--version" in argv:
            return lc.CommandResult(argv=list(argv), returncode=0, stderr=version_text)
        return lc.CommandResult(argv=list(argv), returncode=0, stdout=help_text)

    return runner


class TestDetect:
    def test_reports_version_backends_and_detected_features(self):
        adapter = lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="/opt/llama-server")
        profile = adapter.detect()
        assert profile.available is True
        assert profile.version == "6412 (a1b2c3d4)"
        assert profile.binary == "/opt/llama-server"
        assert "cuda" in profile.backends
        assert profile.supports("flash_attn") and profile.supports("kv_quant")

    def test_old_build_reports_fewer_features_not_an_error(self):
        adapter = lc.LlamaCppAdapter(runner=_runner_for(HELP_2024), binary="/opt/server")
        profile = adapter.detect()
        assert profile.available is True
        assert not profile.supports("flash_attn")
        assert profile.supports("tensor_split")

    def test_unprobeable_binary_is_unavailable_with_the_loader_error(self):
        adapter = lc.LlamaCppAdapter(runner=_runner_for("", fail=True), binary="/opt/broken")
        profile = adapter.detect()
        assert profile.available is False
        assert "not executable" in profile.notes

    def test_detection_is_memoized(self):
        calls = []
        base = _runner_for(HELP_MODERN)

        def counting(argv, timeout_s):
            calls.append(list(argv))
            return base(argv, timeout_s)

        adapter = lc.LlamaCppAdapter(runner=counting, binary="/opt/llama-server")
        adapter.detect()
        adapter.detect()
        adapter.capabilities()
        assert len(calls) == 2, "one --version and one --help, no matter how often we ask"


# =============================================================================================
# Device enumeration — the three states, and why two of them are not the same
# =============================================================================================
#: What a working CUDA build prints. The chatter above the header is real: llama.cpp's CUDA backend
#: announces its own initialisation before anything enumerates.
DEVICES_CUDA = (
    "ggml_cuda_init: GGML_CUDA_FORCE_MMQ:    no\n"
    "ggml_cuda_init: found 1 CUDA devices:\n"
    "  Device 0: NVIDIA GeForce RTX 2060, compute capability 7.5, VMM: yes\n"
    "Available devices:\n"
    "  CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)\n"
)

#: What the SAME build prints when its CUDA runtime DLLs are not beside it. Nothing errors. This is
#: the exact output taken from the broken install this parser was written for.
DEVICES_NONE_TEXT = "Available devices:\n  (none)\n"

#: What a build too old for the flag prints: a usage error, then its whole help text — which
#: contains the phrase "available devices" mid-sentence, and must not be mistaken for a header.
DEVICES_UNSUPPORTED = (
    "error: invalid argument: --list-devices\n"
    "usage: llama-server [options]\n"
    "  -dev,  --device <dev1,dev2,..>   comma-separated list of devices to use for offloading\n"
    "         --list-devices            print list of available devices and exit\n"
)


class TestParseDeviceList:
    """The one probe whose NEGATIVE answer is trustworthy — provided the parser can tell a negative
    from a non-answer. Collapsing those two either fails every pre-flag build or passes the broken
    CUDA install that motivated all of this."""

    def test_a_listed_device_is_parsed_with_its_id_and_name(self):
        probe = lc.parse_device_list(DEVICES_CUDA)
        assert probe.state == lc.DEVICES_LISTED
        assert probe.known is True and probe.definitive_none is False
        assert [d.id for d in probe.devices] == ["CUDA0"]
        assert probe.devices[0].name.startswith("NVIDIA GeForce RTX 2060")
        assert probe.accelerators == probe.devices
        assert "RTX 2060" in probe.describe()

    def test_the_header_with_nothing_under_it_is_a_DEFINITIVE_no(self):
        """`Available devices:` + `(none)` is the build telling us it can see nothing. It ran, it
        reached enumeration, and the answer was zero — that is proof, not silence."""
        probe = lc.parse_device_list(DEVICES_NONE_TEXT)
        assert probe.state == lc.DEVICES_NONE
        assert probe.definitive_none is True and probe.known is True
        assert probe.devices == ()

    def test_a_header_followed_immediately_by_a_blank_line_is_also_a_definitive_no(self):
        assert lc.parse_device_list("Available devices:\n\nbye\n").state == lc.DEVICES_NONE

    def test_an_unsupported_flag_is_UNKNOWN_and_never_a_no(self):
        """Failing an old-but-working build here would be a regression dressed as a safety check."""
        probe = lc.parse_device_list(DEVICES_UNSUPPORTED)
        assert probe.state == lc.DEVICES_UNKNOWN
        assert probe.definitive_none is False and probe.known is False

    def test_help_text_alone_does_not_look_like_a_device_section(self):
        """`print list of available devices and exit` contains the words but is not a header. An
        unanchored search would read a build's own help as 'zero devices'."""
        assert lc.parse_device_list(
            "  --list-devices   print list of available devices and exit\n"
        ).state == lc.DEVICES_UNKNOWN

    def test_no_output_at_all_is_unknown(self):
        assert lc.parse_device_list("").state == lc.DEVICES_UNKNOWN
        assert lc.parse_device_list("   \n").state == lc.DEVICES_UNKNOWN

    def test_the_cpu_backend_is_listed_but_is_not_an_accelerator(self):
        """Newer builds register the CPU as a device. A GPU build that lists only that has still
        found no GPU, so the verdict is taken from `accelerators`, not from the raw count."""
        probe = lc.parse_device_list("Available devices:\n  CPU: 13th Gen Intel Core i7\n")
        assert probe.state == lc.DEVICES_LISTED
        assert len(probe.devices) == 1
        assert probe.accelerators == ()

    @pytest.mark.parametrize("dev_id", ["CUDA0", "Vulkan0", "Metal0", "SYCL0", "ROCm1"])
    def test_every_accelerator_id_family_counts_as_one(self, dev_id):
        probe = lc.parse_device_list(f"Available devices:\n  {dev_id}: A Card (1 MiB, 1 MiB free)\n")
        assert [d.id for d in probe.accelerators] == [dev_id]

    def test_the_section_stops_at_the_first_unindented_line(self):
        probe = lc.parse_device_list(
            "Available devices:\n  CUDA0: A Card\nsomething else entirely: not a device\n")
        assert [d.id for d in probe.devices] == ["CUDA0"]

    def test_the_raw_text_is_carried_so_an_error_can_quote_it(self):
        assert lc.parse_device_list(DEVICES_NONE_TEXT).raw == DEVICES_NONE_TEXT

    def test_it_is_pure(self):
        first = lc.parse_device_list(DEVICES_CUDA)
        assert lc.parse_device_list(DEVICES_CUDA) == first


class TestProbeDevices:
    def _adapter(self, devices_text, *, error=None):
        def runner(argv, timeout_s):
            if lc.DEVICE_LIST_FLAG in argv:
                if error is not None:
                    return lc.CommandResult(argv=list(argv), error=error)
                return lc.CommandResult(argv=list(argv), returncode=0, stdout=devices_text)
            return _runner_for(HELP_MODERN)(argv, timeout_s)

        return lc.LlamaCppAdapter(runner=runner, binary="/opt/llama-server")

    def test_it_runs_the_flag_and_parses_the_answer(self):
        assert self._adapter(DEVICES_CUDA).probe_devices().state == lc.DEVICES_LISTED

    def test_a_binary_that_will_not_run_is_unknown_not_a_denial(self):
        probe = self._adapter("", error="not executable").probe_devices()
        assert probe.state == lc.DEVICES_UNKNOWN
        assert "not executable" in probe.raw, "the loader's own words must survive into the error"

    def test_it_is_memoized_and_a_detect_refresh_clears_it(self):
        """The device list is a fact about the MACHINE, and repairing an install changes it. A
        cached 'none' that survived the repair would report the bug as unfixed."""
        calls = []
        base = self._adapter(DEVICES_CUDA)
        inner = base._runner

        def counting(argv, timeout_s):
            calls.append(list(argv))
            return inner(argv, timeout_s)

        base._runner = counting
        base.probe_devices()
        base.probe_devices()
        assert sum(1 for c in calls if lc.DEVICE_LIST_FLAG in c) == 1
        base.detect(refresh=True)
        base.probe_devices()
        assert sum(1 for c in calls if lc.DEVICE_LIST_FLAG in c) == 2


class TestGpuOffloadIsGatedOnTheDeviceListNotTheBanner:
    """`parse_backends` reads a banner that many builds do not populate. llama.cpp b10588 prints
    `version: 0.2.0-dev (build 10588, commit 70adb1b4c)` and nothing else — so `backends` comes back
    as `["cpu"]`, which is truthy, and a working CUDA build had every GPU candidate rejected with
    "no GPU backend compiled in". The module has always documented an empty backend list as "we
    could not tell"; this is the caller that was reading it as a denial."""

    TERSE_BANNER = ("version: 0.2.0-dev (build 10588, commit 70adb1b4c)\n"
                    "built with Clang 20.1.8 for Windows x86_64\n")

    def _adapter(self, devices_text):
        def runner(argv, timeout_s):
            if lc.DEVICE_LIST_FLAG in argv:
                return lc.CommandResult(argv=list(argv), returncode=0, stdout=devices_text)
            if "--version" in argv:
                return lc.CommandResult(argv=list(argv), returncode=0, stderr=self.TERSE_BANNER)
            return lc.CommandResult(argv=list(argv), returncode=0, stdout=HELP_MODERN)

        adapter = lc.LlamaCppAdapter(runner=runner, binary="/opt/llama-server")
        adapter.detect()
        return adapter

    def _gpu_config(self):
        return _tuned_config(gpu_layers=33)

    def test_a_terse_banner_plus_a_real_device_allows_gpu_offload(self):
        adapter = self._adapter(
            "Available devices:\n  CUDA0: NVIDIA GeForce RTX 2060 (6143 MiB, 5105 MiB free)\n")
        assert adapter.detect().backends == ["cpu"], "the banner really does say nothing"
        ok, note = adapter.supports(ModelProfile(architecture="llama"), self._gpu_config())
        assert ok is True
        assert "RTX 2060" in note, "and it says why it overrode the banner"

    def test_a_terse_banner_plus_no_devices_still_refuses(self):
        adapter = self._adapter("Available devices:\n  (none)\n")
        ok, reason = adapter.supports(ModelProfile(architecture="llama"), self._gpu_config())
        assert ok is False
        assert "enumerates no GPU devices" in reason
        assert "cudart-*" in reason, "name the fix, not just the symptom"

    def test_a_build_that_cannot_be_asked_keeps_the_old_conservative_refusal(self):
        """Unknown is not a licence to assume a GPU. With neither a banner nor a device list, the
        conservative answer is the one that produces a command which works."""
        adapter = self._adapter("error: invalid argument: --list-devices\n")
        ok, reason = adapter.supports(ModelProfile(architecture="llama"), self._gpu_config())
        assert ok is False
        assert "no GPU backend compiled in" in reason

    def test_a_cpu_only_config_never_pays_for_the_probe(self):
        calls = []

        def runner(argv, timeout_s):
            calls.append(list(argv))
            if "--version" in argv:
                return lc.CommandResult(argv=list(argv), returncode=0, stderr=self.TERSE_BANNER)
            return lc.CommandResult(argv=list(argv), returncode=0, stdout=HELP_MODERN)

        adapter = lc.LlamaCppAdapter(runner=runner, binary="/opt/llama-server")
        adapter.detect()
        calls.clear()
        adapter.supports(ModelProfile(architecture="llama"), _tuned_config(gpu_layers=0))
        assert not any(lc.DEVICE_LIST_FLAG in c for c in calls)


class TestSupports:
    def _adapter(self, help_text=HELP_MODERN):
        return lc.LlamaCppAdapter(runner=_runner_for(help_text), binary="/opt/llama-server")

    def test_non_gguf_is_rejected(self):
        ok, reason = self._adapter().supports(
            ModelProfile(architecture="qwen3"), _tuned_config(model_path="/m/model.safetensors"))
        assert ok is False and "GGUF" in reason

    def test_kv_quant_on_an_old_build_is_rejected_because_the_estimate_would_be_wrong(self):
        ok, reason = self._adapter(HELP_2024).supports(
            ModelProfile(architecture="llama"), _tuned_config(flash_attn=False))
        assert ok is False and "KV cache" in reason

    def test_a_supported_config_passes_with_no_caveat(self):
        ok, reason = self._adapter().supports(
            ModelProfile(architecture="qwen3", context_native=262144), _tuned_config())
        assert ok is True and reason == ""

    def test_context_beyond_the_trained_window_is_a_caveat_not_a_rejection(self):
        ok, reason = self._adapter().supports(
            ModelProfile(architecture="llama", context_native=4096), _tuned_config(context=32768))
        assert ok is True
        assert "RoPE" in reason


# =============================================================================================
# Launch / stop / health / metrics with fakes
# =============================================================================================
class FakePopen:
    """Enough of Popen for the adapter: a scripted poll sequence and recorded lifecycle calls."""

    def __init__(self, poll_sequence=(None,), pid=4242):
        self._poll = list(poll_sequence)
        self.pid = pid
        self.calls = []
        self._returncode = None

    def poll(self):
        value = self._poll[0] if len(self._poll) == 1 else self._poll.pop(0)
        if value is not None:
            self._returncode = value
        return value

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        if self._returncode is None:
            raise TimeoutError("still running")
        return self._returncode

    def terminate(self):
        self.calls.append(("terminate", None))
        self._returncode = -15
        self._poll = [-15]

    def kill(self):
        self.calls.append(("kill", None))
        self._returncode = -9
        self._poll = [-9]


def _model_file(tmp_path: Path) -> Path:
    path = tmp_path / "tiny-q4_k_m.gguf"
    path.write_bytes(b"GGUF\x00\x00\x00\x00")
    return path


class TestLaunch:
    def _adapter(self, fetch, help_text=HELP_MODERN):
        return lc.LlamaCppAdapter(runner=_runner_for(help_text), fetch=fetch,
                                  binary="/opt/llama-server")

    def test_ready_when_health_answers(self, tmp_path):
        seen = []

        def fetch(url, timeout):
            seen.append(url)
            if len(seen) < 3:
                raise OSError("connection refused")
            return 200, '{"status": "ok"}'

        adapter = self._adapter(fetch)
        cfg = _tuned_config(model_path=str(_model_file(tmp_path)))
        handle = adapter.launch(
            cfg, spawn=lambda argv, log: FakePopen(), sleep=lambda s: None,
            clock=iter_clock([0.0, 0.1, 0.2, 0.3, 0.4]), log_dir=tmp_path, timeout_s=10.0,
        )
        assert handle.pid == 4242
        assert handle.base_url == "http://127.0.0.1:11455"
        assert handle.openai_base_url == "http://127.0.0.1:11455/v1"
        assert handle.ready_at is not None and handle.load_time_s is not None
        assert handle.log_path.exists()
        assert seen[-1].endswith("/health")
        assert "--flash-attn" in handle.command

    def test_falls_back_to_v1_models_on_a_build_without_health(self, tmp_path):
        def fetch(url, timeout):
            return (404, "") if url.endswith("/health") else (200, '{"data": []}')

        adapter = self._adapter(fetch)
        handle = adapter.launch(
            _tuned_config(model_path=str(_model_file(tmp_path))),
            spawn=lambda argv, log: FakePopen(), sleep=lambda s: None,
            clock=iter_clock([0.0, 0.1]), log_dir=tmp_path,
        )
        assert handle.ready_at is not None

    def test_crash_surfaces_the_log_tail_and_a_classified_kind(self, tmp_path):
        def spawn(argv, log):
            log.write(
                b"llama_model_loader: loaded meta data\n"
                b"ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory\n"
                b"llama_load_model_from_file: failed to load model\n"
            )
            return FakePopen(poll_sequence=[1])

        adapter = self._adapter(lambda url, t: (_ for _ in ()).throw(OSError("refused")))
        with pytest.raises(LaunchError) as exc:
            adapter.launch(_tuned_config(model_path=str(_model_file(tmp_path))),
                           spawn=spawn, sleep=lambda s: None, clock=iter_clock([0.0, 0.1]),
                           log_dir=tmp_path)
        err = exc.value
        assert err.kind == KIND_OOM
        assert err.returncode == 1
        assert any("out of memory" in line for line in err.log_tail)
        assert "cudaMalloc" in str(err), "the user must see the actual error, not just a code"
        assert err.command and err.command[0] == "/opt/llama-server"

    def test_unclassifiable_crash_is_reported_as_crashed_with_the_log(self, tmp_path):
        def spawn(argv, log):
            log.write(b"something went sideways\n")
            return FakePopen(poll_sequence=[3])

        adapter = self._adapter(lambda url, t: (_ for _ in ()).throw(OSError("refused")))
        with pytest.raises(LaunchError) as exc:
            adapter.launch(_tuned_config(model_path=str(_model_file(tmp_path))),
                           spawn=spawn, sleep=lambda s: None, clock=iter_clock([0.0, 0.1]),
                           log_dir=tmp_path)
        assert exc.value.kind == KIND_CRASHED
        assert any("sideways" in line for line in exc.value.log_tail)

    def test_readiness_timeout_stops_the_process_and_reports_timeout(self, tmp_path):
        proc = FakePopen()

        adapter = self._adapter(lambda url, t: (_ for _ in ()).throw(OSError("refused")))
        with pytest.raises(LaunchError) as exc:
            adapter.launch(_tuned_config(model_path=str(_model_file(tmp_path))),
                           spawn=lambda argv, log: proc, sleep=lambda s: None,
                           clock=iter_clock([0.0, 0.0, 99.0, 99.0]), timeout_s=1.0,
                           log_dir=tmp_path)
        assert exc.value.kind == KIND_TIMEOUT
        assert ("kill", None) in proc.calls or ("terminate", None) in proc.calls

    def test_missing_model_is_caught_before_spawning(self, tmp_path):
        adapter = self._adapter(lambda url, t: (200, "ok"))
        spawned = []
        with pytest.raises(LaunchError) as exc:
            adapter.launch(_tuned_config(model_path=str(tmp_path / "nope.gguf")),
                           spawn=lambda argv, log: spawned.append(argv), log_dir=tmp_path)
        assert exc.value.kind == KIND_MODEL_MISSING
        assert spawned == [], "we must not pay for a spawn to learn the file is missing"

    def test_missing_binary_is_a_binary_missing_error(self, tmp_path):
        adapter = lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN, fail=True))
        adapter._profile_cache = None
        adapter._binary_override = None
        import forgeloop.fleet.runtimes.llamacpp as mod

        original = mod.find_binary
        mod.find_binary = lambda **kw: (None, ["nowhere"])
        try:
            with pytest.raises(LaunchError) as exc:
                adapter.launch(_tuned_config(model_path=str(_model_file(tmp_path))),
                               log_dir=tmp_path)
            assert exc.value.kind == KIND_BINARY_MISSING
        finally:
            mod.find_binary = original

    def test_port_zero_is_replaced_by_a_picked_port(self, tmp_path):
        adapter = self._adapter(lambda url, t: (200, '{"status":"ok"}'))
        handle = adapter.launch(_tuned_config(model_path=str(_model_file(tmp_path)), port=0),
                                spawn=lambda argv, log: FakePopen(), sleep=lambda s: None,
                                clock=iter_clock([0.0, 0.1]), log_dir=tmp_path)
        assert handle.config.port > 0
        assert str(handle.config.port) in handle.base_url


class TestStop:
    def test_escalates_signal_then_terminate_then_kill(self):
        proc = FakePopen()
        handle = RuntimeHandle(pid=proc.pid, popen=proc)
        signalled = []
        lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x").stop(
            handle, grace_s=0.01, signaller=lambda h: signalled.append(h.pid))
        assert signalled == [proc.pid]
        assert ("terminate", None) in proc.calls

    def test_is_a_no_op_on_a_dead_process(self):
        proc = FakePopen(poll_sequence=[0])
        lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x").stop(
            RuntimeHandle(pid=proc.pid, popen=proc))
        assert proc.calls == []

    def test_never_raises_even_when_everything_fails(self):
        class Hostile:
            pid = 7

            def poll(self):
                return None

            def wait(self, timeout=None):
                raise RuntimeError("no")

            def terminate(self):
                raise RuntimeError("no")

            def kill(self):
                raise RuntimeError("no")

        lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x").stop(
            RuntimeHandle(pid=7, popen=Hostile()), grace_s=0.01,
            signaller=lambda h: (_ for _ in ()).throw(OSError("denied")))

    def test_handle_with_no_process_is_safe(self):
        lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x").stop(RuntimeHandle())


class TestHealthAndMetrics:
    def test_health_is_a_bool_even_when_the_socket_explodes(self):
        adapter = lc.LlamaCppAdapter(
            runner=_runner_for(HELP_MODERN), binary="x",
            fetch=lambda url, t: (_ for _ in ()).throw(OSError("refused")))
        assert adapter.health(RuntimeHandle(base_url="http://127.0.0.1:1")) is False
        assert adapter.health(RuntimeHandle()) is False

    def test_metrics_merges_process_facts_with_the_prometheus_endpoint(self):
        body = (
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n"
            "# TYPE llamacpp:prompt_tokens_total counter\n"
            "llamacpp:prompt_tokens_total 1024\n"
            "llamacpp:tokens_predicted_total 512\n"
            "llamacpp:kv_cache_usage_ratio 0.25\n"
            "llamacpp:broken_metric NaN\n"
            "llamacpp:labelled{slot=\"0\"} 3\n"
        )
        adapter = lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x",
                                     fetch=lambda url, t: (200, body))
        m = adapter.metrics(RuntimeHandle(pid=99, base_url="http://127.0.0.1:11455",
                                          started_at=1.0, ready_at=3.0))
        assert m["pid"] == 99
        assert m["prompt_tokens_total"] == 1024.0
        assert m["kv_cache_usage_ratio"] == 0.25
        assert m["load_time_s"] == 2.0
        assert "broken_metric" not in m, "a NaN must never enter a metrics dict"
        assert "labelled" not in m

    def test_metrics_degrades_to_process_facts_when_the_endpoint_is_absent(self):
        adapter = lc.LlamaCppAdapter(runner=_runner_for(HELP_MODERN), binary="x",
                                     fetch=lambda url, t: (404, ""))
        m = adapter.metrics(RuntimeHandle(pid=5, base_url="http://127.0.0.1:11455"))
        assert m["pid"] == 5
        assert not any(k.endswith("_total") for k in m), "no fabricated zeros"

    def test_prometheus_parser_is_pure_and_strips_the_namespace(self):
        assert lc.parse_prometheus("llamacpp:n_decode_total 7\n") == {"n_decode_total": 7.0}
        assert lc.parse_prometheus("") == {}


class TestLaunchError:
    def test_str_includes_the_log_tail_and_exit_code(self):
        err = LaunchError("it died", kind=KIND_OOM, log_tail=["cuda oom", "bye"], returncode=1)
        text = str(err)
        assert "it died" in text and "exit code 1" in text and "cuda oom" in text

    def test_unknown_kind_is_normalized(self):
        assert LaunchError("x", kind="banana").kind == KIND_UNKNOWN

    def test_is_a_fleet_error(self):
        assert isinstance(LaunchError("x"), FleetError)


def iter_clock(values):
    """A deterministic monotonic clock: yields ``values`` then repeats the last one forever."""
    state = {"i": 0}
    seq = list(values)

    def clock():
        i = min(state["i"], len(seq) - 1)
        state["i"] += 1
        return seq[i]

    return clock
