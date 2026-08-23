"""Batch-12: the fleet planning pipeline (forgeloop/fleet/plan.py).

**Zero network, zero GPU, zero model files.** The whole pipeline runs here — parse, resolve,
inspect, generate, estimate, gate, predict, rank — against an injected hub client backed by the
committed ``tests/fixtures/hub`` JSON, a GGUF header synthesized in memory by
``build_synthetic_gguf``, and the six ``tests/fixtures/hardware`` machines. An autouse fixture
severs ``urllib.request.urlopen`` outright, so a regression that reintroduces a real request fails
loudly here rather than silently making the suite depend on huggingface.co being up.

The properties under test are the pipeline's contract, not its internals:

* **Totality** — every (machine, model) pair yields either a configuration or a plain error WITH a
  next step. :func:`forgeloop.fleet.plan.plan` never raises, not even when the hub explodes.
* **Physics** — an 8 GB laptop GPU never gets a full-GPU 70B plan. This is the single failure the
  whole feasibility stage exists to prevent, so it is asserted directly rather than inferred.
* **Falsifiability** — rejected candidates survive into the plan carrying the reason they were
  rejected, because "why did you not pick the bigger one" must be answerable.
* **Two audiences** — ``summary()`` contains none of the fleet's vocabulary and ``advanced()``
  contains all of it.
* **Determinism** — two runs of the same inputs produce the same winner and the same order.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from forgeloop.fleet import plan as P
from forgeloop.fleet.gguf import GGUFValue, GGUFValueType as VT, build_synthetic_gguf
from forgeloop.fleet.hub import HubClient
from forgeloop.fleet.types import (
    ExecutionMode,
    HardwareProfile,
    Profile,
    RuntimeProfile,
    UserPreference,
)

FIXTURES = Path(__file__).parent / "fixtures"
HW_DIR = FIXTURES / "hardware"
HUB_DIR = FIXTURES / "hub"

MULTIQUANT = "bartowski/Qwen_Qwen3-8B-GGUF"
SHARDED_70B = "unsloth/Llama-3.3-70B-Instruct-GGUF"


# ---------------------------------------------------------------------------------------------
# Hermeticity
# ---------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real HTTP request is a test failure, not a slow test."""
    import urllib.request

    def forbidden(*args, **kwargs):  # pragma: no cover - reaching it IS the failure
        raise AssertionError("test_fleet_plan attempted a real network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """The developer's own cache, token and offline flags must not change what these tests assert."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path / "forgeloop-home"))
    # Every real HF token spelling, from the one module that owns the list — a hard-coded pair
    # here once misspelled the legacy name and left the real one set.
    from forgeloop.fleet.security import HF_TOKEN_VARS

    for var in ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE", "HF_ENDPOINT", "HF_HOME",
                "FORGELOOP_LLAMA_SERVER") + tuple(HF_TOKEN_VARS):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------------------------
# Machines
# ---------------------------------------------------------------------------------------------
def machines() -> dict:
    return {
        p.stem: HardwareProfile.from_json(p.read_text(encoding="utf-8"))
        for p in sorted(HW_DIR.glob("*.json"))
    }


MACHINES = machines()
LAPTOP_8GB = "rtx2080-mobile-8gb-16gb"
RTX4090 = "rtx4090-24gb-64gb"
CPU_ONLY = "cpu-only-256gb"


def runtime(**overrides) -> RuntimeProfile:
    """A capable llama.cpp build. Overridden per test to drop a capability."""
    base = dict(
        name="llama.cpp", version="b4500", available=True, backends=["cuda", "cpu"],
        features={"flash_attn", "kv_quant", "gpu_offload", "tensor_split", "moe_offload",
                  "split_mode", "draft_model"},
    )
    base.update(overrides)
    return RuntimeProfile(**base)


# ---------------------------------------------------------------------------------------------
# A synthetic GGUF header per quantization, and a hub that serves the committed fixtures
# ---------------------------------------------------------------------------------------------
#: ggml tensor type per repo quant tag. The header must agree with the filename, because the
#: planner reads the format off BOTH and a fixture where they disagree would hide a real bug.
_GGML_FOR = {
    "q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k_m": "Q5_K", "q4_k_m": "Q4_K",
    "iq4_xs": "IQ4_XS", "q2_k": "Q2_K", "q3_k_m": "Q3_K",
}


def _arch_kv(arch: str, layers: int, embd: int, heads: int, kv_heads: int, ffn: int,
             context: int, vocab: int) -> dict:
    return {
        "general.architecture": arch,
        "general.name": f"synthetic-{arch}",
        "general.file_type": GGUFValue(VT.UINT32, 15),
        f"{arch}.block_count": layers,
        f"{arch}.embedding_length": embd,
        f"{arch}.attention.head_count": heads,
        f"{arch}.attention.head_count_kv": kv_heads,
        f"{arch}.context_length": context,
        f"{arch}.rope.dimension_count": embd // heads,
        f"{arch}.feed_forward_length": ffn,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(vocab)],
    }


def _tensors(layers: int, embd: int, heads: int, kv_heads: int, ffn: int, vocab: int,
             ggml: str) -> list:
    head_dim = embd // heads
    kv = kv_heads * head_dim
    out = [("token_embd.weight", (embd, vocab), ggml), ("output.weight", (embd, vocab), ggml)]
    for i in range(layers):
        out += [
            (f"blk.{i}.attn_q.weight", (embd, embd), ggml),
            (f"blk.{i}.attn_k.weight", (embd, kv), ggml),
            (f"blk.{i}.attn_v.weight", (embd, kv), ggml),
            (f"blk.{i}.attn_output.weight", (embd, embd), ggml),
            (f"blk.{i}.ffn_gate.weight", (embd, ffn), ggml),
            (f"blk.{i}.ffn_up.weight", (embd, ffn), ggml),
            (f"blk.{i}.ffn_down.weight", (ffn, embd), ggml),
            (f"blk.{i}.attn_norm.weight", (embd,), "F32"),
        ]
    return out


#: (arch, layers, n_embd, heads, kv_heads, ffn, context, vocab) — proportioned so the synthesized
#: tensor table really does sum to ~8B and ~70B parameters. The vocabulary is truncated to keep the
#: header small; it changes the embedding row count in the tensor dims, which is what the parameter
#: count uses, not the token list length.
SHAPE_8B = ("qwen3", 36, 4096, 32, 8, 12288, 32768, 151936)
SHAPE_70B = ("llama", 80, 8192, 64, 8, 28672, 131072, 128256)

_BLOB_CACHE: dict = {}


def blob_for(shape, quant: str) -> bytes:
    """A byte-exact synthetic GGUF header for ``shape`` at ``quant``. Memoized: 640 tensors is not
    free to encode, and every test in this file wants the same handful."""
    key = (shape, quant)
    if key not in _BLOB_CACHE:
        arch, layers, embd, heads, kv_heads, ffn, context, vocab = shape
        ggml = _GGML_FOR.get(quant, "Q4_K")
        kv = _arch_kv(arch, layers, embd, heads, kv_heads, ffn, context, min(vocab, 512))
        _BLOB_CACHE[key] = build_synthetic_gguf(
            kv, _tensors(layers, embd, heads, kv_heads, ffn, vocab, ggml)
        )
    return _BLOB_CACHE[key]


_QUANT_IN_URL = re.compile(r"-(Q\d_K_[MS]|Q\d_K|Q\d_\d|IQ\d_[A-Z]+)(?:-\d+-of-\d+)?\.gguf", re.I)


def range_fetcher(shape):
    """A ``fetch_range(url, start, length)`` serving the header whose quant the URL names."""

    def fetch_range(url: str, start: int, length: int) -> bytes:
        match = _QUANT_IN_URL.search(url)
        quant = (match.group(1) if match else "q4_k_m").lower().replace("-", "_")
        blob = blob_for(shape, quant)
        return blob[start:start + length]

    return fetch_range


class FixtureFetch:
    """A ``fetch(url, headers) -> (status, body)`` routed on URL substrings, recording every call.

    Anything unrouted gets a Hub-shaped 404, so a test that forgets a route fails the way a typo'd
    repo id would rather than with a KeyError."""

    def __init__(self, *routes, default=(404, b'{"error":"Repository not found"}')):
        self.routes = list(routes)
        self.default = default
        self.urls = []

    def __call__(self, url, headers):
        self.urls.append(url)
        for needle, status, body in self.routes:
            if needle in url:
                return status, body
        return self.default


def fixture(name: str) -> bytes:
    return (HUB_DIR / name).read_bytes()


def hub_8b() -> HubClient:
    """The multi-quant 8B repo, served through the tree endpoint (the primary path)."""
    fetch = FixtureFetch(
        ("/tree/", 200, fixture("tree_multiquant.json")),
        (f"/api/models/{MULTIQUANT}", 200, fixture("model_info_multiquant.json")),
    )
    return HubClient(fetch=fetch, retries=1, retry_base_delay=0.0)


def hub_70b() -> HubClient:
    """The sharded 70B repo, served through the siblings fallback (tree 404s, as old mirrors do)."""
    fetch = FixtureFetch(
        ("/tree/", 404, b'{"error":"not found"}'),
        (f"/api/models/{SHARDED_70B}", 200, fixture("model_info_sharded_70b.json")),
    )
    return HubClient(fetch=fetch, retries=1, retry_base_delay=0.0)


def plan_8b(hw: HardwareProfile, **kwargs):
    kwargs.setdefault("runtime", runtime())
    return P.plan(MULTIQUANT, hardware=hw, hub=hub_8b(), fetch_range=range_fetcher(SHAPE_8B),
                  **kwargs)


def plan_70b(hw: HardwareProfile, **kwargs):
    kwargs.setdefault("runtime", runtime())
    return P.plan(SHARDED_70B, hardware=hw, hub=hub_70b(), fetch_range=range_fetcher(SHAPE_70B),
                  **kwargs)


# ---------------------------------------------------------------------------------------------
# The fixture corpus itself
# ---------------------------------------------------------------------------------------------
def test_hardware_corpus_is_present_and_loads():
    """Six machines, all parseable. Everything below is parametrized over them."""
    assert len(MACHINES) >= 6
    assert LAPTOP_8GB in MACHINES and RTX4090 in MACHINES and CPU_ONLY in MACHINES


def test_synthetic_headers_have_the_parameter_counts_they_claim():
    """A fixture that is secretly a 1B model would make every feasibility assertion vacuous."""
    from forgeloop.fleet.gguf import read_header_from_bytes
    from forgeloop.fleet.inspect import profile_from_gguf

    eight = profile_from_gguf(read_header_from_bytes(blob_for(SHAPE_8B, "q4_k_m")))
    seventy = profile_from_gguf(read_header_from_bytes(blob_for(SHAPE_70B, "q4_k_m")))
    assert 7e9 < eight.params_total < 9.5e9, eight.params_total
    assert 65e9 < seventy.params_total < 75e9, seventy.params_total
    assert eight.n_layers == 36 and seventy.n_layers == 80


# ---------------------------------------------------------------------------------------------
# Totality: a configuration, or a clear error — on every machine, for both models
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(MACHINES))
@pytest.mark.parametrize("size", ["8b", "70b"])
def test_plan_always_produces_a_config_or_an_explained_failure(name, size):
    hw = MACHINES[name]
    p = plan_8b(hw) if size == "8b" else plan_70b(hw)

    assert isinstance(p, P.Plan)
    if p.ok:
        cfg = p.config
        assert cfg is not None and cfg.model_path
        assert cfg.context >= 512
        assert p.chosen.feasibility.feasible
        assert p.error == "" and p.stage == "done"
    else:
        # A failure must be actionable: what went wrong AND what to do about it.
        assert p.error, f"{name}/{size}: failed with no error text"
        assert p.next_step, f"{name}/{size}: failed with no next step"
        assert p.stage != "done"
    # Context survives either way — a failed plan still knows what it was planning for.
    assert p.hardware is hw
    assert p.summary()
    assert p.advanced()


@pytest.mark.parametrize("name", sorted(MACHINES))
def test_a_feasible_plan_never_exceeds_the_machine(name):
    """The winner's estimate must fit the pools it claims. The gate, asserted from outside."""
    p = plan_8b(MACHINES[name])
    if not p.ok:
        pytest.skip("no feasible plan on this machine; covered by the totality test")
    est = p.estimate
    assert est.vram_bytes <= MACHINES[name].total_vram_bytes
    assert est.ram_bytes <= MACHINES[name].memory.total_bytes
    assert p.chosen.feasibility.margin_bytes >= 0


# ---------------------------------------------------------------------------------------------
# The headline physical invariant
# ---------------------------------------------------------------------------------------------
def test_an_8gb_laptop_gpu_never_gets_a_full_gpu_70b_plan():
    """The failure the whole feasibility stage exists to prevent, asserted directly.

    A 70B at Q4_K_M is ~42 GB of weights. On a 8 GB / 16 GB laptop nothing about that fits on the
    card, and the only acceptable outcomes are (a) a plain refusal with a next step, or (b) a plan
    that runs somewhere other than entirely-on-the-GPU. A FULL_GPU plan here would load for two
    minutes and then die in the CUDA allocator."""
    hw = MACHINES[LAPTOP_8GB]
    assert hw.total_vram_bytes < 9 * 1024 ** 3
    p = plan_70b(hw)

    if p.ok:
        assert p.config.mode != ExecutionMode.FULL_GPU
        assert p.config.gpu_layers < (p.config.layers_total or 80)
        assert p.estimate.vram_bytes < hw.total_vram_bytes
    else:
        assert p.error and p.next_step
        assert "recommend" in p.next_step or "smaller" in p.next_step


def test_an_8gb_laptop_gpu_can_still_run_the_8b():
    """The mirror of the test above: the gate must not be so conservative it refuses everything."""
    p = plan_8b(MACHINES[LAPTOP_8GB])
    assert p.ok, p.error
    assert p.estimate.vram_bytes <= MACHINES[LAPTOP_8GB].total_vram_bytes


def test_a_machine_with_no_gpu_plans_on_the_cpu():
    p = plan_8b(MACHINES[CPU_ONLY])
    assert p.ok, p.error
    assert p.config.mode == ExecutionMode.CPU_RAM
    assert p.config.gpu_layers == 0
    assert p.estimate.vram_bytes == 0


def test_the_4090_puts_the_8b_entirely_on_the_card():
    """24 GB and an 8B model is the easy case; if this is not FULL_GPU something is badly off."""
    p = plan_8b(MACHINES[RTX4090])
    assert p.ok, p.error
    assert p.config.mode == ExecutionMode.FULL_GPU
    assert p.config.gpu_layers >= p.config.layers_total


# ---------------------------------------------------------------------------------------------
# Falsifiability: rejected candidates keep their reasons
# ---------------------------------------------------------------------------------------------
def test_rejected_candidates_carry_a_reason_and_a_signed_shortfall():
    """Every rejection must be explainable in bytes, not just in prose."""
    p = plan_8b(MACHINES[LAPTOP_8GB])
    assert p.rejected, "an 8 GB card should reject at least the larger formats of an 8B model"
    for cand in p.rejected:
        assert cand.feasibility.feasible is False
        assert cand.feasibility.reason, "a rejection with no reason is unfalsifiable"
        assert cand.reasons and cand.reasons[0]
        assert cand.feasibility.margin_bytes <= 0, "an infeasible margin must be a shortfall"


def test_rejected_candidates_are_ordered_closest_first():
    p = plan_8b(MACHINES[LAPTOP_8GB])
    shortfalls = [-int(c.feasibility.margin_bytes) for c in p.rejected]
    assert shortfalls == sorted(shortfalls), "the near misses are the informative ones"
    assert len(p.rejected) <= P.MAX_REJECTED


def test_a_machine_that_fits_nothing_names_the_shortfall_in_bytes():
    """The 70B on the laptop: the error must quantify the gap, not merely refuse."""
    p = plan_70b(MACHINES[LAPTOP_8GB])
    if p.ok:
        pytest.skip("this machine found a streaming plan; the refusal path is covered elsewhere")
    assert re.search(r"\d", p.error), f"error carries no number: {p.error!r}"
    assert p.next_step


# ---------------------------------------------------------------------------------------------
# Two audiences
# ---------------------------------------------------------------------------------------------
#: Vocabulary a first-time user has not got. ``summary()`` is contractually free of all of it.
JARGON = (
    "gguf", "vram", "kv cache", "kv-cache", "quantiz", "quantis", "gpu_layers", "gpu layers",
    "ubatch", "flash attn", "flash_attn", "flash attention", "bits per weight", "bits/weight",
    "mmap", "mlock", "tensor_split", "tensor split", "tok/s", "ttft", "prefill", "offload",
    "q4_k", "q5_k", "q6_k", "q8_0", "iq4", "execution mode", "full_gpu", "cpu_ram", "hybrid",
    "config key", "basis", "analytic",
)


def _jargon_in(text: str):
    low = text.lower()
    return [word for word in JARGON if word in low]


@pytest.mark.parametrize("name", sorted(MACHINES))
def test_summary_contains_no_jargon_on_any_machine(name):
    """The plain-language rendering is contractual, and it is easy to break by accident.

    A model NAME can smuggle jargon in (``bartowski/Qwen_Qwen3-8B-GGUF`` contains an acronym and
    the filenames contain a format tag), which is exactly why ``Plan.display_name`` strips both."""
    for p in (plan_8b(MACHINES[name]), plan_70b(MACHINES[name])):
        found = _jargon_in(p.summary())
        assert not found, f"{name}: summary() leaked {found}\n---\n{p.summary()}"


def test_summary_labels_every_predicted_number_as_an_estimate():
    p = plan_8b(MACHINES[RTX4090])
    text = p.summary()
    assert "estimated" in text.lower()
    assert "not yet measured" in text.lower()


def test_summary_is_readable_prose_not_a_field_dump():
    p = plan_8b(MACHINES[RTX4090])
    text = p.summary()
    assert "ForgeLoop will run" in text
    assert "graphics card" in text
    assert "=" not in text.replace("==", ""), "summary should not read like a config file"


def test_advanced_shows_every_knob_and_the_full_arithmetic():
    p = plan_8b(MACHINES[RTX4090])
    text = p.advanced()
    for knob in ("model_path", "context", "gpu_layers", "cache_type_k", "cache_type_v",
                 "batch / ubatch", "threads", "flash_attn", "mmap / mlock", "config key"):
        assert knob in text, f"advanced() is missing the {knob} knob"
    for term in ("weights", "KV cache", "compute buffer", "runtime overhead", "total",
                 "in VRAM", "in RAM"):
        assert term in text, f"advanced() is missing the {term} term"
    # The arithmetic must actually be the arithmetic.
    est = p.estimate
    assert est.total_bytes == est.vram_bytes + est.ram_bytes + est.disk_bytes


def test_advanced_uses_the_vocabulary_summary_avoids():
    """The two renderings are different documents, not one document at two lengths."""
    p = plan_8b(MACHINES[RTX4090])
    found = _jargon_in(p.advanced())
    assert len(found) >= 5, f"advanced() should speak the fleet's own language; found {found}"


def test_advanced_distinguishes_a_real_file_size_from_a_derived_one():
    p = plan_8b(MACHINES[RTX4090])
    text = p.advanced()
    assert ("real file size" in text) or ("DERIVED" in text)
    assert "ESTIMATED" in text, "the memory block must be labelled as an estimate"


def test_advanced_lists_the_rejected_candidates_with_their_reasons():
    p = plan_8b(MACHINES[LAPTOP_8GB])
    text = p.advanced()
    assert "rejected" in text.lower()
    assert p.rejected[0].feasibility.reason.split(",")[0][:20] in text


def test_advanced_names_the_provenance_of_the_model_profile():
    p = plan_8b(MACHINES[RTX4090])
    assert "model source" in p.advanced()
    assert p.model.source == "gguf"


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------
def test_two_runs_of_the_same_inputs_agree_exactly():
    hw = MACHINES[RTX4090]
    a, b = plan_8b(hw), plan_8b(hw)
    assert a.config.key() == b.config.key()
    assert [c.config.key() for c in a.alternatives] == [c.config.key() for c in b.alternatives]
    assert [c.config.key() for c in a.rejected] == [c.config.key() for c in b.rejected]
    assert a.summary() == b.summary()


def test_the_profile_changes_the_answer_but_not_the_determinism():
    hw = MACHINES[RTX4090]
    speed = plan_8b(hw, pref=UserPreference(profile=Profile.SPEED))
    quality = plan_8b(hw, pref=UserPreference(profile=Profile.QUALITY))
    assert speed.ok and quality.ok
    assert speed.config.key() == plan_8b(hw, pref=UserPreference(profile=Profile.SPEED)).config.key()
    # Not asserting WHICH differs — that is the ranker's contract, tested in test_fleet_rank.
    assert isinstance(quality.chosen.score, float)


# ---------------------------------------------------------------------------------------------
# Local references — the fully offline path
# ---------------------------------------------------------------------------------------------
def write_gguf(tmp_path: Path, name: str, shape=SHAPE_8B, quant="q4_k_m") -> Path:
    path = tmp_path / name
    path.write_bytes(blob_for(shape, quant))
    return path


def test_a_local_gguf_plans_with_no_hub_and_no_network(tmp_path):
    path = write_gguf(tmp_path, "Qwen3-8B-Q4_K_M.gguf")
    p = P.plan(str(path), hardware=MACHINES[RTX4090], runtime=runtime(), offline=True)
    assert p.ok, p.error
    assert p.config.model_path == str(path)
    assert p.ref.kind == "local_file"
    assert p.model.source == "gguf"
    assert p.download_bytes == 0
    assert "nothing to download" in p.summary()


def test_a_local_directory_plans_from_the_files_it_contains(tmp_path):
    write_gguf(tmp_path, "Qwen3-8B-Q4_K_M.gguf", quant="q4_k_m")
    write_gguf(tmp_path, "Qwen3-8B-Q8_0.gguf", quant="q8_0")
    p = P.plan(str(tmp_path), hardware=MACHINES[RTX4090], runtime=runtime(), offline=True)
    assert p.ok, p.error
    assert len(p.model_files) == 2
    assert Path(p.config.model_path).is_file()


def test_a_missing_local_file_is_a_plan_not_a_traceback(tmp_path):
    p = P.plan(str(tmp_path / "nope.gguf"), hardware=MACHINES[RTX4090], runtime=runtime(),
               offline=True)
    assert not p.ok
    assert p.stage == "resolve"
    assert "nope.gguf" in p.error
    assert p.next_step


def test_an_empty_directory_fails_with_a_readable_reason(tmp_path):
    (tmp_path / "empty").mkdir()
    p = P.plan(str(tmp_path / "empty"), hardware=MACHINES[RTX4090], runtime=runtime(), offline=True)
    assert not p.ok and "no .gguf" in p.error


# ---------------------------------------------------------------------------------------------
# Failure modes: the pipeline is total
# ---------------------------------------------------------------------------------------------
def test_an_unparseable_reference_becomes_a_plan():
    p = P.plan("!!! not a model !!!", hardware=MACHINES[RTX4090], runtime=runtime())
    assert not p.ok
    assert p.stage == "parse"
    assert p.next_step


def test_a_hub_that_raises_does_not_escape():
    """An unexpected exception anywhere in the pipeline is still a Plan. This is the safety net."""

    class Exploding:
        def get_quantizations(self, repo_id, revision="main"):
            raise RuntimeError("the hub caught fire")

        def resolve_url(self, repo_id, filename, revision="main"):
            raise RuntimeError("also on fire")

    p = P.plan(MULTIQUANT, hardware=MACHINES[RTX4090], hub=Exploding(), runtime=runtime())
    assert not p.ok
    assert "RuntimeError" in p.error and "the hub caught fire" in p.error
    assert p.next_step


def test_a_repo_with_no_gguf_files_says_so():
    fetch = FixtureFetch(
        ("/tree/", 404, b'{"error":"not found"}'),
        ("/api/models/", 200, fixture("model_info_safetensors_only.json")),
    )
    client = HubClient(fetch=fetch, retries=1, retry_base_delay=0.0)
    p = P.plan("Qwen/Qwen3-8B", hardware=MACHINES[RTX4090], hub=client, runtime=runtime())
    assert not p.ok
    assert "GGUF" in p.error


def test_offline_with_nothing_cached_explains_itself():
    p = P.plan(MULTIQUANT, hardware=MACHINES[RTX4090], runtime=runtime(), offline=True)
    assert not p.ok
    assert "offline" in p.error.lower()
    assert p.next_step


def test_the_offline_env_var_is_honoured(monkeypatch):
    monkeypatch.setenv("FORGELOOP_OFFLINE", "1")
    p = P.plan(MULTIQUANT, hardware=MACHINES[RTX4090], hub=hub_8b(), runtime=runtime())
    assert p.offline is True
    assert not p.ok and "offline" in p.error.lower()


# ---------------------------------------------------------------------------------------------
# Degradation: the inspector's three provenance levels
# ---------------------------------------------------------------------------------------------
def test_an_unreadable_header_degrades_to_the_name_and_says_so():
    """No header, no config.json: the profile is a guess about a marketing string, and it is
    labelled as one in both the model record and the user-facing notes."""

    def broken_range(url, start, length):
        raise OSError("range requests not supported by this mirror")

    p = P.plan(MULTIQUANT, hardware=MACHINES[RTX4090], hub=hub_8b(), runtime=runtime(),
               fetch_range=broken_range)
    # It may or may not find a feasible config from a name-derived profile; what it must NOT do is
    # present a guess as a measurement.
    assert p.model.source in {"heuristic", "config.json"}
    assert any("guessed" in n or "config.json" in n for n in p.notes), p.notes
    assert "guessed from its name" in p.advanced() or "config.json" in p.advanced()


def test_a_runtime_that_is_not_installed_is_a_note_not_a_failure():
    p = plan_8b(MACHINES[RTX4090], runtime=RuntimeProfile(name="llama.cpp", available=False,
                                                          notes="binary not found"))
    assert p.ok, p.error
    assert any("was not found" in n for n in p.notes)
    # ...and without kv_quant the planner must not emit a quantized KV cache.
    assert p.config.cache_type_k in {"f16", "f32", "bf16"}


def test_a_build_without_flash_attention_gets_no_flash_attention():
    rt = runtime(features={"kv_quant", "gpu_offload"})
    p = plan_8b(MACHINES[RTX4090], runtime=rt)
    assert p.ok, p.error
    assert p.config.flash_attn is False


# ---------------------------------------------------------------------------------------------
# Reference forms
# ---------------------------------------------------------------------------------------------
def test_a_quant_suffix_constrains_the_plan():
    p = P.plan(f"{MULTIQUANT}:Q4_K_M", hardware=MACHINES[RTX4090], hub=hub_8b(),
               fetch_range=range_fetcher(SHAPE_8B), runtime=runtime())
    assert p.ok, p.error
    assert "q4_k_m" in p.config.model_path.lower()
    assert len(p.model_files) == 1


def test_a_pasted_blob_url_resolves_to_that_one_file():
    """The clipboard path: a user copies the file's page out of their browser."""
    url = f"https://huggingface.co/{MULTIQUANT}/blob/main/Qwen_Qwen3-8B-Q4_K_M.gguf?download=true"
    p = P.plan(url, hardware=MACHINES[RTX4090], hub=hub_8b(),
               fetch_range=range_fetcher(SHAPE_8B), runtime=runtime())
    assert p.ok, p.error
    assert p.ref.kind == "file"
    assert [f.filename for f in p.model_files] == ["Qwen_Qwen3-8B-Q4_K_M.gguf"]
    assert p.config.model_path == "Qwen_Qwen3-8B-Q4_K_M.gguf"


def test_a_url_naming_a_file_the_repo_does_not_have_falls_back_with_a_note():
    url = f"https://huggingface.co/{MULTIQUANT}/blob/main/nope.gguf"
    p = P.plan(url, hardware=MACHINES[RTX4090], hub=hub_8b(),
               fetch_range=range_fetcher(SHAPE_8B), runtime=runtime())
    assert p.ok, p.error
    assert any("nope.gguf is not in" in n for n in p.notes), p.notes
    assert len(p.model_files) > 1


def test_a_quant_the_repo_does_not_have_is_a_note_not_a_failure():
    p = P.plan(f"{MULTIQUANT}:Q3_K_M", hardware=MACHINES[RTX4090], hub=hub_8b(),
               fetch_range=range_fetcher(SHAPE_8B), runtime=runtime())
    assert p.ok, p.error
    assert any("Q3_K_M is not published" in n for n in p.notes), p.notes


def test_download_size_is_the_whole_shard_set_not_one_shard():
    """The bug this prevents: telling a user a sharded 70B is a 25 GB download when it is 42 GB."""
    p = plan_70b(MACHINES[CPU_ONLY])
    if not p.ok:
        pytest.skip("no feasible plan for the 70B here")
    quant = p.config.model_path.lower()
    if "q4_k_m" in quant:
        assert p.download_bytes > 42_000_000_000, p.download_bytes


# ---------------------------------------------------------------------------------------------
# The serializable view
# ---------------------------------------------------------------------------------------------
def test_to_dict_is_json_serializable_and_carries_the_decision():
    p = plan_8b(MACHINES[RTX4090])
    blob = json.dumps(p.to_dict())
    back = json.loads(blob)
    assert back["ok"] is True
    assert back["config"]["model_path"] == p.config.model_path
    assert back["estimate"]["total_bytes"] == p.estimate.total_bytes
    assert isinstance(back["rejected"], list)


def test_to_dict_of_a_failed_plan_still_serializes():
    p = P.plan("!!!", hardware=MACHINES[RTX4090], runtime=runtime())
    blob = json.loads(json.dumps(p.to_dict()))
    assert blob["ok"] is False and blob["config"] is None and blob["error"]
