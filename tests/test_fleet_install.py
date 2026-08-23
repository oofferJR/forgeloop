"""Batch-13: the fleet runtime installer (forgeloop/fleet/install.py).

Not one socket is opened by this file and not one process is spawned. Three injection seams make
that possible and they are the same three the rest of the fleet uses:

* ``fetch`` — the downloader's ``(url, headers=...) -> response`` callable. :class:`FakeHttp` below
  plays GitHub: it serves the release JSON from ``tests/fixtures/releases/`` and serves archive
  bytes this file builds in a tmp_path.
* ``runner`` — the llama.cpp adapter's probe runner, so "run the binary we just installed and see
  what it says" is exercised without a binary that can run.
* ``FORGELOOP_HOME`` — points the whole cache layout at a tmp_path, so installs, activation and
  uninstall all happen inside the test's own directory.

The cases here are the ones that cost a user real bytes, real time or real safety when they are
wrong: installing the CUDA *runtime* bundle instead of the server, installing a build for an ISA
this CPU does not have, installing anything at all without being asked, and unpacking an archive
that writes outside the destination.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

from forgeloop.fleet import install as inst
from forgeloop.fleet.download import DownloadError
from forgeloop.fleet.runtimes import llamacpp as lc
from forgeloop.fleet.types import CpuInfo, FleetError, GpuInfo, HardwareProfile

FIXTURES = Path(__file__).parent / "fixtures"
RELEASES = FIXTURES / "releases"
HARDWARE = FIXTURES / "hardware"


# =============================================================================================
# Fixtures and fakes
# =============================================================================================
def load_release(name: str) -> dict:
    """One hand-authored, API-shaped release object. See tests/fixtures/releases/README.md."""
    return json.loads((RELEASES / f"{name}.json").read_text(encoding="utf-8"))


def load_hardware(name: str) -> HardwareProfile:
    return HardwareProfile.from_json((HARDWARE / f"{name}.json").read_text(encoding="utf-8"))


ALL_HARDWARE = sorted(p.stem for p in HARDWARE.glob("*.json"))
ALL_RELEASES = sorted(p.stem for p in RELEASES.glob("*.json"))


class FakeResponse:
    """The minimal response surface both :func:`install.fetch_release` and
    :func:`forgeloop.fleet.download.download` use: ``status``, ``headers``, ``read(n)``, ``close``.

    Deliberately the shape of ``http.client.HTTPResponse`` — that is what lets ONE injected fetch
    serve the JSON API request and the archive transfer, which is the whole reason the installer
    borrowed the downloader's fetcher signature instead of inventing a second one."""

    def __init__(self, status: int, body: bytes, headers: dict | None = None) -> None:
        self.status = status
        self.headers = dict(headers or {})
        self._body = body
        self._pos = 0
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._body[self._pos:]
        else:
            chunk = self._body[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class FakeHttp:
    """A tiny GitHub. Maps exact URLs to ``(status, body)`` and records every request."""

    def __init__(self, routes: dict | None = None) -> None:
        self.routes = dict(routes or {})
        self.calls: list = []

    def __call__(self, url, headers=None, timeout=None):
        self.calls.append((url, dict(headers or {})))
        if url not in self.routes:
            return FakeResponse(404, b'{"message":"Not Found"}')
        status, body = self.routes[url]
        return FakeResponse(status, body, {"Content-Length": str(len(body))})


def boom_fetch(*args, **kwargs):
    """A fetcher that fails the test if anything reaches it."""
    raise AssertionError(f"the network was touched: {args!r} {kwargs!r}")


def make_zip(members: dict, *, extra: list | None = None) -> bytes:
    """A zip from ``{name: bytes}``, plus optional pre-built ``ZipInfo`` entries."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for info, data in (extra or []):
            zf.writestr(info, data)
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def bundle_zip() -> bytes:
    """A plausible llama.cpp bundle: a server binary, a shared library and a README.

    Note what it deliberately does NOT contain: `cudart64_*.dll`. That is the shape of the real
    Windows CUDA bundle, and it is why `install.companion_is_present` reports False for a directory
    holding only this."""
    return make_zip({
        "llama-server.exe": b"MZ" + b"\x00" * 512,
        "ggml-cuda.dll": b"MZ" + b"\x00" * 256,
        "README.md": b"llama.cpp\n",
    })


def cudart_zip(major: int = 12) -> bytes:
    """The CUDA runtime side-bundle: the three DLL families and no server binary.

    Names matter here rather than contents — `install.COMPANION_RULES[0].evidence` is a list of
    filename globs, so these are exactly the files that make an install "complete"."""
    return make_zip({
        f"cudart64_{major}.dll": b"MZ" + b"\x00" * 128,
        f"cublas64_{major}.dll": b"MZ" + b"\x00" * 128,
        f"cublasLt64_{major}.dll": b"MZ" + b"\x00" * 128,
    })


def release_serving(fixture: str, asset_name: str, blob: bytes, extra: dict | None = None) -> tuple:
    """Take a real fixture release, retarget assets at real bytes, return ``(release, routes)``.

    The fixture keeps its shape, its naming vintage and its full asset list — the matcher is still
    being exercised against captured-shape JSON. Only the chosen assets' declared ``size`` and
    ``digest`` are rewritten to describe the archives this test actually built, because a download
    that verifies against a fabricated hash is a download that never completes.

    ``extra`` maps further asset names to their bytes, which is how a COMPANION is served. A
    Windows CUDA install is two archives, so a test that serves only the primary now fails at the
    second download — deliberately: that is the bug, expressed as a route table."""
    release = load_release(fixture)
    wanted = {asset_name: blob}
    wanted.update(extra or {})
    routes = {}
    for asset in release["assets"]:
        if asset["name"] in wanted:
            payload = wanted[asset["name"]]
            asset["size"] = len(payload)
            asset["digest"] = "sha256:" + hashlib.sha256(payload).hexdigest()
            routes[asset["browser_download_url"]] = (200, payload)
    routes[inst.release_url("latest")] = (200, json.dumps(release).encode("utf-8"))
    return release, routes


def runner_ok(version_text: str = "version: 4879 (a1b2c3d4)\nbuilt with MSVC for x64\n"
                                  "ggml_cuda_init: found 1 CUDA devices"):
    """A probe runner that answers ``--version`` and ``--help`` like a working build."""
    help_text = ("-m, --model FNAME     model path\n"
                 "-ngl, --n-gpu-layers N  layers on the GPU\n"
                 "-fa, --flash-attn     enable flash attention\n"
                 "-c, --ctx-size N      context size\n")

    def runner(argv, timeout_s):
        if "--version" in argv:
            return lc.CommandResult(argv=list(argv), returncode=0, stderr=version_text)
        return lc.CommandResult(argv=list(argv), returncode=0, stdout=help_text)

    return runner


def runner_broken(error: str):
    """A probe runner for a binary that will not execute at all."""

    def runner(argv, timeout_s):
        return lc.CommandResult(argv=list(argv), error=error)

    return runner


@pytest.fixture()
def home(tmp_path, monkeypatch):
    """Point the whole fleet cache at a tmp_path. Returns the fleet root."""
    monkeypatch.setenv("FORGELOOP_HOME", str(tmp_path))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("FORGELOOP_OFFLINE", raising=False)
    return tmp_path / "fleet"


def gpu_profile(*, vendor: str, name: str = "", backend: str = "", os_name: str = "Windows",
                driver: str = "", cc: str = "", vram_gb: int = 16,
                flags=("avx", "avx2"), arch: str = "x86_64") -> HardwareProfile:
    """A HardwareProfile with exactly one GPU. Used for the vendors the fixture set has no box for.

    The shipped hardware fixtures cover NVIDIA, Apple and CPU-only, which is what the fleet's
    reference machines are. AMD and Intel discrete GPUs are synthesised here rather than added to
    ``tests/fixtures/hardware/`` because those fixtures are shared with every other fleet test and
    are not this module's to extend."""
    return HardwareProfile(
        cpu=CpuInfo(vendor="x", model="Test CPU", arch=arch, physical_cores=8, logical_cores=16,
                    flags=set(flags)),
        gpus=[GpuInfo(index=0, vendor=vendor, name=name or vendor, backend=backend,
                      vram_total_bytes=vram_gb * (1024 ** 3), driver_version=driver,
                      compute_capability=cc)],
        os_name=os_name,
    )


# =============================================================================================
# Backend selection
# =============================================================================================
EXPECTED_BACKEND = {
    "cpu-only-256gb": "cpu-avx512",          # AMX Xeon; avx512 is the highest PUBLISHED tier
    "dual-rtx3090-48gb": "cuda12",           # driver 550 -> CUDA 12
    "m4-max-128gb-unified": "metal",         # Metal is compiled into the macOS build
    "rtx2080-mobile-8gb-16gb": "cuda12",     # driver 551 on Windows -> CUDA 12
    "rtx3060-12gb-32gb": "cuda12",           # driver 566 on Windows -> CUDA 12
    "rtx4090-24gb-64gb": "cuda12",           # driver 550 -> CUDA 12
}


class TestSelectBackendOverEveryHardwareFixture:
    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_every_fixture_gets_the_expected_build(self, name):
        choice = inst.select_backend(load_hardware(name))
        assert choice.label == EXPECTED_BACKEND[name], choice.why

    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_every_choice_explains_itself(self, name):
        """``why`` is printed to the user, so an empty one is a bug, not a style issue."""
        choice = inst.select_backend(load_hardware(name))
        assert len(choice.why) > 60
        assert choice.spec.backend in choice.why.lower()

    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_the_ladder_is_ordered_and_has_no_duplicates(self, name):
        ladder = inst.select_backend(load_hardware(name)).ladder
        assert len(set(ladder)) == len(ladder)
        assert ladder[0] == inst.select_backend(load_hardware(name)).spec

    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_the_ladder_never_climbs_the_isa_tiers(self, name):
        """A CPU build for a tier ABOVE the machine dies on an illegal instruction, so it must never
        appear below one for a lower tier."""
        ladder = inst.select_backend(load_hardware(name)).ladder
        isas = [inst.ISA_TIERS.index(r.isa) for r in ladder if r.backend == "cpu" and r.isa]
        assert isas == sorted(isas, reverse=True)

    def test_cpu_only_machine_takes_the_cpu_build_and_can_descend(self):
        choice = inst.select_backend(load_hardware("cpu-only-256gb"))
        assert choice.spec == inst.BackendSpec("cpu", isa="avx512")
        assert [r.label for r in choice.fallbacks] == ["cpu-avx2", "cpu-avx", "cpu-noavx"]

    def test_apple_silicon_has_an_empty_ladder_on_purpose(self):
        """There is no second macOS download to fall to; recovery is a launch flag, not an asset."""
        choice = inst.select_backend(load_hardware("m4-max-128gb-unified"))
        assert choice.label == "metal"
        assert choice.fallbacks == ()
        assert "-ngl 0" in choice.why or "zero GPU layers" in choice.why

    def test_nvidia_ladder_descends_through_cuda11_then_vulkan_then_cpu(self):
        choice = inst.select_backend(load_hardware("rtx4090-24gb-64gb"))
        labels = [r.label for r in choice.ladder]
        assert labels[0] == "cuda12"
        assert labels[1] == "cuda11"
        assert labels[2] == "vulkan"
        assert labels[3].startswith("cpu-")


class TestSelectBackendVendorRules:
    def test_amd_on_windows_prefers_hip_and_falls_to_vulkan(self):
        hw = gpu_profile(vendor="AMD", name="Radeon RX 7900 XTX", backend="rocm",
                         os_name="Windows")
        choice = inst.select_backend(hw)
        assert choice.label == "hip"
        assert [r.label for r in choice.fallbacks][:1] == ["vulkan"]

    def test_amd_on_linux_takes_vulkan_because_no_hip_asset_is_published(self):
        hw = gpu_profile(vendor="AMD", name="Radeon RX 7900 XTX", backend="rocm", os_name="Linux")
        choice = inst.select_backend(hw)
        assert choice.label == "vulkan"
        assert "hip" not in [r.label for r in choice.ladder]
        assert "no prebuilt HIP" in choice.why

    def test_intel_arc_on_windows_prefers_sycl_and_falls_to_vulkan(self):
        hw = gpu_profile(vendor="Intel", name="Intel(R) Arc(TM) A770 Graphics", backend="sycl",
                         os_name="Windows")
        choice = inst.select_backend(hw)
        assert choice.label == "sycl"
        assert "vulkan" in [r.label for r in choice.fallbacks]
        assert "oneAPI" in choice.why

    def test_intel_on_linux_takes_vulkan(self):
        hw = gpu_profile(vendor="Intel", name="Intel Arc A770", backend="sycl", os_name="Linux")
        assert inst.select_backend(hw).label == "vulkan"

    def test_unknown_gpu_vendor_takes_vulkan_not_cpu(self):
        hw = gpu_profile(vendor="Moore Threads", name="MTT S80", backend="", os_name="Linux")
        choice = inst.select_backend(hw)
        assert choice.label == "vulkan"
        assert choice.fallbacks[0].backend == "cpu"

    def test_nvidia_with_a_prehistoric_driver_takes_vulkan_not_cuda(self):
        """A CUDA build on a 390 driver downloads 200 MB and then fails at model load."""
        hw = gpu_profile(vendor="NVIDIA", name="GeForce GTX 1080", backend="cuda", driver="390.157",
                         os_name="Linux")
        choice = inst.select_backend(hw)
        assert choice.label == "vulkan"
        assert not any(r.backend == "cuda" for r in choice.ladder)

    def test_kepler_card_with_a_modern_driver_still_gets_cuda11(self):
        """CUDA 12 dropped compute capability 3.5; a new driver does not bring it back."""
        hw = gpu_profile(vendor="NVIDIA", name="Tesla K80", backend="cuda", driver="470.256.02",
                         cc="3.7", os_name="Linux")
        choice = inst.select_backend(hw)
        assert choice.label == "cuda11"
        assert "cuda12" not in [r.label for r in choice.ladder]

    def test_cuda11_ladder_never_offers_cuda12(self):
        """A driver too old for 12 must not be handed a 12 build as a 'fallback'."""
        hw = gpu_profile(vendor="NVIDIA", name="GeForce GTX 1080", backend="cuda",
                         driver="470.256.02", os_name="Linux")
        choice = inst.select_backend(hw)
        assert choice.label == "cuda11"
        assert "cuda12" not in [r.label for r in choice.ladder]

    def test_unreadable_driver_assumes_cuda12_and_says_so(self):
        hw = gpu_profile(vendor="NVIDIA", name="GeForce RTX 4070", backend="cuda", driver="")
        choice = inst.select_backend(hw)
        assert choice.label == "cuda12"
        assert any("ASSUMPTION" in n for n in choice.notes)

    def test_mixed_vendor_machine_picks_the_largest_card_and_notes_the_others(self):
        hw = gpu_profile(vendor="NVIDIA", name="RTX 4090", backend="cuda", driver="550.54.14",
                         vram_gb=24)
        hw.gpus.append(GpuInfo(index=1, vendor="AMD", name="RX 6600", backend="rocm",
                               vram_total_bytes=8 * (1024 ** 3)))
        choice = inst.select_backend(hw)
        assert choice.label == "cuda12"
        assert any("more than one vendor" in n for n in choice.notes)


class TestCudaMajorRule:
    """The documented rule: a newer driver runs older CUDA runtimes, never the reverse."""

    @pytest.mark.parametrize("driver,os_name,expected", [
        ("550.54.14", "Linux", 12),
        ("525.60.13", "Linux", 12),
        ("525.59.99", "Linux", 11),     # one hair below the CUDA 12 minimum
        ("527.41", "Windows", 12),
        ("527.40", "Windows", 11),      # Windows numbering differs from Linux for the same release
        ("452.39", "Windows", 11),
        ("452.38", "Windows", None),
        ("450.80", "Linux", 11),
        ("450.79", "Linux", None),
        ("390.157", "Linux", None),
    ])
    def test_driver_thresholds_are_per_os(self, driver, os_name, expected):
        assert inst.cuda_major_for(driver, os_name) == expected

    def test_unknown_driver_assumes_the_modern_branch(self):
        assert inst.cuda_major_for("", "Linux") == 12
        assert inst.cuda_major_for("garbage", "Windows") == 12

    def test_compute_capability_can_veto_cuda12(self):
        assert inst.cuda_major_for("550.54.14", "Linux", "3.7") == 11
        assert inst.cuda_major_for("550.54.14", "Linux", "5.0") == 12
        assert inst.cuda_major_for("550.54.14", "Linux", "3.0") is None

    def test_driver_parsing_keeps_two_components(self):
        assert inst.parse_driver_version("550.54.14") == (550, 54)
        assert inst.parse_driver_version("566.36") == (566, 36)
        assert inst.parse_driver_version("") is None
        assert inst.parse_driver_version("not a version") is None


# =============================================================================================
# Asset matching across naming vintages
# =============================================================================================
class TestAssetMatchingAcrossVintages:
    """Three DIFFERENT upstream naming vintages, one matcher, no exact-string comparisons."""

    def test_2024_vintage_isa_split_windows_builds(self):
        rel = load_release("release_2024_b3600")
        asset = inst.resolve_release(fetch=None, backend="cpu-avx2", platform_tag="win-x64",
                                     release=rel)
        assert asset.name == "llama-b3600-bin-win-avx2-x64.zip"

    def test_2024_vintage_three_component_cuda_version(self):
        rel = load_release("release_2024_b3600")
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=rel)
        assert asset.name == "llama-b3600-bin-win-cuda-cu12.2.0-x64.zip"
        assert asset.runner_up == "llama-b3600-bin-win-cuda-cu11.7.1-x64.zip"
        assert asset.sha256 is None, "the 2024 vintage predates GitHub's digest field"

    def test_2025_vintage_picks_the_matching_cuda_major_and_records_the_other(self):
        rel = load_release("release_2025_b4879")
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=rel)
        assert asset.name == "llama-b4879-bin-win-cuda-cu12.4-x64.zip"
        assert asset.runner_up == "llama-b4879-bin-win-cuda-cu11.7-x64.zip"
        assert asset.sha256 and len(asset.sha256) == 64

    def test_2025_vintage_cuda11_request_flips_the_order(self):
        rel = load_release("release_2025_b4879")
        asset = inst.resolve_release(fetch=None, backend="cuda11", platform_tag="win-x64",
                                     release=rel)
        assert asset.name == "llama-b4879-bin-win-cuda-cu11.7-x64.zip"

    def test_2026_renamed_vintage_still_resolves(self):
        """`windows` not `win`, `linux` not `ubuntu`, `12.8` not `cu12.4`, `.tar.gz` not `.zip`.

        Not one asset name in this release matches any earlier vintage. An equality matcher scores
        zero here; the token scorer gets every one of them right."""
        rel = load_release("release_2026_b7420_renamed")
        assert inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                    release=rel).name == "llama-b7420-bin-windows-cuda-12.8-x64.zip"
        assert inst.resolve_release(fetch=None, backend="cpu-avx2", platform_tag="ubuntu-x64",
                                    release=rel).name == "llama-b7420-bin-linux-cpu-x64.tar.gz"
        assert inst.resolve_release(fetch=None, backend="vulkan", platform_tag="win-x64",
                                    release=rel).name == "llama-b7420-bin-windows-vulkan-x64.zip"
        assert inst.resolve_release(fetch=None, backend="cpu", platform_tag="ubuntu-arm64",
                                    release=rel).name == "llama-b7420-bin-linux-cpu-arm64.tar.gz"

    def test_2026_vintage_prefers_the_cuda_major_that_was_asked_for(self):
        """Both 12.8 and 13.0 are present; a CUDA-12 driver must not be handed the 13 build."""
        rel = load_release("release_2026_b7420_renamed")
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=rel)
        assert "12.8" in asset.name
        assert asset.runner_up is not None and "13.0" in asset.runner_up

    @pytest.mark.parametrize("fixture", ["release_2024_b3600", "release_2025_b4879",
                                         "release_2026_b7420_renamed"])
    def test_the_cudart_side_bundle_is_never_chosen(self, fixture):
        """It matches every CUDA token AND is the biggest file in the release. It contains no
        llama-server. This is the single most likely wrong answer."""
        rel = load_release(fixture)
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=rel)
        assert "cudart" not in asset.name

    def test_a_release_missing_this_platform_fails_with_what_it_saw(self):
        """The failure that must be usable. A user reading this error can finish by hand."""
        rel = load_release("release_macos_only_b5100")
        with pytest.raises(inst.AssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64", release=rel)
        message = str(excinfo.value)
        # what was looked for
        assert "platform=win" in message and "arch=x64" in message and "backend=cuda12" in message
        # every asset it actually saw, by name
        for asset in rel["assets"]:
            assert asset["name"] in message
        # and a reason for at least one of them
        assert "wanted win" in message
        # and the way out
        assert inst.RELEASES_PAGE in message
        assert inst.BINARY_ENV_VAR in message

    def test_the_failure_carries_manual_instructions_as_an_attribute_too(self):
        rel = load_release("release_macos_only_b5100")
        with pytest.raises(inst.AssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="vulkan", platform_tag="ubuntu-x64",
                                 release=rel)
        assert excinfo.value.manual
        assert excinfo.value.manual in str(excinfo.value)


class TestScoringRules:
    def test_wrong_platform_cannot_clear_the_floor(self):
        score = inst.score_asset_name("llama-b4879-bin-macos-arm64.zip",
                                      backend="cuda12", platform_tag="win-x64")
        assert score.score < inst.MATCH_FLOOR

    def test_wrong_arch_cannot_clear_the_floor(self):
        score = inst.score_asset_name("llama-b4879-bin-win-arm64.zip",
                                      backend="cpu-avx2", platform_tag="win-x64")
        assert score.score < inst.MATCH_FLOOR

    def test_an_isa_above_this_cpu_cannot_clear_the_floor(self):
        """avx512 on an avx2 machine does not run slowly — it dies on an illegal instruction."""
        score = inst.score_asset_name("llama-b3600-bin-win-avx512-x64.zip",
                                      backend="cpu-avx2", platform_tag="win-x64")
        assert score.score < inst.MATCH_FLOOR
        assert "illegal instruction" in " ".join(score.reasons)

    def test_an_isa_below_this_cpu_is_accepted_with_a_penalty(self):
        low = inst.score_asset_name("llama-b3600-bin-win-noavx-x64.zip",
                                    backend="cpu-avx2", platform_tag="win-x64")
        exact = inst.score_asset_name("llama-b3600-bin-win-avx2-x64.zip",
                                      backend="cpu-avx2", platform_tag="win-x64")
        assert low.eligible and exact.eligible
        assert exact.score > low.score

    def test_a_plain_bundle_is_not_accepted_as_an_accelerator_build(self):
        """The bug this prevents: quietly installing the CPU build on a 4090 and never saying so."""
        score = inst.score_asset_name("llama-b4879-bin-ubuntu-x64.zip",
                                      backend="cuda12", platform_tag="ubuntu-x64")
        assert not score.eligible
        assert "plain build" in " ".join(score.reasons)

    def test_a_plain_bundle_IS_the_cpu_build(self):
        score = inst.score_asset_name("llama-b4879-bin-ubuntu-x64.zip",
                                      backend="cpu-avx2", platform_tag="ubuntu-x64")
        assert score.eligible

    def test_a_macos_bundle_IS_the_metal_build(self):
        """Upstream never writes 'metal' in a filename: there is no macOS build without it."""
        score = inst.score_asset_name("llama-b4879-bin-macos-arm64.zip",
                                      backend="metal", platform_tag="macos-arm64")
        assert score.eligible

    def test_a_different_accelerator_is_refused_rather_than_downgraded(self):
        score = inst.score_asset_name("llama-b4879-bin-win-vulkan-x64.zip",
                                      backend="cuda12", platform_tag="win-x64")
        assert not score.eligible

    @pytest.mark.parametrize("name", [
        "../../../startup/llama-b1-bin-win-vulkan-x64.zip",
        "..\\..\\llama-b1-bin-win-vulkan-x64.zip",
        "C:llama-b1-bin-win-vulkan-x64.zip",
        ".llama-b1-bin-win-vulkan-x64.zip",
        "",
    ])
    def test_an_asset_name_that_is_not_a_plain_filename_is_excluded(self, name):
        """The asset name becomes a path on disk. GitHub is not hostile, but its output is INPUT."""
        score = inst.score_asset_name(name, backend="vulkan", platform_tag="win-x64")
        assert score.disqualified and score.score == float("-inf")

    def test_a_non_http_download_url_is_refused(self):
        rel = {"tag_name": "b1", "assets": [
            {"name": "llama-b1-bin-win-vulkan-x64.zip", "state": "uploaded", "size": 1,
             "browser_download_url": "file:///etc/passwd"},
        ]}
        with pytest.raises(inst.AssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="vulkan", platform_tag="win-x64", release=rel)
        assert "not http(s)" in str(excinfo.value)

    def test_a_hostile_release_tag_cannot_become_a_directory(self, home):
        rel = {"tag_name": "../../../../evil", "assets": [
            {"name": "llama-b1-bin-win-vulkan-x64.zip", "state": "uploaded", "size": 1,
             "browser_download_url": "https://example.invalid/a.zip"},
        ]}
        hw = load_hardware("rtx3060-12gb-32gb")
        with pytest.raises(FleetError):
            inst.resolve_install(hardware=hw, fetch=boom_fetch, backend="vulkan", release=rel)

    def test_non_archives_are_excluded_outright(self):
        score = inst.score_asset_name("llama-b4879-bin-win-cuda-cu12.4-x64.exe",
                                      backend="cuda12", platform_tag="win-x64")
        assert score.disqualified and score.score == float("-inf")

    def test_tokenizer_keeps_version_dots_inside_tokens(self):
        assert inst.tokenize_asset_name("llama-b4879-bin-win-cuda-cu12.4-x64.zip") == [
            "llama", "b4879", "bin", "win", "cuda", "cu12.4", "x64"]
        assert inst.tokenize_asset_name("llama-b7420-bin-linux-cpu-x64.tar.gz") == [
            "llama", "b7420", "bin", "linux", "cpu", "x64"]

    def test_a_bare_number_is_only_a_cuda_version_when_cuda_is_named(self):
        """Otherwise a future `llama-b9999-bin-win-x64-2.0.zip` would be read as CUDA 2."""
        with_cuda = inst.score_asset_name("llama-b7420-bin-windows-cuda-12.8-x64.zip",
                                          backend="cuda12", platform_tag="win-x64")
        assert "CUDA major 12 matches" in with_cuda.reasons
        without = inst.score_asset_name("llama-b9999-bin-win-x64-2.0.zip",
                                        backend="cpu", platform_tag="win-x64")
        assert without.eligible  # read as a CPU bundle, not as CUDA 2

    def test_ranking_is_deterministic_for_identical_scores(self):
        rel = {"tag_name": "b1", "assets": [
            {"name": "llama-b1-bin-win-vulkan-x64.zip", "state": "uploaded", "size": 1,
             "browser_download_url": "https://x/b"},
            {"name": "llama-b1-bin-win-vulkan-x64.zip", "state": "uploaded", "size": 1,
             "browser_download_url": "https://x/a"},
        ]}
        first = inst.resolve_release(fetch=None, backend="vulkan", platform_tag="win-x64",
                                     release=rel)
        second = inst.resolve_release(fetch=None, backend="vulkan", platform_tag="win-x64",
                                      release=rel)
        assert first.name == second.name and first.url == second.url

    def test_an_incomplete_upload_is_excluded(self):
        rel = {"tag_name": "b1", "assets": [
            {"name": "llama-b1-bin-win-vulkan-x64.zip", "state": "starter", "size": 1,
             "browser_download_url": "https://x/a"},
        ]}
        with pytest.raises(inst.AssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="vulkan", platform_tag="win-x64", release=rel)
        assert "upload did not complete" in str(excinfo.value)


class TestBackendSpecParsing:
    @pytest.mark.parametrize("text,expected", [
        ("cuda12", inst.BackendSpec("cuda", cuda_major=12)),
        ("cuda-11", inst.BackendSpec("cuda", cuda_major=11)),
        ("cu12", inst.BackendSpec("cuda", cuda_major=12)),
        ("cuda", inst.BackendSpec("cuda")),
        ("rocm", inst.BackendSpec("hip")),
        ("avx2", inst.BackendSpec("cpu", isa="avx2")),
        ("cpu-noavx", inst.BackendSpec("cpu", isa="noavx")),
        ("vulkan", inst.BackendSpec("vulkan")),
    ])
    def test_parses_the_spellings_a_human_types(self, text, expected):
        assert inst.BackendSpec.parse(text) == expected

    def test_labels_round_trip(self):
        for spec in [inst.BackendSpec("cuda", cuda_major=12), inst.BackendSpec("cpu", isa="avx512"),
                     inst.BackendSpec("vulkan"), inst.BackendSpec("metal"),
                     inst.BackendSpec("hip"), inst.BackendSpec("sycl")]:
            assert inst.BackendSpec.parse(spec.label) == spec

    def test_a_typo_raises_rather_than_silently_becoming_cpu(self):
        with pytest.raises(FleetError):
            inst.BackendSpec.parse("cudaa")
        with pytest.raises(FleetError):
            inst.BackendSpec.parse("")


# =============================================================================================
# Extraction is a security boundary
# =============================================================================================
class TestMaliciousArchives:
    """Each archive here is constructed in the test, not committed. They are the three canonical
    escapes plus the format-specific variants."""

    def test_zip_slip_relative_traversal_is_refused(self, tmp_path):
        blob = make_zip({"../../evil.txt": b"pwned", "llama-server.exe": b"MZ"})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "'..'" in str(excinfo.value)
        assert not (tmp_path.parent / "evil.txt").exists()
        assert not (tmp_path / "evil.txt").exists()

    def test_backslash_traversal_is_refused(self, tmp_path):
        """The classic bypass: POSIX path rules do not split `..\\..\\evil.dll` into components."""
        blob = make_zip({"..\\..\\evil.dll": b"pwned"})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "'..'" in str(excinfo.value)

    def test_absolute_posix_path_is_refused(self, tmp_path):
        blob = make_zip({"/tmp/forgeloop-evil.txt": b"pwned"})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "absolute path" in str(excinfo.value)

    def test_windows_drive_letter_is_refused(self, tmp_path):
        blob = make_zip({"C:\\Windows\\System32\\evil.dll": b"pwned"})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "drive letter" in str(excinfo.value)

    def test_zip_symlink_escape_is_refused_and_named(self, tmp_path):
        """A ZIP symlink is a normal entry whose unix mode says S_IFLNK and whose body is the
        target. A reader that honours the mode without checking containment creates a link to
        /etc/shadow."""
        info = zipfile.ZipInfo("config-link")
        info.create_system = 3  # unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        blob = make_zip({"llama-server.exe": b"MZ"}, extra=[(info, "/etc/shadow")])
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        message = str(excinfo.value)
        assert "symbolic link" in message
        assert "/etc/shadow" in message
        assert "OUTSIDE the destination" in message
        assert not (tmp_path / "dest" / "config-link").exists()

    def test_zip_symlink_that_stays_inside_is_still_refused(self, tmp_path):
        """Stricter than 'refuse escapes' on purpose — a bundle of executables has no links."""
        info = zipfile.ZipInfo("alias")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        blob = make_zip({"llama-server.exe": b"MZ"}, extra=[(info, "llama-server.exe")])
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "symbolic link" in str(excinfo.value)
        assert "OUTSIDE" not in str(excinfo.value)

    def _tar_with(self, path: Path, members: list) -> Path:
        with tarfile.open(str(path), "w:gz") as tf:
            for info, data in members:
                tf.addfile(info, io.BytesIO(data) if data is not None else None)
        return path

    def test_tar_symlink_escape_is_refused(self, tmp_path):
        link = tarfile.TarInfo("config.json")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        archive = self._tar_with(tmp_path / "a.tar.gz", [(link, None)])
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "symbolic link" in str(excinfo.value) and "/etc/passwd" in str(excinfo.value)

    def test_tar_hard_link_escape_is_refused(self, tmp_path):
        link = tarfile.TarInfo("weights.bin")
        link.type = tarfile.LNKTYPE
        link.linkname = "../../../etc/shadow"
        archive = self._tar_with(tmp_path / "a.tar.gz", [(link, None)])
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "hard link" in str(excinfo.value)

    def test_tar_traversal_is_refused(self, tmp_path):
        member = tarfile.TarInfo("../../evil.sh")
        member.size = 5
        archive = self._tar_with(tmp_path / "a.tar.gz", [(member, b"pwned")])
        with pytest.raises(inst.ExtractionRefused):
            inst.safe_extract(archive, tmp_path / "dest")

    def test_tar_device_node_is_refused(self, tmp_path):
        member = tarfile.TarInfo("dev-null")
        member.type = tarfile.CHRTYPE
        archive = self._tar_with(tmp_path / "a.tar.gz", [(member, None)])
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "device node" in str(excinfo.value)

    def test_too_many_members_is_refused(self, tmp_path):
        blob = make_zip({f"f{i}": b"x" for i in range(12)})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest", max_members=5)
        assert "above the 5 member" in str(excinfo.value) or "above the 5" in str(excinfo.value)

    def test_a_decompression_bomb_is_refused_on_declared_size(self, tmp_path):
        blob = make_zip({"big": b"\x00" * 4096})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused):
            inst.safe_extract(archive, tmp_path / "dest", max_total_bytes=1024)

    def test_a_corrupt_archive_is_refused_with_an_explanation(self, tmp_path):
        archive = tmp_path / "a.zip"
        archive.write_bytes(b"this is not a zip file at all")
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest")
        assert "not a readable zip" in str(excinfo.value)

    def test_every_refusal_carries_the_manual_path(self, tmp_path):
        blob = make_zip({"../evil": b"x"})
        archive = tmp_path / "a.zip"
        archive.write_bytes(blob)
        with pytest.raises(inst.ExtractionRefused) as excinfo:
            inst.safe_extract(archive, tmp_path / "dest",
                              manual=inst.manual_instructions("cuda12", "win-x64"))
        assert inst.RELEASES_PAGE in str(excinfo.value)


class TestSafeExtractHappyPath:
    def test_a_normal_bundle_extracts(self, tmp_path):
        archive = tmp_path / "bundle.zip"
        archive.write_bytes(bundle_zip())
        written = inst.safe_extract(archive, tmp_path / "dest")
        assert (tmp_path / "dest" / "llama-server.exe").is_file()
        assert len(written) == 3

    def test_nested_directories_are_created(self, tmp_path):
        archive = tmp_path / "bundle.zip"
        archive.write_bytes(make_zip({"build/bin/llama-server": b"ELF", "build/bin/libggml.so": b"x"}))
        inst.safe_extract(archive, tmp_path / "dest")
        assert (tmp_path / "dest" / "build" / "bin" / "llama-server").is_file()

    def test_a_tar_gz_bundle_extracts(self, tmp_path):
        archive = tmp_path / "bundle.tar.gz"
        with tarfile.open(str(archive), "w:gz") as tf:
            data = b"ELF" + b"\x00" * 64
            info = tarfile.TarInfo("llama-server")
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
        inst.safe_extract(archive, tmp_path / "dest")
        assert (tmp_path / "dest" / "llama-server").is_file()

    def test_find_binary_prefers_the_shallowest_newest_name(self, tmp_path):
        root = tmp_path / "d"
        (root / "build" / "bin").mkdir(parents=True)
        (root / "server.exe").write_bytes(b"MZ")
        (root / "build" / "bin" / "llama-server.exe").write_bytes(b"MZ")
        assert inst.find_binary_in(root) == root / "server.exe"
        (root / "llama-server.exe").write_bytes(b"MZ")
        assert inst.find_binary_in(root) == root / "llama-server.exe"


# =============================================================================================
# Consent
# =============================================================================================
class TestConsentGate:
    def test_install_refuses_without_confirm(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        with pytest.raises(inst.ConsentRequired):
            inst.install(hardware=hw, fetch=boom_fetch)

    def test_the_refusal_happens_before_any_network_traffic(self, home):
        """`boom_fetch` fails the test if it is called, and it is passed in — so a ConsentRequired
        instead of an AssertionError proves the gate is the FIRST statement in the body."""
        hw = load_hardware("rtx4090-24gb-64gb")
        with pytest.raises(inst.ConsentRequired) as excinfo:
            inst.install(hardware=hw, fetch=boom_fetch, confirm=False)
        assert "confirm=True" in str(excinfo.value)

    def test_the_refusal_names_the_build_and_the_manual_path(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        with pytest.raises(inst.ConsentRequired) as excinfo:
            inst.install(hardware=hw, fetch=boom_fetch)
        message = str(excinfo.value)
        assert "cuda12" in message
        assert inst.RELEASES_PAGE in message
        assert inst.BINARY_ENV_VAR in message
        assert "Nothing has been downloaded" in message

    def test_confirm_defaults_to_false(self):
        """The default is the thing that matters; a keyword that defaults True is not a gate."""
        import inspect

        assert inspect.signature(inst.install).parameters["confirm"].default is False

    def test_nothing_is_written_when_consent_is_refused(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        with pytest.raises(inst.ConsentRequired):
            inst.install(hardware=hw, fetch=boom_fetch)
        assert not inst.runtime_root().exists()
        assert not inst.bin_dir().exists()

    def test_resolve_install_needs_no_consent_and_writes_nothing(self, home):
        """This is what makes consent INFORMED: the caller can price the download first."""
        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip())
        plan = inst.resolve_install(hardware=hw, fetch=FakeHttp(routes))
        assert plan.asset.name == "llama-b4879-bin-win-cuda-cu12.4-x64.zip"
        assert plan.download_bytes > 0
        assert "download" in plan.summary()
        assert not inst.bin_dir().exists()


# =============================================================================================
# The full install
# =============================================================================================
class TestInstallEndToEnd:
    #: The companion the Windows CUDA build of the 2025 fixture requires. Served by default in
    #: every helper below, because on Windows a CUDA install that does not fetch it is the bug.
    COMPANION = {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)}

    def _install(self, home, *, fixture="release_2025_b4879",
                 asset="llama-b4879-bin-win-cuda-cu12.4-x64.zip", blob=None, extra=None, **kwargs):
        hw = load_hardware("rtx3060-12gb-32gb")
        blob = blob if blob is not None else bundle_zip()
        _, routes = release_serving(fixture, asset, blob,
                                    self.COMPANION if extra is None else extra)
        http = FakeHttp(routes)
        result = inst.install(hardware=hw, confirm=True, fetch=http, runner=runner_ok(), **kwargs)
        return result, http

    def test_a_full_install_lands_where_the_launcher_looks(self, home):
        result, _ = self._install(home)
        assert result.version == "b4879"
        assert result.backend == "cuda12"
        assert result.install_dir == home / "runtime" / "llama.cpp" / "b4879-cuda12"
        assert result.install_dir.is_dir()
        assert result.bin_dir == home / "bin"
        assert (home / "bin" / "llama-server.exe").is_file()

    def test_the_installed_binary_is_what_find_binary_would_pick_up(self, home):
        self._install(home)
        found, _searched = lc.find_binary(env={}, is_exe=lambda p: p.is_file())
        assert found is not None
        assert Path(found).parent == home / "bin"

    def test_verification_runs_the_binary_and_reports_capabilities(self, home):
        result, _ = self._install(home)
        assert result.runtime.available is True
        assert result.runtime.version == "4879 (a1b2c3d4)"
        assert "cuda" in result.runtime.backends
        assert result.runtime.supports("flash_attn")

    def test_the_archive_is_deleted_after_a_successful_install(self, home):
        result, _ = self._install(home)
        cache = home / "runtime" / "llama.cpp" / ".cache"
        assert not list(cache.glob("*.zip"))

    def test_keep_archive_keeps_it(self, home):
        self._install(home, keep_archive=True)
        cache = home / "runtime" / "llama.cpp" / ".cache"
        assert list(cache.glob("*.zip"))

    def test_the_download_carries_no_authorization_header(self, home, monkeypatch):
        """The API request may carry a token; the asset download must NOT — release assets redirect
        to another origin and a forwarded bearer token is a leaked credential."""
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
        _, http = self._install(home)
        api_calls = [c for c in http.calls if c[0].startswith(inst.RELEASES_API)]
        asset_calls = [c for c in http.calls if not c[0].startswith(inst.RELEASES_API)]
        assert api_calls and asset_calls
        assert any("Authorization" in headers for _url, headers in api_calls)
        assert not any("Authorization" in headers for _url, headers in asset_calls)

    def test_installing_twice_reuses_and_downloads_nothing(self, home):
        first, _ = self._install(home)
        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip())
        # Serve the metadata but make the asset URL explode: a reuse must not touch it.
        for url in list(routes):
            if not url.startswith(inst.RELEASES_API):
                routes[url] = (500, b"this must not be fetched")
        second = inst.install(hardware=hw, confirm=True, fetch=FakeHttp(routes),
                              runner=runner_ok())
        assert second.reused is True
        assert second.downloaded_bytes == 0
        assert second.install_dir == first.install_dir

    def test_a_backend_override_installs_the_overridden_build(self, home):
        result, _ = self._install(home, asset="llama-b4879-bin-win-vulkan-x64.zip",
                                  backend="vulkan")
        assert result.backend == "vulkan"
        assert result.install_dir.name == "b4879-vulkan"

    def test_an_override_keeps_a_real_ladder_underneath_it(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-vulkan-x64.zip", bundle_zip())
        plan = inst.resolve_install(hardware=hw, fetch=FakeHttp(routes), backend="vulkan")
        assert plan.spec.label == "vulkan"
        assert "cuda12" in [r.label for r in plan.choice.ladder]
        assert "overridden" in plan.choice.why

    def test_a_tar_gz_release_installs_too(self, home):
        """The 2026 vintage ships Linux as .tar.gz. Extraction must not be zip-only."""
        blob_buf = io.BytesIO()
        with tarfile.open(fileobj=blob_buf, mode="w:gz") as tf:
            data = b"ELF" + b"\x00" * 64
            info = tarfile.TarInfo("llama-server")
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
        hw = load_hardware("rtx4090-24gb-64gb")  # Linux
        _, routes = release_serving("release_2026_b7420_renamed",
                                    "llama-b7420-bin-linux-vulkan-x64.tar.gz", blob_buf.getvalue())
        result = inst.install(hardware=hw, confirm=True, fetch=FakeHttp(routes),
                              runner=runner_ok(), backend="vulkan")
        assert result.install_dir.name == "b7420-vulkan"
        assert (home / "bin" / "llama-server").is_file()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_posix_gets_the_executable_bit(self, home):
        blob = make_zip({"llama-server": b"ELF" + b"\x00" * 64, "libggml.so": b"ELF"})
        result, _ = self._install(home, blob=blob)
        mode = (result.install_dir / "llama-server").stat().st_mode
        assert mode & stat.S_IXUSR

    def test_a_half_extracted_install_is_never_discoverable(self, home, monkeypatch):
        """Extraction happens in a staging directory; only a COMPLETE tree is renamed into the
        versioned path, so a refusal mid-unpack leaves nothing at a path anyone looks in."""
        evil = make_zip({"llama-server.exe": b"MZ", "../../escape.dll": b"pwned"})
        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-cuda-cu12.4-x64.zip", evil,
                                    self.COMPANION)
        with pytest.raises(inst.ExtractionRefused):
            inst.install(hardware=hw, confirm=True, fetch=FakeHttp(routes), runner=runner_ok())
        assert not (home / "runtime" / "llama.cpp" / "b4879-cuda12").exists()
        assert not (home / "bin").exists()
        assert not list((home / "runtime" / "llama.cpp").glob(".staging-*"))
        assert inst.active_binary() is None

    def test_dest_relocates_the_runtime_tree_but_not_the_discoverable_bin(self, home, tmp_path):
        """`bin` must stay where the launcher looks, or a successful install is invisible."""
        elsewhere = tmp_path / "other-drive"
        result, _ = self._install(home, dest=elsewhere)
        assert result.install_dir == elsewhere / "b4879-cuda12"
        assert result.install_dir.is_dir()
        assert result.bin_dir == home / "bin"
        assert (home / "bin" / "llama-server.exe").is_file()
        assert not (home / "runtime" / "llama.cpp" / "b4879-cuda12").exists()

    def test_progress_is_reported_during_the_download(self, home):
        seen = []
        self._install(home, progress=lambda done, total, rate: seen.append((done, total)))
        assert seen, "the progress callback was never invoked"
        assert seen[-1][0] == seen[-1][1], "the last progress call should be complete"

    def test_a_bundle_with_no_server_binary_is_reported_clearly(self, home):
        blob = make_zip({"README.md": b"nothing useful here"})
        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-cuda-cu12.4-x64.zip", blob,
                                    self.COMPANION)
        with pytest.raises(inst.InstallError) as excinfo:
            inst.install(hardware=hw, confirm=True, fetch=FakeHttp(routes), runner=runner_ok())
        assert "contains no llama-server" in str(excinfo.value)


class TestDiskSpaceRefusal:
    def test_install_refuses_before_downloading_when_the_volume_is_too_small(self, home,
                                                                            monkeypatch):
        """The archives AND their expansion have to fit. `download()` only knows about the one
        archive it is moving, so the installer pre-flights the whole install — discovering it after
        200 MB is the wrong time, and discovering it after 630 MB is worse."""
        from forgeloop.fleet import download as dl

        # 32 MB free against the fixture's declared 187 MB CUDA bundle + 411 MB CUDA runtime.
        monkeypatch.setattr(dl, "free_bytes", lambda path: 32 * 1024 * 1024)
        hw = load_hardware("rtx3060-12gb-32gb")
        # `boom_fetch` proves the refusal happened before a single asset byte was requested; the
        # release metadata comes from the fixture directly, so nothing needs the network at all.
        with pytest.raises(inst.InstallError) as excinfo:
            inst.install(hardware=hw, confirm=True, fetch=boom_fetch, runner=runner_ok(),
                         release=load_release("release_2025_b4879"))
        message = str(excinfo.value)
        assert "not enough room" in message
        assert "2 archives" in message, "a two-file install must be described as two files"
        assert "cudart-llama-bin-win-cu12.4-x64.zip" in message, "name every file it would fetch"
        assert "unpacking them needs about that much" in message
        assert inst.RELEASES_PAGE in message

    def test_the_disk_check_counts_the_companion_and_not_just_the_primary(self, home, monkeypatch):
        """The number that has to fit is the WHOLE install. A volume with room for the 187 MB
        binaries and not for the 411 MB CUDA runtime beside them used to pass this check, download
        the binaries, and fail — or worse, fill the disk."""
        from forgeloop.fleet import download as dl

        release = load_release("release_2025_b4879")
        plan = inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"), fetch=None,
                                    release=release)
        primary, total = plan.asset.size_bytes, plan.total_bytes
        assert total > primary * 3, "the fixture must have a companion bigger than the primary"

        # Enough for the primary and its expansion, nowhere near enough for the pair.
        monkeypatch.setattr(dl, "free_bytes",
                            lambda path: int(primary * inst.INSTALL_SPACE_MULTIPLIER * 1.3))
        with pytest.raises(inst.InstallError) as excinfo:
            inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                         fetch=boom_fetch, runner=runner_ok(), release=release)
        assert "not enough room" in str(excinfo.value)

    def test_a_download_level_failure_still_ends_in_the_manual_path(self, home, monkeypatch):
        """`download()` owns the transfer's own disk check too; whatever it raises must not escape
        as a bare DownloadError, because a DownloadError carries no way out."""
        from forgeloop.fleet import download as dl

        real_free = dl.free_bytes
        calls = {"n": 0}

        def shrinking(path):
            # Let the installer's pre-flight pass, then fail inside download()'s own check.
            calls["n"] += 1
            return real_free(path) if calls["n"] == 1 else 8
        monkeypatch.setattr(dl, "free_bytes", shrinking)

        hw = load_hardware("rtx3060-12gb-32gb")
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        with pytest.raises(inst.InstallError) as excinfo:
            inst.install(hardware=hw, confirm=True, fetch=FakeHttp(routes), runner=runner_ok())
        assert "could not download" in str(excinfo.value)
        assert inst.BINARY_ENV_VAR in str(excinfo.value)

    def test_the_multiplier_is_documented_as_a_prior_not_a_measurement(self):
        assert inst.INSTALL_SPACE_MULTIPLIER > 2.0
        assert "PRIOR" in inst.__doc__ or "prior" in inst.__doc__


# =============================================================================================
# Verification and the fallback ladder
# =============================================================================================
class TestVerifyInstall:
    def _staged(self, tmp_path) -> Path:
        d = tmp_path / "b4879-cuda12"
        d.mkdir(parents=True)
        (d / "llama-server.exe").write_bytes(b"MZ")
        return d

    def test_a_working_binary_produces_a_runtime_profile(self, tmp_path):
        profile = inst.verify_install(self._staged(tmp_path), runner_ok())
        assert profile.available is True
        assert profile.version == "4879 (a1b2c3d4)"
        assert "cuda" in profile.backends

    def test_a_missing_cuda_dll_is_named_not_raised_as_an_oserror(self, tmp_path):
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        with pytest.raises(inst.RuntimeUnusable) as excinfo:
            inst.verify_install(self._staged(tmp_path),
                                runner_broken("could not run: cudart64_12.dll was not found"),
                                choice=choice, spec=choice.spec)
        exc = excinfo.value
        assert exc.cause == "missing_cuda_runtime"
        assert exc.next_fallback == inst.BackendSpec("cuda", cuda_major=11)
        assert "cudart" in str(exc)
        assert "Next thing to try: the cuda11 build" in str(exc)
        assert isinstance(exc, inst.InstallError)

    @pytest.mark.parametrize("text,cause", [
        ("could not run: cudart64_12.dll was not found", "missing_cuda_runtime"),
        ("/lib/x86_64-linux-gnu/libm.so.6: version `GLIBC_2.35' not found", "glibc_too_old"),
        ("OSError: [WinError 193] %1 is not a valid Win32 application", "wrong_architecture"),
        ("Illegal instruction (core dumped)", "illegal_instruction"),
        ("error while loading shared libraries: libvulkan.so.1", "missing_vulkan_loader"),
        ("libamdhip64.so: cannot open shared object file", "missing_hip_runtime"),
        ("not executable: [Errno 13] Permission denied", "not_executable"),
        ("timed out after 20s", "timed_out"),
        ("", "unknown"),
        ("something nobody has ever seen", "unknown"),
    ])
    def test_failure_diagnosis_is_specific(self, text, cause):
        assert inst.diagnose_failure(text) == cause

    def test_every_diagnosis_slug_has_advice(self):
        slugs = {slug for slug, _ in inst._DIAGNOSIS_PATTERNS} | {"unknown"}
        assert slugs <= set(inst._DIAGNOSIS_TEXT)
        assert all(len(inst._DIAGNOSIS_TEXT[s]) > 40 for s in slugs)

    def test_the_bottom_of_the_ladder_says_there_is_nothing_left(self, tmp_path):
        hw = load_hardware("m4-max-128gb-unified")
        choice = inst.select_backend(hw)  # metal, empty ladder
        with pytest.raises(inst.RuntimeUnusable) as excinfo:
            inst.verify_install(self._staged(tmp_path), runner_broken("not executable"),
                                choice=choice, spec=choice.spec)
        assert excinfo.value.next_fallback is None
        assert "no further automatic fallback" in str(excinfo.value)

    def test_a_binary_that_runs_but_does_not_mention_the_backend_only_gets_a_note(self, tmp_path):
        """`parse_backends` reads a best-effort banner; silence is 'we could not tell', not 'no'."""
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        profile = inst.verify_install(
            self._staged(tmp_path),
            runner_ok("version: 3000 (deadbeef)\nbuilt with gcc"),
            choice=choice, spec=choice.spec)
        assert profile.available is True
        assert "does not mention cuda" in profile.notes

    def test_a_directory_with_no_binary_raises_runtime_unusable(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(inst.RuntimeUnusable) as excinfo:
            inst.verify_install(empty, runner_ok())
        assert excinfo.value.cause == "not_found"


class TestFallbackLadder:
    def test_next_after_walks_the_ladder(self):
        choice = inst.select_backend(load_hardware("rtx4090-24gb-64gb"))
        rung = choice.spec
        seen = []
        while rung is not None:
            seen.append(rung.label)
            rung = choice.next_after(rung)
        assert seen == [r.label for r in choice.ladder]

    def test_next_after_an_unknown_rung_is_none_not_an_exception(self):
        choice = inst.select_backend(load_hardware("m4-max-128gb-unified"))
        assert choice.next_after(inst.BackendSpec("hip")) is None

    def test_install_with_fallback_descends_on_a_verification_failure(self, home):
        """CUDA installs but will not run; the walk drops to the CUDA 11 rung and that one works."""
        hw = load_hardware("rtx3060-12gb-32gb")
        release = load_release("release_2025_b4879")
        blob = bundle_zip()
        routes = {inst.release_url("latest"): None}
        for asset in release["assets"]:
            asset["size"] = len(blob)
            asset["digest"] = "sha256:" + hashlib.sha256(blob).hexdigest()
            routes[asset["browser_download_url"]] = (200, blob)
        routes[inst.release_url("latest")] = (200, json.dumps(release).encode("utf-8"))

        attempts = []

        def runner(argv, timeout_s):
            attempts.append(str(argv[0]))
            if "cuda12" in str(argv[0]).replace("\\", "/") or "b4879-cuda12" in str(argv[0]):
                return lc.CommandResult(argv=list(argv),
                                        error="could not run: cudart64_12.dll was not found")
            return runner_ok()(argv, timeout_s)

        result = inst.install_with_fallback(hardware=hw, confirm=True, fetch=FakeHttp(routes),
                                            runner=runner, max_attempts=2)
        assert result.backend == "cuda11"
        assert any("cuda12 build installed but would not run" in n for n in result.notes)

    def test_install_with_fallback_does_not_retry_a_network_failure(self, home):
        """A different backend cannot fix a missing release; retrying just burns the user's time."""
        hw = load_hardware("rtx3060-12gb-32gb")
        release = load_release("release_macos_only_b5100")
        routes = {inst.release_url("latest"): (200, json.dumps(release).encode("utf-8"))}
        with pytest.raises(inst.AssetNotFound):
            inst.install_with_fallback(hardware=hw, confirm=True, fetch=FakeHttp(routes),
                                       runner=runner_ok())

    def test_install_with_fallback_still_needs_consent(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        with pytest.raises(inst.ConsentRequired):
            inst.install_with_fallback(hardware=hw, fetch=boom_fetch)


# =============================================================================================
# Companion assets
#
# The bug these exist for, in one paragraph. `forgeloop fleet install --yes` on an RTX 2060
# resolved `llama-b10588-bin-win-cuda-12.4-x64.zip` (238.9 MB), unpacked it, verified it and
# reported SUCCESS with the line "It can drive | cpu". `ggml-cuda.dll` was present; `cudart64_*.dll`
# was not, because upstream ships the CUDA runtime as a SEPARATE 391.4 MB asset in the same release.
# The binary starts, `--list-devices` prints "(none)", and every token after that is generated on
# the CPU with nothing anywhere saying why.
# =============================================================================================
def _cuda_rule() -> inst.CompanionRule:
    """The one shipped rule. Fetched from the table rather than rebuilt, so a test cannot pass
    against a rule the installer does not actually use."""
    rules = inst.companion_rules_for("cuda12", "win-x64")
    assert len(rules) == 1
    return rules[0]


class TestCompanionRuleTable:
    def test_the_shipped_rule_is_windows_cuda_and_is_required(self):
        rule = _cuda_rule()
        assert rule.fragment == "cudart"
        assert rule.required is True and rule.match_version is True
        assert "cudart64_*.dll" in rule.evidence

    def test_the_rule_is_scoped_by_backend_and_platform_not_applied_everywhere(self):
        assert inst.companion_rules_for("vulkan", "win-x64") == ()
        assert inst.companion_rules_for("cpu-avx2", "win-x64") == ()
        assert inst.companion_rules_for("metal", "macos-arm64") == ()
        # Linux CUDA has no cudart asset upstream — the runtime comes from the distro's packages —
        # so requiring one there would fail every Linux CUDA install for a file that does not exist.
        assert inst.companion_rules_for("cuda12", "ubuntu-x64") == ()

    def test_the_fragment_is_the_same_string_that_disqualifies_a_primary(self):
        """One string spells both halves of 'this is not the server bundle, it is the runtime'. Two
        would drift, and the drift would be a matcher that fetches the cudart archive AS the
        server."""
        assert all(r.fragment in inst.DISQUALIFYING_FRAGMENTS for r in inst.COMPANION_RULES)

    def test_every_rule_explains_itself_in_words_a_person_can_act_on(self):
        for rule in inst.COMPANION_RULES:
            assert len(rule.what) > 20 and len(rule.why) > 40
            assert rule.evidence, "a rule with no evidence cannot detect an incomplete install"


class TestCompanionResolution:
    MATRIX = "release_2026_b10588_cuda_matrix"

    def test_win_x64_cuda12_gets_the_12_4_x64_runtime(self):
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=load_release(self.MATRIX))
        assert asset.name == "llama-b10588-bin-win-cuda-12.4-x64.zip"
        assert [c.name for c in asset.companions] == ["cudart-llama-bin-win-cuda-12.4-x64.zip"]
        assert asset.companions[0].companion_for == "cudart"

    def test_win_x64_cuda13_gets_the_13_3_x64_runtime_not_the_12_4_one(self):
        """All three cudart archives in this release match `win` and carry a CUDA version. Only one
        of them holds `cudart64_13.dll`."""
        asset = inst.resolve_release(fetch=None, backend="cuda13", platform_tag="win-x64",
                                     release=load_release(self.MATRIX))
        assert asset.name == "llama-b10588-bin-win-cuda-13.3-x64.zip"
        assert [c.name for c in asset.companions] == ["cudart-llama-bin-win-cuda-13.3-x64.zip"]

    def test_win_arm64_gets_the_arm64_runtime_and_never_an_x64_one(self):
        """Version AND architecture. A companion matched on 'has cudart in the name' would put x64
        DLLs beside an arm64 binary."""
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-arm64",
                                     release=load_release(self.MATRIX))
        assert asset.name == "llama-b10588-bin-win-cuda-13.4-arm64.zip"
        assert [c.name for c in asset.companions] == ["cudart-llama-bin-win-cuda-13.4-arm64.zip"]

    def test_the_companion_follows_the_chosen_FILE_not_the_machines_driver(self):
        """`spec.cuda_major` is 12 here because the driver supports CUDA 12, but the asset that won
        is a 13.4 build (the only arm64 one). The runtime beside it has to be 13.4."""
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-arm64",
                                     release=load_release(self.MATRIX))
        assert "13.4" in asset.name and "13.4" in asset.companions[0].name

    @pytest.mark.parametrize("fixture,backend", [
        ("release_2024_b3600", "cuda12"),        # `cu12.2.0` — three components
        ("release_2025_b4879", "cuda12"),        # `cu12.4`   — two, with the `cu` prefix
        ("release_2025_b4879", "cuda11"),        # the other branch in the same release
        ("release_2026_b7420_renamed", "cuda12"),  # bare `12.8`, `windows` not `win`
        (MATRIX, "cuda12"),                      # `cuda-12.4`, the current spelling
    ])
    def test_the_companion_is_found_across_every_naming_vintage(self, fixture, backend):
        """Upstream has renamed this family too. A hardcoded companion filename would have broken
        on `cudart-llama-bin-win-cu12.4-...` -> `cudart-llama-bin-win-cuda-12.4-...` exactly as it
        would for the primary, which is why there is one scorer and not two."""
        asset = inst.resolve_release(fetch=None, backend=backend, platform_tag="win-x64",
                                     release=load_release(fixture))
        assert len(asset.companions) == 1
        assert "cudart" in asset.companions[0].name

    def test_vulkan_and_cpu_builds_have_no_companions(self):
        for backend in ("vulkan", "cpu-avx2"):
            asset = inst.resolve_release(fetch=None, backend=backend, platform_tag="win-x64",
                                         release=load_release("release_2025_b4879"))
            assert asset.companions == ()
            assert asset.total_bytes == asset.size_bytes

    def test_a_release_without_the_required_companion_is_a_clear_actionable_failure(self):
        """The 2026 fixture publishes a cudart for 12.8 and none for 13.0. Installing the 13.0
        binaries alone would give a build that starts, reports success and runs on the CPU."""
        with pytest.raises(inst.CompanionAssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="cuda13", platform_tag="win-x64",
                                 release=load_release("release_2026_b7420_renamed"))
        message = str(excinfo.value)
        assert "llama-b7420-bin-windows-cuda-13.0-x64.zip" in message   # what it would have taken
        assert "cudart64_*.dll" in message                              # what is missing
        assert "runs every token on the CPU" in message                 # why that matters
        assert "cudart-llama-bin-windows-12.8-x64.zip" in message       # the listing, with scores
        assert inst.RELEASES_PAGE in message                            # the way out
        assert excinfo.value.rule is not None and excinfo.value.rule.fragment == "cudart"

    def test_a_missing_required_companion_is_an_AssetNotFound_so_the_ladder_descends(self):
        """Not a new kind of failure: a CUDA bundle with no runtime is not an installable build, in
        the same sense as a release that never published a CUDA bundle at all. Being the same
        exception is what lets `resolve_install` and `install_with_fallback` step past it without
        either of them growing a second case."""
        assert issubclass(inst.CompanionAssetNotFound, inst.AssetNotFound)

    def test_the_plan_drops_to_vulkan_when_the_cuda_build_has_no_runtime_to_go_with_it(self, home):
        hw = load_hardware("rtx3060-12gb-32gb")
        release = _release("b1", ["llama-b1-bin-win-cuda-12.4-x64.zip",   # no cudart beside it
                                  "llama-b1-bin-win-vulkan-x64.zip",
                                  "llama-b1-bin-win-cpu-x64.zip"])
        plan = inst.resolve_install(hardware=hw, fetch=None, release=release)
        assert plan.spec.label == "vulkan", "a CUDA build with no CUDA runtime is not a build"
        assert plan.asset.companions == ()

    def test_an_optional_companion_that_is_absent_is_skipped_without_complaint(self, monkeypatch):
        """`required=False` means the primary works alone and the companion only adds something.
        There is no action for a user to take about a bonus file the release did not publish, so
        there is no message about it."""
        optional = inst.CompanionRule(
            fragment="profiler", backends=("cuda",), platforms=("win",), required=False,
            match_version=False, evidence=("nvprof*.dll",),
            what="an optional profiler", why="it is nice to have but nothing needs it")
        monkeypatch.setattr(inst, "COMPANION_RULES", inst.COMPANION_RULES + (optional,))
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=load_release(self.MATRIX))
        assert [c.companion_for for c in asset.companions] == ["cudart"]

    def test_an_optional_companion_that_IS_published_is_fetched(self, monkeypatch):
        optional = inst.CompanionRule(
            fragment="cudart", backends=("cuda",), platforms=("win",), required=False,
            match_version=True, evidence=("cudart64_*.dll",),
            what="an optional runtime", why="this rule exists only to prove optional rules resolve")
        monkeypatch.setattr(inst, "COMPANION_RULES", (optional,))
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=load_release(self.MATRIX))
        assert [c.name for c in asset.companions] == ["cudart-llama-bin-win-cuda-12.4-x64.zip"]

    def test_the_cudart_archive_is_still_refused_as_a_PRIMARY(self):
        """Both halves of the same string, asserted together: it must never be installed as the
        server, and it must be findable as the runtime."""
        asset = inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                     release=load_release(self.MATRIX))
        assert "cudart" not in asset.name
        assert "cudart" in asset.companions[0].name

    def test_scoring_a_companion_is_the_same_function_with_a_rule(self):
        rule = _cuda_rule()
        right = inst.score_asset_name("cudart-llama-bin-win-cuda-12.4-x64.zip", backend="cuda12",
                                      platform_tag="win-x64", companion=rule,
                                      companion_version=(12, 4))
        wrong_version = inst.score_asset_name("cudart-llama-bin-win-cuda-13.3-x64.zip",
                                              backend="cuda12", platform_tag="win-x64",
                                              companion=rule, companion_version=(12, 4))
        wrong_arch = inst.score_asset_name("cudart-llama-bin-win-cuda-12.4-arm64.zip",
                                           backend="cuda12", platform_tag="win-x64",
                                           companion=rule, companion_version=(12, 4))
        not_a_companion = inst.score_asset_name("llama-b1-bin-win-cuda-12.4-x64.zip",
                                                backend="cuda12", platform_tag="win-x64",
                                                companion=rule, companion_version=(12, 4))
        assert right.eligible
        assert not wrong_version.eligible and "would not be loaded" in "; ".join(
            wrong_version.reasons)
        assert not wrong_arch.eligible
        assert not not_a_companion.eligible
        assert "not the cudart side-bundle" in not_a_companion.disqualified

    def test_a_companion_with_no_cu_prefix_still_scores_as_the_cuda_runtime(self):
        """`cudart-llama-bin-win-cu12.4-x64.zip` has no `cuda` token at all — the family fragment is
        the accelerator evidence. Scoring it as 'the plain CPU build' put the only right answer 25
        points below the floor."""
        score = inst.score_asset_name("cudart-llama-bin-win-cu12.4-x64.zip", backend="cuda12",
                                      platform_tag="win-x64", companion=_cuda_rule(),
                                      companion_version=(12, 4))
        assert score.eligible


class TestTheWholeInstallIsWhatIsAgreedTo:
    """Every size a person sees has to count every file. The plan said 238.9 MB; the cost was
    630 MB, and the disk check was made against the smaller number."""

    def _plan(self, fixture="release_2026_b10588_cuda_matrix"):
        return inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"), fetch=None,
                                    release=load_release(fixture))

    def test_the_plan_carries_every_asset_and_their_total(self, home):
        plan = self._plan()
        assert [a.name for a in plan.assets] == ["llama-b10588-bin-win-cuda-12.4-x64.zip",
                                                 "cudart-llama-bin-win-cuda-12.4-x64.zip"]
        assert plan.total_bytes == 250_493_323 + 391_443_627
        assert plan.total_bytes > plan.asset.size_bytes * 2.5
        assert plan.download_bytes == plan.total_bytes, "nothing is installed yet"

    def test_the_consent_text_states_the_total_and_names_both_files(self, home):
        summary = self._plan().summary()
        assert "612.2 MB" in summary, "the number a person agrees to must be the whole install"
        assert "llama-b10588-bin-win-cuda-12.4-x64.zip" in summary
        assert "cudart-llama-bin-win-cuda-12.4-x64.zip" in summary
        assert "will not start without" in summary

    def test_a_single_file_install_still_reads_naturally(self, home):
        plan = inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"), fetch=None,
                                    backend="vulkan",
                                    release=load_release("release_2026_b10588_cuda_matrix"))
        assert plan.total_bytes == plan.asset.size_bytes
        assert "Both files" not in plan.summary()

    def test_the_result_records_every_archive_that_was_unpacked(self, home):
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        result = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(routes), runner=runner_ok())
        assert [a.companion_for for a in result.assets] == ["", "cudart"]
        assert result.downloaded_bytes == sum(a.size_bytes for a in result.assets)

    def test_the_companion_lands_in_the_same_directory_as_the_binaries(self, home):
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        result = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(routes), runner=runner_ok())
        names = {p.name for p in result.install_dir.iterdir()}
        assert {"llama-server.exe", "ggml-cuda.dll", "cudart64_12.dll", "cublas64_12.dll",
                "cublasLt64_12.dll"} <= names
        # and the activated bin directory, which is what the launcher actually runs from
        assert (home / "bin" / "cudart64_12.dll").is_file()

    def test_a_companion_that_tries_to_escape_the_destination_is_refused_like_any_archive(self,
                                                                                          home):
        """The companion goes through `safe_extract`, not around it."""
        evil = make_zip({"cudart64_12.dll": b"MZ", "../../escape.dll": b"pwned"})
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": evil})
        with pytest.raises(inst.ExtractionRefused):
            inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                         fetch=FakeHttp(routes), runner=runner_ok())
        assert not (home / "runtime" / "llama.cpp" / "b4879-cuda12").exists()
        assert not list((home / "runtime" / "llama.cpp").glob(".staging-*"))

    def test_progress_is_reported_once_across_the_whole_install_not_once_per_file(self, home):
        """A caller rendering a percentage must not watch it reach 100% and start again."""
        seen = []
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                     fetch=FakeHttp(routes), runner=runner_ok(),
                     progress=lambda done, total, rate: seen.append((done, total)))
        assert seen
        assert len({total for _done, total in seen}) == 1, "the total changed mid-install"
        assert [d for d, _t in seen] == sorted(d for d, _t in seen), "progress went backwards"
        assert seen[-1][0] == seen[-1][1]


class TestRepairingAnIncompleteInstall:
    """The machines that are already broken. They hold a perfectly good 238.9 MB CUDA bundle and no
    CUDA runtime, written by a version of this module that did not know companions existed — so
    there is no manifest to consult and no reason to make them pay for the bundle twice."""

    def _broken_install(self, home) -> Path:
        """Exactly what `fleet install` produced before this change: binaries, no cudart."""
        d = inst.install_dir_for("b4879", "cuda12")
        d.mkdir(parents=True, exist_ok=True)
        (d / "llama-server.exe").write_bytes(b"MZ" + b"\x00" * 16)
        (d / "ggml-cuda.dll").write_bytes(b"MZ" + b"\x00" * 16)
        return d

    def _routes(self, *, primary_explodes: bool = True):
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        if primary_explodes:
            # Proof, not inference: if the repair fetches the binaries again, this 500 fails it.
            for url in routes:
                if "llama-b4879-bin-win-cuda" in url:
                    routes[url] = (500, b"the binaries must not be fetched again")
        return routes

    def test_the_missing_companion_is_detected_from_the_files_on_disk(self, home):
        d = self._broken_install(home)
        rule = _cuda_rule()
        assert inst.companion_is_present(d, rule) is False
        assert inst.missing_companions(d, "cuda12", "win-x64") == (rule,)

    def test_a_complete_install_needs_no_repair(self, home):
        d = self._broken_install(home)
        for name in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
            (d / name).write_bytes(b"MZ")
        assert inst.companion_is_present(d, _cuda_rule()) is True
        assert inst.missing_companions(d, "cuda12", "win-x64") == ()

    def test_a_half_unpacked_companion_still_counts_as_missing(self, home):
        """ALL of the evidence, not one file of it — llama.cpp needs cudart AND cublas."""
        d = self._broken_install(home)
        (d / "cudart64_12.dll").write_bytes(b"MZ")
        assert inst.companion_is_present(d, _cuda_rule()) is False

    def test_the_plan_calls_it_a_repair_and_only_charges_for_the_companion(self, home):
        self._broken_install(home)
        plan = inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"), fetch=None,
                                    release=load_release("release_2025_b4879"))
        assert plan.already_installed is True
        assert plan.repair is True
        assert [a.companion_for for a in plan.pending_assets] == ["cudart"]
        assert plan.download_bytes == plan.asset.companions[0].size_bytes
        assert plan.download_bytes < plan.total_bytes
        assert "missing" in plan.summary() and "not fetched again" in plan.summary()

    def test_install_completes_it_in_place_without_refetching_the_binaries(self, home):
        d = self._broken_install(home)
        before = (d / "llama-server.exe").stat().st_mtime_ns
        result = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(self._routes()), runner=runner_ok())
        assert result.repaired is True and result.reused is False
        assert result.install_dir == d
        assert (d / "llama-server.exe").stat().st_mtime_ns == before, "the binaries were rewritten"
        assert (d / "cudart64_12.dll").is_file()
        assert inst.missing_companions(d, "cuda12", "win-x64") == ()
        assert result.downloaded_bytes == len(cudart_zip(12))

    def test_the_repaired_install_is_re_activated_so_the_launcher_sees_the_new_dlls(self, home):
        """`bin` holds hard links built at activation time. A repair that did not re-activate would
        fix the versioned directory and leave the directory the launcher actually runs from broken."""
        self._broken_install(home)
        inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                     fetch=FakeHttp(self._routes()), runner=runner_ok())
        assert (home / "bin" / "cudart64_12.dll").is_file()
        assert (home / "bin" / "llama-server.exe").is_file()

    def test_repairing_twice_is_a_plain_reuse_the_second_time(self, home):
        self._broken_install(home)
        inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                     fetch=FakeHttp(self._routes()), runner=runner_ok())
        # Now nothing at all may be fetched.
        routes = self._routes()
        for url in list(routes):
            if not url.startswith(inst.RELEASES_API):
                routes[url] = (500, b"nothing should be fetched")
        second = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(routes), runner=runner_ok())
        assert second.reused is True and second.repaired is False
        assert second.downloaded_bytes == 0

    def test_a_repair_still_requires_consent(self, home):
        self._broken_install(home)
        with pytest.raises(inst.ConsentRequired):
            inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), fetch=boom_fetch)


class TestTheDeviceProbeDecidesWhetherAGpuBuildWorks:
    """`verify_install`'s new measured step. The old code half-noticed this — it built a note saying
    'if generation runs at CPU speeds the wrong asset was installed' — and then downgraded it to a
    note that the CLI printed as a success line."""

    def _staged(self, tmp_path) -> Path:
        d = tmp_path / "b4879-cuda12"
        d.mkdir(parents=True, exist_ok=True)
        (d / "llama-server.exe").write_bytes(b"MZ")
        return d

    def _runner(self, devices_text):
        base = runner_ok()

        def runner(argv, timeout_s):
            if lc.DEVICE_LIST_FLAG in argv:
                return lc.CommandResult(argv=list(argv), returncode=0, stdout=devices_text)
            return base(argv, timeout_s)

        return runner

    LISTED = ("Available devices:\n"
              "  CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)\n")
    NONE = "Available devices:\n  (none)\n"
    UNSUPPORTED = "error: invalid argument: --list-devices\nusage: llama-server [options]\n"

    def test_devices_listed_is_a_pass_and_the_cards_are_recorded(self, tmp_path):
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        profile = inst.verify_install(self._staged(tmp_path), self._runner(self.LISTED),
                                      choice=choice, spec=choice.spec)
        assert profile.available is True
        assert "RTX 2060" in profile.notes
        _profile, probe = inst._verify(self._staged(tmp_path), self._runner(self.LISTED),
                                       choice=choice, spec=choice.spec)
        assert [str(d) for d in probe.accelerators] == [
            "CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)"]

    def test_devices_none_is_a_FAILED_install_not_a_note(self, tmp_path):
        """The exact case that shipped. The binary runs, the banner says cuda, and it can see
        nothing — so it would serve every request from the CPU while reporting success."""
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        with pytest.raises(inst.RuntimeUnusable) as excinfo:
            inst.verify_install(self._staged(tmp_path), self._runner(self.NONE),
                                choice=choice, spec=choice.spec)
        exc = excinfo.value
        assert exc.cause == "no_gpu_devices"
        assert exc.next_fallback == inst.BackendSpec("cuda", cuda_major=11)
        message = str(exc)
        assert "listed no devices" in message
        assert "cudart64_*.dll" in message, "name the likely cause"
        assert "re-running it repairs the folder in place" in message, "say what to do"
        assert inst.BINARY_ENV_VAR in message, "and never a dead end"

    def test_an_unsupported_flag_keeps_todays_lenient_note(self, tmp_path):
        """Every llama.cpp older than the flag lands here. Failing them would be a regression."""
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        profile = inst.verify_install(self._staged(tmp_path), self._runner(self.UNSUPPORTED),
                                      choice=choice, spec=choice.spec)
        assert profile.available is True
        assert "does not answer --list-devices" in profile.notes

    def test_a_build_that_lists_only_the_cpu_backend_is_also_a_failure(self, tmp_path):
        """Newer builds register the CPU as a device. A GPU build that lists only that has still
        found no GPU, and 'one device' must not be mistaken for 'a GPU'."""
        choice = inst.select_backend(load_hardware("rtx3060-12gb-32gb"))
        with pytest.raises(inst.RuntimeUnusable) as excinfo:
            inst.verify_install(self._staged(tmp_path),
                                self._runner("Available devices:\n  CPU: Some Processor\n"),
                                choice=choice, spec=choice.spec)
        assert excinfo.value.cause == "no_gpu_devices"

    def test_a_cpu_build_is_never_asked(self, tmp_path):
        """A CPU install that enumerates no accelerators is correct, and spawning a process to
        confirm it would be a probe with no possible answer."""
        asked = []

        def runner(argv, timeout_s):
            asked.append(list(argv))
            return runner_ok()(argv, timeout_s)

        profile = inst.verify_install(self._staged(tmp_path), runner,
                                      spec=inst.BackendSpec("cpu", isa="avx2"))
        assert profile.available is True
        assert not any(lc.DEVICE_LIST_FLAG in call for call in asked)

    def test_diagnose_failure_knows_this_cause_and_has_advice_for_it(self):
        assert inst.diagnose_failure("the build listed no devices") == "no_gpu_devices"
        assert inst.diagnose_failure("Available devices: (none)") == "no_gpu_devices"
        assert len(inst._DIAGNOSIS_TEXT["no_gpu_devices"]) > 200
        assert "cudart" in inst._DIAGNOSIS_TEXT["no_gpu_devices"]

    def test_the_definitive_case_walks_the_fallback_ladder(self, home):
        """This is why it is a RuntimeUnusable and not a warning: a CUDA install that cannot see the
        card should become a Vulkan install that can, not a success message."""
        release = load_release("release_2025_b4879")
        blobs = {a["name"]: (cudart_zip(12) if "cudart" in a["name"] else bundle_zip())
                 for a in release["assets"]}
        _, routes = release_serving("release_2025_b4879",
                                    "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(), blobs)

        def runner(argv, timeout_s):
            path = str(argv[0]).replace("\\", "/")
            if lc.DEVICE_LIST_FLAG in argv:
                # Both CUDA rungs are blind; the Vulkan one sees the card.
                return lc.CommandResult(
                    argv=list(argv), returncode=0,
                    stdout=self.NONE if "cuda" in path else
                    "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 3060 (12288 MiB)\n")
            return runner_ok()(argv, timeout_s)

        result = inst.install_with_fallback(hardware=load_hardware("rtx3060-12gb-32gb"),
                                            confirm=True, fetch=FakeHttp(routes), runner=runner,
                                            max_attempts=3)
        assert result.backend == "vulkan"
        assert any("no_gpu_devices" in n for n in result.notes)
        assert result.devices == ("Vulkan0: NVIDIA GeForce RTX 3060 (12288 MiB)",)

    def test_the_result_carries_the_devices_as_a_measurement(self, home):
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})

        def runner(argv, timeout_s):
            if lc.DEVICE_LIST_FLAG in argv:
                return lc.CommandResult(argv=list(argv), returncode=0, stdout=self.LISTED)
            return runner_ok()(argv, timeout_s)

        result = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(routes), runner=runner)
        assert result.devices == ("CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)",)
        assert "RTX 2060" in result.summary()

    def test_a_build_that_cannot_be_asked_reports_no_devices_rather_than_a_wrong_one(self, home):
        """Empty means 'we could not tell'. It must never be rendered as 'no GPU' — an install that
        enumerated zero accelerators does not reach here, it raises."""
        _, routes = release_serving(
            "release_2025_b4879", "llama-b4879-bin-win-cuda-cu12.4-x64.zip", bundle_zip(),
            {"cudart-llama-bin-win-cu12.4-x64.zip": cudart_zip(12)})
        result = inst.install(hardware=load_hardware("rtx3060-12gb-32gb"), confirm=True,
                              fetch=FakeHttp(routes), runner=runner_ok())
        assert result.devices == ()
        assert "not reported" in result.summary()


# =============================================================================================
# Layout: list, activate, uninstall
# =============================================================================================
class TestLayout:
    def _fake_install(self, home, version: str, backend: str) -> Path:
        d = inst.install_dir_for(version, backend)
        d.mkdir(parents=True, exist_ok=True)
        (d / "llama-server.exe").write_bytes(b"MZ" + b"\x00" * 16)
        return d

    def test_installed_versions_reads_the_directory_layout(self, home):
        self._fake_install(home, "b4879", "cuda12")
        self._fake_install(home, "b5000", "vulkan")
        items = inst.installed_versions()
        assert [i.label for i in items] == ["b5000-vulkan", "b4879-cuda12"]
        assert all(i.binary is not None and i.size_bytes > 0 for i in items)

    def test_stray_directories_are_ignored_not_errors(self, home):
        self._fake_install(home, "b4879", "cuda12")
        (inst.runtime_root() / "notes").mkdir(parents=True, exist_ok=True)
        (inst.runtime_root() / "b1-nonsense").mkdir(parents=True, exist_ok=True)
        assert [i.label for i in inst.installed_versions()] == ["b4879-cuda12"]

    def test_activate_makes_the_binary_discoverable_and_marks_it_active(self, home):
        d = self._fake_install(home, "b4879", "cuda12")
        target = inst.activate(d)
        assert target == home / "bin"
        assert (target / "llama-server.exe").is_file()
        assert inst.active_binary() == target / "llama-server.exe"
        assert [i.active for i in inst.installed_versions()] == [True]

    def test_activating_a_second_version_replaces_the_first_completely(self, home):
        first = inst.install_dir_for("b4000", "vulkan")
        first.mkdir(parents=True)
        (first / "llama-server.exe").write_bytes(b"OLD")
        (first / "only-in-old.dll").write_bytes(b"OLD")
        inst.activate(first)
        second = self._fake_install(home, "b4879", "cuda12")
        inst.activate(second)
        assert not (home / "bin" / "only-in-old.dll").exists(), "bin holds a MIXTURE of two builds"
        assert (home / "bin" / "llama-server.exe").read_bytes().startswith(b"MZ")

    def test_activation_leaves_no_staging_directories_behind(self, home):
        inst.activate(self._fake_install(home, "b4879", "cuda12"))
        inst.activate(self._fake_install(home, "b5000", "vulkan"))
        assert not list(home.glob("bin.*"))

    def test_active_binary_finds_a_hand_unzipped_build_with_no_marker(self, home):
        """The manual path and the automatic path must converge on the same directory."""
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "llama-server.exe").write_bytes(b"MZ")
        assert inst.active_binary() == home / "bin" / "llama-server.exe"

    def test_active_binary_is_none_when_nothing_is_installed(self, home):
        assert inst.active_binary() is None

    def test_a_corrupt_active_marker_degrades_to_scanning(self, home):
        d = self._fake_install(home, "b4879", "cuda12")
        inst.activate(d)
        (inst.runtime_root() / inst.ACTIVE_MARKER).write_text("{not json", encoding="utf-8")
        assert inst.active_binary() == home / "bin" / "llama-server.exe"

    def test_uninstall_removes_the_directory(self, home):
        d = self._fake_install(home, "b4879", "cuda12")
        removed = inst.uninstall("b4879-cuda12")
        assert removed == [d]
        assert not d.exists()
        assert inst.installed_versions() == []

    def test_uninstall_accepts_a_bare_version_when_unambiguous(self, home):
        self._fake_install(home, "b4879", "cuda12")
        inst.uninstall("b4879")
        assert inst.installed_versions() == []

    def test_uninstall_refuses_an_ambiguous_version(self, home):
        self._fake_install(home, "b4879", "cuda12")
        self._fake_install(home, "b4879", "vulkan")
        with pytest.raises(inst.InstallError) as excinfo:
            inst.uninstall("b4879")
        assert "matches 2 installs" in str(excinfo.value)
        assert len(inst.installed_versions()) == 2

    def test_uninstall_disambiguated_by_backend(self, home):
        self._fake_install(home, "b4879", "cuda12")
        self._fake_install(home, "b4879", "vulkan")
        inst.uninstall("b4879", backend="vulkan")
        assert [i.label for i in inst.installed_versions()] == ["b4879-cuda12"]

    def test_uninstalling_the_active_version_clears_the_bin_directory(self, home):
        d = self._fake_install(home, "b4879", "cuda12")
        inst.activate(d)
        inst.uninstall("b4879-cuda12")
        assert inst.active_binary() is None
        assert not (home / "bin" / "llama-server.exe").exists()

    def test_uninstalling_something_absent_lists_what_is_present(self, home):
        self._fake_install(home, "b4879", "cuda12")
        with pytest.raises(inst.InstallError) as excinfo:
            inst.uninstall("b9999")
        assert "b4879-cuda12" in str(excinfo.value)

    def test_the_bin_directory_is_the_one_the_launcher_searches_first(self, home):
        """If these ever diverge, an install succeeds and the launcher still says 'not found'."""
        from forgeloop.fleet.runtimes.base import fleet_home

        assert inst.bin_dir() == fleet_home() / "bin"

    def test_install_dir_rejects_an_implausible_version(self, home):
        with pytest.raises(FleetError):
            inst.install_dir_for("../../etc", "cuda12")


# =============================================================================================
# The API request itself
# =============================================================================================
class TestReleaseFetch:
    def test_latest_and_tagged_urls(self):
        assert inst.release_url("latest").endswith("/releases/latest")
        assert inst.release_url("b4879").endswith("/releases/tags/b4879")
        assert inst.release_url("").endswith("/releases/latest")

    def test_a_hostile_tag_is_refused_before_it_becomes_a_url(self):
        with pytest.raises(FleetError):
            inst.release_url("../../../other/repo")
        with pytest.raises(FleetError):
            inst.release_url("b1?client_id=x")

    def test_the_token_is_used_when_present_and_absent_when_not(self, monkeypatch):
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        assert "Authorization" not in inst._api_headers()
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_x")
        assert inst._api_headers()["Authorization"] == "Bearer ghp_x"

    def test_a_rate_limit_response_explains_the_token(self):
        http = FakeHttp({inst.release_url("latest"): (403, b'{"message":"rate limit exceeded"}')})
        with pytest.raises(inst.InstallError) as excinfo:
            inst.fetch_release(fetch=http)
        message = str(excinfo.value)
        assert "rate limit" in message and "GITHUB_TOKEN" in message
        assert inst.RELEASES_PAGE in message

    def test_a_rejected_token_says_the_repository_needs_no_token(self):
        """401, not 403: a token that IS set and IS wrong. Common, and silent before this.

        The remedy is the opposite of the 403 remedy — unset the variable rather than set it — so
        sharing 403's wording would send the user in exactly the wrong direction."""
        http = FakeHttp({inst.release_url("latest"): (401, b'{"message":"Bad credentials"}'),
                         inst.releases_list_url(): (401, b'{"message":"Bad credentials"}')})
        with pytest.raises(inst.InstallError) as excinfo:
            inst.fetch_release(fetch=http)
        message = str(excinfo.value)
        assert "GITHUB_TOKEN" in message
        assert "PUBLIC" in message and "unset" in message

    def test_a_missing_tag_says_so(self):
        http = FakeHttp({inst.release_url("b1"): (404, b'{"message":"Not Found"}')})
        with pytest.raises(inst.InstallError) as excinfo:
            inst.fetch_release(fetch=http, version="b1")
        assert "no release with that tag" in str(excinfo.value)

    def test_a_captive_portal_response_is_not_a_json_traceback(self):
        http = FakeHttp({inst.release_url("latest"): (200, b"<html>Sign in to the wifi</html>")})
        with pytest.raises(inst.InstallError) as excinfo:
            inst.fetch_release(fetch=http)
        assert "captive portal" in str(excinfo.value)

    def test_a_transport_failure_becomes_an_install_error_with_the_manual_path(self):
        def refused(url, headers=None, timeout=None):
            raise OSError("connection refused")

        with pytest.raises(inst.InstallError) as excinfo:
            inst.fetch_release(fetch=refused)
        assert "could not reach" in str(excinfo.value)
        assert inst.BINARY_ENV_VAR in str(excinfo.value)

    def test_a_digest_that_is_not_a_sha256_is_dropped_rather_than_passed_on(self):
        assert inst._asset_digest({"digest": "sha256:" + "a" * 64}) == "a" * 64
        assert inst._asset_digest({"digest": "md5:abc"}) is None
        assert inst._asset_digest({"digest": "sha256:short"}) is None
        assert inst._asset_digest({}) is None

    @pytest.mark.parametrize("fixture", ALL_RELEASES)
    def test_every_fixture_round_trips_through_the_fetch_path(self, fixture):
        payload = (RELEASES / f"{fixture}.json").read_bytes()
        http = FakeHttp({inst.release_url("latest"): (200, payload)})
        data = inst.fetch_release(fetch=http)
        assert data["tag_name"] == json.loads(payload)["tag_name"]


# =============================================================================================
# Resolving "latest"
#
# GitHub's /releases/latest returns the newest release that is neither a draft nor a PRERELEASE.
# llama.cpp publishes every binary build as a prerelease, so that endpoint answers with the
# repository's standing marker release — one `nightly-tag.txt` and no binaries — and `fleet install`
# failed on every platform at once. "latest" is therefore resolved from the release LISTING.
# =============================================================================================
MARKER_RELEASE = {
    "tag_name": "v0.2.0", "name": "v0.2.0", "draft": False, "prerelease": False,
    "assets": [{"name": "nightly-tag.txt", "size": 7, "state": "uploaded",
                "browser_download_url": "https://example.invalid/nightly-tag.txt"}],
}


def listing(*releases) -> dict:
    """Routes serving ``releases`` (newest first) from the listing endpoint."""
    return {inst.releases_list_url(): (200, json.dumps(list(releases)).encode("utf-8"))}


class TestResolvingLatest:
    def test_an_archive_free_marker_release_is_not_installable(self):
        assert inst.has_installable_asset(MARKER_RELEASE) is False
        assert inst.has_installable_asset(load_release("release_2025_b4879")) is True

    def test_an_incomplete_upload_does_not_make_a_release_installable(self):
        half = {"assets": [{"name": "llama-b1-bin-win-cuda-x64.zip", "state": "starter"}]}
        assert inst.has_installable_asset(half) is False

    def test_latest_comes_from_the_listing_and_steps_over_the_marker_release(self):
        """The regression this whole section exists for: the marker sorts first and ships nothing."""
        real = load_release("release_2025_b4879")
        http = FakeHttp(listing(MARKER_RELEASE, real))
        assert inst.fetch_release(fetch=http)["tag_name"] == real["tag_name"]

    def test_a_prerelease_is_eligible_because_on_this_repo_the_builds_are_prereleases(self):
        real = dict(load_release("release_2025_b4879"), prerelease=True)
        http = FakeHttp(listing(real))
        assert inst.fetch_release(fetch=http)["tag_name"] == real["tag_name"]

    def test_a_draft_is_skipped_because_its_assets_are_not_downloadable(self):
        draft = dict(load_release("release_2025_b4879"), draft=True, tag_name="b9999")
        real = load_release("release_2024_b3600")
        http = FakeHttp(listing(draft, real))
        assert inst.fetch_release(fetch=http)["tag_name"] == real["tag_name"]

    def test_the_marker_endpoint_is_still_the_fallback_when_the_listing_cannot_be_had(self):
        """A rate-limited or proxied listing must not be the end of the road."""
        real = load_release("release_2025_b4879")
        http = FakeHttp({inst.releases_list_url(): (403, b'{"message":"rate limit"}'),
                         inst.release_url("latest"): (200, json.dumps(real).encode("utf-8"))})
        assert inst.fetch_release(fetch=http)["tag_name"] == real["tag_name"]
        assert any("per_page" in url for url, _ in http.calls), "the listing was never tried"

    def test_a_listing_with_nothing_installable_on_it_falls_back_rather_than_giving_up(self):
        real = load_release("release_2025_b4879")
        routes = listing(MARKER_RELEASE)
        routes[inst.release_url("latest")] = (200, json.dumps(real).encode("utf-8"))
        assert inst.fetch_release(fetch=FakeHttp(routes))["tag_name"] == real["tag_name"]

    def test_an_offline_refusal_is_not_retried_against_the_second_url(self):
        """``FORGELOOP_OFFLINE`` is a refusal to make the request at all, not a failed request."""
        calls = []

        def refuses(url, headers=None, timeout=None):
            calls.append(url)
            raise DownloadError("download: FORGELOOP_OFFLINE is set")

        with pytest.raises(FleetError):
            inst.fetch_release(fetch=refuses)
        assert len(calls) == 1, "an offline refusal was asked the same question twice"

    def test_a_pinned_tag_never_asks_for_the_listing(self):
        real = load_release("release_2025_b4879")
        http = FakeHttp({inst.release_url("b4879"): (200, json.dumps(real).encode("utf-8"))})
        assert inst.fetch_release(fetch=http, version="b4879")["tag_name"] == "b4879"
        assert not any("per_page" in url for url, _ in http.calls)

    @pytest.mark.parametrize("status,body", [(401, b'{"message":"Bad credentials"}'),
                                             (403, b'{"message":"rate limit"}'),
                                             (404, b'{"message":"Not Found"}')])
    def test_a_failed_lookup_hands_over_the_manual_for_THIS_machine(self, home, status, body):
        """The handover has to name the build this machine needs, not a generic CPU one.

        :func:`install.fetch_release` knows the platform but not the backend, so on its own it can
        only guess "cpu". It guessed, and the guess reached the user: an RTX 3060 owner whose token
        had expired was walked through installing the slow build. The backend is known one frame up,
        and that is where the handover is now written."""
        routes = {inst.release_url("latest"): (status, body),
                  inst.releases_list_url(): (status, body)}
        with pytest.raises(inst.InstallError) as excinfo:
            inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"),
                                 fetch=FakeHttp(routes))
        manual = excinfo.value.manual
        assert "cuda12" in manual, "the handover named the wrong build"
        assert "(cpu," not in manual
        assert manual in str(excinfo.value), "the handover must be part of the message too"

    def test_resolve_install_reaches_a_real_asset_through_the_listing(self, home):
        """End to end: the plan a user is shown names a file that exists, not a text marker."""
        real = load_release("release_2025_b4879")
        plan = inst.resolve_install(hardware=load_hardware("rtx3060-12gb-32gb"),
                                    fetch=FakeHttp(listing(MARKER_RELEASE, real)))
        assert plan.asset.name.endswith((".zip", ".tar.gz", ".tar.xz"))
        assert plan.asset.release_tag == real["tag_name"]


# =============================================================================================
# The guided manual fallback
# =============================================================================================
ALL_SPECS = [
    inst.BackendSpec("cuda", cuda_major=12),
    inst.BackendSpec("cuda", cuda_major=11),
    inst.BackendSpec("hip"),
    inst.BackendSpec("sycl"),
    inst.BackendSpec("vulkan"),
    inst.BackendSpec("metal"),
    inst.BackendSpec("cpu", isa="avx512"),
    inst.BackendSpec("cpu", isa="avx2"),
    inst.BackendSpec("cpu", isa="avx"),
    inst.BackendSpec("cpu", isa="noavx"),
    inst.BackendSpec("cpu"),
]
ALL_TAGS = ["win-x64", "win-arm64", "ubuntu-x64", "ubuntu-arm64", "macos-arm64", "macos-x64"]


class TestManualInstructions:
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.label)
    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_non_empty_and_complete_for_every_backend_and_platform(self, spec, tag, home):
        text = inst.manual_instructions(spec, tag)
        assert text.strip()
        assert inst.RELEASES_PAGE in text                 # where to go
        assert "llama-<build>-bin-" in text               # which file
        assert str(inst.bin_dir()) in text                # where to put it
        assert inst.BINARY_ENV_VAR in text                # the escape hatch
        assert "forgeloop fleet scan" in text             # how to confirm

    def test_cuda_instructions_mention_the_cudart_side_bundle(self, home):
        """Forgetting it is the number-one manual-install failure: llama-server.exe exits instantly
        with a missing-DLL box and no explanation."""
        text = inst.manual_instructions("cuda12", "win-x64")
        assert "cudart" in text

    def test_hip_and_sycl_instructions_name_the_runtime_we_cannot_install(self, home):
        assert "ROCm" in inst.manual_instructions("hip", "win-x64")
        assert "oneAPI" in inst.manual_instructions("sycl", "win-x64")

    def test_linux_instructions_mention_chmod(self, home):
        assert "chmod +x" in inst.manual_instructions("cpu-avx2", "ubuntu-x64")

    def test_macos_instructions_mention_quarantine(self, home):
        assert "quarantine" in inst.manual_instructions("metal", "macos-arm64")

    def test_a_bad_platform_tag_degrades_instead_of_raising(self, home):
        assert inst.manual_instructions("cpu", "not-a-tag").strip()

    def test_every_install_error_carries_the_manual_text(self):
        err = inst.InstallError("something broke", manual=inst.manual_instructions("cpu", "win-x64"))
        assert "something broke" in str(err)
        assert inst.RELEASES_PAGE in str(err)
        assert err.manual

    def test_the_platform_tag_argument_is_spelled_platform_tag(self, home):
        """The public signature is `manual_instructions(backend, platform_tag)`; a caller passing it
        as a keyword must work, and the module function of the same name must still be reachable
        from inside the body (that is what `_detect_platform_tag` is for)."""
        assert inst.manual_instructions("cuda12", platform_tag="win-x64").strip()
        assert inst.expected_asset_hint("cuda12", platform_tag="win-x64").strip()
        # and with no tag at all it falls back to this machine's
        assert inst.manual_instructions("cpu").strip()
        assert inst.expected_asset_hint("cpu").strip()

    def test_the_hint_names_both_spellings_where_upstream_has_used_two(self):
        hint = inst.expected_asset_hint("cuda12", "win-x64")
        assert "windows" in hint and "cu12" in hint
        cpu_hint = inst.expected_asset_hint("cpu-avx2", "ubuntu-x64")
        assert "avx2" in cpu_hint and "cpu" in cpu_hint


# =============================================================================================
# Purity and determinism
# =============================================================================================
class TestPurity:
    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_select_backend_is_deterministic(self, name):
        hw = load_hardware(name)
        assert inst.select_backend(hw) == inst.select_backend(hw)

    @pytest.mark.parametrize("name", ALL_HARDWARE)
    def test_select_backend_does_not_mutate_the_profile(self, name):
        hw = load_hardware(name)
        before = hw.to_json()
        inst.select_backend(hw)
        assert hw.to_json() == before

    def test_scoring_is_deterministic(self):
        args = dict(backend="cuda12", platform_tag="win-x64")
        for name in ["llama-b4879-bin-win-cuda-cu12.4-x64.zip", "cudart-llama-bin-win-cu12.4-x64.zip"]:
            assert inst.score_asset_name(name, **args) == inst.score_asset_name(name, **args)

    def test_path_helpers_create_nothing(self, home):
        inst.runtime_root()
        inst.bin_dir()
        inst.install_dir_for("b4879", "cuda12")
        assert not home.exists() or not any(home.iterdir())

    def test_the_module_docstring_answers_the_bundle_question(self):
        doc = inst.__doc__ or ""
        assert "BUNDLE" in doc and "FETCH" in doc
        for reason in ["MIT", "wheel", "matrix", "weekly"]:
            assert reason.lower() in doc.lower(), f"the docstring never mentions {reason}"


# =============================================================================================
# Adversarial review (batch 13): the wrong-build and wrong-number defects an audit pass found.
# =============================================================================================
def _release(tag: str, names) -> dict:
    return {"tag_name": tag, "assets": [
        {"name": n, "size": 1024, "state": "uploaded",
         "browser_download_url": f"https://github.com/x/y/releases/download/{tag}/{n}"}
        for n in names]}


class TestCudaMajorIsADriverFloorNotANearMiss:
    """An NVIDIA driver runs its own CUDA branch and every older one, never a newer one.

    A CUDA 12 asset on a driver ForgeLoop measured below the CUDA 12 threshold is not a
    near-miss to score down — it is a 250 MB download that cannot start. It used to clear
    :data:`~forgeloop.fleet.install.MATCH_FLOOR` anyway (platform + arch + backend, minus twelve
    points for the version), install, fail verification, and leave the ladder reporting *"the
    cuda11 build installed but would not run"* about a build that was never fetched."""

    def test_a_cuda12_asset_is_refused_for_a_cuda11_driver(self):
        with pytest.raises(inst.AssetNotFound) as excinfo:
            inst.resolve_release(fetch=None, backend="cuda11", platform_tag="win-x64",
                                 release=_release("b1", ["llama-b1-bin-win-cuda-cu12.4-x64.zip"]))
        message = str(excinfo.value)
        assert "would not start" in message
        assert "llama-b1-bin-win-cuda-cu12.4-x64.zip" in message, "the listing must name what it saw"

    def test_an_older_cuda_asset_is_still_usable_because_drivers_are_backward_compatible(self):
        # The cudart archive is in the release because on Windows a CUDA bundle without one is not
        # an installable build at all — see TestCompanionAssets.
        asset = inst.resolve_release(
            fetch=None, backend="cuda12", platform_tag="win-x64",
            release=_release("b1", ["llama-b1-bin-win-cuda-cu11.7-x64.zip",
                                    "cudart-llama-bin-win-cu11.7-x64.zip"]))
        assert asset.name == "llama-b1-bin-win-cuda-cu11.7-x64.zip"
        assert [c.name for c in asset.companions] == ["cudart-llama-bin-win-cu11.7-x64.zip"]

    def test_a_branch_newer_than_forgeloops_table_is_installed_rather_than_refused(self):
        """The opposite failure, and the more expensive one. ``cuda_major_for`` cannot return more
        than :data:`~forgeloop.fleet.install.MAX_KNOWN_CUDA_MAJOR`, so an asset above it means the
        TABLE is stale, not that the driver is old. Refusing would drop every NVIDIA box to Vulkan
        the day upstream ships CUDA 13 only."""
        newer = inst.MAX_KNOWN_CUDA_MAJOR + 1
        asset = inst.resolve_release(
            fetch=None, backend=f"cuda{inst.MAX_KNOWN_CUDA_MAJOR}", platform_tag="win-x64",
            release=_release("b1", [f"llama-b1-bin-win-cuda-{newer}.0-x64.zip",
                                    f"cudart-llama-bin-win-cuda-{newer}.0-x64.zip"]))
        assert asset.name.startswith("llama-b1-bin-win-cuda-")
        # And its companion follows the FILE, not the driver: the binaries are a branch newer than
        # ForgeLoop's table, so the runtime beside them must be that branch too.
        assert [c.name for c in asset.companions] == [
            f"cudart-llama-bin-win-cuda-{newer}.0-x64.zip"]

    def test_a_cpu_build_never_stands_in_for_a_cuda_one(self):
        with pytest.raises(inst.AssetNotFound):
            inst.resolve_release(fetch=None, backend="cuda12", platform_tag="win-x64",
                                 release=_release("b1", ["llama-b1-bin-win-cpu-x64.zip",
                                                         "llama-b1-bin-ubuntu-x64.zip"]))


def test_a_disqualified_asset_says_which_rule_it_broke():
    """The reason is printed in front of a person beside the name. It used to recite all three
    possible causes regardless, so a 300-character asset was reported as carrying a path separator
    it did not contain."""
    long_name = "a" * 300 + ".zip"
    reason = inst.score_asset_name(long_name, backend="cpu", platform_tag="win-x64").disqualified
    assert str(len(long_name)) in reason and "characters" in reason, reason
    assert "path separator" not in reason, "it does not contain one; do not say that it does"
    assert "path separator" in inst.score_asset_name("sub/x.zip", backend="cpu",
                                                     platform_tag="win-x64").disqualified
    assert "drive letter" in inst.score_asset_name("C:x.zip", backend="cpu",
                                                   platform_tag="win-x64").disqualified


def test_an_archive_that_breaks_part_way_through_is_refused_not_raised(tmp_path):
    """Corruption found on member 40 of 200 came out of the stdlib as ``BadZipFile`` from inside
    the member loop — neither an ``ExtractionRefused`` nor an ``OSError``, so ``install``'s two
    cleanup arms both missed it and the half-written staging tree stayed on disk."""
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("llama-server", b"\0" * (1024 * 1024))
    raw = good.read_bytes().replace(b"\0" * 64, b"\xff" * 64, 1)   # corrupt the deflate stream
    broken = tmp_path / "broken.zip"
    broken.write_bytes(raw)
    with pytest.raises(inst.ExtractionRefused) as excinfo:
        inst.safe_extract(broken, tmp_path / "dest")
    assert "damaged" in str(excinfo.value)


def test_the_bomb_guard_quotes_the_budget_it_actually_applied(tmp_path):
    """The refusal named the module constant, not the cap the run was using — a number the reader
    could not reconcile with anything they had set."""
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pad.bin", b"\0" * (4 * 1024 * 1024))
    with pytest.raises(inst.ExtractionRefused) as excinfo:
        inst.safe_extract(archive, tmp_path / "dest", max_total_bytes=1024 * 1024)
    assert "1.0 MB" in str(excinfo.value)
    assert "8.0 GB" not in str(excinfo.value)


def _nvidia(driver: str, compute: str) -> HardwareProfile:
    raw = json.loads((HARDWARE / "rtx3060-12gb-32gb.json").read_text(encoding="utf-8"))
    raw["gpus"][0]["driver_version"] = driver
    raw["gpus"][0]["compute_capability"] = compute
    return HardwareProfile.from_json(json.dumps(raw))


class TestWhyItIsCuda11IsStatedCorrectly:
    """The two reasons for landing on CUDA 11 have opposite fixes — an old card cannot be fixed, an
    old driver is a ten-minute download — so saying the wrong one sends the reader shopping for a
    GPU they already own."""

    def test_a_modern_card_with_an_old_driver_blames_the_driver(self):
        notes = " ".join(inst.select_backend(_nvidia("470.82", "8.6")).notes)
        assert "driver (470.82)" in notes
        assert "compute capability 8.6 is below" not in notes, "8.6 is not below 5.0"

    def test_a_kepler_card_with_a_modern_driver_blames_the_card(self):
        notes = " ".join(inst.select_backend(_nvidia("550.54", "3.5")).notes)
        assert "compute capability 3.5 is below" in notes
        assert "driver (550.54) is what cannot" not in notes


def test_the_plan_walks_the_ladder_when_the_release_has_nothing_for_the_top_rung():
    """``install_with_fallback`` descends on ``AssetNotFound``, so a PLAN that stopped at the first
    rung would describe an install that was never going to be attempted — and ``fleet install``,
    which plans before it asks, would refuse a machine with a perfectly good build one rung down.
    Live rather than theoretical: llama.cpp has stopped publishing CUDA 11 builds."""
    hw = _nvidia("470.82", "8.6")                      # a pre-2023 driver: CUDA 11 is the ceiling
    assert inst.select_backend(hw).spec.label == "cuda11"
    release = _release("b1", ["llama-b1-bin-win-cuda-12.4-x64.zip",
                              "llama-b1-bin-win-vulkan-x64.zip",
                              "llama-b1-bin-win-cpu-x64.zip"])
    plan = inst.resolve_install(hardware=hw, fetch=None, release=release)
    assert plan.spec.label == "vulkan", "the plan stopped at a rung this release does not publish"
    assert plan.asset.name == "llama-b1-bin-win-vulkan-x64.zip"
    assert any("no cuda11 build" in n for n in plan.choice.notes), \
        "it substituted a backend without saying so"


def test_an_explicit_backend_is_never_quietly_substituted():
    """The caller forced a build and is owed the error about THAT build."""
    hw = _nvidia("470.82", "8.6")
    release = _release("b1", ["llama-b1-bin-win-vulkan-x64.zip"])
    with pytest.raises(inst.AssetNotFound):
        inst.resolve_install(hardware=hw, fetch=None, release=release, backend="cuda11")
