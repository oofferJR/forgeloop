"""Fleet runtime installer — ForgeLoop fetching, verifying and installing its own llama.cpp.

Every other path in ``forgeloop/fleet`` ends at the same wall: ``fleet plan`` computes a beautiful
configuration and then says *"the llama.cpp server was not found on this machine"*. The user is
sent away to choose between CUDA 12, CUDA 11, Vulkan, HIP/ROCm, SYCL, Metal and four different CPU
builds — which is precisely the expertise this subsystem exists to remove. This module closes that
loop.

=================================================================================================
THE PRODUCT QUESTION: should ForgeLoop BUNDLE llama.cpp, or FETCH it?
=================================================================================================
It must fetch. Bundling is wrong, and it is worth being specific about why, because "just vendor
the binary" is the first thing everyone suggests:

* **There is no such thing as "the" llama.cpp binary.** Upstream ships a different one per backend:
  CUDA 12.x, CUDA 11.x, Vulkan, HIP/ROCm, SYCL, Metal, and CPU builds historically split by ISA
  (``noavx`` / ``avx`` / ``avx2`` / ``avx512``), each of those times two or three architectures
  (x64, arm64) times three platforms. Bundling means bundling the *matrix*, or bundling one cell of
  it and being wrong for most users. A CPU-only wheel on a machine with a 4090 is not a convenience,
  it is a 30x slowdown the user cannot see.

* **The matrix is big.** A CUDA bundle is on the order of 200 MB, and the CUDA *runtime* side-bundle
  another ~400 MB; Vulkan and CPU bundles are tens of MB. Carrying even a useful subset would make
  ``pip install forgeloop`` a multi-gigabyte download for the many users who will never run a local
  model at all.

* **It moves weekly.** llama.cpp tags CI builds continuously — thousands of releases a year. A
  vendored binary is stale within days, and "ForgeLoop pins llama.cpp b4879" would mean shipping a
  ForgeLoop release for every llama.cpp release, forever. The licence is not the obstacle (llama.cpp
  is MIT, redistribution is permitted); the *cadence* is.

* **A Python sdist/wheel is the wrong delivery vehicle for a GPU binary.** Wheel platform tags
  describe an OS and a CPU architecture. They cannot say "this one needs a driver >= 525", so pip
  has no mechanism to choose between a CUDA 12 and a Vulkan build, and no mechanism to refuse the
  wrong one. Every project that has tried lands in the same place: separate index URLs, a matrix of
  ``-cu121`` package names, and a support channel full of people who installed the wrong one.

**So: fetch the right prebuilt release on demand, verify it, and keep it in the fleet cache.**
ForgeLoop's job is to make the *choice* — that is what :func:`select_backend` is — and then to make
the fetch safe, resumable, verified and undoable. And because an automatic fetch can always fail
(no network, a corporate proxy, a CI job that never uploaded the Windows asset, an upstream rename
we did not anticipate), **every failure path in this module ends in
:func:`manual_instructions`** — the exact release page, the exact asset name to look for, the exact
directory to unzip it into, and the ``FORGELOOP_LLAMA_SERVER`` escape hatch. Never a dead end.

=================================================================================================
CONSENT
=================================================================================================
:func:`install` takes ``confirm: bool = False`` and **raises** :class:`ConsentRequired` unless the
caller passes ``True``. There is no environment variable, no config key and no "assume yes on a
TTY" heuristic that can flip it. This is deliberate and it is not paranoia: an install downloads
hundreds of megabytes over someone's connection and writes executables to their disk. No ForgeLoop
code path — not a planner, not a recovery ladder, not an agent — can reach that without a human
decision travelling to this function as an argument. :func:`resolve_install` exists so a caller can
find out *exactly* what would be downloaded (asset name, byte count, destination) and show it,
before asking. That is the intended shape:

    plan = resolve_install(hardware=hw)          # no consent needed; nothing is written
    ...show plan.asset.name and plan.asset.size_bytes to the human...
    result = install(hardware=hw, confirm=True)  # consent travels as an argument

=================================================================================================
EXTRACTION IS A SECURITY BOUNDARY
=================================================================================================
We are unpacking an archive fetched over the network into a directory whose contents we will then
*execute*. :func:`safe_extract` therefore implements its own containment check rather than relying
on ``zipfile.extractall`` / ``tarfile.extractall``. Both stdlib helpers are inadequate here, for
different reasons:

* ``tarfile.extractall``'s protection is the ``filter=`` parameter, whose behaviour is
  **version-dependent in a way we cannot pin**: it arrived in 3.12, was backported into later
  3.9-3.11 patch releases (so whether it exists depends on the user's *patch* version, not their
  minor), defaults to ``fully_trusted``-with-a-warning in 3.12/3.13, and only became ``data`` by
  default in 3.14. This package supports 3.10+, so relying on it would make the installer's security
  posture a function of which Python happens to be on the box.
* ``zipfile.extractall`` does sanitise member names — but it does so **silently, by mangling**. A
  member named ``..\\..\\evil.dll`` is quietly rewritten to ``evil.dll`` inside the destination and
  extraction reports success. For unpacking a random archive that is a reasonable default; for
  unpacking a bundle we are about to execute it is exactly backwards, because it destroys the one
  piece of information we most want: *this archive tried to write outside its destination*.

So: members are read and written one at a time, and every member must survive:

* no absolute path (leading ``/``, a ``C:`` drive letter, or a ``\\\\server\\share`` UNC prefix),
* no ``..`` component **after** backslashes are normalised to forward slashes — a member literally
  named ``..\\..\\evil.dll`` is not split into components by POSIX path rules on Linux and is the
  classic bypass of a naive check,
* no symlink and no hard-link member at all, in either format,
* a final resolved path that is still inside the destination.

Link members are refused *outright*, which is stricter than "refuse links that escape". Two reasons,
both practical: llama.cpp's published bundles are flat directories of real files, so a link inside
one is either an escape attempt or a packaging change that a human should look at before we honour
it; and Windows cannot create symlinks without a privilege the dev box does not have, so honouring
them would produce an installer that works on Linux and fails here. The escape case is still
detected *specifically*, so the refusal message can say whether the link merely existed or was
pointing at ``/etc/cron.d``.

There are also two blunt resource caps (:data:`MAX_MEMBERS`, :data:`MAX_TOTAL_BYTES`) against
decompression bombs. They are **policy numbers, not measurements**: the largest real bundle today is
well under 500 MB across ~40 files, and the caps sit an order of magnitude above that.

=================================================================================================
WHAT IS ESTIMATED AND WHAT IS MEASURED
=================================================================================================
In the spirit the rest of this package holds to — nothing here invents a benchmark, and the
judgement calls are labelled:

* The driver → CUDA-major rule (:data:`CUDA12_MIN_DRIVER`, :data:`CUDA11_MIN_DRIVER`) is
  **documented fact** from NVIDIA's compatibility table, not a guess. See :func:`cuda_major_for`.
* The asset-scoring weights (:data:`WEIGHTS`) and :data:`MATCH_FLOOR` are **policy**, chosen so that
  the four naming vintages in ``tests/fixtures/releases/`` all resolve correctly and so that no
  wrong-platform, wrong-arch or wrong-backend asset can clear the floor. They are not derived from
  data and they will need adjusting the next time upstream renames something. The scores are printed
  in every failure message precisely so that when they *are* wrong, the human can see why.
* :data:`INSTALL_SPACE_MULTIPLIER` is a **prior**: the archive and its expansion coexist on disk, and
  llama.cpp bundles are mostly already-compressed DLLs, so 2.4x the asset size is a floor with a
  little slack. It is not a measurement of any particular bundle.
* Which platforms have a prebuilt HIP or SYCL asset (:data:`HIP_PREBUILT_PLATFORMS`,
  :data:`SYCL_PREBUILT_PLATFORMS`) is an **observation about upstream CI that will age**. It only
  affects which backend is *preferred*; :func:`resolve_release` will still find a HIP asset on any
  platform if one appears, and the fallback ladder covers the case where it has not.
* :data:`COMPANION_RULES` — which backends need a second archive from the same release — is another
  **observation about upstream packaging that will age**. Today it holds one row: Windows CUDA needs
  the ``cudart`` bundle. Adding the next one is a data change; see :class:`CompanionRule` for what
  each field decides, including which absences are a failure and which are a shrug.
* :func:`verify_install` is the one part of this module that is genuinely *measured*: it runs the
  binary we just installed and reads what it says about itself. Everything before it is a plan. It
  measures two different things and they are not equally trustworthy — the ``--version`` banner is
  what the build was COMPILED with (best-effort, often silent, never a denial), while
  ``--list-devices`` is what it can REACH on this machine right now. Only the second can fail an
  install, and only in its definitive state: header printed, nothing under it.

=================================================================================================
A BUILD IS NOT ALWAYS ONE FILE
=================================================================================================
On Windows, llama.cpp's CUDA bundle contains ``ggml-cuda.dll`` and does **not** contain the CUDA
runtime it links against. Those DLLs — ``cudart64_*.dll``, ``cublas64_*.dll``,
``cublasLt64_*.dll`` — ship as a separate ``cudart-*`` asset in the same release, roughly 60% larger
than the binaries themselves. Install the first without the second and nothing announces a problem:
llama-server starts, its banner still says ``cuda``, ``--list-devices`` prints ``(none)``, and every
token is generated on the CPU.

That shipped. A machine with an RTX 2060 installed ``llama-b10588-bin-win-cuda-12.4-x64.zip``
(238.9 MB), verified it, and reported success with the line *"It can drive | cpu"*. The companion
(391.4 MB) was never fetched, so the plan understated the download by 62%, the disk check was made
against the wrong number, and the machine ran at a fraction of its speed with nothing to point at.

Three things follow, spread across this module deliberately rather than patched into one function:

* :data:`COMPANION_RULES` makes "this backend needs more than one archive" a table, resolved from
  the same release by the same scorer (:func:`score_asset_name`'s companion mode) and unpacked into
  the same directory through the same :func:`safe_extract`.
* :class:`InstallPlan` counts every asset. The consent text and the disk pre-flight both use the
  total, because that is what the user pays and what the volume has to hold.
* :func:`verify_install` asks the installed binary to enumerate its devices, and a GPU build that
  enumerates none is a FAILED install — :class:`RuntimeUnusable`, which feeds the existing fallback
  ladder, so a CUDA install that cannot see the card becomes a Vulkan install that can.

And because the broken installs already exist on people's disks, :func:`install` detects a directory
that holds the binaries without their companion and completes it in place, fetching only what is
missing.

=================================================================================================
NETWORK SHAPE
=================================================================================================
One injectable ``fetch`` serves the whole module, and it has the shape
:data:`forgeloop.fleet.download.Fetcher` already defines — ``(url, headers=...) -> response`` with
``.status``, ``.headers`` and ``.read(n)``. That is not an accident of taste: :func:`install` hands
the *same* callable to :func:`forgeloop.fleet.download.download`, and a second shape would mean a
second fake in every test and a second place for offline mode to be forgotten. The API response is a
few hundred KB, so reading it whole through a streaming interface costs nothing.

``GITHUB_TOKEN`` is honoured **solely to dodge the 60-requests-per-hour anonymous rate limit**. The
repository is public; no token is required to read it, and an install with no token set works.
Critically, the token is attached to the *API* request only and never to the asset download: release
assets redirect to ``objects.githubusercontent.com``, and forwarding an ``Authorization`` header
across a cross-origin redirect is how credentials leak. :func:`download` is called with no auth
header at all.

``FORGELOOP_OFFLINE`` is honoured for free, because both requests go through
:func:`forgeloop.fleet.download.urlopen_fetch` when no fetcher is injected, and that function
refuses to open a socket when the variable is set.
"""
from __future__ import annotations

import fnmatch
import json
import os
import platform as _platform
import re
import shutil
import stat
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from forgeloop.fleet.cache import cache_root
from forgeloop.fleet.download import (
    DEFAULT_MIN_FREE_MULTIPLIER,
    DownloadError,
    Fetcher,
    ProgressFn,
    check_disk_space,
)
from forgeloop.fleet.download import _status_of as _http_status  # see note below
from forgeloop.fleet.download import download as _download
from forgeloop.fleet.download import urlopen_fetch
from forgeloop.fleet.runtimes import llamacpp as _llamacpp
from forgeloop.fleet.types import FleetError, HardwareProfile, RuntimeProfile
from forgeloop.fleet.util import GIB, MIB, fmt_bytes

# ``_status_of`` is imported rather than re-spelled on purpose. The installer and the downloader
# share one injected ``fetch`` callable, so "what status did this response object report?" must have
# exactly one answer in this package; two four-line implementations would drift the first time a
# test fake grew a ``getcode()`` and only one of them learned about it. (Precedent:
# ``forgeloop.fleet.rank`` imports ``_quant_from_filename`` from ``candidates`` for the same reason.)


# =============================================================================================
# Upstream coordinates
# =============================================================================================
#: The repository. llama.cpp moved from ``ggerganov/llama.cpp`` to ``ggml-org/llama.cpp`` in 2025;
#: GitHub redirects the old path, but we name the current one so error messages point at the page a
#: user will actually land on.
REPO: str = "ggml-org/llama.cpp"

#: The releases API root. ``/latest`` for the newest non-draft, non-prerelease build;
#: ``/tags/<tag>`` for a pinned one.
RELEASES_API: str = f"https://api.github.com/repos/{REPO}/releases"

#: The human page. Printed in every failure message — this is where the manual path starts.
RELEASES_PAGE: str = f"https://github.com/{REPO}/releases"

#: Consulted for a bearer token, purely to raise the API rate limit from 60/hour (anonymous) to
#: 5000/hour. Never forwarded to the asset download. See the module docstring.
TOKEN_ENV: str = "GITHUB_TOKEN"

#: Sent on every request this module makes. Matches the downloader's, so a proxy log shows one
#: client rather than two.
USER_AGENT: str = "forgeloop-fleet/1 (+https://github.com/forgeloop)"

#: The environment variable that lets a user point ForgeLoop at a llama-server it did not install.
#: Owned by the llama.cpp adapter; re-exported here because every manual-fallback message ends with
#: it and a second spelling would be a support ticket.
BINARY_ENV_VAR: str = _llamacpp.BINARY_ENV_VAR

#: Runtime directory name under ``<cache_root>/runtime``. One runtime per subdirectory, so a future
#: vLLM installer lands beside this one instead of on top of it.
RUNTIME_NAME: str = "llama.cpp"

#: Records which installed version ``<cache_root>/bin`` currently points at. A file, not an
#: inference from the directory contents, because the bin directory holds hard links whose origin is
#: not recoverable from the filesystem on any platform we support.
ACTIVE_MARKER: str = "active.json"

#: Timeout for the releases API request, in seconds. Short: this is one small JSON GET, and a user
#: staring at a hung CLI is worse than a user told to retry.
API_TIMEOUT_S: float = 20.0


# =============================================================================================
# Errors — all derive from FleetError, so one ``except FleetError`` still catches the fleet.
# =============================================================================================
class InstallError(FleetError):
    """A runtime could not be installed. Base for the specific failures below.

    Every instance carries a ``manual`` attribute holding :func:`manual_instructions` output for the
    backend and platform that was being attempted, and that text is already part of ``str(exc)``.
    That is the module's central promise: an automatic failure is never a dead end, it is a
    handover."""

    def __init__(self, message: str, *, manual: str = "") -> None:
        self.manual = manual
        super().__init__(f"{message}\n\n{manual}" if manual else message)


class ConsentRequired(InstallError):
    """:func:`install` was called without ``confirm=True``. Nothing was downloaded or written."""


class AssetNotFound(InstallError):
    """No release asset scored above :data:`MATCH_FLOOR`.

    The message names what was looked for AND lists every asset name actually seen, with its score,
    so a user reading the error can pick the right file by hand from the release page — which is the
    entire point of failing this way instead of with a ``KeyError``."""


class CompanionAssetNotFound(AssetNotFound):
    """The primary asset was found, but a companion this backend REQUIRES is not in the release.

    A subclass of :class:`AssetNotFound` on purpose, and the reason is worth stating because it
    looks at first like a different kind of problem. It is not: a Windows CUDA bundle without its
    ``cudart`` archive is not a build ForgeLoop can install, in exactly the same sense as a release
    that never published a CUDA bundle at all. Making it the same exception means the fallback
    ladder and :func:`resolve_install` step past this rung to the next one without either of them
    growing a second case — the user ends up on Vulkan, which works, instead of on a CUDA install
    that would report success and generate every token on the CPU.

    ``rule`` carries the :class:`CompanionRule` that went unsatisfied, so a caller can say which
    file is missing without re-deriving it from the message."""

    def __init__(self, message: str, *, manual: str = "",
                 rule: Optional["CompanionRule"] = None) -> None:
        self.rule = rule
        super().__init__(message, manual=manual)


class ExtractionRefused(InstallError):
    """An archive member violated the containment rules in :func:`safe_extract`.

    Raised *before* anything is written for that member. Treat it as a security event: a llama.cpp
    release asset has no legitimate reason to contain an absolute path, a ``..`` traversal or a
    symlink."""


class RuntimeUnusable(InstallError):
    """The binary was installed but will not execute here.

    Carries ``cause`` (a short machine-readable slug from :func:`diagnose_failure`) and
    ``next_fallback`` (the next :class:`BackendSpec` on the ladder, or ``None`` at the bottom), so a
    caller can walk the ladder instead of re-deriving it. This exists so that "wrong backend" is a
    recoverable state and not an ``OSError`` traceback."""

    def __init__(self, message: str, *, manual: str = "", cause: str = "unknown",
                 next_fallback: Optional["BackendSpec"] = None) -> None:
        self.cause = cause
        self.next_fallback = next_fallback
        super().__init__(message, manual=manual)


# =============================================================================================
# Backends
# =============================================================================================
#: Every backend name this module understands. ``cpu`` is not a fallback of last resort so much as
#: a first-class answer: on a machine with no GPU it is the *correct* choice, and on a machine whose
#: GPU we cannot drive it is the only choice that will actually start.
BACKENDS: Tuple[str, ...] = ("cuda", "hip", "sycl", "vulkan", "metal", "cpu")

#: CPU ISA tiers in ascending capability order, spelled the way llama.cpp's asset names spell them.
#: A binary built for a tier ABOVE the machine's dies with SIGILL/0xC000001D on the first kernel it
#: executes, which is why :func:`score_asset_name` treats "asset ISA above requested" as fatal
#: rather than as a preference.
ISA_TIERS: Tuple[str, ...] = ("noavx", "avx", "avx2", "avx512")

#: :attr:`CpuInfo.isa_tier` speaks a slightly different vocabulary (it knows about ``amx`` and
#: ``neon``, which llama.cpp has never shipped a separate x86 build for). ``amx`` maps to
#: ``avx512`` because an AMX CPU is an AVX-512 CPU and that is the highest published tier; ``neon``
#: and ``baseline`` map to ``""`` meaning "no ISA token applies" — on arm64 the architecture *is*
#: the tier, and on a pre-AVX x86 the answer is the ``noavx`` build.
ISA_FROM_TIER: Dict[str, str] = {
    "amx": "avx512",
    "avx512": "avx512",
    "avx2": "avx2",
    "avx": "avx",
    "neon": "",
    "baseline": "noavx",
}

#: Platforms for which upstream CI publishes a prebuilt HIP/ROCm bundle. An OBSERVATION about
#: upstream that will age: as of the naming vintages this module was written against, Windows gets a
#: ``win-hip-x64`` asset and Linux does not (ROCm users on Linux are expected to build, or to use
#: the Vulkan build, which needs only the AMD driver). Preferring HIP on a platform that has no HIP
#: asset would not be ambitious, it would be a guaranteed :class:`AssetNotFound`.
HIP_PREBUILT_PLATFORMS: Tuple[str, ...] = ("win",)

#: Same, for SYCL. The extra reason to be conservative here: a SYCL build needs the Intel oneAPI
#: runtime installed separately, which is a second install ForgeLoop cannot perform; the Vulkan
#: build needs nothing but the GPU driver the user already has.
SYCL_PREBUILT_PLATFORMS: Tuple[str, ...] = ("win",)


@dataclass(frozen=True)
class BackendSpec:
    """One concrete build target: a backend, plus the sub-selection that backend needs.

    ``cuda_major`` is meaningful only for ``cuda`` (which CUDA major branch the build was compiled
    against — see :func:`cuda_major_for`); ``isa`` only for ``cpu``. Frozen and hashable so it can
    be a dict key and so a ladder cannot be mutated out from under a caller mid-walk."""

    backend: str
    cuda_major: Optional[int] = None
    isa: str = ""

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise FleetError(
                f"BackendSpec: unknown backend {self.backend!r} (known: {list(BACKENDS)})")
        if self.isa and self.isa not in ISA_TIERS:
            raise FleetError(
                f"BackendSpec: unknown ISA tier {self.isa!r} (known: {list(ISA_TIERS)})")

    @property
    def label(self) -> str:
        """A short, filesystem-safe, round-trippable name: ``cuda12``, ``cpu-avx2``, ``vulkan``.

        Used as the second half of the install directory name (``b4879-cuda12``), so it must contain
        nothing a filesystem objects to and must parse back through :meth:`parse` unchanged — a
        directory whose name cannot be read back is an install that cannot be uninstalled."""
        if self.backend == "cuda" and self.cuda_major:
            return f"cuda{int(self.cuda_major)}"
        if self.backend == "cpu" and self.isa:
            return f"cpu-{self.isa}"
        return self.backend

    @classmethod
    def parse(cls, text: Union[str, "BackendSpec"]) -> "BackendSpec":
        """Inverse of :attr:`label`, and tolerant of the spellings a human types on a command line.

        ``cuda12``/``cuda-12``/``cu12`` all mean CUDA major 12; ``rocm`` means ``hip`` (llama.cpp
        calls the backend HIP and everyone calls the stack ROCm); a bare ISA name like ``avx2`` means
        the CPU build for that tier. Unknown text raises rather than silently degrading to ``cpu``:
        installing a CPU build for someone who asked for ``cuda13`` and mistyped is a 30x slowdown
        they would have no way to notice."""
        if isinstance(text, BackendSpec):
            return text
        raw = str(text or "").strip().lower().replace("_", "-")
        if not raw:
            raise FleetError("BackendSpec.parse: empty backend name")
        if raw in ISA_TIERS:
            return cls("cpu", isa=raw)
        if raw in ("rocm", "hipblas"):
            return cls("hip")
        if raw in ("oneapi",):
            return cls("sycl")
        m = re.match(r"^(?:cuda|cu)-?(\d{1,2})?(?:\.\d+)*$", raw)
        if m:
            major = int(m.group(1)) if m.group(1) else None
            return cls("cuda", cuda_major=major)
        m = re.match(r"^cpu-(.+)$", raw)
        if m and m.group(1) in ISA_TIERS:
            return cls("cpu", isa=m.group(1))
        if raw in BACKENDS:
            return cls(raw)
        raise FleetError(
            f"BackendSpec.parse: unknown backend {text!r}; expected one of {list(BACKENDS)} "
            f"(optionally 'cuda12'/'cuda11' or 'cpu-avx2'), or an ISA tier {list(ISA_TIERS)}")


@dataclass(frozen=True)
class BackendChoice:
    """The decision :func:`select_backend` returns: what to install, what to try next, and why.

    ``fallbacks`` is ordered and it is *real* — every rung is a build that upstream actually
    publishes for this platform and that could plausibly succeed where the rung above it failed. A
    ladder padded with rungs that cannot exist (a Linux HIP asset, a second CUDA major on a driver
    too old for the first) would turn one honest failure into four slow ones, so this module leaves
    those rungs out and says so in ``why``.

    ``why`` is a human sentence, not a debug string; it is what the CLI prints under "ForgeLoop will
    install the CUDA 12 build because ...". If a user disagrees with the choice, ``why`` is the text
    that has to have been wrong."""

    spec: BackendSpec
    fallbacks: Tuple[BackendSpec, ...] = ()
    why: str = ""
    notes: Tuple[str, ...] = ()

    @property
    def backend(self) -> str:
        """The chosen backend name (``"cuda"``, ``"vulkan"``, ...)."""
        return self.spec.backend

    @property
    def label(self) -> str:
        """The chosen build's short label (``"cuda12"``, ``"cpu-avx2"``, ...)."""
        return self.spec.label

    @property
    def ladder(self) -> Tuple[BackendSpec, ...]:
        """``(chosen,) + fallbacks`` — the full ordered list of things to try, best first."""
        return (self.spec,) + tuple(self.fallbacks)

    def next_after(self, spec: BackendSpec) -> Optional[BackendSpec]:
        """The rung below ``spec`` on this ladder, or ``None`` if ``spec`` is the last (or absent).

        Returning ``None`` for an unknown ``spec`` rather than raising is deliberate: a caller that
        installed an explicitly-overridden backend and then hit a verification failure should be
        told "there is nothing further to try automatically" and handed the manual instructions,
        not given a second exception on top of the first."""
        rungs = self.ladder
        for i, rung in enumerate(rungs):
            if rung == spec:
                return rungs[i + 1] if i + 1 < len(rungs) else None
        return None


# =============================================================================================
# Driver -> CUDA runtime compatibility
# =============================================================================================
#: Minimum NVIDIA driver ``(major, minor)`` that can run a **CUDA 12.x** runtime: 525.60 on Linux,
#: 527.41 on Windows. From NVIDIA's "CUDA Toolkit and Corresponding Driver Versions" table — this is
#: documented fact, not a ForgeLoop estimate.
CUDA12_MIN_DRIVER: Dict[str, Tuple[int, int]] = {"windows": (527, 41), "": (525, 60)}

#: Same for **CUDA 11.x**: 450.80 on Linux, 452.39 on Windows.
CUDA11_MIN_DRIVER: Dict[str, Tuple[int, int]] = {"windows": (452, 39), "": (450, 80)}

#: CUDA 12.0 removed support for compute capability 3.5 and 3.7 (Kepler). A GPU below 5.0 must take
#: the CUDA 11 build; below 3.5 no CUDA build will load it at all and Vulkan is the answer.
CUDA12_MIN_COMPUTE: float = 5.0
CUDA_MIN_COMPUTE: float = 3.5

#: The newest CUDA major this module has a driver threshold for — the largest branch above.
#: :func:`cuda_major_for` cannot return more than this, so ``spec.cuda_major == MAX_KNOWN_CUDA_MAJOR``
#: means "at least this new", NOT "exactly this new". That distinction is load-bearing in
#: :func:`score_asset_name`: an asset naming a branch ABOVE this one is evidence that ForgeLoop's
#: table is stale, not that the user's driver is too old, and the two must not be scored the same
#: way. Add a ``CUDA13_MIN_DRIVER`` and this number moves with it.
MAX_KNOWN_CUDA_MAJOR: int = 12


def _compute_capability(gpu: Any) -> Optional[float]:
    """A GPU's compute capability as a number, or ``None`` when it was not readable.

    One parser, because two would disagree: :func:`cuda_major_for` decides WHICH CUDA branch on this
    value and :func:`select_backend` explains WHY in words, and a note that contradicts the decision
    it is explaining is worse than no note."""
    raw = str(getattr(gpu, "compute_capability", "") or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def parse_driver_version(text: str) -> Optional[Tuple[int, int]]:
    """``"550.54.14"`` / ``"566.36"`` -> ``(550, 54)`` / ``(566, 36)``; unparseable -> ``None``.

    Only the first two components are kept, because that is the granularity NVIDIA's compatibility
    table is expressed in and the third component never changes an answer. ``None`` means "we could
    not tell", which is a real state on a locked-down box, and callers must treat it as unknown
    rather than as zero — a zero would read as "ancient driver" and route a modern 4090 to the CPU
    build."""
    m = re.search(r"(\d{1,4})\.(\d{1,3})", str(text or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def cuda_major_for(driver_version: str, os_name: str = "",
                   compute_capability: str = "") -> Optional[int]:
    """Which CUDA major branch this driver can run: ``12``, ``11``, or ``None`` for neither.

    **The rule, stated once so the rest of the module can just call this.** NVIDIA drivers are
    backward compatible and not forward compatible: a driver ships support for one CUDA major branch
    and every older one, so *a newer driver runs older CUDA runtimes, never the reverse*. A CUDA 12
    build on a 470 driver fails at load with ``CUDA driver version is insufficient for CUDA runtime
    version``; a CUDA 11 build on a 570 driver runs perfectly. That asymmetry is the whole reason
    this function prefers the highest branch the driver admits and the fallback ladder only ever
    descends.

    Within a major branch, *minor version compatibility* applies: a runtime built against 12.8 runs
    on any driver that supports 12.0. llama.cpp's Windows CUDA bundles ship the CUDA runtime
    alongside the binary, so the only question that matters is the MAJOR, which is why nothing here
    tries to match ``12.4`` against ``12.6``.

    Thresholds are :data:`CUDA12_MIN_DRIVER` / :data:`CUDA11_MIN_DRIVER`, per-OS because Windows and
    Linux driver numbering diverged for the same CUDA release (527.41 vs 525.60).

    ``compute_capability`` is consulted second: CUDA 12 dropped Kepler, so an sm_35 card with a
    brand-new driver still needs the CUDA 11 build. Below sm_35 no CUDA build applies.

    An unparseable ``driver_version`` returns ``12``. That is a *choice*, and it is defensible: every
    NVIDIA driver released since December 2022 supports CUDA 12, so on a machine where we found an
    NVIDIA GPU but could not read a version, 12 is overwhelmingly the right guess — and if it is
    wrong, the CUDA 11 rung is directly below it on the ladder and the failure is recoverable within
    one retry. :func:`select_backend` records the assumption in ``why`` so it is never silent."""
    system = (os_name or "").strip().lower()
    key = "windows" if system.startswith("win") else ""
    cc: Optional[float] = None
    raw_cc = str(compute_capability or "").strip()
    if raw_cc:
        try:
            cc = float(raw_cc)
        except ValueError:
            cc = None
    if cc is not None and cc < CUDA_MIN_COMPUTE:
        return None

    parsed = parse_driver_version(driver_version)
    if parsed is None:
        # Unknown driver: assume the modern branch, unless the card itself rules it out.
        return 11 if (cc is not None and cc < CUDA12_MIN_COMPUTE) else 12
    if parsed >= CUDA12_MIN_DRIVER[key] and not (cc is not None and cc < CUDA12_MIN_COMPUTE):
        return 12
    if parsed >= CUDA11_MIN_DRIVER[key]:
        return 11
    return None


# =============================================================================================
# Platform tags
# =============================================================================================
#: Asset-name platform tokens -> our canonical platform. Upstream has spelled the same three
#: platforms several ways over the years and will again; aliases are the cheapest possible
#: insurance and cost nothing when unused.
PLATFORM_ALIASES: Dict[str, str] = {
    "win": "win", "windows": "win", "win32": "win", "win64": "win", "mingw": "win", "msvc": "win",
    "ubuntu": "ubuntu", "linux": "ubuntu", "debian": "ubuntu",
    "macos": "macos", "mac": "macos", "osx": "macos", "darwin": "macos",
}

#: Asset-name arch tokens -> our canonical arch.
ARCH_ALIASES: Dict[str, str] = {
    "x64": "x64", "x86-64": "x64", "x86_64": "x64", "amd64": "x64", "x86": "x64", "i686": "x64",
    "arm64": "arm64", "aarch64": "arm64", "arm": "arm64",
}

#: Backends whose absence from an asset name is *evidence of that backend* rather than evidence of a
#: CPU build. macOS is the only case: there is no macOS bundle without Metal, so upstream has never
#: needed to write the word in a filename. Getting this wrong would make every Apple Silicon install
#: fail with "no asset matched metal".
IMPLICIT_BACKENDS: Dict[str, Tuple[str, ...]] = {"macos": ("metal", "cpu")}


def platform_tag(hardware: Optional[HardwareProfile] = None, *,
                 system: Optional[str] = None, machine: Optional[str] = None) -> str:
    """The ``"<platform>-<arch>"`` tag an asset name must agree with: ``win-x64``, ``macos-arm64``.

    Derived from a :class:`HardwareProfile` when one is given (``os_name`` and ``cpu.arch``, both of
    which the profiler fills in on every platform), and from the running interpreter otherwise. The
    explicit ``system``/``machine`` overrides exist so one machine's test suite can exercise all
    three platforms' rules — this function must never be the reason a Linux behaviour is untested on
    the Windows dev box.

    An unrecognised platform falls back to ``ubuntu``, and an unrecognised architecture to ``x64``.
    Both are the majority case and both are *visible* failures rather than silent ones: the wrong
    tag produces an :class:`AssetNotFound` listing every real asset name, which is exactly the
    message a user on an exotic platform needs."""
    if hardware is not None:
        raw_system = system if system is not None else (hardware.os_name or "")
        raw_machine = machine if machine is not None else (hardware.cpu.arch or "")
    else:
        raw_system = system if system is not None else sys.platform
        raw_machine = machine if machine is not None else _platform.machine()

    s = str(raw_system or "").strip().lower()
    if s.startswith("win") or s == "nt":
        plat = "win"
    elif s.startswith("darwin") or s.startswith("mac") or s == "osx":
        plat = "macos"
    else:
        plat = "ubuntu"

    m = str(raw_machine or "").strip().lower().replace(" ", "")
    if m in ("arm64", "aarch64") or m.startswith("armv8") or m.startswith("arm64"):
        arch = "arm64"
    else:
        arch = "x64"
    return f"{plat}-{arch}"


#: Private alias for :func:`platform_tag`. Several public functions below take a ``platform_tag``
#: PARAMETER (it is part of their signature and the name is right) and still need to ask the machine
#: for its own tag as a default — inside those bodies the parameter shadows the function. Aliasing
#: is the least-bad fix: renaming the parameter would make the public API read wrong, and renaming
#: the function would break every other module that imports it.
_detect_platform_tag = platform_tag


def split_platform_tag(tag: str) -> Tuple[str, str]:
    """``"win-x64"`` -> ``("win", "x64")``. Raises :class:`FleetError` on anything else.

    Strict, because a malformed tag would otherwise silently disable the platform component of the
    score and let a macOS asset win on a Windows box."""
    parts = str(tag or "").strip().lower().split("-")
    if len(parts) != 2 or parts[0] not in PLATFORM_ALIASES.values() or parts[1] not in ("x64", "arm64"):
        raise FleetError(
            f"platform tag {tag!r} is not '<platform>-<arch>' with platform in "
            f"{sorted(set(PLATFORM_ALIASES.values()))} and arch in ['x64', 'arm64']")
    return parts[0], parts[1]


# =============================================================================================
# select_backend — the decision
# =============================================================================================
def _cpu_spec(hardware: HardwareProfile) -> BackendSpec:
    """The CPU build this machine's ISA tier calls for. See :data:`ISA_FROM_TIER`."""
    return BackendSpec("cpu", isa=ISA_FROM_TIER.get(hardware.cpu.isa_tier, ""))


def _cpu_ladder(hardware: HardwareProfile) -> Tuple[BackendSpec, ...]:
    """The CPU build, then every *lower* ISA tier, best first.

    A real ladder, not padding: the one way a correctly-chosen CPU build fails is that the ISA
    detection was optimistic (a hypervisor masking AVX-512, a CPU that reports the flag but has it
    fused off, a downclock-on-AVX512 policy that makes the kernel trap), and every one of those is
    fixed by dropping a tier. Ascending tiers are never offered, because a build above the machine's
    tier does not run slowly — it dies on an illegal instruction."""
    spec = _cpu_spec(hardware)
    if not spec.isa:
        return (spec,)
    idx = ISA_TIERS.index(spec.isa)
    return tuple(BackendSpec("cpu", isa=t) for t in reversed(ISA_TIERS[: idx + 1]))


def select_backend(hardware: HardwareProfile) -> BackendChoice:
    """Pick the llama.cpp build for this machine. PURE — profile in, decision out, no I/O.

    Every branch, and the reason it is that way:

    * **NVIDIA with a CUDA-capable driver -> a CUDA build.** The major comes from
      :func:`cuda_major_for`, i.e. from NVIDIA's own driver/runtime compatibility table, because a
      driver runs its own CUDA branch and every older one but never a newer one. So the ladder
      descends: CUDA 12 -> CUDA 11 (only when the driver actually supports 12, since a 470 driver
      that cannot run 12 has no business being offered it) -> Vulkan -> CPU. Vulkan is on an NVIDIA
      ladder deliberately: it is slower, but it needs only the graphics driver, so it is the rung
      that still works when the CUDA runtime is the thing that is broken.
    * **NVIDIA with a driver too old for either branch -> Vulkan.** Not CUDA-and-hope: a CUDA build
      on an insufficient driver fails at *model load*, minutes in, after a multi-hundred-megabyte
      download.
    * **AMD -> HIP where upstream publishes one, else Vulkan.** Today that means HIP on Windows and
      Vulkan on Linux (:data:`HIP_PREBUILT_PLATFORMS`). Vulkan on an AMD card is a genuinely good
      answer, not a consolation prize — it needs only the driver the user already installed, where
      HIP needs a matching ROCm stack.
    * **Intel -> SYCL where upstream publishes one, else Vulkan.** Same shape, with an extra reason
      to be conservative: a SYCL build needs the Intel oneAPI runtime installed separately, and
      ForgeLoop cannot install it. Vulkan needs nothing.
    * **Apple Silicon -> the macOS arm64 build.** Metal is compiled in; there is no macOS build
      without it and no separate Metal asset to choose. Consequently this is the one branch with an
      EMPTY fallback list, and that is honest rather than lazy: recovering from a Metal failure on
      macOS is a launch-flag change (``-ngl 0`` on the same binary), not a different download, and
      offering a phantom second download would waste the user's time to arrive back here.
    * **Any other GPU, or a GPU we could not identify -> Vulkan.** Vulkan is the universal backend:
      Intel iGPUs, Qualcomm Adreno, Mesa on anything, an NVIDIA card whose driver we failed to read.
      If a GPU is present at all, Vulkan is more likely to help than the CPU build.
    * **No GPU -> the CPU build matched to the ISA tier**, with lower tiers below it.

    **What this function deliberately does NOT decide.** It picks a *binary*, not a plan. Whether to
    offload layers to a weak integrated GPU, how many, and at what context is the planner's job
    (:mod:`forgeloop.fleet.candidates`, :mod:`forgeloop.fleet.plan`) and depends on measurements this
    function does not have. A Vulkan build happily runs entirely on the CPU with ``-ngl 0``, so
    choosing Vulkan for a machine with a feeble iGPU costs nothing and keeps the option open. That
    is why there is no "the iGPU is too small, install the CPU build" branch here — it would be a
    performance judgement made in the wrong module with the wrong information.

    Multi-GPU: the decision follows :attr:`HardwareProfile.primary_gpu` (most total VRAM), and any
    other vendor present is recorded in ``notes`` rather than silently ignored. llama.cpp binaries
    are single-backend, so a mixed NVIDIA+AMD box genuinely has to pick one, and picking the biggest
    card is the choice that leaves the most VRAM usable."""
    notes: List[str] = []
    gpus = list(hardware.gpus or [])
    tag = platform_tag(hardware)
    plat, arch = split_platform_tag(tag)
    cpu_ladder = _cpu_ladder(hardware)
    cpu_first = cpu_ladder[0]

    vendors = {(g.vendor or "").strip().lower() for g in gpus if (g.vendor or "").strip()}
    if len(vendors) > 1:
        notes.append(
            f"this machine has GPUs from more than one vendor ({', '.join(sorted(vendors))}); "
            f"a llama.cpp binary carries one backend, so the largest card decides")

    # ---- No GPU at all -----------------------------------------------------------------------
    primary = hardware.primary_gpu
    if primary is None:
        isa_note = (f"the {cpu_first.isa} build" if cpu_first.isa
                    else "the plain build (this architecture has no ISA-split builds)")
        return BackendChoice(
            spec=cpu_first,
            fallbacks=cpu_ladder[1:],
            why=(f"no GPU was detected, so ForgeLoop will install the CPU build for {tag}. The CPU "
                 f"reports the {hardware.cpu.isa_tier} instruction-set tier, which selects "
                 f"{isa_note}; recent llama.cpp releases ship a single CPU bundle that picks the "
                 f"right kernels at runtime, and either shape is matched."),
            notes=tuple(notes),
        )

    vendor = (primary.vendor or "").strip().lower()
    name = (primary.name or "").strip()
    backend_hint = (primary.backend or "").strip().lower()

    # ---- Apple Silicon (and Intel Macs) ------------------------------------------------------
    if plat == "macos" or vendor.startswith("apple") or backend_hint == "metal":
        return BackendChoice(
            spec=BackendSpec("metal"),
            fallbacks=(),
            why=(f"this is macOS ({tag}), where Metal is compiled into the only binary upstream "
                 f"publishes — there is no separate Metal asset to choose and no macOS build "
                 f"without it. The fallback list is empty on purpose: if Metal misbehaves on "
                 f"{name or 'this GPU'} the fix is to launch the same binary with zero GPU layers, "
                 f"not to download a different one."),
            notes=tuple(notes),
        )

    # ---- NVIDIA ------------------------------------------------------------------------------
    if vendor.startswith("nvidia") or backend_hint == "cuda":
        major = cuda_major_for(primary.driver_version, hardware.os_name, primary.compute_capability)
        driver = (primary.driver_version or "").strip()
        if major is None:
            return BackendChoice(
                spec=BackendSpec("vulkan"),
                fallbacks=cpu_ladder,
                why=(f"{name or 'this NVIDIA GPU'} was found, but its driver "
                     f"({driver or 'version unreadable'}) is below the minimum for even the CUDA 11 "
                     f"runtime ({CUDA11_MIN_DRIVER['windows' if plat == 'win' else '']!r}), or the "
                     f"card's compute capability is below {CUDA_MIN_COMPUTE}. A CUDA build would "
                     f"download several hundred megabytes and then fail at model load, so ForgeLoop "
                     f"will install the Vulkan build, which needs only the graphics driver."),
                notes=tuple(notes + ["updating the NVIDIA driver would make a CUDA build usable and "
                                     "is worth doing before accepting Vulkan speeds"]),
            )
        spec = BackendSpec("cuda", cuda_major=major)
        rungs: List[BackendSpec] = []
        if major == 12:
            # Only offer CUDA 11 when the driver is new enough for 12 — a driver that supports 12
            # supports 11 by definition. The reverse rung would be a guaranteed second failure.
            rungs.append(BackendSpec("cuda", cuda_major=11))
        rungs.append(BackendSpec("vulkan"))
        rungs.extend(cpu_ladder)
        if not driver:
            notes.append(
                "the NVIDIA driver version could not be read, so CUDA 12 is an ASSUMPTION (every "
                "driver released since December 2022 supports it). If the binary refuses to start, "
                "the CUDA 11 build is the next rung and costs one retry.")
        if major == 11:
            # WHY the answer is CUDA 11 decides what the user should do about it, and the two
            # reasons have opposite fixes: an old card cannot be fixed, an old driver is a
            # ten-minute download. This note used to fire on compute capability whenever the answer
            # was 11 and a capability had been read AT ALL — printing "compute capability 8.6 is
            # below 5.0" on an Ampere card with a 2021 driver, which is arithmetically false and
            # sends the reader shopping for a GPU they already have.
            cc = _compute_capability(primary)
            if cc is not None and cc < CUDA12_MIN_COMPUTE:
                notes.append(
                    f"compute capability {cc} is below {CUDA12_MIN_COMPUTE}, which CUDA 12 dropped "
                    f"(Kepler), so the CUDA 11 build is the highest branch this card can use")
            elif driver:
                notes.append(
                    f"this card could use CUDA 12; the driver ({driver}) is what cannot. Updating "
                    f"the NVIDIA driver would move it up a rung, and is worth doing before "
                    f"accepting CUDA 11 — several llama.cpp releases no longer publish a CUDA 11 "
                    f"build at all")
        return BackendChoice(
            spec=spec,
            fallbacks=tuple(rungs),
            why=(f"{name or 'an NVIDIA GPU'} with driver {driver or 'unknown'} supports the CUDA "
                 f"{major} runtime, so ForgeLoop will install the CUDA {major} build. NVIDIA drivers "
                 f"run their own CUDA branch and every older one but never a newer one, so the "
                 f"ladder below this only descends: "
                 f"{' -> '.join(r.label for r in rungs) or 'nothing'}."),
            notes=tuple(notes),
        )

    # ---- AMD ---------------------------------------------------------------------------------
    if (vendor.startswith("amd") or vendor.startswith("advanced micro")
            or backend_hint in ("rocm", "hip")):
        if plat in HIP_PREBUILT_PLATFORMS:
            return BackendChoice(
                spec=BackendSpec("hip"),
                fallbacks=(BackendSpec("vulkan"),) + cpu_ladder,
                why=(f"{name or 'an AMD GPU'} on {plat}, where upstream publishes a prebuilt HIP "
                     f"(ROCm) bundle. HIP is the faster path when the ROCm runtime is present; if it "
                     f"is not, the Vulkan build below it needs nothing but the AMD display driver."),
                notes=tuple(notes),
            )
        return BackendChoice(
            spec=BackendSpec("vulkan"),
            fallbacks=cpu_ladder,
            why=(f"{name or 'an AMD GPU'} was found, but upstream publishes no prebuilt HIP/ROCm "
                 f"bundle for {plat} — ROCm users there are expected to build llama.cpp themselves. "
                 f"The Vulkan build is a first-class answer on AMD hardware and needs only the "
                 f"driver already installed."),
            notes=tuple(notes + [
                f"if you have a ROCm toolchain and want the HIP build, build it and point "
                f"{BINARY_ENV_VAR} at the result; ForgeLoop will use it"]),
        )

    # ---- Intel -------------------------------------------------------------------------------
    if vendor.startswith("intel") or backend_hint == "sycl":
        if plat in SYCL_PREBUILT_PLATFORMS:
            return BackendChoice(
                spec=BackendSpec("sycl"),
                fallbacks=(BackendSpec("vulkan"),) + cpu_ladder,
                why=(f"{name or 'an Intel GPU'} on {plat}, where upstream publishes a prebuilt SYCL "
                     f"bundle. SYCL is the faster path on Arc, but it needs the Intel oneAPI runtime "
                     f"installed separately — ForgeLoop cannot install that for you, so the Vulkan "
                     f"build sits directly below it and needs only the graphics driver."),
                notes=tuple(notes),
            )
        return BackendChoice(
            spec=BackendSpec("vulkan"),
            fallbacks=cpu_ladder,
            why=(f"{name or 'an Intel GPU'} was found, but upstream publishes no prebuilt SYCL "
                 f"bundle for {plat}, and a SYCL build would also require the oneAPI runtime. The "
                 f"Vulkan build works on Intel Arc and on Intel integrated graphics with nothing but "
                 f"the driver."),
            notes=tuple(notes),
        )

    # ---- Something else ----------------------------------------------------------------------
    return BackendChoice(
        spec=BackendSpec("vulkan"),
        fallbacks=cpu_ladder,
        why=(f"a GPU was detected ({name or vendor or 'vendor unknown'}) that ForgeLoop does not "
             f"have a dedicated backend rule for, so it will install the Vulkan build — the one "
             f"backend that runs on essentially any GPU with a modern driver. If Vulkan will not "
             f"start, the CPU build below it always will."),
        notes=tuple(notes + [
            "an unrecognised GPU vendor usually means the detector could not reach a vendor tool; "
            "`forgeloop fleet scan` shows what it did and did not see"]),
    )


# =============================================================================================
# Asset name scoring
#
# NEVER an equality test. Upstream has renamed these files repeatedly (`win` -> `windows`,
# `ubuntu` -> `linux`, `cu12.2.0` -> `cu12.4` -> `12.8`, four ISA builds collapsed into one `cpu`
# build) and will again. A scorer over tokens degrades into "no confident match, here is what I
# saw"; an equality test degrades into a crash on a release nobody has looked at yet.
# =============================================================================================
#: Score contributions. Policy numbers — see the module docstring's estimated-vs-measured section.
#: The signs are the load-bearing part: everything that would put a binary on disk that CANNOT run
#: here (wrong platform, wrong architecture, an ISA above this CPU's) is negative enough that no
#: accumulation of positives can lift it over :data:`MATCH_FLOOR`.
WEIGHTS: Dict[str, float] = {
    "platform_match": 40.0,
    "platform_mismatch": -60.0,
    "platform_absent": 0.0,
    "arch_match": 20.0,
    "arch_mismatch": -40.0,
    "arch_absent": 6.0,
    "backend_match": 30.0,
    "backend_mismatch": -30.0,
    "backend_implicit": 24.0,     # no accelerator token, and none was wanted (cpu / macOS metal)
    "backend_missing": -25.0,     # no accelerator token, but one WAS wanted -> this is the CPU build
    "backend_unwanted": -25.0,    # an accelerator token, but the CPU build was wanted
    "cuda_major_match": 15.0,
    "cuda_major_mismatch": -12.0,   # the asset is an OLDER major: newer drivers still run it
    "cuda_major_too_new": -45.0,    # the asset needs a newer driver than this machine has
    "cuda_version_absent": -6.0,
    "isa_match": 12.0,
    "isa_generic": 9.0,           # the modern single `cpu` bundle with runtime dispatch
    "isa_lower_step": -3.0,       # per tier below the machine's: runs, just leaves speed on the table
    "isa_higher": -45.0,          # would die on an illegal instruction
    "isa_absent": 4.0,
    "llama_prefix": 5.0,
    "bin_token": 2.0,
    "unknown_token": -0.5,
    "unknown_token_floor": -3.0,
    # -- companion-only terms (see CompanionRule). They are in the same table because a companion is
    # scored by the same function; a second weights dict would be a second matcher wearing a hat.
    "companion_version_match": 15.0,
    "companion_version_mismatch": -60.0,   # cudart 13.3 beside CUDA 12.4 binaries loads nothing
    "companion_version_absent": -20.0,     # the family, but no version to check against
}

#: The confidence gate. An asset must score above this to be installed. Calibrated so that the
#: *weakest legitimate* match — correct platform, no arch token, the right implicit backend — clears
#: it comfortably (0 + 6 + 24 + 5 + 2 = 37 does NOT, which is why ``arch_absent`` alone is not
#: enough and a platform token is effectively required), while every wrong-platform, wrong-arch,
#: wrong-backend or too-new-ISA asset lands far below. When nothing clears it, that is not a bug: it
#: is the module refusing to guess, and :class:`AssetNotFound` hands the job to the human with every
#: name and score it saw.
MATCH_FLOOR: float = 60.0

#: Archive extensions we can actually open. Anything else is not a candidate at any score — a
#: ``.exe`` installer or a ``.7z`` is not something :func:`safe_extract` can unpack, and pretending
#: otherwise would trade a clear "no match" for a confusing "unsupported archive" three steps later.
ARCHIVE_SUFFIXES: Tuple[str, ...] = (".zip", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")

#: Name fragments that identify an asset as something OTHER than the server bundle, regardless of
#: how well its tokens match. ``cudart-llama-bin-win-cu12.4-x64.zip`` is the CUDA runtime DLL
#: side-bundle: it contains ``cudart64_12.dll`` and friends and no ``llama-server.exe``, it is the
#: largest file in the release, and it matches every token a CUDA search looks for. It is the single
#: most likely thing a naive matcher installs by mistake.
#: (``xcframework`` is Apple's multi-architecture *library* bundle for embedding llama.cpp in an
#: app; it contains no executable. ``source`` catches the source archives some releases attach by
#: hand. Kept short and specific on purpose — a fragment like ``src`` would match inside unrelated
#: words and silently exclude a real asset, which is the failure mode this whole module is built to
#: avoid.)
DISQUALIFYING_FRAGMENTS: Tuple[str, ...] = ("cudart", "xcframework", "source")


# ---------------------------------------------------------------------------------------------
# Companion assets — the half of the install that is not the binaries
# ---------------------------------------------------------------------------------------------
# `cudart` appears in DISQUALIFYING_FRAGMENTS above because it is not the server bundle. That was
# correct and it was not enough: on Windows the CUDA bundle does not merely *coexist* with the
# cudart archive, it REQUIRES it. `llama-b10588-bin-win-cuda-12.4-x64.zip` ships `ggml-cuda.dll`
# and no `cudart64_12.dll`, `cublas64_12.dll` or `cublasLt64_12.dll`; without those three beside it
# the CUDA backend silently fails to load and `llama-server --list-devices` prints
#
#     Available devices:
#       (none)
#
# on a machine with a perfectly good RTX card. Nothing crashes. The server starts, verification
# passed, and every subsequent plan and benchmark ran on the CPU at a fraction of the speed with no
# indication why. That is the bug this section exists to close, and it is worth naming precisely:
# the installer was not wrong about WHICH asset to fetch, it was wrong about HOW MANY.
#
# So a backend may declare that its primary asset is incomplete on its own, and name the rule for
# finding the rest. It is a table rather than an `if backend == "cuda" and plat == "win"` because
# the next one is already visible on the horizon — upstream publishes ROCm and SYCL bundles whose
# runtimes are separate downloads today and might not be tomorrow — and a data row is a change a
# person can review in one screen.
@dataclass(frozen=True)
class CompanionRule:
    """A second asset that must be unpacked alongside the primary for a backend to actually work.

    One row of :data:`COMPANION_RULES`. Everything about how the companion is *found* comes from
    the same machinery as the primary (:func:`score_asset_name`, :data:`WEIGHTS`,
    :data:`MATCH_FLOOR`); this type only says WHICH family to look for, WHERE the rule applies, and
    what happens when the release does not publish it.

    ``fragment`` is the name fragment that identifies the family — the *same* string that
    :data:`DISQUALIFYING_FRAGMENTS` uses to keep it from being mistaken for the server bundle. That
    is not a coincidence and the two must not drift: an asset is a companion precisely because it is
    not the primary, and one string spelling both halves of that sentence is how they stay agreed.

    ``match_version`` means the companion must carry the SAME accelerator version as the primary,
    to the minor. For CUDA that is not fussiness: ``cudart64_13.dll`` does not satisfy a binary
    linked against ``cudart64_12.dll``, and a release that publishes cudart for 12.4, 13.3 and 13.4
    (b10588 does) offers three ways to install the wrong one. The version compared is the one parsed
    out of the PRIMARY's name, so the two archives agree with each other rather than each agreeing
    separately with a guess.

    ``required`` is the load-bearing flag and it decides what an absent companion means:

    * ``required=True`` — the primary is unusable alone, so a release that does not publish the
      companion has, for our purposes, no build for this backend. That is raised as
      :class:`CompanionAssetNotFound` (a subclass of :class:`AssetNotFound`), which means the
      fallback ladder descends past this rung exactly as it does for any other backend the release
      does not ship. The user gets a Vulkan install that works, not a CUDA install that does not.
    * ``required=False`` — the primary works without it and the companion only adds something (a
      profiler, an optional kernel pack). An absent optional companion is skipped **silently**: it
      is not a degradation the user can act on, so a warning would be noise.

    ``evidence`` is how :func:`companion_is_present` recognises an install that already has this
    companion unpacked, WITHOUT a manifest file. Manifests are the obvious design and they cannot
    help the machines that already have the broken install — those were written by a version of this
    module that did not know companions existed. Filenames can: ``cudart64_*.dll`` is in the tree or
    it is not."""

    fragment: str
    backends: Tuple[str, ...]
    platforms: Tuple[str, ...]
    required: bool
    match_version: bool
    evidence: Tuple[str, ...]
    what: str
    why: str

    def applies_to(self, spec: "BackendSpec", platform_tag: str) -> bool:
        """Does this rule govern ``spec`` on ``platform_tag``? Pure."""
        plat, _arch = split_platform_tag(platform_tag)
        return spec.backend in self.backends and plat in self.platforms


#: Every companion rule ForgeLoop knows. Adding a backend's runtime side-bundle is a row here, not
#: a branch anywhere.
#:
#: **Why there is exactly one row today**, stated because an empty-looking table invites the
#: question. Windows + CUDA is the only place upstream splits a *required* runtime out of the build:
#:
#: * **Linux CUDA** is deliberately absent. Upstream publishes no ``cudart`` archive for Linux; the
#:   CUDA runtime there comes from the distribution's CUDA packages or from the driver, so a rule
#:   requiring one would fail every Linux CUDA install for a file that does not exist.
#: * **HIP/ROCm and SYCL** are absent for the opposite reason: their runtimes are genuinely separate
#:   *installers* (AMD's HIP SDK, Intel's oneAPI), not release assets, so there is nothing for this
#:   module to fetch. :func:`manual_instructions` and :data:`_DIAGNOSIS_TEXT` say so in words, which
#:   is the most an installer can honestly do. If upstream ever ships a redistributable beside the
#:   binaries, it becomes a row with ``required=False`` first and ``True`` only once we have seen a
#:   build that will not start without it.
#: * **Vulkan, Metal and the CPU builds** need nothing beyond the driver already on the machine.
COMPANION_RULES: Tuple[CompanionRule, ...] = (
    CompanionRule(
        fragment="cudart",
        backends=("cuda",),
        platforms=("win",),
        required=True,
        match_version=True,
        evidence=("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"),
        what="the NVIDIA CUDA runtime DLLs (cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll)",
        why=("upstream's Windows CUDA bundle links against them dynamically and does not contain "
             "them. Without them ggml-cuda.dll never loads, llama-server starts anyway, and every "
             "token is generated on the CPU"),
    ),
)


def companion_rules_for(backend: Union[str, "BackendSpec"],
                        platform_tag: str) -> Tuple[CompanionRule, ...]:
    """The companion rules that govern ``backend`` on ``platform_tag``, in table order. Pure."""
    spec = BackendSpec.parse(backend)
    return tuple(rule for rule in COMPANION_RULES if rule.applies_to(spec, platform_tag))


#: Tokens that carry no selection signal and must not be penalised as "unknown".
NOISE_TOKENS: frozenset = frozenset({"llama", "llamacpp", "cpp", "bin", "binary", "server",
                                     "release", "master", "build", "portable"})

#: Accelerator tokens as they appear in asset names -> our backend vocabulary.
ACCEL_ALIASES: Dict[str, str] = {
    "cuda": "cuda", "cublas": "cuda", "nvidia": "cuda",
    "vulkan": "vulkan", "kompute": "vulkan",
    "hip": "hip", "rocm": "hip", "hipblas": "hip",
    "sycl": "sycl", "oneapi": "sycl", "intel": "sycl",
    "metal": "metal",
    "musa": "musa", "cann": "cann", "opencl": "opencl", "clblast": "opencl", "blas": "blas",
    "openblas": "blas", "rpc": "rpc",
}

_BUILD_TAG = re.compile(r"^b\d{3,7}$")
_CUDA_VERSION = re.compile(r"^(?:cu|cuda)?(\d{1,2})(?:\.(\d{1,3}))?(?:\.(\d{1,3}))?$")


@dataclass(frozen=True)
class AssetScore:
    """One asset's verdict, with the arithmetic kept so a human can audit a bad pick.

    ``reasons`` is not debug output that happens to be readable — it is printed verbatim in
    :class:`AssetNotFound`, and it is the thing that turns "ForgeLoop could not find a build" into
    "ForgeLoop wanted a ``win`` token and this file says ``macos``"."""

    name: str
    score: float
    reasons: Tuple[str, ...] = ()
    disqualified: str = ""

    @property
    def eligible(self) -> bool:
        """Not categorically excluded AND above :data:`MATCH_FLOOR`."""
        return not self.disqualified and self.score >= MATCH_FLOOR


def _plain_filename_problem(name: str) -> str:
    r"""``""`` when ``name`` is safe as a single filename here, else WHY it is not.

    The GitHub API is not hostile, but its output is INPUT — and this particular string becomes a
    path (``<runtime_root>/.cache/<name>``). One release asset uploaded as ``..\..\..\startup.bat``
    would turn "download a runtime" into "write a file anywhere". Rejected: anything empty, any
    ``/`` or ``\``, any ``..``, a leading ``.`` (which would hide the file and, on the download
    path, could collide with the ``.cache``/``.staging`` names this module reserves), a drive
    letter, a NUL, and anything over 200 characters (which no filesystem should be asked to hold and
    which is the shape of a padding attack rather than a filename).

    It returns the reason rather than a bool because the reason ends up in front of a person: this
    module's whole failure strategy is to print every asset it saw with the score it got and why,
    and a disqualification that recited all five possible causes regardless of which one fired was
    a sentence the reader could not check against the name in the same line. A 300-character asset
    name was being reported as carrying a path separator it did not contain."""
    raw = str(name or "")
    if not raw:
        return "the name is empty"
    if "\x00" in raw:
        return "the name contains a NUL byte"
    if len(raw) > _MAX_ASSET_NAME_CHARS:
        return (f"the name is {len(raw)} characters, past the {_MAX_ASSET_NAME_CHARS}-character "
                f"limit for a filename")
    if "/" in raw or "\\" in raw:
        return "the name carries a path separator"
    if re.match(r"^[A-Za-z]:", raw):
        return "the name starts with a Windows drive letter, which makes it an absolute path"
    if raw.startswith("."):
        return "the name starts with a dot, which hides the file and collides with the .cache and " \
               ".staging names this module reserves"
    return ""


#: The longest asset filename this module will accept. Not a filesystem limit (Windows allows 255
#: per component); a ceiling well under it, because upstream's longest real asset name is under 50
#: characters and anything near this is a padding attack rather than a build.
_MAX_ASSET_NAME_CHARS: int = 200


def _is_plain_filename(name: str) -> bool:
    """Boolean form of :func:`_plain_filename_problem`, for the callers that only need the verdict."""
    return not _plain_filename_problem(name)


def strip_archive_suffix(name: str) -> Tuple[str, str]:
    """``"x.tar.gz"`` -> ``("x", ".tar.gz")``; unknown extension -> ``(name, "")``.

    Longest suffix first, so ``.tar.gz`` is not mistaken for ``.gz`` of a file called ``x.tar``."""
    low = str(name or "").lower()
    for suffix in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True):
        if low.endswith(suffix):
            return str(name)[: -len(suffix)], suffix
    return str(name), ""


def tokenize_asset_name(name: str) -> List[str]:
    """Split an asset name into lowercase tokens, keeping dots INSIDE tokens.

    Dots are kept because they carry the version: ``cu12.2.0`` and ``12.8`` are single meaningful
    tokens, and splitting them would turn a CUDA major into three unrelated integers. The archive
    extension is removed first (by :func:`strip_archive_suffix`) precisely so that keeping dots does
    not drag ``zip`` and ``gz`` into the token list."""
    stem, _ = strip_archive_suffix(name)
    return [t for t in re.split(r"[-_+ /]+", stem.strip().lower()) if t]


def _cuda_version_of(tokens: Sequence[str], *,
                     assume_cuda: bool = False) -> Optional[Tuple[int, Optional[int]]]:
    """The CUDA ``(major, minor)`` a name advertises, or ``None``.

    Two spellings are accepted, and the second one needs a guard. ``cu12.4`` is unambiguous. A bare
    ``12.8`` is only read as a CUDA version when the name ALSO carries a ``cuda`` token — otherwise
    any future ``llama-b9999-bin-win-x64-2.0.zip`` would be read as CUDA 2, which is worse than not
    reading a version at all.

    ``assume_cuda`` supplies that token when the CONTEXT already establishes it. The case is
    ``cudart-llama-bin-windows-12.8-x64.zip``: ``cudart`` is not in :data:`ACCEL_ALIASES`, so the
    guard would refuse to read ``12.8`` and the archive would come back unversioned — which scores
    as "cannot be shown to match" rather than as "does not match", and left a 12.8 runtime eligible
    to be installed beside 13.0 binaries. The caller that sets this flag has already established
    that the file is the CUDA runtime family; the guard has nothing left to protect against."""
    has_cuda_word = assume_cuda or any(ACCEL_ALIASES.get(t) == "cuda" for t in tokens)
    for tok in tokens:
        if tok in ARCH_ALIASES or tok in PLATFORM_ALIASES or _BUILD_TAG.match(tok):
            continue
        explicit = tok.startswith("cu") and not tok.startswith("cud")
        m = _CUDA_VERSION.match(tok)
        if not m:
            continue
        if not (explicit or (has_cuda_word and tok[0].isdigit())):
            continue
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) is not None else None
        return major, minor
    return None


#: A bare ``<major>[.<minor>[.<patch>]]`` token, for accelerator families other than CUDA. Only
#: consulted when the backend's own word is already in the name, for the same reason
#: :func:`_cuda_version_of` guards its bare-number branch: without that condition a build tag or a
#: year would become a version number.
_ACCEL_VERSION = re.compile(r"^(\d{1,2})(?:\.(\d{1,3}))?(?:\.\d{1,3})?$")


def _accel_version_of(tokens: Sequence[str], backend: str, *,
                      assume_backend: bool = False) -> Optional[Tuple[int, Optional[int]]]:
    """The accelerator version a name advertises for ``backend``, or ``None``.

    CUDA has its own parser (:func:`_cuda_version_of`) because upstream has spelled it four ways —
    ``cu12.2.0``, ``cu12.4``, ``cuda-12.8``, bare ``12.8`` — and the ``cu`` prefix needs special
    handling. Everything else takes the generic rule: a bare numeric token, and only when the
    backend's own word appears in the same name (``rocm-7.14``, ``sycl-2025.1``).

    This is the one part of :class:`CompanionRule` that is not purely data. A future rule with
    ``match_version=True`` on a backend whose version upstream spells unusually will need its
    spelling taught here — and until it is, the version simply does not parse, which
    :func:`score_asset_name` scores as ``companion_version_absent`` rather than as a match. Failing
    to recognise a version can only make a companion *less* likely to be chosen, never more.

    ``assume_backend`` says "the caller already knows this file belongs to ``backend``" — which is
    true of a companion, whose family fragment established it. See :func:`_cuda_version_of`."""
    if backend == "cuda":
        return _cuda_version_of(tokens, assume_cuda=assume_backend)
    if not (assume_backend or any(ACCEL_ALIASES.get(t) == backend for t in tokens)):
        return None
    for tok in tokens:
        if tok in ARCH_ALIASES or tok in PLATFORM_ALIASES or _BUILD_TAG.match(tok):
            continue
        m = _ACCEL_VERSION.match(tok)
        if m:
            return int(m.group(1)), (int(m.group(2)) if m.group(2) is not None else None)
    return None


def _fmt_accel_version(version: Optional[Tuple[int, Optional[int]]]) -> str:
    """``(12, 4)`` -> ``"12.4"``; ``(13, None)`` -> ``"13"``; ``None`` -> ``"unversioned"``."""
    if version is None:
        return "unversioned"
    major, minor = version
    return f"{major}.{minor}" if minor is not None else f"{major}"


def score_asset_name(name: str, *, backend: Union[str, BackendSpec], platform_tag: str,
                     companion: Optional[CompanionRule] = None,
                     companion_version: Optional[Tuple[int, Optional[int]]] = None) -> AssetScore:
    """Score one asset NAME against a wanted backend and platform. PURE — no I/O, no state.

    The scoring table is :data:`WEIGHTS` and the pass mark is :data:`MATCH_FLOOR`; both are
    documented as policy, not measurement. The shape of the rules, which is the part that matters:

    * **Platform and architecture are the strong terms**, and a *mismatch* is a large negative
      rather than a disqualification. Same outcome (nothing wrong can clear the floor), but one
      mechanism instead of two, and the score still ranks the near-misses so ``runner_up`` and the
      failure listing are informative.
    * **The accelerator token is three-valued, not two.** Present-and-matching is a big positive.
      Present-and-different is a big negative — a Vulkan binary must never be installed when CUDA
      was asked for; that is what the fallback ladder is for, chosen deliberately, not by accident.
      *Absent* is the interesting one, and its meaning depends on what was wanted: for a CPU build
      (or for Metal on macOS, see :data:`IMPLICIT_BACKENDS`) an absent token IS the match, while for
      an accelerator it is positive evidence that this is the plain CPU bundle and must be scored
      down hard. Without that asymmetry a CUDA request on a release with no CUDA asset would quietly
      install the CPU build and the user would spend a week wondering why their 4090 is idle.
    * **CUDA major is a preference, not a gate.** Asking for 12 and finding only 11 is a penalty
      (-12) that still leaves the asset well above the floor, because a CUDA-12-capable driver runs
      an 11 runtime fine. Asking for 11 and finding only 12 gets the same penalty and the same
      treatment — which is technically too generous, and is the one place this function is
      deliberately optimistic: the install will fail at verification with a specific, recoverable
      error rather than never being attempted.
    * **CUDA minor breaks ties upward.** Within a major, minor version compatibility means a newer
      runtime still runs on the same driver, so 12.8 is preferred to 12.4 by a fraction of a point —
      enough to order them, small enough that it can never outweigh a real signal.
    * **ISA is asymmetric in the other direction.** A build for a tier *above* this CPU dies on an
      illegal instruction, so it is scored -45 and cannot win. A build for a tier below merely
      leaves speed on the table, so it is a small per-step penalty. The modern generic ``cpu``
      bundle scores just under an exact ISA match, because when upstream ships both, the specific
      one is still the better pick.

    **Companion mode.** Passing ``companion`` scores the same name against the same backend and
    platform, but for the *side-bundle* described by that :class:`CompanionRule` rather than for the
    server binaries. Every term above still applies — platform, architecture and accelerator are
    exactly as load-bearing for a cudart archive as for a binaries archive — and three things change,
    each of them an inversion rather than a new rule:

    * **The family fragment swaps sign.** ``cudart`` disqualifies an asset from being the primary;
      in companion mode its *absence* is what disqualifies. The other disqualifying fragments still
      apply, so an ``xcframework`` cannot become anybody's companion.
    * **An absent accelerator token is implicit, not missing.** ``cudart-llama-bin-win-cu12.4-x64``
      carries no ``cuda`` token at all — the family fragment is the accelerator evidence, which is
      the same reasoning :data:`IMPLICIT_BACKENDS` uses for Metal on macOS. Scoring it as "no
      accelerator token, so this is the plain CPU build" would put the only correct answer 25 points
      below the floor.
    * **The version must AGREE, and disagreement is fatal.** With ``companion_version`` supplied
      (the version parsed out of the primary's own name) a different major *or minor* costs
      ``companion_version_mismatch``, which no accumulation of positives can recover from. This is
      the one place the module abandons its usual "a mismatch is just a big penalty, let the ranking
      speak" posture for something closer to a gate, and it is deliberate: b10588 publishes cudart
      for 12.4, 13.3 and 13.4, all three match ``win``+``x64``+``cuda``, and exactly one of them
      loads beside the 12.4 binaries. A near-miss here is not a slower install, it is the same
      silent CPU fallback the whole section exists to prevent.

    Returns an :class:`AssetScore` even for disqualified assets, because the failure message lists
    every name it saw *with its verdict*, and "this one was excluded because it is the CUDA runtime
    bundle" is far more useful to a human than silence."""
    spec = BackendSpec.parse(backend)
    plat, arch = split_platform_tag(platform_tag)
    original = str(name or "")
    low = original.lower()
    reasons: List[str] = []
    family = str(companion.fragment).lower() if companion is not None else ""

    # An asset name is untrusted input that becomes a FILENAME on disk (the downloaded archive is
    # written as `<runtime_root>/.cache/<name>`). A name carrying a path separator, a drive letter
    # or a leading dot is not a candidate at any score — the containment rules that protect
    # extraction have to protect the download too, and the cheapest place to do that is before the
    # name is ever used.
    problem = _plain_filename_problem(original)
    if problem:
        return AssetScore(original, float("-inf"),
                          disqualified=f"not a plain filename: {problem}")

    stem, suffix = strip_archive_suffix(original)
    if not suffix:
        return AssetScore(original, float("-inf"),
                          disqualified=f"not an archive ForgeLoop can unpack (want one of "
                                       f"{', '.join(ARCHIVE_SUFFIXES)})")
    if family and family not in low:
        return AssetScore(
            original, float("-inf"),
            disqualified=(f"the name does not contain {family!r}, so it is not the {family} "
                          f"side-bundle this backend also needs"))
    for fragment in DISQUALIFYING_FRAGMENTS:
        if fragment == family:
            continue  # in companion mode this fragment is the thing we are looking FOR
        if fragment in low:
            return AssetScore(
                original, float("-inf"),
                disqualified=(f"the name contains {fragment!r}, which marks it as a side-bundle "
                              f"rather than the server binaries"))

    tokens = tokenize_asset_name(original)
    score = 0.0

    # -- platform ------------------------------------------------------------------------------
    found_platforms = {PLATFORM_ALIASES[t] for t in tokens if t in PLATFORM_ALIASES}
    if not found_platforms:
        score += WEIGHTS["platform_absent"]
        reasons.append("no platform token in the name")
    elif plat in found_platforms:
        score += WEIGHTS["platform_match"]
        reasons.append(f"platform {plat} matches")
    else:
        score += WEIGHTS["platform_mismatch"]
        reasons.append(f"platform is {'/'.join(sorted(found_platforms))}, wanted {plat}")

    # -- architecture --------------------------------------------------------------------------
    found_arches = {ARCH_ALIASES[t] for t in tokens if t in ARCH_ALIASES}
    if not found_arches:
        score += WEIGHTS["arch_absent"]
        reasons.append("no architecture token in the name")
    elif arch in found_arches:
        score += WEIGHTS["arch_match"]
        reasons.append(f"architecture {arch} matches")
    else:
        score += WEIGHTS["arch_mismatch"]
        reasons.append(f"architecture is {'/'.join(sorted(found_arches))}, wanted {arch}")

    # -- accelerator ---------------------------------------------------------------------------
    found_accels = {ACCEL_ALIASES[t] for t in tokens if t in ACCEL_ALIASES}
    implicit_ok = set(IMPLICIT_BACKENDS.get(plat, ())) | {"cpu"}
    if family:
        # The family fragment IS the accelerator evidence for a companion: an archive called
        # `cudart-...` is the CUDA runtime whether or not the word `cuda` also appears in the name,
        # and upstream has spelled it both ways one release apart.
        implicit_ok = implicit_ok | {spec.backend}
    if spec.backend in found_accels:
        score += WEIGHTS["backend_match"]
        reasons.append(f"backend {spec.backend} named in the file")
    elif found_accels:
        score += WEIGHTS["backend_mismatch"]
        reasons.append(f"backend is {'/'.join(sorted(found_accels))}, wanted {spec.backend}")
    elif spec.backend in implicit_ok:
        score += WEIGHTS["backend_implicit"]
        reasons.append(
            f"no accelerator token, but the {family!r} prefix names the {spec.backend} runtime"
            if family else
            f"no accelerator token, which is how the {spec.backend} build is spelled on {plat}")
    else:
        score += WEIGHTS["backend_missing"]
        reasons.append(f"no accelerator token at all, so this is the plain build, not {spec.backend}")

    # -- accelerator version ---------------------------------------------------------------------
    if companion is not None and companion.match_version:
        # A companion is checked against the PRIMARY's version, not against the machine's driver.
        # The two archives have to agree with each other: `cudart64_12.dll` satisfies a binary
        # linked against CUDA 12 and nothing else, and which CUDA branch the driver could in
        # principle run has no bearing on that.
        found = _accel_version_of(tokens, spec.backend, assume_backend=True)
        if found is None:
            score += WEIGHTS["companion_version_absent"]
            reasons.append(f"the name carries no {spec.backend} version, so it cannot be shown to "
                           f"match the binaries")
        elif companion_version is None:
            reasons.append(f"{spec.backend} version {_fmt_accel_version(found)}; the binaries' own "
                           f"name carries no version, so agreement could not be checked")
        elif found == companion_version:
            score += WEIGHTS["companion_version_match"]
            reasons.append(f"{spec.backend} version {_fmt_accel_version(found)} matches the "
                           f"binaries exactly")
        else:
            score += WEIGHTS["companion_version_mismatch"]
            reasons.append(
                f"this is the {_fmt_accel_version(found)} runtime and the binaries are "
                f"{_fmt_accel_version(companion_version)}; its DLLs are versioned into their "
                f"filenames and would not be loaded")
    elif spec.backend == "cuda":
        version = _cuda_version_of(tokens)
        if version is None:
            score += WEIGHTS["cuda_version_absent"]
            reasons.append("the name carries no CUDA version")
        else:
            major, minor = version
            if spec.cuda_major is None or major == spec.cuda_major:
                score += WEIGHTS["cuda_major_match"]
                reasons.append(f"CUDA major {major} matches")
            elif major > spec.cuda_major and spec.cuda_major < MAX_KNOWN_CUDA_MAJOR:
                # A CUDA major is a DRIVER floor, and the mismatch is not symmetric. An NVIDIA
                # driver runs its own CUDA branch and every older one, never a newer one — which is
                # the same sentence `select_backend` puts in its `why`. So a CUDA 12 asset on a box
                # whose driver was MEASURED below the CUDA 12 threshold is not a near-miss to be
                # scored down, it is a 250 MB download that cannot start — and it was clearing the
                # floor, scoring platform + arch + backend and losing only 12 points for the
                # version. The install then failed verification, the ladder stepped past it, and the
                # note said "the cuda11 build installed but would not run" about a build that was
                # never fetched. Same treatment as `isa_higher`, for the same reason.
                score += WEIGHTS["cuda_major_too_new"]
                reasons.append(
                    f"the file needs CUDA {major} but this machine's driver only supports CUDA "
                    f"{spec.cuda_major}; it would not start")
            elif major > spec.cuda_major:
                # The asset names a branch NEWER than any this module has a driver threshold for.
                # That is not evidence the driver is too old — it is evidence ForgeLoop's table has
                # not been updated (see MAX_KNOWN_CUDA_MAJOR). Disqualifying here would be the
                # `--advanced` version of the bug this whole section exists to prevent: the day
                # upstream ships CUDA 13 only, every NVIDIA box would silently drop to Vulkan or the
                # CPU build. Penalise, install it, and let `verify_install` — which RUNS the binary
                # — be the thing that decides, with the ladder underneath it if it cannot.
                score += WEIGHTS["cuda_major_mismatch"]
                reasons.append(
                    f"CUDA major is {major}; ForgeLoop only has driver thresholds up to CUDA "
                    f"{MAX_KNOWN_CUDA_MAJOR}, so whether this driver can load it is decided by "
                    f"running it")
            else:
                score += WEIGHTS["cuda_major_mismatch"]
                reasons.append(f"CUDA major is {major}, wanted {spec.cuda_major} — older, so it "
                               f"still runs on this driver")
            # Tie-break toward the newest minor within the major. Deliberately tiny.
            score += min(int(minor or 0), 20) * 0.1

    # -- ISA -----------------------------------------------------------------------------------
    if spec.backend == "cpu":
        found_isa = [t for t in tokens if t in ISA_TIERS]
        generic = any(t == "cpu" for t in tokens)
        if found_isa:
            asset_isa = max(found_isa, key=ISA_TIERS.index)
            if not spec.isa:
                # This machine has no x86 ISA tier (arm64, or detection found nothing). An ISA-named
                # build is for a different architecture family; the arch term already handles the
                # common case, so treat it as merely unhelpful rather than fatal.
                score += WEIGHTS["isa_lower_step"]
                reasons.append(f"the file is the {asset_isa} build and no ISA tier was requested")
            elif asset_isa == spec.isa:
                score += WEIGHTS["isa_match"]
                reasons.append(f"ISA {asset_isa} matches this CPU exactly")
            elif ISA_TIERS.index(asset_isa) > ISA_TIERS.index(spec.isa):
                score += WEIGHTS["isa_higher"]
                reasons.append(
                    f"the file needs {asset_isa} but this CPU only reports {spec.isa}; it would "
                    f"die on an illegal instruction")
            else:
                steps = ISA_TIERS.index(spec.isa) - ISA_TIERS.index(asset_isa)
                score += WEIGHTS["isa_generic"] + WEIGHTS["isa_lower_step"] * steps
                reasons.append(
                    f"the file is the {asset_isa} build and this CPU supports {spec.isa}; it will "
                    f"run, {steps} tier(s) below what the hardware allows")
        elif generic:
            score += WEIGHTS["isa_generic"]
            reasons.append("the generic CPU bundle (runtime kernel dispatch)")
        else:
            score += WEIGHTS["isa_absent"]
            reasons.append("no ISA token in the name")

    # -- shape hints ---------------------------------------------------------------------------
    # Upstream's companions are named `cudart-llama-bin-...`, so the family fragment sits where
    # `llama` sits on a primary. Both spellings earn the same small "this is shaped like one of
    # ours" bonus; without it the only correct companion would be marked down for having a
    # first token nobody recognised.
    if tokens and (tokens[0] == "llama" or (family and tokens[0] == family)):
        score += WEIGHTS["llama_prefix"]
    if "bin" in tokens:
        score += WEIGHTS["bin_token"]

    known = (set(NOISE_TOKENS) | set(PLATFORM_ALIASES) | set(ARCH_ALIASES)
             | set(ACCEL_ALIASES) | set(ISA_TIERS) | {"cpu"})
    if family:
        known = known | {family}
    unknown = [t for t in tokens
               if t not in known and not _BUILD_TAG.match(t) and not _CUDA_VERSION.match(t)]
    if unknown:
        penalty = max(WEIGHTS["unknown_token"] * len(unknown), WEIGHTS["unknown_token_floor"])
        score += penalty
        reasons.append(f"unrecognised token(s): {', '.join(unknown)}")

    return AssetScore(original, round(score, 3), tuple(reasons))


# =============================================================================================
# Release resolution
# =============================================================================================
@dataclass(frozen=True)
class ReleaseAsset:
    """One asset we intend to download, plus the evidence for choosing it.

    ``sha256`` comes from GitHub's ``digest`` field (``"sha256:<hex>"``), which the API only started
    returning in 2025 and which is absent from older releases. When it is present it is handed
    straight to :func:`forgeloop.fleet.download.download` and the bytes are authenticated; when it is
    ``None`` the download is verified by SIZE ONLY. That is a real, stated weakening — a size check
    catches a truncated transfer and a mirror serving the wrong file, and catches nothing at all
    about a tampered one. Over HTTPS to github.com the transport is the authentication; we do not
    pretend otherwise by inventing a hash.

    ``runner_up`` is kept because the fallback ladder is only credible if the second choice was
    written down at the moment the first was made.

    ``companions`` holds the side-bundles that must be unpacked into the SAME directory for this
    build to work at all — see :class:`CompanionRule`. It is on the asset rather than on the plan
    because "which files make up this build" is a property of the release, decided at the moment the
    primary was chosen, and every consumer of an asset (the plan, the consent text, the disk check,
    the installer) needs the same answer. A companion's own ``companions`` is always empty; there is
    no recursion here and there is no case that would want one. ``companion_for`` names the family
    an asset satisfies (``"cudart"``) and is empty on a primary."""

    name: str
    url: str
    size_bytes: int
    sha256: Optional[str]
    release_tag: str
    release_name: str = ""
    release_url: str = ""
    score: float = 0.0
    runner_up: Optional[str] = None
    runner_up_score: Optional[float] = None
    considered: Tuple[str, ...] = ()
    why: str = ""
    companions: Tuple["ReleaseAsset", ...] = ()
    companion_for: str = ""

    @property
    def all_assets(self) -> Tuple["ReleaseAsset", ...]:
        """This asset and every companion, primary first. The full list of what gets downloaded."""
        return (self,) + tuple(self.companions)

    @property
    def total_bytes(self) -> int:
        """Bytes for the WHOLE build — primary plus companions.

        This, not ``size_bytes``, is the number a consent prompt and a disk check must use. The
        distinction is not academic: on b10588 the Windows CUDA build is a 238.9 MB primary and a
        391.4 MB companion, so a plan quoting ``size_bytes`` understates what the user is agreeing
        to by 62% and understates what the volume must hold by the same."""
        return sum(int(a.size_bytes or 0) for a in self.all_assets)


def _api_headers(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Headers for the releases API. Adds a bearer token IF one is in the environment.

    The token buys one thing: 5000 requests/hour instead of 60. It is not required, it grants no
    access we do not already have anonymously (the repo is public), and it is **never** attached to
    the asset download — see the module docstring. ``X-GitHub-Api-Version`` is pinned because GitHub
    reserves the right to change the default, and a silently-migrated response shape is exactly the
    class of breakage this module is built to survive loudly."""
    e = os.environ if env is None else env
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": USER_AGENT,
    }
    token = str(e.get(TOKEN_ENV) or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def release_url(version: str = "latest") -> str:
    """The API URL for a release. ``"latest"`` or a tag such as ``"b4879"``.

    The tag is validated rather than interpolated blindly: it becomes part of a URL, and a tag
    containing ``../`` or a query string would let a catalog value redirect this request at another
    endpoint entirely."""
    tag = str(version or "latest").strip()
    if tag in ("", "latest"):
        return f"{RELEASES_API}/latest"
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", tag):
        raise FleetError(
            f"install: release version {version!r} is not a plausible tag (letters, digits, dot, "
            f"dash and underscore only, e.g. 'b4879' or 'latest')")
    return f"{RELEASES_API}/tags/{tag}"


#: How many releases the listing asks for when resolving ``"latest"``. llama.cpp publishes several
#: builds a day, so a page of 30 covers roughly the last week — deep enough to step over a run of
#: marker releases or a build whose CI dropped one platform, shallow enough to stay one request.
RELEASES_PAGE_SIZE: int = 30


def releases_list_url(per_page: int = RELEASES_PAGE_SIZE) -> str:
    """The API URL for a PAGE of releases, newest first. Used only to resolve ``"latest"``."""
    count = max(1, min(100, int(per_page)))
    return f"{RELEASES_API}?per_page={count}"


def has_installable_asset(release: Mapping[str, Any]) -> bool:
    """Does this release carry at least one completed upload this module could unpack?

    The question is deliberately about the ARCHIVE SUFFIX and nothing else — not the backend, not
    the platform. A release that ships archives but none for *this* machine is a matching failure
    and must be reported as one by :func:`resolve_release`, with its full asset listing. A release
    that ships no archive at all is not a candidate for anything and is what this skips over."""
    for asset in (release.get("assets") or ()):
        if not isinstance(asset, Mapping):
            continue
        name = str(asset.get("name") or "")
        if not name or not _is_plain_filename(name):
            continue
        if str(asset.get("state") or "uploaded").strip().lower() != "uploaded":
            continue
        if strip_archive_suffix(name)[1]:
            return True
    return False


def fetch_release(*, fetch: Optional[Fetcher], version: str = "latest",
                  env: Optional[Mapping[str, str]] = None,
                  manual: str = "") -> Dict[str, Any]:
    """GET one release from the API and return the parsed JSON object.

    ``manual`` is the handover attached to every failure here. It is a parameter because this
    function knows the platform but NOT which build the machine needs, and its default — the
    generic CPU instructions — is therefore a guess. When the caller knows better it says so:
    :func:`resolve_release` passes the manual for the backend actually selected. Without that, a
    404 or a rate limit walked the owner of a CUDA card through installing the slow build.

    ``fetch`` may be ``None``, which selects :func:`forgeloop.fleet.download.urlopen_fetch` — the
    same default the downloader uses, so ``FORGELOOP_OFFLINE`` is honoured here for free and the
    scheme allow-list applies. Passing an explicit callable is what makes the whole test suite
    hermetic.

    The three interesting statuses get an interpretation rather than a bare number, because each has
    a different remedy: 403/429 is almost always the anonymous rate limit (set ``GITHUB_TOKEN``),
    404 on a tag means that build was never published or has been deleted, and anything else is
    handed over with the body prefix so the user can see what a proxy said.

    **``"latest"`` does not mean ``/releases/latest``.** GitHub's ``latest`` endpoint returns the
    newest release that is neither a draft nor a PRERELEASE, and llama.cpp publishes every binary
    build as a prerelease — so that endpoint answers with the repository's standing marker release,
    which carries a single ``nightly-tag.txt`` and no binaries at all. Asking it is how this command
    came to fail on every platform at once. So ``latest`` is resolved from the release LISTING,
    newest first, taking the first entry that actually ships an archive
    (:func:`has_installable_asset`), and the marker endpoint is kept only as the fallback for when
    the listing cannot be had."""
    fetcher: Fetcher = fetch if fetch is not None else urlopen_fetch
    handover = manual or manual_instructions("cpu", platform_tag())
    if str(version or "latest").strip() in ("", "latest"):
        found = _latest_release_with_assets(fetcher, env, handover)
        if found is not None:
            return found
    url = release_url(version)
    data = _get_release_json(fetcher, url, env, handover)
    if not isinstance(data, dict):
        raise InstallError(
            f"the llama.cpp release API returned {type(data).__name__}, expected one release object",
            manual=handover)
    return data


def _get_release_json(fetcher: Fetcher, url: str, env: Optional[Mapping[str, str]],
                      manual: str) -> Any:
    """One GET against the releases API, returning the parsed body.

    Shared by the single-release fetch and the listing so that "what does a 403 mean, and what does
    a non-JSON 200 mean" has exactly one answer. The caller checks the SHAPE it wanted; everything
    up to and including "this is valid JSON" is decided here."""
    try:
        response = fetcher(url, headers=_api_headers(env))
    except FleetError:
        raise
    except OSError as exc:
        raise InstallError(
            f"could not reach the llama.cpp release API at {url} ({exc})",
            manual=manual) from exc

    try:
        status = _http_status(response)
        body = response.read()
    finally:
        closer = getattr(response, "close", None)
        if callable(closer):
            closer()

    if isinstance(body, str):
        body = body.encode("utf-8")
    if status != 200:
        hint = {
            403: (f" — this is almost always GitHub's anonymous rate limit (60 requests/hour). Set "
                  f"{TOKEN_ENV} to any personal access token, or wait an hour, or install by hand."),
            401: (f" — {TOKEN_ENV} is set but GitHub rejected it, so the token is expired, "
                  f"revoked or mistyped. This repository is PUBLIC and needs no token at all: "
                  f"unset {TOKEN_ENV} and this works anonymously."),
            429: f" — rate limited. Set {TOKEN_ENV}, or wait.",
            404: (" — no release with that tag. 'latest' always exists; a specific build tag may "
                  "have been deleted or may never have completed CI."),
        }.get(int(status), "")
        raise InstallError(
            f"the llama.cpp release API returned HTTP {status} for {url}{hint}\n"
            f"{(body or b'')[:200].decode('utf-8', errors='replace')}",
            manual=manual)

    try:
        return json.loads((body or b"").decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise InstallError(
            f"the llama.cpp release API returned HTTP 200 with a body that is not JSON for {url}; "
            f"this is usually a captive portal or a proxy interstitial",
            manual=manual) from exc


def _latest_release_with_assets(fetcher: Fetcher, env: Optional[Mapping[str, str]],
                                manual: str) -> Optional[Dict[str, Any]]:
    """The newest listed release that ships an archive, or ``None`` to fall back to ``/latest``.

    Drafts are skipped (their assets are not downloadable); prereleases are NOT, because on this
    repository the prereleases *are* the builds. ``None`` rather than an exception for every
    listing-shaped disappointment — a 404, a rate limit, a body that is not a list, a page with
    nothing installable on it — because the marker endpoint is still worth trying and its failure
    carries the message the user should actually read. The one thing that does propagate is a
    :class:`~forgeloop.fleet.types.FleetError` raised by the FETCHER itself: ``FORGELOOP_OFFLINE``
    and the scheme allow-list are refusals to make the request at all, and retrying a second URL
    after one of those would be asking the same question twice."""
    try:
        data = _get_release_json(fetcher, releases_list_url(), env, manual)
    except InstallError:
        return None
    except FleetError:
        raise
    if not isinstance(data, list):
        return None
    for entry in data:
        if not isinstance(entry, Mapping):
            continue
        if bool(entry.get("draft")):
            continue
        if has_installable_asset(entry):
            return dict(entry)
    return None


def _asset_digest(asset: Mapping[str, Any]) -> Optional[str]:
    """Pull a lowercase hex sha256 out of GitHub's ``digest`` field, or ``None``.

    The field is spelled ``"sha256:<64 hex>"``. Anything else — a different algorithm, a truncated
    value, a null — becomes ``None`` rather than being passed on as if it were a sha256, because
    :func:`forgeloop.fleet.download.download` would then delete a perfectly good download for
    failing to match a value that was never a hash."""
    raw = str(asset.get("digest") or "").strip().lower()
    if not raw.startswith("sha256:"):
        return None
    hexpart = raw.split(":", 1)[1].strip()
    return hexpart if re.fullmatch(r"[0-9a-f]{64}", hexpart) else None


def resolve_release(*, fetch: Optional[Fetcher], backend: Union[str, BackendSpec],
                    platform_tag: str, version: str = "latest",
                    env: Optional[Mapping[str, str]] = None,
                    release: Optional[Mapping[str, Any]] = None) -> ReleaseAsset:
    """Query the release API and pick the asset that matches ``backend`` on ``platform_tag``.

    ``release`` short-circuits the network entirely when a caller already has the JSON (the test
    suite reads it from ``tests/fixtures/releases/``, and a CLI that just listed a release can avoid
    a second request). Everything below the fetch is a pure function of that object.

    Selection is :func:`score_asset_name` over every asset, best score wins, second best is recorded
    as ``runner_up``. There is no exact-name path and no hardcoded name template anywhere — see that
    function's docstring for why.

    When nothing clears :data:`MATCH_FLOOR`, this raises :class:`AssetNotFound` containing (a) what
    was looked for, spelled as tokens, (b) **every asset name in the release with its score and the
    reason it lost**, and (c) the manual instructions. That message is not a courtesy; it is the
    designed output of the failure path. A user staring at it has the release page URL, the list of
    files that release actually contains, and an explanation of which token was wrong — which is
    everything needed to finish the install by hand in two minutes.

    **Companions are resolved here too, from the same release and by the same scorer.** Once the
    primary is chosen, every :class:`CompanionRule` that governs this backend on this platform is
    run against the same asset list, with the primary's own accelerator version as the thing the
    companion must agree with (see :func:`score_asset_name`'s companion mode). A ``required``
    companion that the release does not publish raises :class:`CompanionAssetNotFound`; an optional
    one that is absent is skipped in silence. There is deliberately no second matcher and no
    hardcoded companion filename: upstream has already renamed this family once
    (``cudart-llama-bin-win-cu12.4-x64.zip`` -> ``cudart-llama-bin-win-cuda-12.4-x64.zip``) and a
    template would have broken on that rename exactly as it would for the primary."""
    spec = BackendSpec.parse(backend)
    plat, arch = split_platform_tag(platform_tag)
    data: Mapping[str, Any] = release if release is not None else fetch_release(
        fetch=fetch, version=version, env=env,
        manual=manual_instructions(spec, platform_tag))

    tag = str(data.get("tag_name") or data.get("name") or version or "unknown").strip()
    assets = [a for a in (data.get("assets") or []) if isinstance(a, Mapping)]
    scored = _score_assets(assets, spec=spec, platform_tag=platform_tag)
    eligible = [pair for pair in scored if pair[0].eligible]

    if not eligible:
        wanted = f"platform={plat}, arch={arch}, backend={spec.label}"
        raise AssetNotFound(
            f"no llama.cpp release asset in {tag} matched {wanted} with confidence above "
            f"{MATCH_FLOOR:g}.\n"
            f"Here is every asset {tag} actually contains, with the score it got and why:\n"
            f"{_score_listing(scored)}\n"
            f"If one of those IS the file you want, ForgeLoop's matcher is out of date — download "
            f"it by hand as described below and everything else will work.",
            manual=manual_instructions(spec, platform_tag, tag=tag))

    best_score, best_asset = eligible[0]
    runner = eligible[1][0] if len(eligible) > 1 else None
    primary = _build_release_asset(best_score, best_asset, data=data, tag=tag, spec=spec,
                                   platform_tag=platform_tag,
                                   considered=tuple(s.name for s, _ in scored),
                                   runner_up=runner)
    companions = _resolve_companions(assets, primary=primary, spec=spec, platform_tag=platform_tag,
                                     data=data, tag=tag)
    if not companions:
        return primary
    return replace(primary, companions=companions)


def _score_assets(assets: Sequence[Mapping[str, Any]], *, spec: BackendSpec, platform_tag: str,
                  companion: Optional[CompanionRule] = None,
                  companion_version: Optional[Tuple[int, Optional[int]]] = None
                  ) -> List[Tuple[AssetScore, Mapping[str, Any]]]:
    """Score every asset in a release, best first. One implementation for primaries and companions.

    Sorting is deterministic: score descending, then name ascending. Two assets can only tie if
    upstream published two names with identical token content, and in that case alphabetical is at
    least stable across runs, which a set-ordered pick would not be.

    An upload that never completed is recorded as disqualified rather than skipped, because the
    failure listing is only trustworthy if it accounts for every name the release contains."""
    scored: List[Tuple[AssetScore, Mapping[str, Any]]] = []
    for asset in assets:
        name = str(asset.get("name") or "")
        if not name:
            continue
        if str(asset.get("state") or "uploaded").strip().lower() != "uploaded":
            scored.append((AssetScore(name, float("-inf"),
                                      disqualified="the upload did not complete"), asset))
            continue
        scored.append((score_asset_name(name, backend=spec, platform_tag=platform_tag,
                                        companion=companion,
                                        companion_version=companion_version), asset))
    scored.sort(key=lambda pair: (-pair[0].score, pair[0].name))
    return scored


def _score_listing(scored: Sequence[Tuple[AssetScore, Mapping[str, Any]]]) -> str:
    """Every asset with its score and the reason it got it, one per line, for a failure message."""
    lines = [f"  {s.name}  [score {_fmt_score(s.score)}]  "
             f"{s.disqualified or '; '.join(s.reasons)}" for s, _ in scored]
    return "\n".join(lines) if lines else "  (this release has no assets at all)"


def _build_release_asset(score: AssetScore, raw: Mapping[str, Any], *, data: Mapping[str, Any],
                         tag: str, spec: BackendSpec, platform_tag: str,
                         considered: Tuple[str, ...] = (),
                         runner_up: Optional[AssetScore] = None,
                         companion_for: str = "") -> ReleaseAsset:
    """Turn a winning score plus its API record into a :class:`ReleaseAsset`, or raise.

    The URL checks live here rather than at each call site so that a companion's download URL is
    validated exactly as strictly as a primary's. It came out of the same network response and it
    is handed to the same downloader; there is no reason for it to be trusted more."""
    url = str(raw.get("browser_download_url") or "").strip()
    if not url:
        raise AssetNotFound(
            f"release {tag} lists {score.name} but gives it no browser_download_url",
            manual=manual_instructions(spec, platform_tag, tag=tag))
    # The downloader refuses non-http(s) itself, but only when it is using its DEFAULT fetcher — an
    # injected one is trusted to do as it is told. The URL came from a network response, so it is
    # checked here too, where the check applies regardless of who does the fetching.
    if not url.lower().startswith(("http://", "https://")):
        raise AssetNotFound(
            f"release {tag} gives {score.name} a download URL that is not http(s): {url!r}",
            manual=manual_instructions(spec, platform_tag, tag=tag))
    return ReleaseAsset(
        name=score.name,
        url=url,
        size_bytes=int(raw.get("size") or 0),
        sha256=_asset_digest(raw),
        release_tag=tag,
        release_name=str(data.get("name") or tag),
        release_url=str(data.get("html_url") or f"{RELEASES_PAGE}/tag/{tag}"),
        score=score.score,
        runner_up=runner_up.name if runner_up else None,
        runner_up_score=runner_up.score if runner_up else None,
        considered=considered,
        why="; ".join(score.reasons),
        companion_for=companion_for,
    )


def _resolve_companions(assets: Sequence[Mapping[str, Any]], *, primary: ReleaseAsset,
                        spec: BackendSpec, platform_tag: str, data: Mapping[str, Any],
                        tag: str) -> Tuple[ReleaseAsset, ...]:
    """Every companion the rules demand for this build, resolved from the same release.

    The version the companion is matched against comes from the PRIMARY's own filename, not from
    the machine's driver and not from ``spec.cuda_major``. That is the whole point: the two archives
    have to agree with each other. ``spec.cuda_major`` is 12 on this machine because the driver
    supports CUDA 12, but the asset that was actually chosen might be ``cuda-12.4`` or, on a release
    that only ships one branch, ``cuda-13.3`` — and the companion has to follow the *file*.

    A required companion with no match raises :class:`CompanionAssetNotFound` carrying the whole
    asset listing with scores, exactly as a missing primary does, because the human reading it has
    the same job: find the right file on the release page, or conclude that this release does not
    have one. An optional companion with no match returns nothing and says nothing — there is no
    action for a user to take about a file that would have been a bonus."""
    rules = companion_rules_for(spec, platform_tag)
    if not rules:
        return ()
    primary_version = _accel_version_of(tokenize_asset_name(primary.name), spec.backend)
    plat, arch = split_platform_tag(platform_tag)
    out: List[ReleaseAsset] = []
    for rule in rules:
        wanted = primary_version if rule.match_version else None
        scored = _score_assets(assets, spec=spec, platform_tag=platform_tag, companion=rule,
                               companion_version=wanted)
        eligible = [pair for pair in scored if pair[0].eligible]
        if not eligible:
            if not rule.required:
                continue
            raise CompanionAssetNotFound(
                f"llama.cpp release {tag} publishes {primary.name}, but not the matching "
                f"{rule.fragment} archive it needs to run.\n"
                f"That archive holds {rule.what}, and {rule.why}.\n"
                f"ForgeLoop looked for a {rule.fragment} asset for platform={plat}, arch={arch}"
                + (f", {spec.backend} {_fmt_accel_version(primary_version)}" if wanted else "")
                + f" and scored every asset in the release:\n{_score_listing(scored)}\n"
                f"Installing {primary.name} on its own would give you a build that starts, reports "
                f"success, and runs every token on the CPU — so ForgeLoop will not do it. The next "
                f"backend on the ladder needs nothing extra.",
                manual=manual_instructions(spec, platform_tag, tag=tag), rule=rule)
        best, raw = eligible[0]
        runner = eligible[1][0] if len(eligible) > 1 else None
        out.append(_build_release_asset(best, raw, data=data, tag=tag, spec=spec,
                                        platform_tag=platform_tag,
                                        considered=tuple(s.name for s, _ in scored),
                                        runner_up=runner, companion_for=rule.fragment))
    return tuple(out)


def _fmt_score(score: float) -> str:
    """Format a score for a human-readable listing; ``-inf`` prints as ``excluded``."""
    return "excluded" if score == float("-inf") else f"{score:.1f}"


# =============================================================================================
# Safe extraction
# =============================================================================================
#: Refuse an archive with more members than this. llama.cpp bundles hold on the order of 40 files;
#: this is a bomb guard with three orders of magnitude of headroom, not a fit to any real archive.
MAX_MEMBERS: int = 4096

#: Refuse an archive whose members sum to more than this uncompressed. The largest real bundle is
#: comfortably under 500 MB. POLICY, not a measurement.
MAX_TOTAL_BYTES: int = 8 * GIB


def _reject(name: str, reason: str, *, manual: str = "") -> "ExtractionRefused":
    """Build the refusal. Kept in one place so every message reads the same way to a user."""
    return ExtractionRefused(
        f"refusing to extract archive member {name!r}: {reason}. This is a security check — a "
        f"llama.cpp release bundle has no legitimate reason to contain such a member, so either the "
        f"download was tampered with or upstream's packaging changed in a way a human should look "
        f"at before ForgeLoop unpacks it.",
        manual=manual)


def safe_member_path(name: str, dest: Path, *, manual: str = "") -> Path:
    """Validate one archive member name and return where it may be written. Raises otherwise.

    The checks, in order, and why each is separate rather than folded into one ``resolve()`` test:

    1. **Backslashes are normalised to forward slashes FIRST.** A ZIP member literally named
       ``..\\..\\evil.dll`` is a single path component to ``posixpath`` on Linux, so a ``".." in
       Path(name).parts`` check passes it and the later join then does the traversal on Windows.
       This is the classic bypass and it has to be handled before anything else looks at components.
    2. **Absolute paths** — a leading ``/``, a ``C:`` drive prefix, or a ``//server/share`` UNC
       prefix. ``Path("/etc/passwd")`` joined to a destination *discards the destination* on POSIX,
       so this must never reach a join.
    3. **``..`` components**, after normalisation. Rejected outright rather than resolved away,
       because a member that wants to climb out is not a member we want at all, even if the climb
       happens to land back inside.
    4. **A final containment check on the resolved path**, which catches anything the component
       rules did not think of — including a destination directory that itself sits under a symlink
       someone else placed. Belt and braces, and cheap.

    ``manual`` is the :func:`manual_instructions` text to attach to a refusal, threaded down from
    :func:`install` so that even a *security* failure ends in a handover rather than a dead end.

    Returns the absolute destination path. Never creates anything."""
    raw = str(name or "")
    if not raw.strip():
        raise _reject(raw, "the name is empty", manual=manual)
    if "\x00" in raw:
        raise _reject(raw, "the name contains a NUL byte", manual=manual)

    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("//"):
        raise _reject(raw, "it is an absolute path", manual=manual)
    if re.match(r"^[A-Za-z]:", normalized):
        raise _reject(raw, "it carries a Windows drive letter, which is an absolute path",
                      manual=manual)

    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts:
        raise _reject(raw, "the name resolves to nothing", manual=manual)
    if any(p == ".." for p in parts):
        raise _reject(raw, "it contains a '..' component that would escape the destination",
                      manual=manual)

    dest = Path(dest)
    target = dest.joinpath(*parts)
    try:
        base_real = dest.resolve()
        target_real = Path(os.path.normpath(str(target))).resolve()
    except OSError as exc:  # pragma: no cover - only on an unreadable destination
        raise _reject(raw, f"the destination path could not be resolved ({exc})", manual=manual)
    try:
        target_real.relative_to(base_real)
    except ValueError:
        raise _reject(raw, f"the resolved path {target_real} is outside {base_real}", manual=manual)
    return target


def _zip_member_kind(info: "zipfile.ZipInfo") -> str:
    """``"dir"``, ``"symlink"`` or ``"file"`` for a ZIP entry.

    ZIP has no member-type field; a symlink is encoded as a regular entry whose *unix mode*, stored
    in the top 16 bits of ``external_attr`` by unix zip implementations, has ``S_IFLNK`` set, and
    whose body is the link target. A reader that ignores those bits will happily write the target
    string into a file named ``config.json`` — harmless — but a reader that honours them without
    checking containment will create a link to ``/etc/shadow``. We look, and we refuse."""
    if info.is_dir():
        return "dir"
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        return "symlink"
    return "file"


def safe_extract(archive: Path, dest: Path, *, max_members: int = MAX_MEMBERS,
                 max_total_bytes: int = MAX_TOTAL_BYTES,
                 manual: str = "") -> List[Path]:
    """Unpack ``archive`` into ``dest``, member by member, with containment enforced by us.

    **Not** ``extractall`` — see the module docstring for why neither stdlib helper is usable here
    (``tarfile``'s ``filter=`` behaves differently on every Python patch level this package
    supports; ``zipfile`` sanitises by *silently mangling* the name, which throws away the fact that
    an archive tried to escape). Instead every member is validated by :func:`safe_member_path`, then
    streamed out with an explicit ``open(..., "wb")``.

    Link members — symlinks in either format, hard links in tar — are refused outright rather than
    validated. The escape case is detected and named *specifically* so the message can say whether
    the link merely existed or was aimed at ``/etc``; see the module docstring for why "refuse all"
    is the right strictness for a bundle of executables. Character/block devices and FIFOs in a tar
    are refused for the same reason.

    Two bomb guards (``max_members``, ``max_total_bytes``) are checked against the archive's own
    declared sizes BEFORE any bytes are written, and the running total is checked again as bytes
    land, because a declared size is an attacker-controlled number.

    On POSIX the file mode from the archive is preserved for the executable bit only (ZIPs created
    on Windows carry no mode at all, which is why :func:`install` also runs its own chmod pass).

    Returns the list of files written, in archive order. On any refusal the partially-written
    destination is left in place for inspection — :func:`install` extracts into a staging directory
    it then deletes, so a refused archive never leaves anything discoverable."""
    archive = Path(archive)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _, suffix = strip_archive_suffix(archive.name)
    # Corruption discovered PART WAY THROUGH — a bad CRC on member 40 of 200, a truncated gzip
    # stream, a deflate stream with an impossible back-reference — does not come out of the open. It
    # surfaces from inside the member loop, and as whichever exception the underlying compression
    # library felt like: `zipfile.BadZipFile`, `tarfile.ReadError`, `zlib.error`, `lzma.LZMAError`,
    # a bare `EOFError`. Left alone those escaped `safe_extract` as neither an ExtractionRefused nor
    # an OSError, so `install`'s two cleanup arms both missed them: the partially-written
    # `.staging-*` tree stayed on disk and the caller got an exception carrying no manual
    # instructions.
    #
    # So the rule is stated by what it EXCLUDES rather than by enumerating a list that the next
    # compression backend will fall off: an ExtractionRefused is already the right answer and passes
    # through, an OSError is a fact about the DISK (full, read-only, gone) and `install` has its own
    # arm for it, and everything else that can go wrong while unpacking means the same thing to the
    # user — this archive did not unpack.
    try:
        if suffix == ".zip" or (not suffix and zipfile.is_zipfile(str(archive))):
            return _extract_zip(archive, dest, max_members, max_total_bytes, manual)
        if suffix in (".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar"):
            return _extract_tar(archive, dest, max_members, max_total_bytes, manual)
    except (ExtractionRefused, OSError):
        raise
    except Exception as exc:  # noqa: BLE001 - see the comment above: any other failure is corruption
        raise ExtractionRefused(
            f"{archive.name} is damaged and stopped unpacking part way through "
            f"({type(exc).__name__}: {exc}); the download is corrupt or the disk it landed on is "
            f"failing", manual=manual) from exc
    raise ExtractionRefused(
        f"ForgeLoop does not know how to unpack {archive.name!r} (known: "
        f"{', '.join(ARCHIVE_SUFFIXES)})", manual=manual)


def _extract_zip(archive: Path, dest: Path, max_members: int, max_total_bytes: int,
                 manual: str) -> List[Path]:
    """ZIP half of :func:`safe_extract`. See that docstring for the rules."""
    written: List[Path] = []
    total = 0
    try:
        zf = zipfile.ZipFile(str(archive))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ExtractionRefused(
            f"{archive.name} is not a readable zip archive ({exc}); the download is corrupt or the "
            f"server served something else", manual=manual) from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ExtractionRefused(
                f"{archive.name} declares {len(infos)} members, above the {max_members} cap",
                manual=manual)
        declared = sum(int(i.file_size or 0) for i in infos)
        if declared > max_total_bytes:
            raise ExtractionRefused(
                f"{archive.name} would expand to {fmt_bytes(declared)}, above the "
                f"{fmt_bytes(max_total_bytes)} cap", manual=manual)

        for info in infos:
            kind = _zip_member_kind(info)
            target = safe_member_path(info.filename, dest, manual=manual)
            if kind == "symlink":
                # Read a bounded prefix, not the whole member. The body of a symlink entry is its
                # target path — a few hundred bytes at most — and a member that CLAIMS to be a
                # symlink while decompressing to gigabytes is a bomb wearing a link's clothes. We
                # only need enough to name the target in the refusal.
                with zf.open(info) as link_body:
                    link_target = link_body.read(4096).decode("utf-8", errors="replace")
                raise _reject(
                    info.filename,
                    f"it is a symbolic link pointing at {link_target!r}"
                    + (" which is OUTSIDE the destination" if _escapes(link_target, target, dest)
                       else ""),
                    manual=manual)
            if kind == "dir":
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                total += _copy_capped(src, out, max_total_bytes - total, info.filename, manual)
            _apply_zip_mode(info, target)
            written.append(target)
    return written


def _extract_tar(archive: Path, dest: Path, max_members: int, max_total_bytes: int,
                 manual: str) -> List[Path]:
    """tar half of :func:`safe_extract`. See that docstring for the rules.

    Defensive rather than load-bearing today: llama.cpp has published ZIPs for every platform for
    years. It exists because the 2026 naming vintage in the test fixtures ships ``.tar.gz`` for
    Linux, and because "we only support the format upstream used last year" is how an installer
    breaks on a Tuesday."""
    written: List[Path] = []
    total = 0
    try:
        tf = tarfile.open(str(archive), "r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ExtractionRefused(
            f"{archive.name} is not a readable tar archive ({exc}); the download is corrupt or the "
            f"server served something else", manual=manual) from exc
    with tf:
        members = tf.getmembers()
        if len(members) > max_members:
            raise ExtractionRefused(
                f"{archive.name} declares {len(members)} members, above the {max_members} cap",
                manual=manual)
        declared = sum(int(m.size or 0) for m in members)
        if declared > max_total_bytes:
            raise ExtractionRefused(
                f"{archive.name} would expand to {fmt_bytes(declared)}, above the "
                f"{fmt_bytes(max_total_bytes)} cap", manual=manual)

        for member in members:
            target = safe_member_path(member.name, dest, manual=manual)
            if member.issym() or member.islnk():
                kind = "symbolic link" if member.issym() else "hard link"
                escapes = _escapes(member.linkname, target, dest)
                raise _reject(
                    member.name,
                    f"it is a {kind} pointing at {member.linkname!r}"
                    + (" which is OUTSIDE the destination" if escapes else ""),
                    manual=manual)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isreg():
                raise _reject(member.name,
                              "it is a device node, FIFO or other special file", manual=manual)
            src = tf.extractfile(member)
            if src is None:  # pragma: no cover - only for member types already rejected above
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with src, target.open("wb") as out:
                total += _copy_capped(src, out, max_total_bytes - total, member.name, manual)
            if os.name != "nt" and (member.mode or 0) & 0o111:
                _chmod_executable(target)
            written.append(target)
    return written


def _escapes(link_target: str, member_path: Path, dest: Path) -> bool:
    """Would following ``link_target`` from ``member_path`` land outside ``dest``?

    Used only to make a refusal message specific — the link is refused either way. Absolute targets
    escape by definition; relative ones are resolved against the member's own directory, which is how
    the OS would resolve them."""
    raw = str(link_target or "").replace("\\", "/")
    if not raw:
        return False
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        return True
    try:
        resolved = Path(os.path.normpath(str(member_path.parent / raw)))
        resolved.relative_to(Path(os.path.normpath(str(dest))))
        return False
    except (ValueError, OSError):
        return True


def _copy_capped(src: Any, out: Any, budget: int, name: str, manual: str) -> int:
    """Stream ``src`` into ``out``, refusing to exceed ``budget`` bytes. Returns bytes written.

    The declared size in an archive header is attacker-controlled, so the pre-flight sum is not
    enough — a member can declare 1 KB and decompress to 40 GB. This counts what actually lands."""
    written = 0
    chunk = 1 * MIB
    while True:
        block = src.read(chunk)
        if not block:
            break
        written += len(block)
        if written > budget:
            # The number quoted is the budget ACTUALLY applied — what is left of the archive's
            # allowance after every member before this one — not the module constant. Those differ
            # whenever a caller passed its own `max_total_bytes` or whenever earlier members have
            # already spent some of it, and a refusal that names a cap the run was not using is a
            # number a reader cannot reconcile with anything.
            raise ExtractionRefused(
                f"archive member {name!r} expanded past the {fmt_bytes(max(0, budget))} still "
                f"allowed for this archive; this is a decompression bomb guard", manual=manual)
        out.write(block)
    return written


def _apply_zip_mode(info: "zipfile.ZipInfo", target: Path) -> None:
    """Carry the executable bit across on POSIX; do nothing on Windows.

    ZIPs produced on Windows store no unix mode at all (``external_attr >> 16 == 0``), which is why
    llama.cpp's Linux bundles need :func:`_chmod_executable` from :func:`install` regardless of what
    this preserves."""
    if os.name == "nt":
        return
    mode = (info.external_attr >> 16) & 0o777
    if mode & 0o111:
        _chmod_executable(target)


def _chmod_executable(path: Path) -> None:
    """``chmod +x`` for user/group/other, preserving the read/write bits. Never raises.

    Best-effort on purpose: a filesystem that will not take a mode change (a FAT-formatted USB
    stick, a network share) is not a reason to fail an install that has otherwise succeeded — the
    binary simply will not start, and :func:`verify_install` reports that with a specific message."""
    try:
        current = path.stat().st_mode
        path.chmod(current | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


# =============================================================================================
# Install layout
# =============================================================================================
def runtime_root(root: Optional[Path] = None, env: Optional[Mapping[str, str]] = None) -> Path:
    """``<cache_root>/runtime/llama.cpp`` — the parent of every installed version. Pure."""
    base = Path(root) if root is not None else cache_root(env)
    return base / "runtime" / RUNTIME_NAME


def bin_dir(root: Optional[Path] = None, env: Optional[Mapping[str, str]] = None) -> Path:
    """``<cache_root>/bin`` — where the ACTIVE runtime is discoverable. Pure.

    This exact path is already the first entry
    :func:`forgeloop.fleet.runtimes.llamacpp.find_binary` searches, which is what makes an install
    take effect with no configuration, no PATH edit and no restart."""
    base = Path(root) if root is not None else cache_root(env)
    return base / "bin"


def install_dir_for(version: str, backend: Union[str, BackendSpec],
                    root: Optional[Path] = None,
                    env: Optional[Mapping[str, str]] = None) -> Path:
    """``<cache_root>/runtime/llama.cpp/<version>-<backend label>``. Pure.

    Version and backend are both in the directory name, and both are needed: two backends of the
    same build coexist during a fallback walk, and the same backend across two builds coexists while
    a user compares them. A name that dropped either would make one of those overwrite the other."""
    spec = BackendSpec.parse(backend)
    tag = str(version or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", tag):
        raise FleetError(f"install: version {version!r} is not a plausible directory name component")
    return runtime_root(root, env) / f"{tag}-{spec.label}"


@dataclass(frozen=True)
class InstalledRuntime:
    """One installed llama.cpp, as found on disk."""

    version: str
    backend: str
    path: Path
    binary: Optional[Path]
    size_bytes: int
    active: bool = False

    @property
    def label(self) -> str:
        """``"b4879-cuda12"`` — the directory name, and what :func:`uninstall` accepts."""
        return f"{self.version}-{self.backend}"


#: Binary names to look for inside an extracted bundle, best first. Mirrors
#: :data:`forgeloop.fleet.runtimes.llamacpp.BINARY_NAMES` — the same list, because a bundle whose
#: server the installer cannot find is a bundle the launcher will not find either.
BINARY_NAMES: Tuple[str, ...] = _llamacpp.BINARY_NAMES


def find_binary_in(directory: Path) -> Optional[Path]:
    """Locate ``llama-server`` inside an extracted bundle. Deterministic; ``None`` if absent.

    Bundles have been flat (``llama-server.exe`` at the root) and nested (``build/bin/llama-server``)
    at different times, so this walks — but it walks with a *total order*: shallower beats deeper,
    then the newer ``llama-server`` name beats the legacy ``server``, then alphabetical. Determinism
    matters here more than it looks: without it, an archive containing both a root binary and a
    ``build/bin`` copy could activate a different one on each run depending on directory iteration
    order, and the resulting "sometimes it has CUDA and sometimes it doesn't" is unfalsifiable."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    candidates: List[Tuple[int, int, str, Path]] = []
    for path in directory.rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        name = path.name.lower()
        if name not in tuple(n.lower() for n in BINARY_NAMES):
            continue
        depth = len(path.relative_to(directory).parts)
        rank = [n.lower() for n in BINARY_NAMES].index(name)
        candidates.append((depth, rank, str(path).lower(), path))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][3]


def companion_is_present(directory: Path, rule: CompanionRule) -> bool:
    """Has ``rule``'s companion already been unpacked into ``directory``? Never raises.

    **Filenames, not a manifest**, and the reason is the machine this was written on. A manifest
    written at install time is the obvious design and it is strictly better for every install made
    *after* it exists — and it can say nothing at all about the installs that already exist, which
    were written by a version of this module that did not know companions were a thing. Those are
    precisely the broken ones. So the test is evidence that survives having never been recorded:
    ``cudart64_12.dll`` is in the tree or it is not.

    ALL of ``rule.evidence`` must match. For CUDA that is deliberate rather than fussy — a tree with
    ``cudart64_*.dll`` but no ``cublas64_*.dll`` is a half-unpacked companion, and llama.cpp needs
    both. A rule with no evidence patterns returns ``True``: "we have no way to check" must not
    become "it is missing", or every run would re-download a companion it already has.

    The match is case-insensitive on every platform. Windows filesystems are, the only rule today is
    Windows-only, and a case-sensitive check that missed ``cudart64_12.DLL`` would trigger an
    endless repair."""
    directory = Path(directory)
    patterns = tuple(str(p).lower() for p in (rule.evidence or ()))
    if not patterns:
        return True
    try:
        if not directory.is_dir():
            return False
    except OSError:
        return False
    names: List[str] = []
    try:
        for child in directory.rglob("*"):
            try:
                if child.is_file():
                    names.append(child.name.lower())
            except OSError:
                continue
    except OSError:
        return False
    return all(any(fnmatch.fnmatchcase(name, pattern) for name in names) for pattern in patterns)


def missing_companions(directory: Path, backend: Union[str, BackendSpec],
                       platform_tag: str) -> Tuple[CompanionRule, ...]:
    """The companion rules for this build whose payload is NOT in ``directory``, in table order.

    This is what turns "an install is already here" into the three-way question :func:`install`
    actually needs to answer: complete (reuse it), incomplete (finish it in place), or absent
    (fetch it all). Optional rules are included in the answer — a caller repairing an install may as
    well fetch an optional companion it is missing while it is already talking to the release — but
    an optional rule never *forces* a repair, because :func:`install` only repairs when a REQUIRED
    companion is missing. See :meth:`InstallPlan.repair`."""
    return tuple(rule for rule in companion_rules_for(backend, platform_tag)
                 if not companion_is_present(directory, rule))


def _dir_size(path: Path) -> int:
    """Total bytes of a directory tree, ignoring anything unreadable. Never raises."""
    total = 0
    try:
        for child in Path(path).rglob("*"):
            try:
                if child.is_file():
                    total += child.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


def _active_record(root: Optional[Path] = None,
                   env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Read ``<runtime_root>/active.json``, or ``{}``. Never raises on a corrupt file.

    A corrupt marker means "we do not know what is active", which degrades to
    :func:`active_binary` scanning the bin directory. Raising here would make a one-byte truncation
    in a cache file break every subsequent command."""
    path = runtime_root(root, env) / ACTIVE_MARKER
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def installed_versions(root: Optional[Path] = None,
                       env: Optional[Mapping[str, str]] = None) -> List[InstalledRuntime]:
    """Every llama.cpp ForgeLoop has installed, newest build first.

    Reads the directory layout, not a manifest, so a version deleted with ``rm -rf`` simply stops
    being listed rather than becoming a stale entry that errors on use. Directory names that do not
    parse as ``<version>-<backend>`` are skipped silently: the runtime root is inside a cache the
    user is allowed to poke at, and a stray folder is not an error condition.

    Ordering is by build number descending where the version parses as ``b<digits>`` (which is every
    real llama.cpp tag), then by name, so ``fleet install --list`` reads newest-first without the
    caller sorting."""
    root_dir = runtime_root(root, env)
    active = _active_record(root, env)
    active_label = f"{active.get('version', '')}-{active.get('backend', '')}"
    out: List[InstalledRuntime] = []
    try:
        entries = sorted(root_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return out
    for entry in entries:
        if not entry.is_dir():
            continue
        name = entry.name
        if "-" not in name:
            continue
        version, _, backend = name.partition("-")
        if not version or not backend:
            continue
        try:
            BackendSpec.parse(backend)
        except FleetError:
            continue
        out.append(InstalledRuntime(
            version=version,
            backend=backend,
            path=entry,
            binary=find_binary_in(entry),
            size_bytes=_dir_size(entry),
            active=(name == active_label),
        ))

    def sort_key(item: InstalledRuntime) -> Tuple[int, int, str]:
        m = re.fullmatch(r"b(\d+)", item.version)
        return (0, -int(m.group(1)), item.label) if m else (1, 0, item.label)

    out.sort(key=sort_key)
    return out


def active_binary(root: Optional[Path] = None,
                  env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """The ``llama-server`` ForgeLoop would launch, or ``None``.

    Answers from ``active.json`` first (it names the exact file), and falls back to scanning
    ``<cache_root>/bin`` when the marker is missing or stale — which is what happens after a user
    unzips a build there by hand following :func:`manual_instructions`. That fallback is the point:
    the manual path and the automatic path must converge on the same directory, or the guide would be
    teaching users to do something ForgeLoop then ignores.

    Does NOT check that the file runs; that is :func:`verify_install`'s job and it costs a process
    spawn."""
    record = _active_record(root, env)
    candidate = str(record.get("binary") or "").strip()
    if candidate:
        path = Path(candidate)
        try:
            if path.is_file():
                return path
        except OSError:
            pass
    return find_binary_in(bin_dir(root, env))


def uninstall(version: str, *, backend: Optional[Union[str, BackendSpec]] = None,
              root: Optional[Path] = None,
              env: Optional[Mapping[str, str]] = None) -> List[Path]:
    """Delete an installed version. Returns the directories removed.

    ``version`` accepts either the bare build tag (``"b4879"``) or a full label
    (``"b4879-cuda12"``). A bare tag that matches more than one backend raises rather than guessing
    — deleting the CUDA build when the user meant the Vulkan one costs them a 200 MB re-download,
    and the ambiguity is trivially resolvable by naming the backend.

    If the removed version is the active one, ``<cache_root>/bin`` and the active marker are cleared
    in the same call. Leaving them would point ForgeLoop at hard links to deleted content — on
    Windows the links keep the file alive and the user would find their "uninstalled" runtime still
    serving, which is worse than either outcome."""
    wanted = str(version or "").strip()
    if not wanted:
        raise FleetError("uninstall: no version given")
    spec = BackendSpec.parse(backend) if backend is not None else None
    matches: List[InstalledRuntime] = []
    for item in installed_versions(root, env):
        if item.label == wanted:
            matches = [item]
            break
        if item.version == wanted and (spec is None or item.backend == spec.label):
            matches.append(item)
    if not matches:
        known = [i.label for i in installed_versions(root, env)]
        raise InstallError(
            f"no installed llama.cpp matches {wanted!r}"
            + (f" with backend {spec.label}" if spec else "")
            + (f"; installed: {', '.join(known)}" if known else "; nothing is installed"))
    if len(matches) > 1:
        raise InstallError(
            f"{wanted!r} matches {len(matches)} installs ({', '.join(m.label for m in matches)}); "
            f"pass the full label or a backend to say which one")

    removed: List[Path] = []
    for item in matches:
        if item.active:
            _clear_active(root, env)
        shutil.rmtree(item.path, ignore_errors=True)
        removed.append(item.path)
    return removed


def _clear_active(root: Optional[Path] = None, env: Optional[Mapping[str, str]] = None) -> None:
    """Empty ``<cache_root>/bin`` and delete the active marker. Best-effort, never raises."""
    target = bin_dir(root, env)
    try:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_symlink():
            target.unlink()
    except OSError:
        pass
    try:
        (runtime_root(root, env) / ACTIVE_MARKER).unlink()
    except OSError:
        pass


def activate(install_dir: Path, *, root: Optional[Path] = None,
             env: Optional[Mapping[str, str]] = None) -> Path:
    """Point ``<cache_root>/bin`` at an installed version. Returns the bin directory.

    **The atomicity story, stated plainly, including its limit.** The expensive and dangerous part —
    extraction — happens somewhere else entirely (:func:`install` unpacks into a staging directory
    and only renames a *complete* tree into the versioned location), so by the time this runs there
    is nothing half-finished to expose. What is left is making a small directory swap that never
    leaves ``bin`` holding a mixture of two versions:

    1. build ``bin.incoming-<pid>`` beside the target, populated with hard links to the installed
       files (falling back to a copy per file where ``os.link`` cannot work — a different volume, an
       exFAT stick, a network share). Hard links cost no disk space and give byte-identical content,
       which matters because the alternative, copying a CUDA bundle, is another 200 MB.
    2. rename any existing ``bin`` aside to ``bin.old-<pid>``,
    3. rename ``bin.incoming-<pid>`` into place,
    4. delete ``bin.old-<pid>``.

    Steps 2 and 3 are each an atomic directory rename on the same volume (POSIX ``rename``, Windows
    ``MoveFile``), so the honest limit is this: between them there is a microsecond-scale window in
    which ``<cache_root>/bin`` does not exist. A process searching for a binary at that instant sees
    "not installed" and moves on to the next search location. It never sees a partial install. That
    trade — a vanishingly brief *absence* instead of any possibility of a *mixture* — is deliberate,
    and it is why this does not try to be a single atomic operation that Windows cannot provide for
    directories anyway.

    Not used: a symlink. It would be one operation instead of N, but Windows requires either
    Developer Mode or an elevated process to create one, and an installer whose last step needs
    admin on the platform it is most needed on is not an installer.

    One more honest limit, this one platform-specific: on Windows a directory cannot be renamed
    while a file inside it is open, so activating a new build **while a llama-server launched from
    the old one is still running** fails with a sharing violation. The failure is clean — the
    previous ``bin`` is left exactly as it was and an :class:`InstallError` says so — but the fix is
    to stop the server first (``forgeloop fleet serve --stop``), and that is not something this
    function can do on the caller's behalf. POSIX has no such restriction: a running process keeps
    its inode and the rename simply succeeds."""
    install_dir = Path(install_dir)
    binary = find_binary_in(install_dir)
    if binary is None:
        raise InstallError(
            f"the extracted bundle at {install_dir} contains no {' or '.join(BINARY_NAMES)}; "
            f"either the wrong asset was downloaded or upstream changed the archive layout",
            manual=manual_instructions("cpu", platform_tag()))

    source = binary.parent
    target = bin_dir(root, env)
    target.parent.mkdir(parents=True, exist_ok=True)
    incoming = target.with_name(f"{target.name}.incoming-{os.getpid()}")
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir(parents=True)

    for child in sorted(source.iterdir(), key=lambda p: p.name):
        if not child.is_file():
            continue
        link = incoming / child.name
        try:
            os.link(str(child), str(link))
        except (OSError, NotImplementedError, AttributeError):
            shutil.copy2(str(child), str(link))
        if os.name != "nt":
            _chmod_executable(link)

    stale = target.with_name(f"{target.name}.old-{os.getpid()}")
    shutil.rmtree(stale, ignore_errors=True)
    try:
        if target.is_symlink() or target.exists():
            os.rename(str(target), str(stale))
        os.rename(str(incoming), str(target))
    except OSError as exc:
        shutil.rmtree(incoming, ignore_errors=True)
        if stale.exists() and not target.exists():
            os.rename(str(stale), str(target))
        raise InstallError(
            f"could not point {target} at the new install ({exc}); the previous runtime, if any, is "
            f"untouched", manual=manual_instructions("cpu", platform_tag())) from exc
    finally:
        shutil.rmtree(stale, ignore_errors=True)

    name = install_dir.name
    version, _, backend_label = name.partition("-")
    active_path = target / binary.name
    runtime_root(root, env).mkdir(parents=True, exist_ok=True)
    (runtime_root(root, env) / ACTIVE_MARKER).write_text(
        json.dumps({
            "version": version,
            "backend": backend_label,
            "dir": str(install_dir),
            "binary": str(active_path),
            "activated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2) + "\n",
        encoding="utf-8")
    return target


# =============================================================================================
# Verification
# =============================================================================================
#: (cause slug, substrings) in priority order. Order is load-bearing exactly as it is in
#: ``llamacpp._FAILURE_PATTERNS``: a missing CUDA DLL on Windows also produces a generic "could not
#: run" from the loader, so the specific pattern must be tested first or every recoverable
#: wrong-backend install would be reported as an unrecoverable broken file.
_DIAGNOSIS_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    # First, because it is the only DEFINITIVE one. The others infer a cause from an error message
    # the loader happened to print; this one is the binary's own enumeration of what it can see, and
    # it fires on a build that started cleanly and printed no error at all. If a later pattern
    # matched first, the most reliable observation in the module would be reported as a guess.
    ("no_gpu_devices", ("listed no devices", "available devices: (none)", "enumerated no devices")),
    ("missing_cuda_runtime", (
        "cudart64", "cublas64", "cublaslt64", "libcudart", "libcublas",
        "cuda driver version is insufficient", "cuda_error_system_driver_mismatch",
        "no cuda-capable device", "cuda error", "nvcuda.dll", "libcuda.so",
    )),
    ("missing_hip_runtime", ("amdhip64", "libamdhip", "hipblas", "rocblas", "librocblas")),
    ("missing_sycl_runtime", ("sycl7", "sycl8", "libsycl", "pi_level_zero", "ze_loader",
                              "intel oneapi", "libsvml")),
    ("missing_vulkan_loader", ("vulkan-1.dll", "libvulkan", "vk_icd", "no vulkan devices",
                               "failed to find a vulkan")),
    ("glibc_too_old", ("glibc_2.", "version `glibc", "libstdc++.so.6: version",
                       "cxxabi_", "glibcxx_")),
    ("wrong_architecture", ("not a valid win32 application", "exec format error",
                            "bad cpu type", "is not a valid application", "0xc000007b")),
    ("illegal_instruction", ("illegal instruction", "0xc000001d", "sigill")),
    ("missing_shared_library", ("cannot open shared object file", "error while loading shared "
                                "libraries", "the specified module could not be found",
                                "dll load failed", "image not found")),
    ("not_executable", ("not executable", "permission denied", "eacces")),
    ("not_found", ("not found", "no such file", "cannot find the file", "errno 2")),
    ("timed_out", ("timed out", "timeout")),
)

#: Human sentences for each slug: what almost certainly went wrong, and what to do next. Kept
#: separate from the patterns so the wording can be improved without touching the matcher.
_DIAGNOSIS_TEXT: Dict[str, str] = {
    "no_gpu_devices":
        "the binary runs, but its own `--list-devices` enumerated nothing. A GPU build that cannot "
        "see a GPU will start anyway and generate every token on the CPU at a fraction of the "
        "speed, which is why ForgeLoop treats this as a failed install rather than a warning. On "
        "Windows the overwhelmingly likely cause is that the accelerator runtime DLLs are not "
        "beside llama-server.exe — a CUDA build needs the `cudart-*` archive from the SAME release "
        "unpacked into the same folder (cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll). "
        "`forgeloop fleet install` fetches that archive automatically now; if this install predates "
        "that, re-running it repairs the folder in place without re-downloading the binaries. The "
        "other causes are a GPU driver too old for the build, and a card that is genuinely absent "
        "or disabled in Device Manager.",
    "missing_cuda_runtime":
        "the CUDA runtime this build needs is not present or the NVIDIA driver is older than the "
        "build's CUDA branch. On Windows the release also ships a `cudart-*` bundle whose DLLs must "
        "sit beside llama-server.exe; on Linux the driver's own libcuda must be installed.",
    "missing_hip_runtime":
        "the ROCm/HIP runtime this build needs is not installed. ForgeLoop cannot install it for "
        "you — the AMD HIP SDK is a separate download.",
    "missing_sycl_runtime":
        "the Intel oneAPI runtime this build needs is not installed. ForgeLoop cannot install it "
        "for you — it is a separate Intel download.",
    "missing_vulkan_loader":
        "the Vulkan loader or a Vulkan-capable driver is missing. Updating the GPU driver installs "
        "it on every vendor.",
    "glibc_too_old":
        "this Linux is older than the one upstream builds on (the assets are built on a recent "
        "Ubuntu), so its glibc/libstdc++ is too old for the binary. No amount of retrying fixes "
        "this; a container, a newer distribution, or a local build does.",
    "wrong_architecture":
        "the binary is for a different CPU architecture than this machine — an x64 build on arm64 "
        "or the reverse.",
    "illegal_instruction":
        "the binary uses CPU instructions this processor does not have. That means the ISA tier was "
        "read too optimistically; a lower CPU build is the fix.",
    "missing_shared_library":
        "a shared library the binary links against is missing. If this is a GPU build, it is almost "
        "always the accelerator runtime; if it is the CPU build, the platform bundle does not match "
        "this OS.",
    "not_executable":
        "the file exists but the operating system refused to execute it — usually a lost executable "
        "bit, occasionally an antivirus quarantine or an exec-mount restriction.",
    "not_found":
        "the binary is not where we just put it. Something removed it between extraction and the "
        "probe, which on Windows is very often antivirus.",
    "timed_out":
        "the binary started but never answered `--version`. That is unusual and usually means it is "
        "waiting on a driver that is itself hung.",
    "unknown":
        "the binary would not run and did not say why in a way ForgeLoop recognises.",
}


def diagnose_failure(text: str) -> str:
    """Map a failed probe's output to a cause slug. PURE, case-insensitive substrings.

    Substrings rather than exact messages for exactly the reason
    :func:`forgeloop.fleet.runtimes.llamacpp.classify_failure` gives: these strings come from the
    OS loader, the CUDA runtime and the C++ standard library, and they are reworded without notice.
    A stable fragment survives rewording; an exact message does not.

    Returns ``"unknown"`` when nothing matches, which is an honest answer and not a failure — the
    raw text is carried in the exception either way, so a wrong slug degrades the *advice* and never
    hides the truth."""
    low = str(text or "").lower()
    if not low.strip():
        return "unknown"
    for slug, patterns in _DIAGNOSIS_PATTERNS:
        for pattern in patterns:
            if pattern in low:
                return slug
    return "unknown"


def verify_install(path: Union[str, Path], runner: Optional[Any] = None, *,
                   choice: Optional[BackendChoice] = None,
                   spec: Optional[BackendSpec] = None) -> RuntimeProfile:
    """Run the installed ``llama-server --version`` and report what it can do.

    **Reuses the adapter rather than re-parsing.**
    :class:`forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter` already knows how to probe a binary
    for its build number, its compiled-in backends and its flag vocabulary, and it already handles
    the awkward parts (the version banner goes to stderr; some builds exit non-zero for
    ``--version``; ``--help`` layout has changed four times). Duplicating any of that here would
    guarantee that the installer's idea of "this build has CUDA" drifts from the launcher's. So this
    function constructs the adapter with ``binary=`` pointing at what we just extracted and asks it.

    ``path`` may be the binary itself or the directory it lives in. ``runner`` is the adapter's
    injectable probe runner, so the whole verification path is testable without spawning anything.

    **The contract that makes the fallback ladder work:** a binary that will not execute raises
    :class:`RuntimeUnusable` — never a raw ``OSError``, never ``FileNotFoundError``, never a
    ``CalledProcessError``. The exception names the likely cause (:func:`diagnose_failure`), says
    what to do about it, and carries ``next_fallback``, the next :class:`BackendSpec` on the ladder,
    so the caller's recovery is ``exc.next_fallback`` and not a re-derivation of the decision.

    A binary that DOES run but whose version banner does not mention the backend we installed
    produces a *note*, not an error. ``parse_backends`` reads a best-effort banner and older builds
    print nothing useful, so an empty backend list means "we could not tell" — treating it as a
    denial would fail installs that are perfectly fine.

    **The device probe is the part that can say NO.** For any backend other than ``cpu``, this then
    runs the binary's own ``--list-devices`` through
    :meth:`~forgeloop.fleet.runtimes.llamacpp.LlamaCppAdapter.probe_devices` and reads the three-way
    answer :func:`~forgeloop.fleet.runtimes.llamacpp.parse_device_list` produces:

    * **devices listed** — good, and they are recorded in ``notes`` so the CLI can print the card
      the user actually has instead of repeating what the banner claims.
    * **the header printed with nothing under it** — DEFINITIVE. The build ran, reached
      enumeration, and found zero accelerators. That raises :class:`RuntimeUnusable`, which feeds
      the existing fallback ladder, and that is the correct behaviour rather than a harsh one: a
      CUDA install that cannot see the card should become a Vulkan install that can, not a success
      message. This is the case that shipped broken — a Windows CUDA bundle with no CUDA runtime
      beside it verified clean, reported "It can drive: cpu", and quietly halved every benchmark
      afterwards.
    * **the flag is unsupported, or the probe said nothing** — unknown, and the lenient banner note
      above is all that is reported. An older build with a working CUDA backend lands here and must
      not be failed for being old.

    Note the asymmetry with the banner check: the banner is evidence about the BUILD (what it was
    compiled with) and enumeration is evidence about this MACHINE (what the build can reach). Only
    the second can be a denial, because only the second observed a negative rather than failing to
    observe a positive.

    The rule is applied uniformly to every non-``cpu`` backend, Metal included. That is the honest
    reading of "a GPU build that sees no GPU is broken", and it is worth flagging that macOS is the
    one place where it has no ladder underneath it (:func:`select_backend` gives Metal an empty
    fallback list on purpose), so a Metal build that enumerated nothing fails outright with the
    manual instructions rather than descending. That is the right outcome — there is no second macOS
    asset to try — but it does mean this check is the only thing standing between an Apple user and
    a hard failure, so it deliberately refuses only on the DEFINITIVE state and never on unknown."""
    return _verify(path, runner, choice=choice, spec=spec)[0]


def _verify(path: Union[str, Path], runner: Optional[Any] = None, *,
            choice: Optional[BackendChoice] = None,
            spec: Optional[BackendSpec] = None
            ) -> Tuple[RuntimeProfile, "_llamacpp.DeviceProbe"]:
    """:func:`verify_install`, plus the raw device probe. See that function for the whole rationale.

    Two return values rather than one because :func:`install` needs the device list as *data* — it
    goes into :attr:`InstallResult.devices` and from there into the CLI's "It can drive" line — and
    the public function's contract is a :class:`RuntimeProfile`. The alternatives were both worse:
    re-running the probe in ``install`` would pay a second process spawn to learn what was just
    learned, and parsing the devices back out of ``profile.notes`` means inventing a delimiter that
    cannot appear in a device name, which ``NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)``
    already breaks for the obvious choice of a comma."""
    target = Path(path)
    binary = target if target.is_file() else find_binary_in(target)
    spec = spec or (choice.spec if choice else None)
    label = spec.label if spec else "the runtime"
    nxt = choice.next_after(spec) if (choice and spec) else None
    manual = manual_instructions(spec or "cpu", platform_tag())

    if binary is None:
        raise RuntimeUnusable(
            f"no {' or '.join(BINARY_NAMES)} was found under {target} after installing {label}",
            manual=manual, cause="not_found", next_fallback=nxt)

    adapter = _llamacpp.LlamaCppAdapter(runner=runner, binary=str(binary))
    profile = adapter.detect(refresh=True)
    if profile.available:
        if spec and spec.backend not in ("cpu",) and profile.backends:
            wanted = "rocm" if spec.backend == "hip" else spec.backend
            if wanted not in profile.backends:
                profile.notes = "; ".join(filter(None, [
                    profile.notes,
                    f"this build's version banner lists {profile.backends} and does not mention "
                    f"{wanted}; llama.cpp's banner is best-effort so this may simply be an older "
                    f"build that does not print its backends, but if generation runs at CPU speeds "
                    f"the wrong asset was installed"]))
        if spec is None or spec.backend == "cpu":
            return profile, _llamacpp.DeviceProbe()
        probe = adapter.probe_devices()
        if probe.state == _llamacpp.DEVICES_LISTED and probe.accelerators:
            profile.notes = "; ".join(filter(None, [
                profile.notes,
                f"devices: {', '.join(str(d) for d in probe.accelerators)}"]))
            return profile, probe
        if probe.definitive_none or (probe.state == _llamacpp.DEVICES_LISTED
                                     and not probe.accelerators):
            listed = ", ".join(str(d) for d in probe.devices) or "(none)"
            raise RuntimeUnusable(
                f"the {label} build of llama.cpp was installed to {binary} and starts, but it "
                f"listed no devices — `llama-server --list-devices` reported: {listed}.\n"
                f"Likely cause (no_gpu_devices): {_DIAGNOSIS_TEXT['no_gpu_devices']}\n"
                f"A GPU build that cannot see a GPU is not a working install: it would serve every "
                f"request from the CPU while reporting success, so ForgeLoop refuses it here rather "
                f"than letting you discover it as unexplained slowness."
                + (f"\n\nNext thing to try: the {nxt.label} build "
                   f"(`forgeloop fleet install --backend {nxt.label}`)." if nxt else
                   "\n\nThere is no further automatic fallback for this machine."),
                manual=manual, cause="no_gpu_devices", next_fallback=nxt)
        # DEVICES_UNKNOWN: the build does not answer the question. Say so, and keep going — this is
        # every llama.cpp older than the flag, and failing them would be a regression.
        profile.notes = "; ".join(filter(None, [
            profile.notes,
            "this build does not answer --list-devices, so ForgeLoop could not confirm it can see "
            "a GPU; if generation runs at CPU speeds, the accelerator runtime is the first thing "
            "to check"]))
        return profile, probe

    detail = profile.notes or "the binary produced no output"
    cause = diagnose_failure(detail)
    advice = _DIAGNOSIS_TEXT.get(cause, _DIAGNOSIS_TEXT["unknown"])
    nxt_text = (f"\n\nNext thing to try: the {nxt.label} build "
                f"(`forgeloop fleet install --backend {nxt.label}`)."
                if nxt else
                "\n\nThere is no further automatic fallback for this machine.")
    raise RuntimeUnusable(
        f"the {label} build of llama.cpp was installed to {binary} but will not run here.\n"
        f"Likely cause ({cause}): {advice}\n"
        f"What the probe saw: {detail}{nxt_text}",
        manual=manual, cause=cause, next_fallback=nxt)


# =============================================================================================
# The guided manual fallback
# =============================================================================================
def expected_asset_hint(backend: Union[str, BackendSpec], platform_tag: str = "") -> str:
    """The asset filename SHAPE to look for on the release page, as a human pattern.

    A pattern rather than a name, because the exact spelling is upstream's to change — which is the
    same reason :func:`score_asset_name` exists. Two lines: one concrete pattern a person can scan
    ~15 filenames against in a couple of seconds, and beneath it the substitutions upstream has
    actually made, so a release that does not match the first line is still findable. Inlining the
    alternates into the pattern was tried and produced a line nobody could read."""
    spec = BackendSpec.parse(backend)
    plat, arch = split_platform_tag(platform_tag or _detect_platform_tag())
    alternates: List[str] = []
    if plat == "win":
        alternates.append("`windows` where this says `win`")
    if plat == "ubuntu":
        alternates.append("`linux` where this says `ubuntu`, and `.tar.gz` instead of `.zip`")

    if spec.backend == "cuda":
        major = spec.cuda_major or 12
        accel = f"-cuda-cu{major}.x"
        alternates.append(f"`{major}.x` where this says `cu{major}.x` (newer releases dropped the "
                          f"`cu` prefix)")
    elif spec.backend in ("metal", "cpu") and not spec.isa:
        # No accelerator segment. For Metal that is not an omission: no macOS bundle has ever
        # spelled it, because there is no macOS bundle without it (manual_instructions says so in
        # its own words, so it is not repeated in the alternates line).
        accel = ""
        if spec.backend == "cpu":
            alternates.append("`-cpu` inserted before the architecture on newer releases")
    elif spec.backend == "cpu":
        accel = f"-{spec.isa}"
        alternates.append(f"`-cpu` instead of `-{spec.isa}` on releases after the four ISA builds "
                          f"were merged into one that picks kernels at runtime")
    else:
        accel = f"-{spec.backend}"

    pattern = f"llama-<build>-bin-{plat}{accel}-{arch}.zip"
    if not alternates:
        return pattern
    return pattern + "\n      (upstream has also used: " + "; ".join(alternates) + ")"


def manual_instructions(backend: Union[str, BackendSpec], platform_tag: str = "",
                        *, tag: str = "", root: Optional[Path] = None,
                        env: Optional[Mapping[str, str]] = None) -> str:
    """The guided fallback: how to finish this install by hand. Always non-empty.

    Printed whenever the automatic path is refused (no consent), impossible (offline, rate-limited,
    a release with no matching asset) or unsuccessful (the binary will not run). It is the reason
    this module has no dead ends: **every** :class:`InstallError` carries this text, and
    ``str(exc)`` already includes it, so even a caller that catches the exception and prints nothing
    but the message still shows the user the way out.

    Four things, in the order a person needs them: the page, the file, the folder, the escape hatch.
    The folder is spelled as a real absolute path on THIS machine — a manual instruction that says
    "your fleet cache" and makes the reader work out where that is on Windows is a manual instruction
    that does not get followed."""
    spec = BackendSpec.parse(backend)
    tag_value = platform_tag or _detect_platform_tag()
    try:
        plat, _ = split_platform_tag(tag_value)
    except FleetError:
        # A caller handed us a tag we cannot read. That is not a reason to withhold the way out:
        # fall back to this machine's own tag and still print something actionable.
        tag_value = _detect_platform_tag()
        plat, _ = split_platform_tag(tag_value)
    target = bin_dir(root, env)
    page = f"{RELEASES_PAGE}/tag/{tag}" if tag else f"{RELEASES_PAGE}/latest"

    _, arch_value = split_platform_tag(tag_value)
    extra: List[str] = []
    for rule in companion_rules_for(spec, tag_value):
        # Driven by the same table the automatic path uses, so a rule added there cannot be
        # forgotten here — the manual instructions are what a user follows when the automatic path
        # failed, which is exactly when a stale second copy of the rule would hurt most.
        extra.append(
            f"   {'ALSO' if rule.required else 'OPTIONALLY ALSO'} download the "
            f"`{rule.fragment}-llama-bin-{plat}-{spec.backend}-<version>-{arch_value}.zip` from the "
            f"SAME release and unzip it into the SAME folder — pick the one whose version matches "
            f"the build you took above ({rule.fragment} for CUDA 13 will not work with CUDA 12 "
            f"binaries). It holds {rule.what}, and {rule.why}."
            + ("" if rule.required else " The build starts without it."))
    if spec.backend == "hip":
        extra.append("   The HIP build needs AMD's ROCm/HIP SDK installed separately. If you do not "
                     "have it, take the vulkan asset instead — it needs only the display driver.")
    if spec.backend == "sycl":
        extra.append("   The SYCL build needs Intel's oneAPI runtime installed separately. If you "
                     "do not have it, take the vulkan asset instead — it needs only the driver.")
    if spec.backend == "metal":
        extra.append("   Nothing else is needed: Metal is compiled into the macOS build. macOS may "
                     "quarantine the download — `xattr -dr com.apple.quarantine <folder>` clears it.")
    if plat == "ubuntu":
        extra.append("   After unzipping, `chmod +x` the binaries — zip archives do not carry the "
                     "executable bit.")

    lines = [
        f"How to install llama.cpp by hand ({spec.label}, {tag_value}) — four steps:",
        "",
        f" 1. Open {page}",
        " 2. Download the asset named like:",
        f"      {expected_asset_hint(spec, tag_value)}",
        f" 3. Unzip it so that llama-server{'.exe' if plat == 'win' else ''} ends up directly in:",
        f"      {target}",
        "    ForgeLoop looks there first, so nothing else needs configuring.",
    ]
    lines.extend(extra)
    lines.extend([
        "",
        " 4. Or, if you already have a llama-server somewhere else (a build of your own, a "
        "distro package, another tool's copy), skip all of the above and point ForgeLoop at it:",
        f"      {BINARY_ENV_VAR}=<full path to llama-server"
        f"{'.exe' if plat == 'win' else ''}>",
        "    That variable wins over everything, including anything ForgeLoop installed itself.",
        "",
        "Then run `forgeloop fleet scan` to confirm ForgeLoop can see it.",
    ])
    return "\n".join(lines)


# =============================================================================================
# install
# =============================================================================================
#: Disk needed as a multiple of the asset's compressed size: the archive and its expansion coexist
#: on disk during extraction. A PRIOR, not a measurement — llama.cpp bundles are mostly
#: already-compressed DLLs so they expand modestly, and 2.4x leaves room for the downloader's own
#: 1.15x safety margin on top of a ~2x expansion. Wrong in the safe direction costs a user nothing;
#: wrong in the unsafe direction fills their system drive, which is why it is not 1.1.
INSTALL_SPACE_MULTIPLIER: float = 2.4


@dataclass(frozen=True)
class InstallPlan:
    """What :func:`install` WOULD do, computed without downloading or writing anything.

    Exists so consent can be *informed*: a CLI can print the file list, the byte count and the
    destination, and only then ask. Consent obtained without telling the user they are about to pull
    630 MB is consent in name only — and 630 MB is the real number for a Windows CUDA install, not
    the 238.9 MB the primary asset alone declares. Every size on this object counts the WHOLE
    install (:attr:`assets`), because that is what the user pays for and what the volume has to
    hold; ``plan.asset.size_bytes`` is still there and still means the primary alone, but nothing
    that faces a person should use it.

    ``missing`` is the companion rules whose payload is not already in ``install_dir``, and together
    with ``already_installed`` it makes three states rather than two: nothing here (a full install),
    everything here (reuse it), or the binaries here without their runtime (:attr:`repair` — finish
    it in place, which is a 391 MB download instead of a 630 MB one)."""

    choice: BackendChoice
    spec: BackendSpec
    platform_tag: str
    asset: ReleaseAsset
    install_dir: Path
    bin_dir: Path
    already_installed: bool
    manual: str
    missing: Tuple[CompanionRule, ...] = ()

    @property
    def assets(self) -> Tuple[ReleaseAsset, ...]:
        """Every file this install fetches, primary first. See :attr:`ReleaseAsset.all_assets`."""
        return self.asset.all_assets

    @property
    def total_bytes(self) -> int:
        """Bytes for the complete install: primary plus every companion. Ignores what is on disk."""
        return self.asset.total_bytes

    @property
    def repair(self) -> bool:
        """Is this an install that exists but is missing a REQUIRED companion?

        Optional companions never make an install a repair. An optional side-bundle that upstream
        happens not to have published, or that a user deleted, is not a broken install and re-
        fetching it unasked would spend someone's bandwidth on a file that changes nothing."""
        return self.already_installed and any(rule.required for rule in self.missing)

    @property
    def pending_assets(self) -> Tuple[ReleaseAsset, ...]:
        """The assets that would actually be TRANSFERRED, given what is already on disk.

        A fresh install pending-lists everything. A repair pending-lists only the companions whose
        payload is absent — the 238.9 MB of binaries are already unpacked and correct, and making
        the user fetch them again to obtain a file that sits beside them would be the sort of thing
        that makes people install by hand instead. A complete install pending-lists nothing."""
        if not self.already_installed:
            return self.assets
        if not self.repair:
            return ()
        wanted = {rule.fragment for rule in self.missing}
        return tuple(a for a in self.asset.companions if a.companion_for in wanted)

    @property
    def download_bytes(self) -> int:
        """Bytes to transfer, counting what is already on disk. ``0`` for a complete install."""
        return sum(int(a.size_bytes or 0) for a in self.pending_assets)

    def summary(self) -> str:
        """One paragraph a CLI can print verbatim before asking for consent."""
        if self.already_installed and not self.repair:
            return (f"llama.cpp {self.asset.release_tag} ({self.spec.label}) is already installed at "
                    f"{self.install_dir}; nothing would be downloaded.")
        pending = self.pending_assets
        files = ", ".join(f"{a.name} ({fmt_bytes(a.size_bytes)})" for a in pending)
        unverified = [a.name for a in pending if not a.sha256]
        verified = ("" if not unverified else
                    f" No checksum is published for {', '.join(unverified)}, so for "
                    f"{'those' if len(unverified) > 1 else 'that one'} the HTTPS connection to "
                    f"github.com is what authenticates the bytes.")
        if self.repair:
            names = ", ".join(rule.what for rule in self.missing if rule.required)
            return (f"llama.cpp {self.asset.release_tag} ({self.spec.label}) is already installed at "
                    f"{self.install_dir}, but it is missing {names}. ForgeLoop would download "
                    f"{files} — {fmt_bytes(self.download_bytes)} in total — and unpack it into the "
                    f"existing folder. The {fmt_bytes(self.asset.size_bytes)} of binaries already "
                    f"there are not fetched again.{verified}")
        extra = ("" if len(pending) < 2 else
                 f" Both files go into the same folder: {self.asset.name} is the server and its "
                 f"companion holds the runtime libraries it will not start without.")
        return (f"ForgeLoop would download {files} — {fmt_bytes(self.total_bytes)} in total — from "
                f"the llama.cpp {self.asset.release_tag} release, verify each file, unpack them "
                f"into {self.install_dir}, and make the result discoverable at {self.bin_dir}."
                f"{extra}{verified}\n"
                f"Why this build: {self.choice.why}")


@dataclass
class InstallResult:
    """What :func:`install` actually did. Every field is an observation, not a plan."""

    backend: str
    version: str
    asset: ReleaseAsset
    install_dir: Path
    binary: Path
    bin_dir: Path
    runtime: RuntimeProfile
    downloaded_bytes: int
    reused: bool = False
    fallbacks: Tuple[str, ...] = ()
    notes: List[str] = field(default_factory=list)
    #: Every archive that was unpacked into ``install_dir``, primary first. Plural because a Windows
    #: CUDA install is two files, and a result that named only the first would disagree with the
    #: plan the user consented to.
    assets: Tuple[ReleaseAsset, ...] = ()
    #: What the installed binary said when asked to enumerate its devices, as
    #: ``["CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5013 MiB free)"]``. Empty means the build does
    #: not answer ``--list-devices`` (an install that enumerated ZERO devices does not get here — it
    #: raises :class:`RuntimeUnusable`), so a CLI must render empty as "not reported" and never as
    #: "no GPU". This is a MEASUREMENT: it is what the binary on disk printed, not what the release
    #: name or the version banner claims.
    devices: Tuple[str, ...] = ()
    #: True when the install already existed and only its missing companion was fetched.
    repaired: bool = False

    def summary(self) -> str:
        """One line for the CLI. Says where it went and what it is, not what it will do."""
        what = ("repaired the already-installed" if self.repaired else
                "reused the already-installed" if self.reused else "installed")
        version = f" {self.runtime.version}" if self.runtime.version else ""
        drives = (", ".join(self.devices) if self.devices
                  else "not reported (this build does not answer --list-devices)")
        return (f"{what} llama.cpp {self.version} ({self.backend}){version} at {self.binary}; "
                f"devices it can drive: {drives}")


def _first_rung_with_an_asset(choice: BackendChoice, *, fetch: Optional[Fetcher],
                              platform_tag: str, version: str,
                              env: Optional[Mapping[str, str]],
                              release: Optional[Mapping[str, Any]]
                              ) -> Tuple[BackendSpec, ReleaseAsset, BackendChoice]:
    """The highest rung of ``choice.ladder`` this release actually publishes a build for.

    Returns the rung, its asset, and a ``choice`` whose ``spec``/``fallbacks``/``notes`` describe
    where it landed — so everything downstream (the consent prompt, the install directory name, the
    manual instructions) talks about the build that will really be fetched.

    The last rung's :class:`AssetNotFound` is what propagates when nothing matches, because the
    bottom of the ladder is the CPU build and its listing is the most informative: an asset table
    that has nothing for the plain CPU build is a release that has nothing for this PLATFORM, which
    is a different problem from "no GPU build for this card" and reads that way."""
    ladder = list(choice.ladder) or [choice.spec]
    skipped: List[str] = []
    last: Optional[AssetNotFound] = None
    for spec in ladder:
        try:
            asset = resolve_release(fetch=fetch, backend=spec, platform_tag=platform_tag,
                                    version=version, env=env, release=release)
        except AssetNotFound as exc:
            skipped.append(spec.label)
            last = exc
            continue
        if not skipped:
            return spec, asset, choice
        landed = BackendChoice(
            spec=spec,
            fallbacks=tuple(r for r in ladder if r != spec and r.label not in skipped),
            why=(f"{choice.why} This release publishes no "
                 f"{', '.join(skipped)} build for this machine, so ForgeLoop dropped to "
                 f"{spec.label}."),
            notes=tuple(choice.notes) + (
                f"this llama.cpp release ships no {', '.join(skipped)} build for this machine; "
                f"{spec.label} is the fastest one it does ship",),
        )
        return spec, asset, landed
    assert last is not None  # the loop body either returns or sets `last`
    raise last


def resolve_install(*, hardware: HardwareProfile, fetch: Optional[Fetcher] = None,
                    backend: Optional[Union[str, BackendSpec]] = None,
                    version: str = "latest", dest: Optional[Path] = None,
                    root: Optional[Path] = None,
                    env: Optional[Mapping[str, str]] = None,
                    release: Optional[Mapping[str, Any]] = None) -> InstallPlan:
    """Work out exactly what :func:`install` would do, WITHOUT downloading or writing anything.

    Makes one small HTTP request (the release metadata) and no more — and not even that when the
    caller passes ``release``. This is the function a CLI calls to fill in a consent prompt, and it
    is safe to call speculatively.

    ``backend`` overrides :func:`select_backend`. An override still gets a ladder — the one
    :func:`select_backend` would have built for this machine, with the override at the top — so a
    user who forces ``vulkan`` on an NVIDIA box still has somewhere to fall to.

    ``dest`` relocates the RUNTIME directory (where ``<version>-<backend>`` trees are unpacked),
    not the whole cache: activation still points ``<cache_root>/bin`` at the result, because that is
    where the launcher looks and moving it would make the install invisible. Useful for putting a
    large install on a second drive; note that ``bin`` then holds copies rather than hard links,
    since links cannot cross a volume.

    **When ForgeLoop is choosing the backend, the PLAN walks the ladder too.** If this release
    publishes nothing for the preferred rung, the next rung is resolved instead and a note says so.
    That is not a convenience: :func:`install_with_fallback` descends on the same failure, so a plan
    that stopped at the first rung would describe an install that was never going to be attempted —
    and a CLI which shows the plan before asking would refuse a machine that had a perfectly good
    build one rung down. The case is live rather than theoretical: llama.cpp has stopped publishing
    CUDA 11 builds, so every NVIDIA box with a pre-2023 driver takes this path.

    An EXPLICIT ``backend`` never walks. The caller forced a build and is owed the error about that
    build, not a quiet substitution — the same asymmetry :func:`install_with_fallback` applies to
    its own ``backend`` override.

    **The plan describes the whole install, not its first file.** ``asset.companions`` carries the
    side-bundles this backend also needs (:class:`CompanionRule`), :attr:`InstallPlan.total_bytes`
    is their sum, and :attr:`InstallPlan.missing` says which of them are not already unpacked in
    ``install_dir``. That last one is what makes an incomplete install visible: a directory holding
    the CUDA binaries and no CUDA runtime is neither "installed" nor "absent", and reporting it as
    the first is how a broken install stays broken through repeated re-runs of this command."""
    choice = select_backend(hardware)
    spec = BackendSpec.parse(backend) if backend is not None else choice.spec
    if spec != choice.spec:
        remaining = tuple(r for r in choice.ladder if r != spec)
        choice = BackendChoice(
            spec=spec, fallbacks=remaining,
            why=(f"backend was overridden to {spec.label} by the caller. For reference, ForgeLoop "
                 f"would have chosen {choice.spec.label}: {choice.why}"),
            notes=choice.notes)
    tag = platform_tag(hardware)
    if backend is not None:
        asset = resolve_release(fetch=fetch, backend=spec, platform_tag=tag, version=version,
                                env=env, release=release)
    else:
        spec, asset, choice = _first_rung_with_an_asset(
            choice, fetch=fetch, platform_tag=tag, version=version, env=env, release=release)
    # Both branches go through install_dir_for's tag validation: the release tag arrives from a
    # network response and becomes a directory name, and `dest` must not be a way around that.
    target = install_dir_for(asset.release_tag, spec, root, env)
    if dest is not None:
        target = Path(dest) / target.name
    installed = find_binary_in(target) is not None
    return InstallPlan(
        choice=choice,
        spec=spec,
        platform_tag=tag,
        asset=asset,
        install_dir=target,
        bin_dir=bin_dir(root, env),
        already_installed=installed,
        manual=manual_instructions(spec, tag, tag=asset.release_tag, root=root, env=env),
        # Only meaningful for a directory that already holds binaries; for a fresh install every
        # rule is trivially "missing" and saying so would make `repair` true for something that does
        # not exist yet.
        missing=missing_companions(target, spec, tag) if installed else (),
    )


def install(*, hardware: HardwareProfile, confirm: bool = False,
            fetch: Optional[Fetcher] = None, dest: Optional[Path] = None,
            progress: Optional[ProgressFn] = None,
            backend: Optional[Union[str, BackendSpec]] = None,
            version: str = "latest", runner: Optional[Any] = None,
            verify: bool = True, keep_archive: bool = False,
            root: Optional[Path] = None, env: Optional[Mapping[str, str]] = None,
            release: Optional[Mapping[str, Any]] = None) -> InstallResult:
    """Install llama.cpp for this machine. **Requires ``confirm=True``.**

    **The consent gate is the first statement in the body and it has no override.** Not an
    environment variable, not a config key, not "assume yes when stdin is a TTY". This function
    downloads hundreds of megabytes over someone's connection and writes executables to their disk,
    and the only thing that authorises it is a caller passing ``confirm=True`` — a decision that has
    to be made in code a human wrote, in a place a human can see. Use :func:`resolve_install` to
    find out what would happen (asset, size, destination) and show it before asking. There is
    deliberately no way for a planner, a recovery ladder or an agent to reach this by accident.

    The sequence, and why the order is the design:

    1. **Consent**, before anything else — including before the metadata request, so a refused
       install makes no network traffic at all.
    2. **Resolve** the backend and the assets (:func:`resolve_install`) — plural, because a build
       can be more than one archive (:class:`CompanionRule`). What happens next depends on what is
       already on disk, and there are three answers, not two:

       * nothing installed -> fetch everything;
       * installed and complete -> stop here and return ``reused=True``. An install must be
         idempotent, because the CLI calls it after a failed launch and re-downloading 200 MB to
         arrive at the same bytes wastes the user's connection;
       * installed but missing a REQUIRED companion -> **repair it in place**. Only the missing
         companion is fetched; the binaries already unpacked are left alone. This is the path that
         exists for machines that were installed before this module knew companions were a thing —
         they have a perfectly good 238.9 MB CUDA bundle and no CUDA runtime, and making them pay
         for the bundle a second time to obtain the file that belongs beside it would be absurd.

    3. **Pre-flight the disk** for every pending archive *plus* its expansion
       (:data:`INSTALL_SPACE_MULTIPLIER`). :func:`forgeloop.fleet.download.download` already refuses
       to start a transfer that cannot fit, but it only knows about the one archive it is moving;
       unpacking needs the space again, a build can be two archives, and discovering either of those
       after 630 MB is the wrong time.
    4. **Download** each asset, via :func:`forgeloop.fleet.download.download` — which already
       implements resumable range requests, the 200-vs-206-vs-416 server behaviours, streaming to a
       ``.part``, size and sha256 verification, and atomic publication. None of that is
       re-implemented here; this module contributes the URL, the expected size and (when GitHub
       publishes one) the digest. The archives land in a ``.cache/`` directory beside the install
       directories (``<runtime_root>/.cache/``, or ``<dest>/.cache/`` when ``dest`` was given), so
       the downloads, the staging tree and the final rename are all on one volume — which is what
       makes the rename atomic and what lets one disk check cover all of it. Progress is reported
       against the whole install rather than per file (:func:`_span_progress`).
    5. **Extract every archive into ONE staging directory** with :func:`safe_extract` — the
       companion unpacks alongside the binaries, through the same containment checks and never
       around them — then rename the *complete* tree into ``<version>-<backend>``. This is the
       invariant: a half-extracted install is never at a discoverable path, because the discoverable
       path only ever comes into existence as a finished rename. (The repair path is the documented
       exception; see :func:`_merge_into` for what replaces the guarantee there and why it is
       enough.)
    6. **chmod +x** on POSIX (zip archives do not carry the executable bit).
    7. **Activate**: point ``<cache_root>/bin`` at it (:func:`activate`).
    8. **Verify** by running it (:func:`verify_install`) — the one measured step. A binary that will
       not start, *or that starts and enumerates no GPU when a GPU build was installed*, raises
       :class:`RuntimeUnusable` naming the likely cause and the next rung of the ladder. The install
       is left on disk: it cost a download, the user may want to inspect it, and ``uninstall`` is
       one command.

    Any :class:`forgeloop.fleet.download.DownloadError` — a full disk, a checksum mismatch, a
    truncated transfer, an HTTP error — is re-raised as an :class:`InstallError` carrying the manual
    instructions, with the original preserved as ``__cause__``. That is the no-dead-ends rule
    applied to the one part of the pipeline this module did not write.

    Parameters worth naming: ``dest`` relocates the runtime directory only (see
    :func:`resolve_install`); ``runner`` is the probe runner :func:`verify_install` uses, injected in
    tests; ``verify=False`` skips step 8, which is for a caller that intends to run its own probe
    and does not want to pay two process spawns; ``keep_archive`` leaves the downloaded zip in
    ``.cache`` (it is deleted by default, because it is hundreds of megabytes of bytes we have
    already unpacked); ``release`` supplies the release JSON directly and skips the API request
    entirely."""
    if not confirm:
        choice = select_backend(hardware)
        spec = BackendSpec.parse(backend) if backend is not None else choice.spec
        tag = platform_tag(hardware)
        raise ConsentRequired(
            "install() will download a llama.cpp release (typically 20-650 MB depending on backend "
            "— a Windows CUDA build is TWO archives, the binaries and the CUDA runtime they will "
            "not start without) and write executable files into ForgeLoop's cache. It refuses to do "
            "that without an explicit decision, so it must be called with confirm=True.\n"
            "Nothing has been downloaded and nothing has been written. Call resolve_install(...) "
            "first to see exactly which files would be fetched, how large they are in total, and "
            f"where they would go, show that to the person, and pass their answer through as "
            f"confirm.\n"
            f"For reference, this machine would get the {spec.label} build.",
            manual=manual_instructions(spec, tag, root=root, env=env))

    plan = resolve_install(hardware=hardware, fetch=fetch, backend=backend, version=version,
                           dest=dest, root=root, env=env, release=release)
    notes: List[str] = list(plan.choice.notes)
    fallbacks = tuple(r.label for r in plan.choice.fallbacks)

    if plan.already_installed and not plan.repair:
        binary = find_binary_in(plan.install_dir)
        assert binary is not None  # already_installed is defined as "find_binary_in returned"
        activate(plan.install_dir, root=root, env=env)
        profile, probe = (_verify(plan.install_dir, runner, choice=plan.choice, spec=plan.spec)
                          if verify else
                          (RuntimeProfile(name=RUNTIME_NAME, binary=str(binary)),
                           _llamacpp.DeviceProbe()))
        notes.append(f"{plan.asset.release_tag} ({plan.spec.label}) was already installed; "
                     f"nothing was downloaded")
        return InstallResult(
            backend=plan.spec.label, version=plan.asset.release_tag, asset=plan.asset,
            install_dir=plan.install_dir, binary=active_binary(root, env) or binary,
            bin_dir=plan.bin_dir, runtime=profile, downloaded_bytes=0, reused=True,
            fallbacks=fallbacks, notes=notes, assets=plan.assets,
            devices=tuple(str(d) for d in probe.accelerators))

    pending = plan.pending_assets
    if plan.repair:
        notes.append(
            f"{plan.asset.release_tag} ({plan.spec.label}) was already installed at "
            f"{plan.install_dir} but was missing "
            f"{', '.join(rule.what for rule in plan.missing if rule.required)}; ForgeLoop completed "
            f"it in place and did not re-download the "
            f"{fmt_bytes(plan.asset.size_bytes)} of binaries")

    # The archives, the staging tree and the final install all live under the same parent, so the
    # rename that publishes the finished tree is a same-volume rename (the only kind that is
    # atomic) and the disk check covers the one volume that actually has to hold all three.
    staging_parent = plan.install_dir.parent
    archive_dir = staging_parent / ".cache"
    archive_dir.mkdir(parents=True, exist_ok=True)

    # The archives and their expansion coexist. download() checks ONE archive at a time; this checks
    # the whole install at once, which is the number that matters when a build is two files. The
    # b10588 Windows CUDA install is 238.9 MB of binaries plus a 391.4 MB runtime, so a check
    # against the primary alone passes on a volume that the install then fills.
    pending_bytes = sum(int(a.size_bytes or 0) for a in pending)
    needed = int(pending_bytes * INSTALL_SPACE_MULTIPLIER)
    try:
        check_disk_space(archive_dir, needed, DEFAULT_MIN_FREE_MULTIPLIER)
    except DownloadError as exc:
        listing = ", ".join(f"{a.name} ({fmt_bytes(a.size_bytes)})" for a in pending)
        raise InstallError(
            f"not enough room to install llama.cpp {plan.asset.release_tag} ({plan.spec.label}): "
            f"it is {len(pending)} archive{'s' if len(pending) != 1 else ''} totalling "
            f"{fmt_bytes(pending_bytes)} — {listing} — and unpacking them needs about that much "
            f"again, so ForgeLoop wants roughly {fmt_bytes(needed)} free under {archive_dir}. "
            f"{exc}",
            manual=plan.manual) from exc

    archives: List[Tuple[ReleaseAsset, Path]] = []
    transferred = 0
    for asset in pending:
        archive = archive_dir / asset.name
        try:
            # Note the deliberate absence of any Authorization header here: release assets redirect
            # to a different origin, and a forwarded bearer token is a leaked credential.
            _download(asset.url, archive,
                      expected_size=asset.size_bytes or None,
                      sha256=asset.sha256,
                      progress=_span_progress(progress, transferred, pending_bytes),
                      fetch=fetch)
        except DownloadError as exc:
            raise InstallError(
                f"could not download {asset.name} from {asset.url}: {exc}",
                manual=plan.manual) from exc
        archives.append((asset, archive))
        transferred += int(asset.size_bytes or 0)

    staging = staging_parent / f".staging-{plan.asset.release_tag}-{plan.spec.label}-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        # Every archive unpacks into the SAME staging directory, through the same containment
        # checks. That is what "the companion sits beside the binaries" means on disk, and doing it
        # in staging rather than into the live tree is what keeps a refused or corrupt companion
        # from ever touching an install that currently works.
        for asset, archive in archives:
            safe_extract(archive, staging, manual=plan.manual)
        if os.name != "nt":
            _chmod_bundle(staging)
        final = plan.install_dir
        final.parent.mkdir(parents=True, exist_ok=True)
        if plan.repair:
            _merge_into(staging, final)
            shutil.rmtree(staging, ignore_errors=True)
        else:
            if final.exists():
                # A directory here with no binary in it (already_installed was False) is a previous
                # run's wreckage. Replacing it is the point of having a staging directory.
                shutil.rmtree(final, ignore_errors=True)
            os.rename(str(staging), str(final))
    except ExtractionRefused:
        # The archive is DELETED on a containment refusal, and only there. Keeping a partial
        # extraction's input would let the next run "resume" onto bytes we have already judged
        # hostile; keeping it after a merely unlucky failure (a full disk mid-unpack) is what makes
        # the retry free, which is why the other branches leave it alone.
        shutil.rmtree(staging, ignore_errors=True)
        for _asset, archive in archives:
            try:
                archive.unlink()
            except OSError:
                pass
        raise
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise InstallError(
            f"could not unpack {plan.asset.release_tag} ({plan.spec.label}) into "
            f"{plan.install_dir}: {exc}. The downloaded archives were left in {archive_dir} so a "
            f"retry does not have to fetch them again.",
            manual=plan.manual) from exc
    if not keep_archive:
        for _asset, archive in archives:
            try:
                archive.unlink()
            except OSError:
                pass

    activate(plan.install_dir, root=root, env=env)
    binary = active_binary(root, env) or find_binary_in(plan.install_dir)
    if binary is None:  # pragma: no cover - activate() raises first
        raise InstallError(
            f"{plan.asset.name} unpacked but contains no {' or '.join(BINARY_NAMES)}",
            manual=plan.manual)

    profile, probe = (_verify(plan.install_dir, runner, choice=plan.choice, spec=plan.spec)
                      if verify else
                      (RuntimeProfile(name=RUNTIME_NAME, binary=str(binary)),
                       _llamacpp.DeviceProbe()))
    unverified = [a.name for a in pending if not a.sha256]
    if unverified:
        notes.append(
            f"this release publishes no sha256 for {', '.join(unverified)}, so "
            f"{'those downloads were' if len(unverified) > 1 else 'that download was'} verified by "
            f"size only; the transport (HTTPS to github.com) is what authenticated the bytes")
    return InstallResult(
        backend=plan.spec.label, version=plan.asset.release_tag, asset=plan.asset,
        install_dir=plan.install_dir, binary=binary, bin_dir=plan.bin_dir, runtime=profile,
        downloaded_bytes=pending_bytes, reused=False, fallbacks=fallbacks, notes=notes,
        assets=plan.assets, devices=tuple(str(d) for d in probe.accelerators),
        repaired=bool(plan.repair))


def _span_progress(progress: Optional[ProgressFn], done_before: int,
                   grand_total: int) -> Optional[ProgressFn]:
    """Re-base one file's progress onto the whole install's byte count.

    :func:`forgeloop.fleet.download.download` reports ``(done, total)`` for the file it is moving,
    which was the whole truth while an install was one file. With a companion it is half of one: a
    caller that renders a percentage would watch it climb to 100% and start again, and a caller that
    throttles its output by fraction (the CLI does) would print nothing at all for the second file,
    because its own high-water mark is already past 1.0. So each transfer is offset by the bytes
    already moved and reported against the total for the install.

    ``None`` in, ``None`` out — a caller that wants no progress must not be given a wrapper."""
    if progress is None:
        return None
    base = max(0, int(done_before))
    total = max(1, int(grand_total))

    def report(done: int, _file_total: Optional[int], rate: float) -> None:
        progress(min(total, base + max(0, int(done))), total, rate)

    return report


def _merge_into(source: Path, destination: Path) -> None:
    """Move everything under ``source`` into ``destination``, replacing files of the same name.

    The repair path's last step, and the one place in this module where a finished tree is added to
    rather than renamed into place. The usual invariant — a discoverable path only ever comes into
    existence as a complete rename — cannot apply here, because the discoverable path already exists
    and holds a working set of binaries that the user does not want deleted and re-fetched.

    What replaces it is a weaker but sufficient guarantee: the *archive* was already unpacked
    somewhere else and passed every containment check before a single byte of it reached the live
    install, so what is being moved here is known-good content from a known-good archive. Files
    appear one at a time and a crash halfway leaves a partial set of DLLs — which is exactly the
    state the install was already in, and which the next run detects and repairs again, because
    :func:`companion_is_present` requires ALL of a rule's evidence and not one file of it.

    ``os.replace`` rather than ``shutil.move`` so that overwriting an existing file of the same name
    is atomic and does not depend on the destination not existing."""
    source = Path(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for child in sorted(source.rglob("*"), key=lambda p: str(p)):
        relative = child.relative_to(source)
        target = destination / relative
        if child.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(child), str(target))


def _chmod_bundle(directory: Path) -> None:
    """``chmod +x`` the things in an extracted bundle that need it, on POSIX only.

    ZIP archives built by Windows CI carry no unix mode at all, so a Linux user unpacking
    ``llama-...-bin-ubuntu-x64.zip`` gets a ``llama-server`` with mode 0644 and a "Permission
    denied" that looks like a ForgeLoop bug. The rule: an extensionless regular file, a shared
    object (``.so``, ``.so.1``, ``.dylib``), or anything whose name starts with ``llama-``. It is
    deliberately generous — marking a README executable is harmless, and failing to mark a helper
    binary breaks the tools the user reaches for next."""
    for path in Path(directory).rglob("*"):
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        name = path.name
        low = name.lower()
        if ("." not in name or low.endswith((".so", ".dylib")) or ".so." in low
                or low.startswith("llama-") or low.startswith("ggml")):
            _chmod_executable(path)


def install_with_fallback(*, hardware: HardwareProfile, confirm: bool = False,
                          max_attempts: int = 3, **kwargs: Any) -> InstallResult:
    """Walk the fallback ladder: install, verify, and try the next rung when THIS one cannot work.

    This is what makes :attr:`BackendChoice.fallbacks` more than a comment. Two failures descend,
    and they are exactly the two a different backend can fix:

    * :class:`RuntimeUnusable` — "the binary is on disk and will not run here".
    * :class:`AssetNotFound` — "this release publishes no build for this backend on this machine".
      That one is per-RUNG by construction: the matcher was asked for a cuda11 build and this
      release has none, which says nothing at all about whether it has a vulkan one. It used to
      propagate, on the reasoning that "a different backend cannot fix a missing release" — true of
      a release with no assets for this *platform*, and false of the far more common case where
      upstream simply stopped shipping one backend. llama.cpp dropping CUDA 11 turned that
      distinction from theoretical into the reason an install failed outright on a machine that had
      a perfectly good Vulkan path. :class:`CompanionAssetNotFound` is a subclass and descends for
      the same reason: a CUDA bundle whose CUDA runtime the release does not publish is not an
      installable build, and Vulkan one rung down needs nothing extra.

    Everything else propagates immediately — a network error, a full disk, a refused extraction —
    because retrying those with a different backend just fails again more slowly, on the user's
    bandwidth.

    ``confirm`` covers the whole walk, not each rung. The thing the user agreed to is "install a
    llama.cpp runtime for me"; asking again after the first one turned out to be the wrong backend
    would be a worse experience and no more informed. ``max_attempts`` bounds the bandwidth: three
    rungs is at most a few hundred megabytes, and every attempt after the first is announced through
    ``progress`` and recorded in :attr:`InstallResult.notes`.

    If every rung fails, the LAST exception is raised — it is the one describing the CPU build, the
    rung that should always work, so its diagnosis is the most informative about what is actually
    wrong with the machine."""
    choice = select_backend(hardware)
    override = kwargs.pop("backend", None)
    ladder = list(choice.ladder) if override is None else [BackendSpec.parse(override)] + [
        r for r in choice.ladder if r != BackendSpec.parse(override)]
    attempts = max(1, int(max_attempts))
    notes: List[str] = []
    last: Optional[InstallError] = None
    for spec in ladder[:attempts]:
        try:
            result = install(hardware=hardware, confirm=confirm, backend=spec, **kwargs)
        except RuntimeUnusable as exc:
            notes.append(f"the {spec.label} build installed but would not run ({exc.cause})")
            last = exc
            continue
        except CompanionAssetNotFound as exc:
            # A more specific sentence for a more specific fact. "publishes no cuda12 build" would
            # be wrong here — it publishes one, and it is unusable because the runtime that belongs
            # beside it is not there. A user who reads the general wording and then sees the CUDA
            # bundle sitting on the release page has been told something they can check and
            # disprove, which costs more trust than saying nothing would.
            rule = exc.rule.fragment if exc.rule else "companion"
            notes.append(f"this release publishes a {spec.label} build but not the {rule} archive "
                         f"it needs, so installing it would have produced a GPU build that runs on "
                         f"the CPU")
            last = exc
            continue
        except AssetNotFound as exc:
            # Deliberately worded as "publishes no build" rather than "failed": nothing was
            # downloaded, nothing was written, and the user's next question is which backend they
            # ended up on — which the note answers by naming what each rung did NOT have.
            notes.append(f"this release publishes no {spec.label} build for this machine")
            last = exc
            continue
        result.notes = list(notes) + list(result.notes)
        return result
    assert last is not None  # the loop body either returns or sets `last`
    raise last


__all__ = [
    "ACTIVE_MARKER", "ARCHIVE_SUFFIXES", "BACKENDS", "BINARY_ENV_VAR", "BINARY_NAMES",
    "COMPANION_RULES",
    "CUDA11_MIN_DRIVER", "CUDA12_MIN_DRIVER", "INSTALL_SPACE_MULTIPLIER", "ISA_TIERS",
    "MAX_KNOWN_CUDA_MAJOR",
    "MATCH_FLOOR", "MAX_MEMBERS", "MAX_TOTAL_BYTES", "RELEASES_API", "RELEASES_PAGE",
    "RELEASES_PAGE_SIZE", "REPO", "RUNTIME_NAME", "TOKEN_ENV", "WEIGHTS",
    "AssetNotFound", "AssetScore", "BackendChoice", "BackendSpec", "CompanionAssetNotFound",
    "CompanionRule", "ConsentRequired",
    "ExtractionRefused", "InstallError", "InstallPlan", "InstallResult", "InstalledRuntime",
    "ReleaseAsset", "RuntimeUnusable",
    "activate", "active_binary", "bin_dir", "companion_is_present", "companion_rules_for",
    "cuda_major_for", "diagnose_failure",
    "expected_asset_hint", "fetch_release", "find_binary_in", "has_installable_asset", "install",
    "install_dir_for",
    "install_with_fallback", "installed_versions", "manual_instructions", "missing_companions",
    "parse_driver_version",
    "platform_tag", "release_url", "releases_list_url", "resolve_install", "resolve_release",
    "runtime_root",
    "safe_extract", "safe_member_path", "score_asset_name", "select_backend",
    "split_platform_tag", "strip_archive_suffix", "tokenize_asset_name", "uninstall",
    "verify_install",
]
