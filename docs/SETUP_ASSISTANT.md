# ForgeLoop setup assistant — from a machine with nothing installed to a running local model

`docs/LOCAL_FLEET.md` describes a planner that computes a beautiful configuration and then, on a
fresh machine, says *"the llama.cpp server was not found on this machine"*. That was the wall. Batch
13 is the two pieces that get you past it:

* **`forgeloop fleet install`** — ForgeLoop fetches, verifies and installs its own llama.cpp, and
  makes the backend choice (CUDA 12 / CUDA 11 / Vulkan / HIP / SYCL / Metal / four CPU tiers) that
  the user was previously sent away to make.
* **`forgeloop setup`** — a conversation. You say what you want in words; ForgeLoop drives its own
  fleet through a closed set of eleven tools, and nothing that costs you anything happens without a
  `y/N` you typed.

> **The rule that governs the whole subsystem:** a language model is an untrusted party sitting
> between the user and their disk, their bandwidth and their GPU. Every guarantee below is
> structural — a property of the code — not a request made of the model in a prompt. Where a
> guarantee *is* only a prompt, this document says so.

---

## The zero-to-running path

Three commands, starting from a machine with nothing on it — no llama.cpp, no model, no API key.

```bash
pip install forgeloop        # 1. ForgeLoop itself
forgeloop fleet install      # 2. the program that runs models (ForgeLoop picks the build)
forgeloop setup              # 3. talk your way to a model that fits, and start it
```

Step 2 is the one you can skip: `setup`'s `install_runtime` tool does the same install from inside
the conversation, behind the same confirmation. It is listed separately because it is also the
answer to `forgeloop doctor`'s one actionable warning, and because a user who already knows what
they want should not have to have a conversation to get it:

```
$ forgeloop doctor
...
local fleet (forgeloop fleet)

  [ !] local model server: not installed - run `forgeloop fleet install` and ForgeLoop will fetch
       the right build for this machine (or set FORGELOOP_LLAMA_SERVER to one you have)
  [ok] GPU visible: NVIDIA GeForce RTX 2060 (6.0 GB VRAM, backend cuda)
  [ok] usable for a local model: 4.0 GB VRAM + 10.8 GB RAM (after ForgeLoop's safety margin)
  [ok] fleet cache writable: C:\Users\jaabi\AppData\Local\forgeloop\fleet

  fix: `forgeloop fleet install` downloads the right build for this machine, or `forgeloop setup`
       walks you through the whole thing.
```

`forgeloop setup` is `forgeloop fleet setup` promoted to the top level, forwarded verbatim so the
fleet's parser owns the flags. Both spellings work; nothing that learned the longer form breaks.

---

## `forgeloop fleet install`

### Why ForgeLoop fetches llama.cpp instead of bundling it

"Just vendor the binary" is the first thing everyone suggests, so `forgeloop/fleet/install.py`
answers it at the top of the file. Four reasons, and none of them is the licence — llama.cpp is MIT
and redistribution is permitted:

* **There is no such thing as "the" llama.cpp binary.** Upstream ships one per backend — CUDA 12.x,
  CUDA 11.x, Vulkan, HIP/ROCm, SYCL, Metal, and CPU builds historically split by ISA
  (`noavx`/`avx`/`avx2`/`avx512`) — times two or three architectures, times three platforms.
  Bundling means bundling the *matrix*, or bundling one cell of it and being wrong for most users.
  A CPU-only wheel on a machine with a 4090 is not a convenience; it is a 30× slowdown the user
  cannot see.
* **The matrix is big.** A CUDA bundle is ~200 MB and the CUDA runtime side-bundle another ~400 MB.
  Carrying a useful subset would make `pip install forgeloop` a multi-gigabyte download for the many
  users who will never run a local model at all.
* **It moves weekly.** llama.cpp tags CI builds continuously — thousands of releases a year. A
  vendored binary is stale within days, and "ForgeLoop pins llama.cpp b4879" would mean shipping a
  ForgeLoop release for every llama.cpp release, forever. The *cadence* is the obstacle.
* **A Python wheel is the wrong delivery vehicle for a GPU binary.** Wheel platform tags describe an
  OS and a CPU architecture. They cannot say "this one needs a driver ≥ 525", so pip has no
  mechanism to choose between a CUDA 12 and a Vulkan build and no mechanism to refuse the wrong one.
  Every project that has tried lands in the same place: separate index URLs, a matrix of `-cu121`
  package names, and a support channel full of people who installed the wrong one.

So ForgeLoop fetches the right prebuilt release on demand, verifies it, and keeps it in the fleet
cache. **ForgeLoop's job is to make the choice.**

### What it downloads, and from where

| | |
|---|---|
| Repository | `ggml-org/llama.cpp` (the current path; GitHub redirects the old `ggerganov/` one) |
| Metadata | `https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30` for `latest` (see below), or `/tags/<tag>` with `--version` |
| Asset | one release archive — `.zip`, `.tar.gz`, `.tgz`, `.tar.xz`, `.tar.bz2` or `.tar` |
| Verified | against the sha256 GitHub publishes when it publishes one; by size otherwise, in which case HTTPS to github.com is what authenticates the bytes — and the output says exactly that |
| Timeout | 20 s on the metadata request. One small JSON GET; a hung CLI is worse than a retry |

`GITHUB_TOKEN` is honoured **solely** to lift the anonymous 60-requests-per-hour rate limit to
5000. The repository is public and an install with no token works. Critically, the token goes on the
*API* request only and **never** on the asset download: release assets redirect to
`objects.githubusercontent.com`, and forwarding an `Authorization` header across a cross-origin
redirect is how credentials leak. `FORGELOOP_OFFLINE` is honoured for free, because both requests go
through the downloader's `urlopen_fetch`, which refuses to open a socket when it is set.

### How the backend is chosen — the full decision table

`install.select_backend(hardware)` is **pure**: profile in, decision out, no I/O. It returns the
build to install, an ordered fallback ladder, and a human sentence (`why`) that the CLI prints. If
you disagree with the choice, `why` is the text that has to have been wrong.

| What the profiler found | Build installed | Ladder below it |
|---|---|---|
| macOS / Apple Silicon (or vendor `apple`, or backend hint `metal`) | `metal` | **empty, on purpose** |
| NVIDIA whose driver supports CUDA 12 | `cuda12` | `cuda11` → `vulkan` → CPU tiers |
| NVIDIA whose driver supports CUDA 11 only | `cuda11` | `vulkan` → CPU tiers |
| NVIDIA below the CUDA 11 driver floor, or compute capability < 3.5 | `vulkan` | CPU tiers |
| AMD, on a platform with a prebuilt HIP asset (today: Windows) | `hip` | `vulkan` → CPU tiers |
| AMD, anywhere else (today: Linux) | `vulkan` | CPU tiers |
| Intel, on a platform with a prebuilt SYCL asset (today: Windows) | `sycl` | `vulkan` → CPU tiers |
| Intel, anywhere else | `vulkan` | CPU tiers |
| A GPU with no dedicated rule, or one we could not identify | `vulkan` | CPU tiers |
| No GPU at all | `cpu-<isa tier>` | every **lower** ISA tier, best first |

The reasoning behind the odd-looking rows:

* **Metal's empty ladder is honest, not lazy.** There is no macOS bundle *without* Metal and no
  separate Metal asset to choose. Recovering from a Metal failure is a launch-flag change (`-ngl 0`
  on the same binary), not a different download, so offering a phantom second download would waste
  the user's time to arrive back here.
* **Vulkan sits on the NVIDIA ladder deliberately.** It is slower, but it needs only the graphics
  driver — so it is the rung that still works when the CUDA runtime is the broken thing.
* **AMD on Linux gets Vulkan because upstream publishes no Linux HIP asset.** Preferring HIP on a
  platform that has no HIP asset would not be ambitious; it would be a guaranteed `AssetNotFound`.
  Vulkan on an AMD card is a genuinely good answer — it needs only the driver already installed.
* **Intel gets Vulkan for the same reason plus one more:** a SYCL build needs the Intel oneAPI
  runtime installed separately, and ForgeLoop cannot install that for you.
* **The CPU ladder only ever descends.** A build for a tier *above* the machine's does not run
  slowly — it dies on an illegal instruction (SIGILL / `0xC000001D`). The one way a
  correctly-chosen CPU build fails is optimistic ISA detection (a hypervisor masking AVX-512, a
  fused-off flag), and every one of those is fixed by dropping a tier.
* **The multi-GPU rule:** the decision follows `HardwareProfile.primary_gpu` (most total VRAM); any
  other vendor present is recorded in `notes` rather than silently ignored. A llama.cpp binary
  carries one backend, so a mixed NVIDIA+AMD box genuinely has to pick, and picking the biggest card
  leaves the most VRAM usable.

**`select_backend` picks a binary, not a plan.** Whether to offload layers to a weak iGPU, how many,
and at what context is the planner's job (`candidates.py`, `plan.py`) and depends on measurements
this function does not have. A Vulkan build happily runs entirely on the CPU with `-ngl 0`, so
choosing Vulkan for a feeble iGPU costs nothing and keeps the option open — which is why there is no
"this iGPU is too small, install the CPU build" branch here.

#### The driver → CUDA-major rule

This is **documented fact from NVIDIA's compatibility table**, not a ForgeLoop estimate. NVIDIA
drivers are backward compatible and not forward compatible: a driver ships support for one CUDA
major branch and every older one. A CUDA 12 build on a 470 driver fails at load with
`CUDA driver version is insufficient for CUDA runtime version`; a CUDA 11 build on a 570 driver runs
perfectly. That asymmetry is why the ladder only ever descends.

| CUDA major | Minimum driver, Linux | Minimum driver, Windows |
|---|---|---|
| 12.x | 525.60 | 527.41 |
| 11.x | 450.80 | 452.39 |

Compute capability is consulted second: CUDA 12 dropped Kepler, so an sm_35 card with a brand-new
driver still needs the CUDA 11 build (`CUDA12_MIN_COMPUTE = 5.0`); below sm_35 no CUDA build applies
at all (`CUDA_MIN_COMPUTE = 3.5`) and Vulkan is the answer.

An **unparseable** driver version returns 12. That is a choice, and it is defensible: every NVIDIA
driver released since December 2022 supports CUDA 12. If it is wrong, the CUDA 11 rung is directly
below it and the failure costs one retry. `select_backend` records the assumption in `notes`, so it
is never silent.

#### The CPU ISA mapping

`CpuInfo.isa_tier` speaks a slightly different vocabulary from llama.cpp's asset names:

| `isa_tier` | asset ISA token | why |
|---|---|---|
| `amx` | `avx512` | an AMX CPU is an AVX-512 CPU, and that is the highest published tier |
| `avx512` | `avx512` | |
| `avx2` | `avx2` | |
| `avx` | `avx` | |
| `neon` | *(none)* | on arm64 the architecture **is** the tier |
| `baseline` | `noavx` | pre-AVX x86 |

Recent llama.cpp releases ship a single CPU bundle that picks kernels at runtime. The scorer matches
either shape (`isa_generic` scores 9, `isa_match` scores 12).

### Matching the asset — a scorer, never an equality test

Upstream has renamed these files repeatedly (`win` → `windows`, `ubuntu` → `linux`, `cu12.2.0` →
`cu12.4` → `12.8`, four ISA builds collapsed into one `cpu` build) and will again. A scorer over
tokens degrades into "no confident match, here is what I saw"; an equality test degrades into a
crash on a release nobody has looked at yet.

The weights in `install.WEIGHTS` are **policy numbers**. The *signs* are the load-bearing part:
anything that would put a binary on disk that **cannot run here** — wrong platform (−60), wrong
architecture (−40), an ISA above this CPU's (−45) — is negative enough that no accumulation of
positives can lift it over `MATCH_FLOOR = 60.0`.

Some names are excluded outright regardless of score (`DISQUALIFYING_FRAGMENTS`). The important one
is **`cudart`**: `cudart-llama-bin-win-cu12.4-x64.zip` is the CUDA runtime DLL side-bundle. It
contains `cudart64_12.dll` and friends and **no** `llama-server.exe`, it is the largest file in the
release, and it matches every token a CUDA search looks for. It is the single most likely thing a
naive matcher installs by mistake.

When nothing clears the floor, that is not a bug — it is the module refusing to guess. Real output
from this machine, today:

```
$ python -c "from forgeloop.fleet import hardware, install; install.resolve_install(hardware=hardware.detect(quick=True))"
AssetNotFound: no llama.cpp release asset in v0.2.0 matched platform=win, arch=x64,
backend=cuda12 with confidence above 60.
Here is every asset v0.2.0 actually contains, with the score it got and why:
  nightly-tag.txt  [score excluded]  not an archive ForgeLoop can unpack (want one of .zip,
                                     .tar.gz, .tgz, .tar.xz, .tar.bz2, .tar)
If one of those IS the file you want, ForgeLoop's matcher is out of date - download it by hand
as described below and everything else will work.
```

The output above was real, and it was also the symptom of a bug one layer up. llama.cpp's CI builds
are published as GitHub **prereleases**, and `/releases/latest` excludes prereleases by definition,
so `latest` resolved to `v0.2.0` — the repository's standing marker release, which carries one
`nightly-tag.txt` and no binaries. The matcher was behaving perfectly; it was being handed the wrong
release. `fetch_release` now resolves `latest` from `GET /releases?per_page=30`, newest-first, taking
the first entry that actually ships an archive, and `fleet install` works with no flags:

```bash
forgeloop fleet install            # resolves b10587 (or whatever is newest) on its own
forgeloop fleet install --version b10587   # still available, still one request
```

The refusal shown above is still exactly what happens when a release ships archives but none that
match *this* machine — that is a matching failure and is reported as one, with the full listing. The
listing walk only steps over releases that carry no archive at all.

With a real build tag, on this machine:

```
$ forgeloop fleet install --version b10587
ForgeLoop can install the program that runs models on this machine.
What it installs  | llama.cpp, release b10587
Why this build    | your NVIDIA GeForce RTX 2060, using its CUDA support - the
                  | fastest option on this machine
File              | llama-b10587-bin-win-cuda-12.4-x64.zip  (238.9 MB)
Where it goes     | C:\Users\jaabi\AppData\Local\forgeloop\fleet\runtime\llama.
                  | cpp\b10587-cuda12
How it is checked | against the checksum the publisher published

Nothing has been downloaded yet. This will fetch 238.9 MB, once.
Install it? [y/N]
```

`--advanced` swaps the plain view for the fleet's own vocabulary — including the runner-up, so you
can see the decision it did *not* make:

```
$ forgeloop fleet install --version b10587 --advanced
backend          cuda12   platform=win-x64
why              NVIDIA GeForce RTX 2060 with driver 581.42 supports the CUDA 12 runtime, so
                 ForgeLoop will install the CUDA 12 build. NVIDIA drivers run their own CUDA
                 branch and every older one but never a newer one, so the ladder below this only
                 descends: cuda11 -> vulkan -> cpu-avx2 -> cpu-avx -> cpu-noavx.
fallback ladder  cuda11, vulkan, cpu-avx2, cpu-avx, cpu-noavx
asset            llama-b10587-bin-win-cuda-12.4-x64.zip  238.9 MB  tag=b10587  sha256=published
runner-up        llama-b10587-bin-win-cuda-13.3-x64.zip
install_dir      C:\Users\jaabi\AppData\Local\forgeloop\fleet\runtime\llama.cpp\b10587-cuda12
bin_dir          C:\Users\jaabi\AppData\Local\forgeloop\fleet\bin
already          False

Nothing has been downloaded yet. This will fetch 238.9 MB, once.
```

The runner-up was the **CUDA 13.3** asset. The scorer took CUDA 12 because the driver rule said 12 —
not because 12 sorted first.

### Where it lands

| Path | What it is |
|---|---|
| `<cache_root>/runtime/llama.cpp/<version>-<backend>/` | one directory per installed build — `b10587-cuda12`, `b10587-vulkan`. Both parts are in the name because two backends of the same build coexist during a fallback walk, and the same backend across two builds coexists while you compare them |
| `<cache_root>/bin/` | the **active** runtime, as hard links into the install directory. This exact path is already the first entry `runtimes/llamacpp.find_binary` searches, which is what makes an install take effect with no configuration, no PATH edit and no restart |
| `<cache_root>/runtime/llama.cpp/active.json` | which version `bin` currently points at. A file, not an inference from directory contents, because `bin` holds hard links whose origin is not recoverable from the filesystem |
| `<cache_root>/runtime/llama.cpp/.cache/` | the downloaded archive, deleted after a successful unpack unless `keep_archive=True` |

`cache_root` is `$FORGELOOP_HOME/fleet` when set, else `%LOCALAPPDATA%\forgeloop\fleet` on Windows,
`~/Library/Application Support/forgeloop/fleet` on macOS, `$XDG_DATA_HOME/forgeloop/fleet` or
`~/.forgeloop/fleet` elsewhere.

**Nothing outside that tree is touched.** No system directories, no PATH edit, no drivers, no
registry. Deleting `<cache_root>/runtime` **and** `<cache_root>/bin` undoes the install completely —
being able to say that is what makes "yes" a reasonable answer.

> **A small inaccuracy in the prompt, named rather than glossed.** The confirmation text says
> *"Removing `<cache_root>/runtime` undoes it completely"*. It does not, quite: `bin/` holds **hard
> links** to those files (or, across volumes, real copies), so deleting the install directory alone
> leaves a working `llama-server` behind in `bin/` — hard links keep the inode alive. Removing both
> directories is the complete undo. Nothing outside the fleet cache is involved either way.

### The sequence, and why the order is the design

1. **Consent** — before anything else, *including before the metadata request*, so a refused install
   makes no network traffic at all.
2. **Resolve** the backend and the asset. If this version and backend are already installed, stop
   and return `reused=True`. An install must be idempotent: the CLI will call it after a failed
   launch, and re-downloading 200 MB to arrive at the same bytes wastes the user's connection.
3. **Pre-flight the disk** for the archive *plus* its expansion. `INSTALL_SPACE_MULTIPLIER = 2.4`.
   The downloader already refuses a transfer that cannot fit, but it only knows about the archive;
   unpacking needs the space again, and discovering that after a 200 MB download is the wrong time.
4. **Download** through `fleet/download.py` — resumable range requests, the 200/206/416 server
   behaviours, streaming to a `.part`, size and sha256 verification, atomic publication. None of it
   is re-implemented here.
5. **Extract into a staging directory** (see the security boundary below), then rename the
   **complete** tree into `<version>-<backend>`. The invariant: a half-extracted install is never at
   a discoverable path, because the discoverable path only comes into existence as a finished
   rename.
6. **`chmod +x`** on POSIX. ZIP archives built by Windows CI carry no unix mode at all, so a Linux
   user unpacking `...-bin-ubuntu-x64.zip` otherwise gets a mode-0644 `llama-server` and a
   "Permission denied" that looks like a ForgeLoop bug.
7. **Activate** — build `bin.incoming-<pid>` beside the target with hard links (falling back to a
   copy per file across volumes), rename any existing `bin` aside, rename the new one into place,
   delete the old. Both renames are atomic on one volume. **The honest limit:** between them there
   is a microsecond-scale window in which `<cache_root>/bin` does not exist. A process searching at
   that instant sees "not installed" and moves to the next search location. It never sees a
   *mixture*. That trade — a vanishingly brief absence instead of any possibility of a mixture — is
   deliberate. A symlink would be one operation instead of N, but Windows needs Developer Mode or
   elevation to create one, and an installer whose last step needs admin on the platform it is most
   needed on is not an installer.
8. **Verify by running it** — the one genuinely **measured** step in the whole module. Everything
   before it is a plan.

### Extraction is a security boundary

We are unpacking an archive fetched over the network into a directory whose contents we will then
*execute*, so `safe_extract` implements its own containment check rather than using
`zipfile.extractall` / `tarfile.extractall`. Both stdlib helpers are inadequate here, for different
reasons:

* `tarfile.extractall`'s protection is the `filter=` parameter, whose behaviour is
  **version-dependent in a way we cannot pin** — it arrived in 3.12, was backported into later
  3.9–3.11 *patch* releases, defaults to `fully_trusted`-with-a-warning in 3.12/3.13, and only
  became `data` by default in 3.14. This package supports 3.10+, so relying on it would make the
  installer's security posture a function of which Python happens to be on the box.
* `zipfile.extractall` *does* sanitise member names — but **silently, by mangling**. A member named
  `..\..\evil.dll` is quietly rewritten to `evil.dll` inside the destination and extraction reports
  success. That destroys the one piece of information we most want: *this archive tried to write
  outside its destination.*

So members are read and written one at a time, and every member must survive: no absolute path
(leading `/`, a drive letter, a `\\server\share` UNC prefix); no `..` component **after** backslashes
are normalised to forward slashes (a member literally named `..\..\evil.dll` is not split into
components by POSIX rules on Linux, and that is the classic bypass of a naive check); no symlink and
no hard-link member **at all**, in either format; and a final resolved path still inside the
destination. Link members are refused outright rather than "refused when they escape", because
llama.cpp's bundles are flat directories of real files — a link inside one is either an escape
attempt or a packaging change a human should look at — and because Windows cannot create symlinks
without a privilege the dev box does not have.

Two blunt caps guard against decompression bombs: `MAX_MEMBERS = 4096` and
`MAX_TOTAL_BYTES = 8 GiB`, both enforced against **bytes actually written**, not the
attacker-controlled declared size in the header. They are policy numbers with three orders of
magnitude of headroom over the ~40-file, sub-500 MB real bundles.

On a containment refusal the archive is **deleted** — and only there. Keeping a hostile input would
let the next run "resume" onto bytes we have already judged hostile; keeping it after a merely
unlucky failure (a full disk mid-unpack) is what makes the retry free, which is why the other
branches leave it alone.

### Verification, and the fallback ladder

`verify_install` runs the binary we just installed and asks it what it can do — reusing
`LlamaCppAdapter`, the same code the launcher uses, rather than re-parsing the version banner. (The
adapter already handles the awkward parts: the banner goes to stderr, some builds exit non-zero for
`--version`, and `--help` layout has changed four times. Duplicating any of it would guarantee that
the installer's idea of "this build has CUDA" drifts from the launcher's.)

A binary that will not execute raises `RuntimeUnusable` — never a raw `OSError`, never a
`FileNotFoundError`, never a `CalledProcessError`. That exception carries a cause slug from
`diagnose_failure`, a sentence about what to do, and `next_fallback`, the next rung, so a caller's
recovery is `exc.next_fallback` and not a re-derivation of the decision.

`diagnose_failure` maps loader/runtime output to one of these, by case-insensitive substring in
priority order (order is load-bearing: a missing CUDA DLL on Windows also produces a generic "could
not run", so the specific pattern must be tested first):

| Cause | What it means, and what fixes it |
|---|---|
| `missing_cuda_runtime` | the CUDA runtime is absent or the driver is older than the build's branch. On Windows the release also ships a `cudart-*` bundle whose DLLs must sit beside `llama-server.exe` |
| `missing_hip_runtime` | the ROCm/HIP SDK is not installed. **ForgeLoop cannot install it for you** |
| `missing_sycl_runtime` | the Intel oneAPI runtime is not installed. Same |
| `missing_vulkan_loader` | updating the GPU driver installs it on every vendor |
| `glibc_too_old` | this Linux is older than the one upstream builds on. **No amount of retrying fixes this**; a container, a newer distribution, or a local build does |
| `wrong_architecture` | an x64 build on arm64 or the reverse |
| `illegal_instruction` | the ISA tier was read too optimistically; a lower CPU build is the fix |
| `missing_shared_library` | on a GPU build, almost always the accelerator runtime |
| `not_executable` | a lost executable bit, occasionally antivirus quarantine or an exec-mount restriction |
| `not_found` | the binary is not where we just put it — on Windows, very often antivirus |
| `timed_out` | the binary started but never answered `--version`; usually a hung driver |
| `unknown` | nothing matched. An honest answer, not a failure — the raw text is carried in the exception either way |

`install_with_fallback` walks the ladder on `RuntimeUnusable` **and only on `RuntimeUnusable`** —
"the binary is on disk and will not run here" is the only failure a different backend can fix. A
network error, a full disk or an `AssetNotFound` propagates immediately, because retrying those with
a different backend just fails again more slowly on the user's bandwidth. `max_attempts` defaults to
3; one human "yes" covers the whole walk, because the thing the user agreed to is "install a
llama.cpp runtime for me" and asking again after the first turned out to be the wrong backend would
be a worse experience and no more informed. If every rung fails, the **last** exception is raised —
it describes the CPU build, the rung that should always work, so its diagnosis is the most
informative about what is actually wrong with the machine.

A build that *does* run but whose banner does not mention the backend we installed produces a
**note**, not an error. `parse_backends` reads a best-effort banner and older builds print nothing
useful, so an empty list means "we could not tell"; treating it as a denial would fail installs that
are perfectly fine.

### The manual path — there are no dead ends

Every `InstallError` carries `manual_instructions()` output, and `str(exc)` already includes it, so
even a caller that catches the exception and prints nothing but the message still shows the user the
way out. Four things, in the order a person needs them: the page, the file, the folder, the escape
hatch — and the folder is spelled as a **real absolute path on this machine**, because an
instruction that says "your fleet cache" and makes the reader work out where that is on Windows is
an instruction that does not get followed.

```
$ forgeloop fleet install --offline
error: ForgeLoop is offline, so it cannot fetch the program that runs models. Unset
FORGELOOP_OFFLINE to let it reach the network, or follow the steps below to install it by hand.
How to install llama.cpp by hand (cuda12, win-x64) - four steps:

 1. Open https://github.com/ggml-org/llama.cpp/releases/latest
 2. Download the asset named like:
      llama-<build>-bin-win-cuda-cu12.x-x64.zip
      (upstream has also used: `windows` where this says `win`; `12.x` where this says `cu12.x`
       (newer releases dropped the `cu` prefix))
 3. Unzip it so that llama-server.exe ends up directly in:
      C:\Users\jaabi\AppData\Local\forgeloop\fleet\bin
    ForgeLoop looks there first, so nothing else needs configuring.
   ALSO download `cudart-llama-bin-win-cu12.x-<arch>.zip` from the same release and unzip it into
   the SAME folder. It holds the CUDA runtime DLLs; without them llama-server exits immediately
   with a missing-DLL error and no explanation.

 4. Or, if you already have a llama-server somewhere else (a build of your own, a distro package,
    another tool's copy), skip all of the above and point ForgeLoop at it:
      FORGELOOP_LLAMA_SERVER=<full path to llama-server.exe>
    That variable wins over everything, including anything ForgeLoop installed itself.

Then run `forgeloop fleet scan` to confirm ForgeLoop can see it.
```

The extra step is backend-specific — HIP and SYCL say "if you do not have the SDK, take the vulkan
asset instead"; Metal says nothing else is needed but warns about `xattr -dr com.apple.quarantine`;
Linux says to `chmod +x` after unzipping.

**`FORGELOOP_LLAMA_SERVER` wins over everything, including anything ForgeLoop installed itself.**
That is the escape hatch for a build of your own, a distro package, or another tool's copy.

### Consent, stated as a property

`install.install()` takes `confirm: bool = False` and **raises `ConsentRequired` unless the caller
passes `True`**. There is no environment variable, no config key and no "assume yes on a TTY"
heuristic that can flip it. No ForgeLoop code path — not a planner, not a recovery ladder, not an
agent — can reach a download without a human decision travelling to that function as an argument.
`resolve_install` exists so a caller can find out exactly what would be fetched (asset name, byte
count, destination) and show it *before* asking; consent obtained without telling the user they are
about to pull 200 MB is consent in name only.

`forgeloop fleet install --yes` skips the CLI's question by passing consent as an argument — not by
setting a variable the installer honours, because there is no such variable.

### Flags

| Flag | What it does |
|---|---|
| `--backend` | force a build: `cuda12`, `cuda11`, `vulkan`, `rocm`/`hip`, `sycl`, `metal`, `cpu`, or a bare ISA tier like `avx2`. An override still gets a ladder — the one this machine would have had, with the override at the top |
| `--version TAG` | pin a llama.cpp release tag instead of `latest` |
| `--yes` / `-y` | skip the confirmation |
| `--advanced` | the fleet's own vocabulary: scores, the runner-up asset, the full ladder, the install and bin directories |
| `--json` | one strict JSON object on stdout, all chatter on stderr |
| `--offline` | refuse the network; prints the manual path |

---

## `forgeloop setup` — the conversation

### What it is for

Every capability in `forgeloop/fleet` is a subcommand you have to already know exists. `setup` is
the answer to that: you say what you want in words, and ForgeLoop drives its own fleet.

The **first** thing it prints is which brain is answering, what that costs *you*, and what happens
to what you type — followed by the options that cost nothing. Somebody who does not know what an API
key is should be able to tell from that paragraph whether they are about to be charged.

```
$ forgeloop setup --no-llm
ForgeLoop setup - I can walk you through running an AI model on this computer.

Who is answering you:
  No model - fixed questions
    Cost: Nothing at all. No account, no key, no download, no internet connection.
    Privacy: Nothing leaves this machine, because nothing is sent anywhere.
    Note: I ask a set list of questions in a set order. I understand a number, yes or no, and
          'quit'. I cannot understand a sentence.
    Note: Everything I tell you about your machine or about a model comes straight from the tool
          that checked it - I do not know anything myself.

  Options that cost nothing, if you would rather not use the one above:
    forgeloop setup --no-llm       a fixed list of questions. No key, no network, free.
    MISTRAL_API_KEY=...            Mistral's free tier drives the conversation.
    a small model already here     found automatically; nothing leaves this machine.

  Type `quit` at any time. Nothing is downloaded or started without you saying yes.
```

That free-options list is printed **even when the current backend is already free**. A user on a
paid rung is the one who most needs to know a free one exists, and a user on a free rung reading the
same list learns what the others are — which is what makes the first sentence checkable rather than
something to take on trust.

### `setup`'s flags

| Flag | What it does |
|---|---|
| `--no-llm` | the fixed-question wizard: no key, no model, no network. Always available |
| `--model KEY` | which brain drives it: a key from `configs/models.yaml`, or `mistral` / `anthropic` / `local` / `scripted` |
| `--resume` | pick up the most recent setup on this machine. What its **tools** achieved comes back; what you **agreed to** does not |
| `--json` | one strict JSON object on stdout, all chatter on stderr |
| `--yes` / `-y` | **accepted and inert here**, and the surface says so. It comes from the shared parser and means "skip the confirmation before a download"; during `setup` every consequential action is asked about one at a time and only a person can answer, so there is no code path from a flag to that answer. `forgeloop fleet install --yes` and `forgeloop fleet serve <model> --yes` are the unattended paths |

### What the assistant can do — the complete tool surface

Eleven tools. That is the whole set; the registry is closed and
`tests/test_fleet_assistant_tools.py` asserts on these exact names, so adding a twelfth is a
conscious act with a failing test attached.

| Tool | Consequence | What it does |
|---|---|---|
| `scan_machine` | `read_only` | profile this computer — processor, memory, graphics card, disk, and how much of each ForgeLoop would let a model use |
| `search_models` | `read_only` | search the Hugging Face hub, ranked by publisher trust. Each hit carries a **rough** guess from the repository *name* |
| `inspect_model` | `read_only` | which versions one reference ships, how large each download is, which of them fit — sizes from the real file listing, verdicts from the planner |
| `plan_model` | `read_only` | the full decision: which version, how much goes on the graphics card, memory needed, expected speed, what would have to be downloaded |
| `recommend_models` | `read_only` | what this machine should run for a kind of work. An empty list is a real answer |
| `check_runtime` | `read_only` | is llama.cpp installed, and if not which build would be chosen |
| `install_runtime` | `changes_system` | install llama.cpp for this hardware — **asks first** |
| `download_model` | `spends_network` | fetch the weights — **asks first** |
| `start_model` | `changes_system` | launch the local server and leave it running — **asks first** |
| `stop_model` | `read_only` | stop the server *this conversation* started |
| `write_config` | `spends_disk` | write `models.fleet.yaml` so ForgeLoop's own roles use the local model — **asks first** |

`stop_model` being `read_only` deserves the explanation, because it does terminate a process. The
`consequence` field measures *what the user pays*: stopping costs no disk, no bandwidth and no new
system state, it releases resources rather than taking them, and `start_model` undoes it. It also
takes **no arguments** — that is the security property. It can only stop a server this surface
started and cannot be pointed at an arbitrary process.

### What the assistant cannot do

**There is no shell tool. No file-read tool. No file-write tool that accepts an arbitrary path. No
"run this Python" tool. No HTTP tool.** The model cannot run code on this machine, and it cannot read
a file it was not already going to read as part of provisioning a model.

That is a design constraint, not an omission. The natural instinct when building an assistant is to
hand it a shell "just for diagnostics" — and a shell tool makes every other control decorative: the
confirmation gate, the path containment, the argument validation and the closed registry are all one
`subprocess.run` away from irrelevance.

**The cost is real and should be named.** An assistant that cannot read your `nvidia-smi` output or
grep a llama.cpp log is a worse debugger than one that can. The judgement is that provisioning a
local model does not require debugging an arbitrary machine, and that the failure modes the fleet
*does* need to explain are already carried as structured data by `Plan`, `RuntimeProfile` and
`LaunchError` (which already captures the log tail itself).

Where a path or a reference *is* accepted, it is contained:

* **References** go through `hub.parse_reference`, the fleet's own front door — `owner/repo`, a Hub
  URL, `owner/repo:Q4_K_M`, or a local `.gguf` path, in exactly the spellings the CLI accepts and
  nothing else. A reference that resolves to a **local path** must additionally sit inside
  `Deps.model_roots` (the project directory, the fleet cache, the Hugging Face cache). Without that
  check a reference is a filesystem oracle: `inspect_model("C:/Users/x/.ssh/id_rsa")` would tell the
  model whether that file exists.
* **Paths** are resolved through symlinks (`os.path.realpath`) and *then* required to be inside the
  project directory or the fleet cache. Resolution before containment is the whole check —
  `../../etc/passwd`, an absolute path, a UNC path, a second drive and a symlink planted inside the
  repo that points out of it are all refused by the same rule rather than by four string checks that
  each have to be right. `write_config` additionally requires a `.yaml`/`.yml` suffix: not security
  (a contained path is contained whatever it is called) but because writing a model config over your
  `README.md` because the model mistyped is a bad afternoon.
* **Integers** are range-checked and never coerced. `"10"` is refused rather than accepted, because
  silently accepting it teaches the model a shape the schema says is wrong; `limit=100000` is
  refused rather than clamped, because clamping makes the model believe it got what it asked for.
* **Use-case names** must resolve inside `catalog.USE_CASES`. An unknown label is refused *with the
  list of valid ones* rather than dropped, because a dropped label produces a confident
  recommendation for a request nobody made.

A refusal is a **value**, not an exception:
`{"tool": ..., "ok": false, "error": {"code": ..., "message": ..., "hint": ...}}`. A model that gets
one can read it and try again — a traceback ends the conversation and teaches the model nothing.

### The confirmation gate — a model cannot consent on your behalf

Anything that is not `read_only` sets `requires_confirmation`, and `invoke()` will not run it unless
its own `confirmed=True` **keyword argument** — supplied by the runner, in Python, out of band — is
set.

The critical detail is where that flag is *not* read from. The consequential tools **do** declare a
`confirm` parameter in their JSON schema, so the model can see the concept exists and understand why
its call did not go through. But `invoke` **discards the model's value for it before validation** and
substitutes the runner's flag. Verified on this machine:

```
$ python -c "invoke('install_runtime', {'confirm': True}, deps=Deps())"
gate held. model_requested_confirm = True
consequence: changes_system
---
Install the llama.cpp inference server (cuda build) into
  C:\Users\jaabi\AppData\Local\forgeloop\fleet\runtime.
This downloads a program from the internet and puts it on this machine. It does not change
anything else: no system directories, no PATH, no drivers. Removing
  C:\Users\jaabi\AppData\Local\forgeloop\fleet\runtime undoes it completely.
```

A model that emits `{"confirm": true}` gets exactly the same `ConfirmationRequired` as one that emits
nothing. The only trace of its attempt is `model_requested_confirm`, reported so a runner can notice
a model that keeps reaching for the switch. **This is the difference between a policy ("the model
should ask first") and a property ("the model cannot not ask").** Policies get argued out of by
sufficiently persuasive text in a README.

The description shown at the gate is written by the tool's **own previewer**, in the second person,
naming the concrete cost — the byte count, the path, the port. The CLI does not summarize it,
shorten it or add to it, because every one of those is a way for the question and the action to
drift apart. And the previewer runs **read-only work only**, so asking "what would this cost?" is
itself free of consequence.

```
  ForgeLoop needs your permission:
  Download about 4.4 GB of model files for Qwen2.5 Coder 7B Instruct over this machine's
  internet connection, into ...\forgeloop\fleet\models.
  That is 4.4 GB of the user's data allowance and 4.4 GB of disk space. It cannot be undone
  except by deleting the files.
  Go ahead? [y/N]
```

Three ways to get a "no", all of them the safe direction: there is no `confirm` callback (so nobody
is there to say yes — which is why an unattended run makes every consequential action structurally
impossible), the callback raised, or the callback returned something that is not a `bool`. A host bug
must not spend a user's bandwidth.

**A declined confirmation is not an error.** It is fed back to the model as an ordinary tool result
saying the user said no, with the hint *"do not ask again for the same thing — acknowledge it, and
offer a cheaper option or ask what they would prefer"*, so the conversation continues gracefully
instead of the whole setup dying because someone answered "not right now".

**The honest limit: a confirmed action is fully confirmed.** Once you say yes to `download_model`,
the whole shard set is fetched; there is no second gate per file. That is exactly why the
description is required to state the total, and why it is computed from the plan rather than
guessed. And the total itself can be low: `Plan.download_bytes` sums the sizes the Hub *listing*
reported for files not already on disk, so a partial listing makes it a lower bound. The prompt says
"about".

### The Goal state machine — progress is derived, never claimed

**This is the single most important property in the subsystem.** A language model that reports
success it did not achieve is the characteristic failure of LLM-driven provisioning, and the only
defence that works is refusing to take its word for anything.

`Goal` is a state machine over six facts, and every one becomes true **only** by observing the
envelope of a successful tool call. There is no method that takes a stage name and marks it done,
and there is deliberately no way for assistant text to reach the object at all.

| Stage | Reached by |
|---|---|
| ForgeLoop has looked at this computer | `scan_machine` ok |
| the program that runs models is installed | `check_runtime` or `install_runtime` returning `installed: true` — the adapter having found a binary and got a version out of it, not a guess. `install_runtime` **re-probes** rather than believing the installer, so the field means the same thing in both places |
| a model has been worked out that fits this computer | `plan_model` returning `ok: true`. **`search_models`, `inspect_model` and `recommend_models` reach nothing** — naming a model is not choosing one |
| the model's files are on this computer | `download_model` ok, or `plan_model` reporting `would_download_bytes == 0` (the planner looked at the disk and found them), or `start_model` running |
| the model is running as a local server | `start_model` returning `running: true`. **Revoked** by `stop_model` — a machine that could only move forwards would let the assistant stop the server and still call the setup finished |
| ForgeLoop's own settings point at it | `write_config` ok |

An envelope with `ok: false` proves nothing and is ignored — *even* a refusal that says "already
installed", because the refusal path is where a fake or a bug is most likely to be, and the cost of
missing a stage is one extra tool call while the cost of inventing one is a false success.

When an assistant claims a finish it has not reached, ForgeLoop **appends its own sentence** through
the same output channel. Nothing is edited or hidden — the model's text has already been printed —
but the last thing the user reads is the checked version. Verified with a backend that does nothing
but lie:

```
'All set! Your model is now running.'
"ForgeLoop's own check does not agree that the setup is finished. It only counts what its tools
 actually did, not what the assistant says. what is still not done: ForgeLoop has looked at this
 computer; the program that runs models is installed; a model has been worked out that fits this
 computer; the model's files are on this computer; the model is running as a local server;
 ForgeLoop's own settings point at it."

  [ ] ForgeLoop has looked at this computer
  [ ] the program that runs models is installed
  [ ] a model has been worked out that fits this computer
  [ ] the model's files are on this computer
  [ ] the model is running as a local server
  [ ] ForgeLoop's own settings point at it
```

Three honest limits on this, all of them consequences of the same design:

* **The claim detector is a fixed list of twenty English phrases** matched against lowercased,
  whitespace-collapsed text (`"all set"`, `"is now running"`, `"good to go"`, …). It will miss a
  model that invents new phrasing and it will occasionally fire on a model quoting a tool's own
  words. Its *consequence* is chosen to make both harmless: it only ever **appends** ForgeLoop's own
  checked statement. A false positive costs one extra sentence; a false negative costs nothing that
  `Conversation.progress()` does not already tell the host.
* **`Goal` records evidence and does not enforce ordering.** `plan_model` succeeding before
  `scan_machine` ran is possible — the planner detects hardware itself — and is recorded as such.
  The stage list is the order of expected progress, not a lock.
* **Stages are facts about the past.** `server_running` means a `start_model` call returned
  `running: true`. A server killed by the OS, by a reboot or by another process is invisible here. A
  host that needs live truth should call the session's own health probe.

`SUCCESS_STAGE` is deliberately `server_running`, not the last stage: the user asked for a running
local model, and writing `models.fleet.yaml` is a convenience on top of that. A person who stops
after the server starts has got what they came for.

### Everything is bounded, and every bound produces a sentence

Small models loop. A 3B model asked to check the machine will call `scan_machine` eleven times in a
row if nothing stops it, and the thing that has to stop it is the harness, not luck. Four
independent bounds, all reset per user turn, all module constants so a host can read them and print
them:

| Constant | Value | What it bounds |
|---|---|---|
| `DEFAULT_MAX_TURNS` | 24 | backend turns inside one `send()`. A complete setup is eight tool-bearing turns plus the sentences between them |
| `DEFAULT_MAX_TOOL_CALLS` | 12 | tool calls inside one `send()` |
| `DEFAULT_REPEAT_LIMIT` | 3 | executions of one *identical* `(tool, arguments)` pair. Three, not one, because "do it, fix it, confirm it" is correct — a model that runs `check_runtime`, installs, then runs `check_runtime` again is doing exactly the right thing |
| `MAX_REPEAT_REFUSALS` | 3 | repeat refusals before the turn stops |
| `MAX_MALFORMED_CALLS` | 3 | calls whose arguments would not parse |
| `MAX_UNKNOWN_TOOLS` | 3 | calls naming a tool that does not exist |
| `MAX_EMPTY_REPLIES` | 2 | turns carrying neither text nor a call |
| `MAX_TEXT_CHARS` | 8,000 | assistant text kept per turn; the cut is marked in the text |
| `MAX_ARGUMENT_ECHO_CHARS` | 800 | how much of a model's broken argument text is echoed back to it |
| `_SETUP_MAX_TURNS` (CLI) | 60 | user turns in one `forgeloop setup` session |

**Bounds surface as events and sentences, not exceptions.** A conversation that ends because a small
model emitted a bad brace is a bad conversation. Hitting a bound sets `Conversation.limit`, emits an
`EVENT_LIMIT` event, and pushes plain English through `on_message` so the user is *told* — and the
next `send()` still works.

The repeat detector runs **before** the call, so an identical repeat costs nothing at all: no hub
request, no hardware probe, and critically **no second confirmation prompt at the user**.

### What the model never gets to do

* **Nothing a backend emits is executed, evaluated, imported, or used as a filesystem path.** There
  is no branch anywhere in `loop.py` that turns model text into behaviour.
* **Assistant text is scrubbed before the host prints it.** `clean_model_text` normalises line
  endings, strips ANSI CSI and OSC escape sequences and C0 control characters, and caps the length
  with a visible marker — because the host is about to print this into a terminal and a model that
  emits an escape sequence (copied out of a log it was shown, or hallucinated) should not be able to
  move the cursor, repaint the screen or set the window title. *Honest limit:* this does not touch
  Unicode bidirectional overrides or homoglyphs. Those are a display problem for the surface, not
  something a conversation loop can fix without mangling legitimate non-Latin text. And a model that
  wants to write a *misleading sentence* still can — no filtering fixes that; the `Goal` machine is
  what does.
* **A malformed call's raw text never re-enters the message history.** It goes onto the wire as `{}`
  and is shown to the model once, in the error result. Re-sending it would make the next request
  malformed too.

### What this does *not* protect against

* **It does not make the model's advice correct.** Nothing here checks that the repository the model
  chose is the one you wanted, or that it is not malware with a good README. The recommendation is
  the model's; the **cost** is gated. `fleet/security.py` is what looks at what a repo actually
  contains, and `session.refuse_unsafe_files` is what enforces it on the download path — the tool
  surface inherits both by calling through the normal fleet code rather than around it. See
  [LOCAL_FLEET.md § Security posture](./LOCAL_FLEET.md#security-posture).
* **Path containment is a boundary against mistakes and against the model, not against you.** Your
  own `Deps` can widen `model_roots` to anything, and the process runs with your permissions
  throughout. Exactly as in `security.py`, this is defense in depth and not containment: a real
  boundary is a container.
* **Memoized hardware goes stale.** Detection happens once per conversation, because it spawns
  PowerShell on Windows and that is not something to do once per tool call. If you close a game
  between two tool calls, the free-VRAM figure the assistant is reasoning about is the older one.
  (Available memory is a snapshot everywhere in the fleet; this makes the snapshot a little older.)

---

## The backend ladder — which brain is driving, and what it costs you

`assistant/backends.select_backend` walks five rungs in order and stops at the first that can
actually run. **The user we are building for is, by definition, the user with no model** — they have
no local server (that is what they came here for) and may have no API key, no account and no
network. A setup flow that requires a model in order to install a model is a circular dependency,
and rung (e) is the resolution.

| Rung | Taken when | What it costs you |
|---|---|---|
| **a. configured** | `--model <key>` names a key in `configs/models.yaml` | whatever that provider charges. It is your existing ForgeLoop model, so an existing user's boss model just works |
| **b. Mistral** | `MISTRAL_API_KEY` holds a non-empty value | **nothing on Mistral's free tier.** Your key, your account. Your prompts go to Mistral's API and nowhere else |
| **c. Anthropic** | `ANTHROPIC_API_KEY` holds a non-empty value **and** the `anthropic` SDK is importable | real money, per token, on your account |
| **d. local** | a small model is already on this disk, or `FORGELOOP_ASSISTANT_BASE_URL` names a running server | nothing but electricity, and the graphics card for as long as the server runs. **Nothing leaves the machine** |
| **e. scripted** | always | nothing. A fixed script of fixed questions. Works offline, works with no key, understands numbers and yes/no only |

**Rung (e) is the load-bearing one.** It is not a degraded mode we tolerate; it is the reason the
feature is shippable. **Setup is never gated behind a credential or a download.** The whole
conversation is testable with no network and no model, and every rung above (e) is an *upgrade* to a
path that already worked. If the ladder ever grows a rung that can fail, it goes above (e), never
below it.

Verified with an empty environment and no local model:

```
ScriptedBackend  rung=scripted
No model - fixed questions
  Cost: Nothing at all. No account, no key, no download, no internet connection.
  Privacy: Nothing leaves this machine, because nothing is sent anywhere.
  Note: MISTRAL_API_KEY is not set, so ForgeLoop did not use Mistral's free models. You can create
        a key at console.mistral.ai and set that variable.
  Note: ANTHROPIC_API_KEY is not set, so ForgeLoop did not use Anthropic's models.
  Note: There is no small model on this computer yet, so ForgeLoop did not start one. It will not
        download anything without asking.
```

Every skipped rung says *why* it was skipped, and the reason is scrubbed of the credential before it
reaches the screen — belt and braces over the provider's own redaction, because that string is built
from an exception raised by code ForgeLoop does not own, and a message with a key in it is a key on
the screen and, from there, in a bug report.

### About your Mistral key, specifically

The key is **yours**. You create it at `console.mistral.ai`, you set it as an environment variable,
and ForgeLoop reads that variable at call time.

* **ForgeLoop never stores it.** There is no `api_key` parameter on `MistralProvider`'s constructor,
  no config field, no dotfile read, no keyring lookup. `MISTRAL_API_KEY` is the only source — a
  deliberate *narrowing* of the parent `OpenAICompatibleProvider` (which accepts a literal and falls
  back to `OPENAI_API_KEY`), because the moment a credential can be written into a config file,
  somebody commits one. `configs/models.yaml` can carry a `provider: mistral` entry into a public
  repo and still carry no secret.
* **ForgeLoop never asks you to type it.** There is no prompt anywhere in ForgeLoop that accepts a
  key as typed input, and there should never be one: a secret typed into a terminal lands in shell
  history, and a tool that asks for one teaches a habit that phishing exploits.
* **It goes nowhere but Mistral.** It is passed as an `Authorization` header value into the parent
  class's transport and is never interpolated into a URL, a log line or a payload.
* **It never appears in anything ForgeLoop emits.** `__repr__` prints `***redacted***`; every
  network call is wrapped so an exception whose message contains the key is re-raised with it
  replaced — with `raise ... from None` on that path, because chaining would attach the *original,
  unscrubbed* exception as `__context__` and the default traceback printer walks the chain.

  *What that cannot cover, stated honestly:* it scrubs the message of the exception ForgeLoop
  raises. It does not scrub a traceback rendering that prints frame locals (a debugger,
  `format_exc(chain=True)` on an exception we did not construct), the memory of the process, or
  anything a third-party library logs on its own before raising. The structural defence is the
  header-only path above; the scrubber is the second line, not the first.

**Which Mistral models are free is Mistral's decision, not ForgeLoop's.** `FREE_TIER_MODELS` is a
recorded list — the names documented on la Plateforme when the file was written — and it is a
**prior**, not a verified capability matrix. Mistral retires names, repoints `-latest` aliases and
changes tier eligibility on their own schedule. Nothing calls `/v1/models` to check, because that
would put a network call on a path that must stay cheap. The constructor accepts **any** model
string: the list is a menu, not a whitelist, and the API is the judge. The default is
`mistral-small-latest`, chosen as the first entry documented to support tool calls, because
everything ForgeLoop asks a hosted model to do is tool-driven. Override it with
`FORGELOOP_ASSISTANT_MODEL`.

Cost accounting is off by default: `price_in`/`price_out` are `0.0`, so `cost_usd` comes back `0.0`.
**That zero means "not priced", not "this call was free."** On the free tier it is also literally
free; on a paid account it is wrong until you put real numbers in the model config.

### The local rung never downloads

The fleet could plan and fetch a 0.5B model in a minute or two, and that would be a perfectly good
assistant. It does not, because spending gigabytes of somebody's connection *because they opened a
chat window* is precisely the behaviour the assistant's own prompt forbids it from having. A model
that is not here yet is offered as a choice, never taken as a default — and the way it gets here is
the tool layer's `download_model`, behind its own human confirmation. Once it is there, this rung
finds it on the next run. Even `--model local` forces the rung to *look*, not to fetch: with nothing
on disk and no server running it raises.

The rung also starts a server, which takes the graphics card. That happens **lazily**, on the first
reply, so merely choosing a backend never takes the GPU, and `LocalServerBackend.ensure_started` is
exposed so a surface can do it in the open with a confirmation instead. When the conversation ends,
`forgeloop setup` releases the assistant's own backend — but deliberately **not** the model server
you asked it to start, because that is the thing you came for.

Discovery reads parameter counts out of **file names** (`inspect.profile_from_name`). That is a
guess about a marketing string, and it is labelled as one on the record it returns. It does not open
the files, because the point of this path is to be fast enough to run while deciding whether to say
hello. `MAX_ASSISTANT_PARAMS = 5B` is the ceiling on what will be picked up automatically: a bigger
model is one you probably want for real work, and commandeering it to run a setup wizard would take
your graphics card for the wrong job.

`FORGELOOP_ASSISTANT_BASE_URL` points the assistant at an OpenAI-compatible server that is **already
running** — `forgeloop fleet serve` in another terminal, an existing Ollama or LM Studio, a box on
the network. Set it and rung (d) connects instead of launching: no plan, no download, no process.

---

## The small-model path — what breaks, and what catches it

This is the honest "what breaks" section. The assistant is designed to be driven by a ~1–4B model,
because that is what fits on the machines this feature exists for. Such a model fails in specific,
repeatable ways, and each failure has a specific harness bound that catches it.

### Why the prompt is written the way it is

Everything else in `forgeloop/fleet` enforces its discipline in code: the planner labels a number
`estimated` because `PerfPrediction` carries a `basis` field, and `fleet plan` cannot print `Q4_K_M`
in its plain view because `cli.plain_jargon` fails the test suite if it does. **A language model has
no such structure.** The only lever on what comes out of its mouth is what went into it, which makes
`assistant/prompts.py` a load-bearing component and not documentation.

The problem it solves: ForgeLoop's central claim is that reality is the judge — a tok/s figure means
nothing unless you say whether a stopwatch produced it. A model that has read the internet *knows*
that a 7B at 4 bits "gets about 40 tok/s on a 3060", and it will say so, fluently, with no idea
whether it is true on **this** machine. That single sentence undoes the entire subsystem: the user
believes a number no tool produced, the real server does 11 tok/s, and they conclude ForgeLoop is
broken.

So rule one is not a style preference: **the assistant is not allowed to be the source of any
quantity.** It calls a tool and repeats what came back, including the tool's own
estimated-versus-measured framing.

There are three prompt variants, and there is more than one because the ladder may hand the
conversation to a frontier model or to a 0.5B sitting in the user's cache:

| Variant | For | Shape |
|---|---|---|
| `SYSTEM_PROMPT_FULL` | a capable model | explains **why** each rule exists, because a capable model generalizes from a reason and will handle a situation the rules did not anticipate |
| `SYSTEM_PROMPT_SHORT` | a small model on a transport with **no** tool channel | orders only. No rationale, an explicit `CALL <tool> {...}` output format, one tool per turn, and a worked example immediately after the rules |
| `SYSTEM_PROMPT_SHORT_NATIVE` | a small model whose transport **does** carry tool calls | the same orders, with the text protocol replaced by "make the call through the tool mechanism you were given" |

Reasons are what a small model paraphrases instead of obeying; at 3B, every sentence that is not an
instruction is a distraction. And the native/text split is not cosmetic: **telling a model with a
tool channel to type `CALL scan_machine {}` produces prose, the normalizer sees no call, and the
request disappears with no error raised anywhere.**

The jargon rule is a **table, not an instruction**, for the same reason. Telling a model "use plain
language" produces plain-sounding language with *quantization* still in it, because the model does
not consider that a hard word. `GLOSSARY` lists the terms that are banned bare, each paired with the
exact parenthetical the assistant must attach on first use — derived from the same vocabulary
`cli.PLAIN_BANNED_TERMS` bans from the CLI's plain view, so the assistant's mouth is held to the
CLI's standard, not a looser one.

Every variant must contain the same safety floor. `REQUIRED_RULE_PHRASES` is that floor as literal
substrings, and the test suite runs the cross-product of `all_prompts()` and that tuple:

```
"never state a speed, a size or a fit as fact"
"estimated"  /  "measured"
"one question at a time"
"never invent a model name"
"say what it will cost, then ask"
```

That is the mechanism that stops "let me tighten the short prompt" from quietly deleting the
anti-fabrication line six months from now — and it covers a fourth variant automatically on the day
one is added.

### What a ~1–4B model does badly, and what catches it

| Failure | What it looks like | What catches it |
|---|---|---|
| **Looping** | calls `scan_machine` eleven times in a row; or alternates two tools forever | `repeat_limit = 3` refuses the identical call **before it executes** — no hub request, no probe, **no second confirmation prompt**. After `MAX_REPEAT_REFUSALS = 3` such refusals the turn stops with a sentence. `DEFAULT_MAX_TOOL_CALLS = 12` and `DEFAULT_MAX_TURNS = 24` are the outer walls |
| **Malformed tool JSON** | a trailing comma, single quotes, a prose sentence inside the braces | the call is answered with a parse error naming the problem and echoing up to 800 characters of what it sent, so it can fix it — small models almost always do. After `MAX_MALFORMED_CALLS = 3` the turn stops. The broken text never enters the message history |
| **Writing the call as prose on a native transport** | emits `CALL scan_machine {}` as ordinary content while a `tools` schema was on the wire | `_recover_text_call` reads the call back out of the text. Deliberately narrow: only when the reply carried **no** native tool calls, only when the recovered name is a tool actually on offer, and the recovered turn is marked in `BackendReply.notes` so the behaviour is visible rather than magical. It is not a licence to skip the native prompt — the prompt is what stops this happening; this is what catches it when the prompt does not |
| **Claimed success** | "All set! Your model is now running." with no `start_model` call anywhere | the `Goal` machine, which only counts tool results. ForgeLoop appends its own checked statement of what is and is not true, through the same channel, so the last thing the user reads is the correction |
| **Inventing a model name** | a plausible `owner/repo` that 404s | `RULE_NO_INVENTED_MODELS` in every prompt variant — *and* nothing else. **This one is prompt-only.** The structural half is that `search_models` exists and its results are real; a model that ignores the rule produces a reference that `inspect_model` then fails to resolve, which is a visible failure rather than a silent one |
| **Fabricating a speed** | "you'll get about 40 tokens a second" | `RULE_NO_FABRICATED_NUMBERS` — and **that is all**, today. This one is prompt-only, and the honest statement is that `forgeloop setup` does **not** currently re-print a successful tool result beside the assistant's sentence, so nothing structurally contradicts a fabricated number in the moment. The tool envelope is available to the surface (`on_tool` carries it, and `--json` emits it), and printing it is the obvious fix. See the roadmap |
| **Inventing a tool name** | `download_models`, `run_shell` | the registry is closed and lookup is **exact** — no fuzzy resolution. A model that calls `download_models` is told that tool does not exist and shown the real list, not quietly routed to `download_model`. After `MAX_UNKNOWN_TOOLS = 3` the turn stops |
| **Two questions in one message** | a beginner answers the last one and ignores the rest | `RULE_ONE_QUESTION`. Prompt-only, and the few-shot examples demonstrate the shape. A small model will still occasionally do it |
| **Two tool calls in one turn**, then reasoning about the second result before it exists | | `RULE_ONE_TOOL_AT_A_TIME`, plus the loop running calls sequentially and feeding each result back before the next turn |
| **Dead turns** | empty replies from a sampling accident | re-prompted once with a `NUDGE_TEXT` user turn (never a system message — every backend's `prepare` treats a system message as "the caller supplied the prompt", so injecting one would silently delete the assistant's entire system prompt). After `MAX_EMPTY_REPLIES = 2`, the turn stops |
| **Runaway generation** | 200 KB in one turn | capped at `MAX_TEXT_CHARS = 8,000` with the cut marked in the text, so nobody debugs a sentence ForgeLoop truncated without saying so |
| **Terminal escape sequences in output** | copied out of a log it was shown, or hallucinated | `clean_model_text` strips ANSI CSI/OSC and C0 controls before the host prints |

**The honest bottom line on prompts: a prompt is a request, not a constraint.** It reduces
fabrication; it cannot prevent it. The structural defences are the ones to rely on — the closed tool
registry, the argument validation, the confirmation gate the model cannot forge, and the `Goal`
machine. Notice what that list covers and what it does not: **the structural defences constrain what
the assistant can *do*, not what it can *say*.** The one claim they reach is "the setup is
finished", because that is the one the `Goal` machine can check. A wrong tok/s figure in a sentence
is caught by nothing today.

**And no number in the prompts is tuned.** There is no evaluation harness measuring "how often does
a 3B model fabricate a tok/s figure with prompt A versus prompt B", so the variants are informed
judgement, not a measured result. What *is* tested is that the safety phrases are present in every
variant — a real invariant with a real failure mode.

---

## Privacy

### The conversation

* **The scripted rung sends nothing anywhere.** No account, no key, no network.
* **The local rung sends nothing anywhere.** The model runs on your machine.
* **The hosted rungs send what you type to that vendor's API and nowhere else.** The intro paragraph
  says which vendor, before you type anything.
* **Your API key is read from an environment variable at call time and is never stored, logged, or
  transmitted anywhere but the vendor's API.** See [the Mistral section](#about-your-mistral-key-specifically).

### The transcript

`assistant/transcript.py` writes a redacted, append-only, **local-only** record of one setup — every
tool call, every tool result, every confirmation and its answer, and the assistant's own words, in
order, with timestamps. It exists because a guided setup is the one part of ForgeLoop that can fail
in front of somebody who has no idea what any of it means: when the download stalls at 80% or the
server starts and immediately dies, they cannot describe what happened, because they were never
shown the machinery. This is what they can send instead.

* **It never leaves the machine.** Nothing in the module transmits anything. It writes JSON Lines
  under `<fleet cache>/logs/assistant/` (`~/.forgeloop/fleet/logs/assistant/` on Linux) and reads
  them back. There is no upload, no telemetry hook, and no network import. If you choose to send one
  to somebody, that is a copy-and-paste you perform yourself.
* **It is redacted before it is written, not after.** The redactor runs on every record on the way to
  the file, so a credential never lands on disk in the first place — a post-hoc scrubber would leave
  a window in which the secret is sitting in a file, and would do nothing at all for the copy
  already flushed. The rule for what is credential-shaped is not invented here: it is
  `security.is_credential_like`, the same predicate that decides which environment variables are
  withheld from a launched inference process. A term added to `security.CREDENTIAL_SUBSTRINGS`
  protects launched processes and setup transcripts in the same commit.
* **What it does *not* contain:** the system prompt, the few-shot examples, the raw provider
  payloads, or token counts. It records what the *loop emitted*, not a wire capture. Putting a
  provider's raw response in a user-facing file is how prompts leak.
* **Resume, because a 20 GB download is not something to restart.** A setup interrupted after the
  weights landed comes back knowing the weights landed — because the transcript replays its recorded
  **tool results** through the very same `Goal.observe` the live loop uses. A separate "restore
  progress" routine would eventually disagree with the live derivation, and the user would have no
  way to tell which one was lying.

**Honest limits on redaction:**

* It is *name*-shaped (`HF_TOKEN=...`, `{"api_key": "..."}`, `--api-key ...`) plus exactly five
  *value* shapes, each anchored on a prefix the vendor publishes as stable and each with a length
  floor that keeps it off ordinary prose: `hf_…` (Hugging Face), `sk-…`/`sk-ant-…` (OpenAI /
  Anthropic), `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_…` (GitHub), `AKIA…` (AWS) and `xoxb-`/`xoxa-`/…
  (Slack). The list is deliberately short: every addition is a new way to destroy legitimate
  content. It will **not** catch a secret with no name and no recognizable prefix — a bare
  40-character hex string in a sentence is indistinguishable from a commit hash, and a scrubber that
  redacted every long hex-looking run would destroy the model file digests this log exists to
  record. The mitigation is structural rather than textual: **the tool surface has no shell, no file
  read and no arbitrary HTTP, so the only credentials that can reach a tool result are ones
  ForgeLoop itself put there — and it does not put any there.**
* It **over-fires in the safe direction**. Anything named `session`, `auth` or `cookie` is redacted
  whether or not it was secret. A transcript is a debugging aid; losing a field is cheap, leaking one
  is not.
* A resumed conversation carries the **redacted** history, because that is the only history on disk.
  That is a feature — a credential that appeared once is not re-injected into a model's context — but
  it means a resumed transcript is not byte-identical to the live one it came from.
* Redaction covers `NAME=value`, `"name": "value"` (as a real mapping *and* as serialised text),
  `--flag value`, `Authorization: Bearer <token>`, the adjacent-element case in an `argv` list, and
  five vendor token prefixes. The vendor rules carry a length floor of 16-20 characters after the
  prefix, so a *short* string beginning `sk-` is left alone — `sk-` is three characters and
  `sk-learn` is a word. Real keys from every vendor listed are far above the floor; a test canary
  shorter than a real key will read as a leak when it is only a rule declining to guess.

**One file per run, and how to get back into it.** `Transcript.open()` stamps the default name with
the UTC time and refuses a name already taken (on disk, or already handed out by this process), so a
log is a record of *one* setup. `forgeloop setup --resume` reopens the most recent one and appends to
it, which is what makes a resumed session continue rather than begin a second one. Resume runs
*before* the opening header is written, because that header is itself a record and an empty log would
otherwise read back as one line of history — "picking up an earlier setup (0 messages, 0 actions)".

**Where it is attached.** `forgeloop setup` opens one through `Deps.make_transcript()` and passes it
to `Conversation(transcript=...)`. Three details are deliberate:

* It is opened **after** the terminal check, so a run with no counterparty writes nothing. (Windows
  reports a `NUL` stdin as a terminal, so `forgeloop setup </dev/null` slips past that check and is
  caught by the end-of-input guard instead — after a short transcript of the opening exchange has
  been written. That file is a truthful record of an attempted setup and is left alone; deleting a
  log on the guess that it is worthless is the more dangerous of the two mistakes.)
* The user is **told**, in `transcript.PRIVACY_NOTE` — the module's own sentence, quoted rather than
  re-worded, so the promise the file makes and the promise the user reads cannot drift.
* Failing to open one **never stops a setup**. A read-only cache or a full disk means running
  without a log, not refusing to set the machine up — the same rule `Conversation` already applies
  to a transcript that breaks mid-run.

---

## Limitations, and what is not built yet

Stated as a roadmap, not as a disclaimer paragraph nobody reads.

**Limitations of what ships today**

* **The asset scorer's weights are policy, not data.** They are chosen so the four naming vintages in
  `tests/fixtures/releases/` all resolve and no wrong-platform/arch/backend asset can clear the
  floor. They will need adjusting the next time upstream renames something — and the scores are
  printed in every failure message precisely so that when they are wrong, a human can see why.
* **Which platforms have a prebuilt HIP or SYCL asset is an observation that will age.** It only
  affects which backend is *preferred*; `resolve_release` will still find a HIP asset on any platform
  if one appears.
* **There is no `forgeloop fleet uninstall`.** `install.uninstall()` exists as a Python function and
  is tested; nothing on the CLI calls it. Removing `<cache_root>/runtime` and `<cache_root>/bin` by
  hand works — and the confirmation prompt's "removing `<runtime>` undoes it completely" is a
  sentence short, because `bin/` holds hard links that survive it.
* **Activating a new build while a server from the old one is running fails on Windows**, because a
  directory cannot be renamed while a file inside it is open. The failure is clean — the previous
  `bin` is left exactly as it was and the error says so — but the fix is to stop the server first,
  and that is not something `activate` can do on the caller's behalf. POSIX has no such restriction.
* **The claimed-success detector is a fixed English phrase list.** It misses novel phrasing and
  occasionally fires on a quotation. Its consequence — appending one checked sentence — is chosen so
  that both directions are cheap.
* **Prompt-level rules are requests, and the structural defences cover *actions*, not *claims*.**
  Anti-fabrication, one-question-at-a-time and no-invented-model-names have no enforcement at the
  sentence level. The `Goal` machine covers the one claim that matters most — "the setup is
  finished" — because that is the one it can check against evidence. A wrong tok/s figure in a
  sentence is caught by nothing today.
* **The SURFACE does not re-print a successful tool result.** `_setup_tool_line` prints one sentence
  per tool call, prints failures, and redraws the `Goal` checklist when something moves — but on
  success it stays quiet, deliberately, because the assistant is about to say what it found and
  printing the envelope too would double everything. The consequence is that the surface never puts
  the tool's own number next to the assistant's paraphrase of it, which is the cheapest structural
  answer to fabrication available and is not built. Note the exception, and that it is a BACKEND
  rather than the surface: the scripted wizard prints the tool's own named fields itself
  (`_headline_lines`), because it has no model to paraphrase with — which is why it is the one rung
  where a fabricated number is impossible rather than merely discouraged.
* **`forgeloop setup` needs a terminal, and detects its absence rather than discovering it.** With no
  TTY and no injected reader it prints how to run it interactively, names the underlying commands,
  and exits non-zero — verified: exit code 1. It never blocks on a stdin that will never produce a
  line, and `forgeloop setup </dev/null` in a script does not exit 0 having done nothing.
* **No wall-clock budget on a backend turn.** The loop counts calls to `respond()`; it knows nothing
  about tokens, streaming or latency, and a backend that blocks forever inside `respond` blocks the
  loop forever. Timeouts belong to the transport, which is the only layer that can implement one
  honestly.
* **`rough_fit` is a guess about a guess** — a parameter count parsed out of a marketing string,
  times a bits-per-weight constant that is itself a lower bound, at one assumed format (`Q4_K_M`).
  It says so: every payload carries `"basis": "estimated-from-name"`. `inspect_model` reads the real
  listing.
* **`rough_fit` has one owner.** It used to have two: `cli._guess_fit` was a private twin over the
  same three functions and the same assumed format, agreeing with it "because the logic is written
  twice, not because it is shared". By the time they were unified they had already drifted — the
  twin said *"cannot tell from the name"* where this says *"from the name alone"*, and reported a
  non-zero `params_total` beside an `unknown` verdict where this reports zero. `forgeloop fleet
  search` now renders `rough_fit`'s payload directly, and `tier_words` (the publisher phrases) went
  the same way.

**Fixed by the adversarial review pass, and worth naming because the tests did not catch them**

* **The scripted wizard could not choose a model.** `_remember_options` looked for `1. Name` lines
  in the last tool result. A tool result reaches a backend as the JSON envelope
  `loop._envelope_text` writes — one line, no newlines, no numbered list in it — so the menu was
  always empty and every number the user typed got *"I do not have a list to choose from"*, printed
  directly underneath a list. The bottom rung, the one that is supposed to work with no key, no
  model and no network, could not get past model selection. It now reads the envelope's
  `recommendations[]` and takes each item's `reference`, which is also the string the next step
  actually needs (the text rule took a *display name*, which `plan_model` would have failed on).
  The reason the test suite missed it is worth stating: `CANNED_RESULTS` in
  `tests/test_fleet_assistant_backends.py` fed the wizard pre-rendered prose that nothing in
  production produces. There is now a `REAL_ENVELOPES` fixture beside it.
* **The wizard printed raw envelopes.** Several thousand characters of `budget_binding` and
  `kv_cache` in front of somebody who asked for help running a model. It now renders a closed list
  of named fields (`_HEADLINE_FIELDS`) and a numbered menu, with every estimated-versus-measured
  label still attached to the number it belongs to — field selection, not summarizing, which is the
  only rendering a backend with no model is entitled to do. Long values are cut with the cut
  declared, which is what finally took the runtime probe's twelve search paths out of this view.
* **A consent prompt for an action that could not happen.** `_p_start_model` and
  `_p_download_model` returned the plan's FAILURE as the confirmation *description*, so the user was
  shown "ForgeLoop could not work out how to run X" and then asked "Go ahead?". A prompt that does
  not matter is how somebody learns to stop reading the ones that do. Both now raise, and `invoke`
  turns that into a `preview_failed` result with no human interrupted.
* **The wizard said "that is the setup finished" after a failure** — ForgeLoop's own words making
  the unearned success claim the conversation loop exists to catch a *model* making. The closing
  sentence is now chosen from the result.

**Not built yet — the roadmap**

1. ~~**Offer to RESUME a previous setup.**~~ **Done** — `forgeloop setup --resume`. An adversarial
   review pass found this entry describing machinery that was written, documented and tested with no
   production caller, which is the same shape as the Batch-12 security module that nothing invoked,
   so it was wired rather than left on a list. `Deps.make_transcript(resume=True)` reopens the most
   recent log, `_setup_resume` replays it through `Conversation.resume()`, and the checklist comes
   back showing what the *tools* proved — not what the last assistant said. Consent is deliberately
   **not** restored: a recorded yes says a person agreed to one download at one moment, and
   re-granting it from a file would turn a log into an authorization token, so the surface prints
   *"ForgeLoop did not carry over any permission you gave last time"* and asks again if it needs to.
   What is still missing is the *offer* — nothing proactively says "there is an unfinished setup from
   Tuesday, pick it up?"; the user has to type `--resume`. That is a prompt-design question.

   Two defects underneath it were fixed in the same pass. The log's filename was the fixed string
   `setup`, and the log is append-only, so every setup this machine ever ran wrote into one
   ever-growing file — and replaying it would have rebuilt progress from *every run that ever
   happened*, telling a user that a server which started three weeks ago was still up. And
   `transcript.latest()` — a question about whether an earlier setup exists — was answering it by
   creating three cache directories on a machine that had never run one.
2. **`forgeloop fleet uninstall` / `--list`.** `installed_versions()`, `uninstall()` and the
   `active.json` marker already exist and are tested; only the CLI verb is missing.
3. **A measured comparison of the prompt variants.** Right now "the short prompt works better on a
   3B" is informed judgement. The honest version is a harness that runs the same scripted setup
   against several small models and counts malformed calls, loops and unearned success claims. The
   `Goal` machine is already exactly the right scorer for it — it is objective by construction —
   which makes this the cheapest real evaluation in the repo to build.
5. **Echo the numbers the tools returned, beside the assistant's sentence.** The `plan_model` and
   `scan_machine` envelopes already carry every figure with its `estimated`/`measured` basis
   attached, `on_tool` already hands the surface the whole envelope, and `TOOL_SENTENCES` already
   proves the surface can narrate. Printing the tool's own two or three headline numbers under a
   successful call would make a fabricated figure visibly disagree with the record on the same
   screen — which is the fleet's own discipline (a number must say where it came from, next to the
   number) applied to the one surface that currently exempts itself from it.
6. **Streaming.** `BackendReply` is a whole turn; the loop calls `respond` and waits. A small local
   model producing 200 tokens at 8 tok/s is 25 seconds of an apparently frozen terminal, and the
   only thing printed in the meantime is the tool sentence. Token streaming through `on_message` is
   a real usability gap, not a correctness one.
7. **A second runtime installer.** The layout (`<cache_root>/runtime/<name>/`) was chosen so a vLLM
   or MLX installer lands *beside* llama.cpp's rather than on top of it. Nothing else about that
   exists yet; see [LOCAL_FLEET.md's roadmap](./LOCAL_FLEET.md#limitations-and-what-is-not-built-yet)
   for the adapter-side blockers.

---

## See also

* **[docs/LOCAL_FLEET.md](./LOCAL_FLEET.md)** — the planner this assistant drives: the pipeline, the
  real memory formulas, the five execution modes, the estimated-vs-measured ledger, the recovery
  ladder, and the security posture the tool surface inherits.
* `forgeloop/fleet/install.py` — the installer, with the bundle-versus-fetch argument, the
  extraction-security rationale and the estimated-vs-measured section in its module docstring.
* `forgeloop/fleet/assistant/tools.py` — the airlock. Read the module docstring for the full
  zero-trust argument.
* `forgeloop/fleet/assistant/loop.py` — the harness bounds and the `Goal` state machine.
* `forgeloop/fleet/assistant/prompts.py` — the safety layer that is written in English.
