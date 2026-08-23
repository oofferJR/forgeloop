# llama.cpp release fixtures — HAND-AUTHORED, NOT CAPTURED TRAFFIC

Every JSON file in this directory was **written by hand to be shaped like** a GitHub Releases API
response (`GET /repos/{owner}/{repo}/releases/latest` and `.../releases/tags/{tag}`). **None of it
is a recording of a real request**, and nothing in it should be treated as a fact about any real
llama.cpp release.

That distinction matters enough to spell out, because these files are the only "GitHub" the
installer's test suite ever sees (`tests/test_fleet_install.py` injects a fake `fetch` into
`forgeloop.fleet.install.resolve_release`, so no test can reach the network):

* **The asset NAMES are the point.** They are written to reproduce the *shapes* llama.cpp's CI has
  actually used, because `forgeloop/fleet/install.py` matches assets by scoring tokens rather than by
  string equality, and the only way to show that works is to run it against several naming vintages
  that disagree with each other. The names are reconstructed from memory of upstream conventions and
  are approximate; treat them as *plausible shapes*, not as a changelog.
* **Every `id`, `node_id`, `download_count`, timestamp and `size` is invented.** The sizes are
  order-of-magnitude plausible (a CUDA bundle is hundreds of MB, a CPU bundle tens of MB) so that
  disk-space arithmetic and byte formatting are exercised against realistic numbers. They are useless
  as evidence about real download sizes.
* **Every `digest` is fabricated** — obvious repeating hex patterns. They exist to prove that the
  installer *passes a digest through* to `forgeloop.fleet.download.download` when GitHub supplies
  one, and passes `None` when it does not. **They authenticate nothing.** Never copy one into a
  verification path.
* The `body` of each release says so too, so a fixture that escapes this directory still announces
  what it is.

## What each fixture is for

| File | Naming vintage | Exercises |
| --- | --- | --- |
| `release_2024_b3600.json` | the ISA-split era: `win-avx`, `win-avx2`, `win-avx512`, `win-noavx`, CUDA spelled `cu12.2.0` | picking the CPU build that matches the machine's ISA tier, refusing an ISA build *above* the machine's tier, and three-component CUDA versions |
| `release_2025_b4879.json` | the two-CUDA era: `cuda-cu12.4` and `cuda-cu11.7` side by side, plus `hip`, `sycl`, `vulkan`, `ubuntu-vulkan` | driver→CUDA-major selection, the runner-up record, and the accelerator-token vocabulary the fleet cares about |
| `release_2026_b7420_renamed.json` | an **invented future** rename: `windows` not `win`, `linux` not `ubuntu`, bare `12.8` not `cu12.4`, generic `cpu` instead of an ISA token, `.tar.gz` for Linux | that the matcher is a scorer over aliases and not an equality test — this vintage must resolve correctly even though not one asset name matches any earlier vintage. It also ships a `cudart` for 12.8 and **none for 13.0**, which is the "the release does not publish the required companion" case |
| `release_2026_b10588_cuda_matrix.json` | the CUDA *matrix* era: three CUDA binary bundles (`12.4-x64`, `13.3-x64`, `13.4-arm64`) and three matching `cudart` archives | companion resolution — the companion must be matched on CUDA version **and** architecture, not merely on "the one with `cudart` in the name", and the plan's total must be primary + companion (238.9 MB + 391.4 MB = 630 MB) rather than the primary alone |
| `release_macos_only_b5100.json` | a release whose Windows and Linux CI jobs never uploaded | the **failure** path: asking for `win-x64` here must raise `InstallError` naming what was looked for and listing every asset name actually seen, so a human can finish the job by hand |

### One exception to "everything is invented"

`release_2026_b10588_cuda_matrix.json` is the one file whose asset **names and sizes were
transcribed from a real listing** (`ggml-org/llama.cpp` tag `b10588`, read on 2026-08-23), and it
says so in its own `body`. The reason is that the bug it exists for **is the arithmetic**: ForgeLoop
resolved `llama-b10588-bin-win-cuda-12.4-x64.zip` (238.9 MB), never fetched
`cudart-llama-bin-win-cuda-12.4-x64.zip` (391.4 MB), installed a CUDA build with no CUDA runtime,
verified it, and reported success — and a fixture with invented sizes could not show that the number
the user consents to is 630 MB and not 238.9 MB. Everything else in that file — ids, `node_id`s,
digests, timestamps, download counts — is still invented, and **the digests still authenticate
nothing**.

## Deliberately awkward cases baked in

These are not padding; each one reproduces a real API shape that breaks a naive matcher.

1. **`cudart-llama-bin-win-cu12.2.0-x64.zip`** is present in several fixtures. It is the CUDA
   *runtime DLL* side-bundle, it is the single largest asset in the release, and it matches every
   token a naive CUDA matcher looks for — `win`, `cu12.2.0`, `x64`, even the word `llama`.
   Installing it *as the server* gives the user 400 MB of DLLs and no `llama-server.exe`, so the
   matcher must refuse it outright — **and** it is required alongside the server bundle on Windows,
   so the matcher must also be able to find it deliberately. Both halves are tested, and they are
   the same string (`install.COMPANION_RULES[0].fragment` is the `cudart` in
   `install.DISQUALIFYING_FRAGMENTS`).
2. **Two CUDA majors in one release** (`cu12.4` and `cu11.7` in `b4879`), each with its own matching
   `cudart`. Exactly one binary bundle is right for a given driver, the other must still be recorded
   as the runner-up so the fallback ladder has somewhere to go — and whichever is chosen, the
   companion picked must be the one for *that* branch.
3. **Three `cudart` archives, one release** (`b10588`: `cuda-12.4-x64`, `cuda-13.3-x64`,
   `cuda-13.4-arm64`). All three carry `cudart`, `win` and a CUDA version; only one loads beside any
   given binary bundle. A companion matcher that stopped at "contains cudart" would be wrong two
   times in three.
4. **Three-component CUDA versions** (`cu12.2.0`) in the 2024 vintage and two-component (`cu12.4`) in
   the 2025 one — the same field, two spellings, one release apart.
5. **`llama-b4879-bin-win-arm64.zip`** — a Windows asset with no accelerator token *and* a
   non-`x64` arch. A matcher that only checks the platform token would hand a Windows-on-ARM binary
   to an x86 machine.
6. **`llama-b5100-xcframework.zip`** — an asset with neither a platform nor an arch token. It must
   never be selected as anybody's fallback simply because it failed to disqualify itself.
7. **`digest` is present on some assets and absent on all of the 2024 vintage.** GitHub only started
   returning it in 2025. The installer must verify against it when it is there and must not pretend
   to when it is not.
