# ForgeLoop local fleet — from "I have a GPU" to a working local endpoint

`forgeloop/fleet/` is ForgeLoop's local fleet provisioner: it profiles the real machine, resolves a
model reference to concrete files, computes what physically fits, ranks candidate configurations,
benchmarks the survivors, autotunes the winner, launches it, and hands ForgeLoop a working
OpenAI-compatible endpoint. It is a native ForgeLoop capability — `forgeloop fleet <subcommand>`,
`provider: fleet` — not a second tool with its own binary, its own config format or its own name.

**The inversion at its core.** Until now, running a local worker meant *you* answered every
question: which quantization, how many GPU layers, how big a context, which KV cache dtype, flash
attention on or off, which port, and then you hand-wrote a `base_url`. The fleet flips the
direction of that conversation. You name a **goal** (`--use-case coding`) or a **model**
(`Qwen/Qwen3-8B-GGUF`), and ForgeLoop picks the quantization, the context, the runtime, the
placement and every flag — then shows you the arithmetic it used, and lets you disagree with it on
the evidence.

> **The one discipline everything else follows from:** a number that came from arithmetic must say
> so, next to the number, every time it is printed. `basis="analytic"` is not a comment; it is a
> field. See [Estimated vs measured](#estimated-vs-measured--the-full-ledger), which is the section
> to read if you read only one.

---

## Why this belongs in ForgeLoop

ForgeLoop's loop is cheap only if its *workers* are cheap. The boss model plans; the workers grind
through generate → solve → harvest, thousands of turns at a time, and every one of those turns
billed to a hosted API is money spent on tokens the verifier is going to judge anyway.
`forgeloop/providers/openai_compatible.py` has always been able to talk to a local
llama.cpp / vLLM / Ollama server, and `configs/models.yaml` has always been able to wire a role to
one:

```yaml
coder:
  provider: local
  model: qwen2.5-coder-7b
  base_url: http://localhost:8000/v1     # <- and where does THIS come from?
```

Everything between "I have a GPU" and that URL was left to the user: know GGUF, know what a k-quant
recipe costs per weight, know grouped-query attention well enough to size a KV cache, know how many
layers fit after the CUDA context takes its cut, launch a server with the right flags, read the
port back out. That is inference expertise, and it is not the expertise ForgeLoop is asking its
users for.

Batch 12 deletes that requirement. `provider: fleet` in `configs/models.fleet.yaml` is the same
role wiring with the URL removed:

```yaml
coder:
  provider: fleet
  model: Qwen/Qwen3-8B-GGUF
  profile: balanced
  context: 16384
```

The provider that ends up backing that role is still `OpenAICompatibleProvider` — the fleet does not
replace it, it *supplies* it. See [Driving the loop with it](#driving-the-loop-with-it).

---

## The 60-second path

Three commands. `scan` and `recommend` touch the network not at all — the machine profile comes off
the machine and the catalog is a file in the repo. `serve` does, and asks first.

### 1. `forgeloop fleet scan` — what this machine is

```
$ forgeloop fleet scan
This machine
  Processor           Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz - 6 cores (12 threads)
  Memory              31.8 GB total, 16.6 GB free right now
  Graphics            NVIDIA GeForce RTX 2060 - 6.0 GB of its own memory
  Free disk           63.0 GB on C:\Users\you\.forgeloop\fleet
  Usable for a model  4.0 GB on the graphics card, 12.4 GB of system memory
  Local server        not installed yet; `forgeloop fleet serve` will tell you how
  Models are kept in  C:\Users\you\AppData\Local\forgeloop\fleet

  Next: `forgeloop fleet recommend` suggests models that fit here.
```

Note the fourth-from-last line. **"Usable" is not "total"** — 6.0 GB of VRAM becomes 4.0 GB the
planner may spend, after the margin policy in [the memory model](#the-memory-model). That
subtraction is the whole reason plans from this tool tend to start instead of OOM-ing at token one.

`--bench` additionally *measures* memory bandwidth (about a second) instead of leaving it unknown;
without it the bandwidth fields are `null`, never a spec-sheet figure. `--advanced` prints every
detected field in the fleet's own vocabulary; `--json` prints the whole `HardwareProfile` plus the
machine `fingerprint` that keys every cache.

### 2. `forgeloop fleet recommend --use-case coding` — what it should run

```
$ forgeloop fleet recommend --use-case coding
Models ForgeLoop would run on this machine

  1. Qwen3-4B
       speed      about 79 tokens a second (estimated, not yet measured)
       memory     3.3 GB on the graphics card, 600.0 MB of system memory
       why        Qwen3-4B at balanced quality - scores 0.41 on your requested mix (coding); that
                  is a hand-set prior from the catalog, not a benchmark result.
       why        Predicted ~79.3 tokens a second decode (analytic - computed from a
                  memory-bandwidth PRIOR for hardware like this, not measured here; no model has
                  actually been run here yet).
       watch out  needs a ~2.0 GB download (size estimated from the format's size per weight; the
                  hub stage confirms the real file)
       watch out  8K context, not the model's full 32K
       watch out  GPU memory bandwidth was not detected; assumed a conservative 200 GB/s PRIOR.
       watch out  capability numbers are hand-set priors, not measured benchmark results
       try it     forgeloop fleet plan Qwen/Qwen3-4B-GGUF
```

Every claim in that block carries its provenance in the sentence: the capability score says it is a
hand-set prior, the speed says whether the bandwidth behind it was measured here or assumed, the
download size says it was derived from the format's size per weight rather than read off a listing.
That is not verbosity — a recommendation you cannot audit is a recommendation you cannot overrule.

Three details in that block are load-bearing and were each a defect once:

* **The speed line names its own provenance.** Nothing in detection measures a GPU's memory bus, so
  on most machines the bandwidth behind that number is a table entry, and the sentence says so. It
  used to say "computed from this machine's memory bandwidth" unconditionally.
* **Every caveat is printed, not the first two.** The disclaimers sort after the practical notes, so
  a fixed truncation deleted exactly the sentences that keep the numbers above them honest.
* **`try it` names a repository, not the catalog id.** `qwen3-4b` is the catalog's own short id and
  the Hub has never heard of it; handing it to `plan` returned `HTTP 401 ... set HF_TOKEN` for a
  repository that does not exist. `fleet plan` now also expands a catalog id itself, so both spellings
  work.

The default view is checked mechanically, not by review: `cli.plain_jargon` is run over the REAL
rendered output of every default command and must come back empty. Format tags are rewritten to the
quality band they mean (`Q4_K_M` → "high quality"), `tok/s` to "tokens a second", `VRAM` to
"graphics-card memory". Model references and the commands containing them are exempt — mangling
`Qwen/Qwen3-4B-GGUF` to satisfy a word filter would hand you a command that does not run — and
`--advanced` prints the fleet's own vocabulary untouched.


Use cases accepted: `general`, `coding`, `agentic_coding`, `tool_use`, `math`, `homework`,
`writing`, `research`, `vision`, `long_documents`, `roleplay`, `low_latency`, plus aliases
(`code`→`coding`, `chat`→`general`, `tools`→`tool_use`, `agent`→`agentic_coding`, `fast`→
`low_latency`, …) and any bare capability axis (`reasoning`, `long_context`, …). An unknown label is
a loud error, never a silently-ignored one. `--top N` changes how many are shown, `--profile`
changes what is being optimized for, and `--make-it-run` accepts options that run slowly rather
than none at all.

An empty list is a real answer and exits non-zero: nothing in the catalog fits here at the profile
you asked for.

### 3. `forgeloop fleet serve <hf-ref>` — do it

`serve` plans, prints the plan, states the download size and the port, **asks**, and only then
fetches and launches. `--yes` is the only way to skip the question; a non-TTY stdin answers *no*
rather than assuming.

```
$ forgeloop fleet serve bartowski/Qwen2.5-Coder-7B-Instruct-GGUF
ForgeLoop will run Qwen2.5 Coder 7B Instruct on this machine.

  Where it runs     mostly on NVIDIA GeForce RTX 2060 (57% of it), the rest on the processor
  How fast          about 10 tokens a second once it starts answering (estimated, not yet measured)
  How much it       8,192 tokens of conversation at a time
    keeps in view
  Memory it needs   2.9 GB of 6.0 GB on the graphics card, 2.9 GB of 31.8 GB of system memory (estimated)
  First-time setup  4.4 GB to download, once

Why this one:
  - as much of the model as will fit is on the graphics card; the rest runs on the processor
  - it leaves 1.1 GB spare, so other programs still have room

ForgeLoop is about to start Qwen2.5 Coder 7B Instruct on this machine.
  It will first download 4.4 GB, once.
  It will listen on http://127.0.0.1:8080
Go ahead? [y/N]
```

The download figure counts only what is actually missing. `Plan.download_bytes` skips any file
already in the `huggingface_hub` cache or in the fleet's own model directory — the same lookup
(`cache.find_local_model`) the launcher uses to decide whether to fetch at all, so the number the
user consents to and the fetch that happens can never disagree. It used to sum the hub listing
unconditionally, which meant a model already on disk still printed "First-time setup 2.3 GB to
download, once".

`serve` and `optimize` both check the one precondition they cannot recover from **before** the
download: if llama-server is not installed, they refuse, say so, and fetch nothing. The plan already
knows — `plan.runtime.available` is what prints "the llama.cpp server was not found on this machine"
in the plan's own notes — and acting on it a step later than that costs somebody a multi-gigabyte
download for a launch that was never going to happen.

After the launch it takes one short measurement (skip with `--no-bench`) so the speed line stops
being an estimate, then holds the endpoint open until Ctrl-C:

```
Qwen2.5 Coder 7B Instruct is running on this machine.

  Point ForgeLoop at   http://127.0.0.1:8080/v1
  Speed                about 11 tokens a second (measured just now)
  Keeps in view        8,192 tokens at a time

  To use it from an agent role, in configs/models.fleet.yaml:
      provider: fleet
      base_url: http://127.0.0.1:8080/v1

  Leave this running. Press Ctrl-C to stop it.
```

### The rest of the surface

| Command | What it does |
|---|---|
| `fleet scan [--bench]` | Profile this machine. `--bench` measures memory bandwidth. |
| `fleet search <query> [--limit N]` | Search the hub, with a *rough* fit verdict per hit. |
| `fleet model <ref>` | Which versions this reference ships, and which of them fit here. |
| `fleet plan <ref> [--context N]` | The full decision. Downloads nothing, launches nothing. |
| `fleet serve <ref> [--context N] [--port N] [--no-bench] [--make-it-run]` | Plan → ask → fetch → launch → hold. |
| `fleet serve <ref> --api-key [ID…] \| --no-auth [--lan]` | The same, behind an authenticated front door that also speaks the Anthropic shape. See [Serving it to other software](#serving-it-to-other-software--keys-and-the-front-door). |
| `fleet key new \| list \| revoke \| show` | The API keys for that front door. `new` is the only one that can ever print a key. |
| `fleet connect [--tool NAME]` | Copy-pasteable setup for whatever you want to point at the running model. |
| `fleet recommend [--use-case ...] [--top N] [--make-it-run]` | What this machine should run, for the work named. |
| `fleet optimize <ref> [--budget S]` | Measure several settings, keep and save the fastest. |
| `fleet bench <ref>` | Re-measure the saved winner. Does **not** tune. |
| `fleet cache [--list] [--path]` | What the fleet has put on this disk. |

Shared flags on every subcommand: `--json` (one strict JSON object on stdout, all chatter to
stderr), `--advanced` (every knob, in the fleet's own vocabulary), `--plain` (no colours),
`--offline` (refuse the network; same as `FORGELOOP_OFFLINE=1`), `--yes`/`-y`. `--profile` on every
subcommand that plans: `balanced` (default), `quality`, `speed`, `efficient`, `make_it_run`.

`fleet key` is the one exception to "every subcommand", and deliberately: the shared flags hang off
its four *actions* (`fleet key list --json`, not `fleet key --json list`). Attaching them to both
would let the outer spelling parse and then silently lose the flag, because argparse copies a
subparser's defaults over the parent namespace and the inner `json_out=False` would overwrite the
outer `True`. One level, one place, no surprise.

Two things `--json` guarantees, because a caller parsing stdout depends on both. **The confirmation
prompt is never written to stdout** — `input()` puts its prompt there by default, which turned any
`--json` run that reached a `y/N` into an unparseable document, so the question goes to stderr like
every other piece of chatter. And **`fleet install --json` without `--yes` describes rather than
asks**: it emits the plan with `installed: false` and `consent_required: true` and spends nothing,
because there is no human behind a machine-readable channel to answer a question. `--yes` still
performs the install and reports it.

Exit codes: `0` success, `1` the command failed or produced an empty answer, `2` usage.

---

## The runtime — `forgeloop fleet install`

Everything above ends at the same wall on a fresh machine: `serve` and `optimize` refuse before the
download because *"the llama.cpp server was not found on this machine"*. Batch 13 closes that loop.
**ForgeLoop fetches, verifies and installs its own llama.cpp**, and makes the backend choice — CUDA
12, CUDA 11, Vulkan, HIP/ROCm, SYCL, Metal, or one of four CPU ISA tiers — that the user was
previously sent away to make.

```bash
forgeloop fleet install                 # ForgeLoop picks the build for this machine
forgeloop fleet install --version b10587 --advanced
```

**It fetches; it does not bundle.** There is no such thing as "the" llama.cpp binary — upstream
ships one per backend, times two or three architectures, times three platforms. A CUDA bundle alone
is ~200 MB (plus a ~400 MB CUDA-runtime side-bundle), CI tags thousands of builds a year, and a
Python wheel tag can describe an OS and a CPU architecture but cannot say "this one needs a driver
≥ 525" — so pip has no mechanism to choose between a CUDA and a Vulkan build, or to refuse the wrong
one. Bundling means shipping the matrix or being wrong for most users; a CPU-only build on a machine
with a 4090 is not a convenience, it is a 30× slowdown the user cannot see.

`install.select_backend(hardware)` is **pure** — profile in, decision out, no I/O — and returns
three things: the build, an ordered fallback ladder, and a human sentence (`why`) that the CLI
prints. If you disagree with the choice, `why` is the text that has to have been wrong.

| Found | Installed | Ladder below it |
|---|---|---|
| macOS / Apple Silicon | `metal` | **empty, on purpose** — recovering from a Metal failure is `-ngl 0` on the same binary, not a different download |
| NVIDIA, driver supports CUDA 12 | `cuda12` | `cuda11` → `vulkan` → CPU tiers |
| NVIDIA, driver supports CUDA 11 only | `cuda11` | `vulkan` → CPU tiers |
| NVIDIA below the CUDA 11 driver floor, or compute capability < 3.5 | `vulkan` | CPU tiers |
| AMD where upstream publishes a HIP asset (today: Windows) | `hip` | `vulkan` → CPU tiers |
| AMD elsewhere (today: Linux) | `vulkan` | CPU tiers |
| Intel where upstream publishes a SYCL asset (today: Windows) | `sycl` | `vulkan` → CPU tiers |
| Intel elsewhere, or a GPU with no rule | `vulkan` | CPU tiers |
| No GPU | `cpu-<isa tier>` | every **lower** ISA tier |

The driver → CUDA-major rule is **documented fact from NVIDIA's compatibility table**, not a
ForgeLoop estimate: CUDA 12.x needs 525.60 (Linux) / 527.41 (Windows), CUDA 11.x needs 450.80 /
452.39. Drivers are backward compatible and never forward compatible, which is why the ladder only
descends. The CPU ladder only descends for a harder reason: a build for a tier *above* the machine's
does not run slowly, it dies on an illegal instruction.

Asset matching is a **scorer, never an equality test** — upstream has renamed these files repeatedly
(`win` → `windows`, `cu12.2.0` → `cu12.4` → `12.8`, four ISA builds collapsed into one) and will
again. Anything that would put an unrunnable binary on disk scores far below `MATCH_FLOOR = 60`, and
`cudart-*` (the CUDA runtime DLL side-bundle, which contains no `llama-server`, is the largest file
in the release and matches every CUDA token) is excluded by name. When nothing clears the floor the
module refuses to guess and prints every asset it saw with its score.

Everything lands under the fleet cache and nothing outside it is touched — no system directories, no
PATH edit, no drivers, no registry:

```
<cache_root>/runtime/llama.cpp/<version>-<backend>/   one directory per build (b10587-cuda12)
<cache_root>/runtime/llama.cpp/active.json            which one bin points at
<cache_root>/bin/                                     the ACTIVE runtime, as hard links
```

`<cache_root>/bin` is already the first path `runtimes/llamacpp.find_binary` searches, which is what
makes an install take effect with no configuration and no restart. Deleting `<cache_root>/runtime`
**and** `<cache_root>/bin` undoes it completely — both, because `bin` holds hard links (or,
across volumes, copies), so removing only the install directory leaves a working binary behind.

Three properties worth naming here, all documented in full in
[SETUP_ASSISTANT.md](./SETUP_ASSISTANT.md):

* **Consent is an argument, not a setting.** `install()` raises `ConsentRequired` unless the caller
  passes `confirm=True`. There is no environment variable and no "assume yes on a TTY" heuristic
  that can flip it. `resolve_install()` exists so a caller can show the asset name, byte count and
  destination *before* asking.
* **Extraction is a security boundary.** `safe_extract` does its own containment rather than trusting
  `zipfile.extractall` (which sanitises **silently, by mangling** — destroying the one fact we want:
  *this archive tried to escape*) or `tarfile.extractall` (whose `filter=` behaviour depends on the
  user's Python *patch* version). Absolute paths, `..` after backslash normalisation, and **all**
  link members are refused, with bomb caps on member count and written bytes.
* **No dead ends.** Every failure — no consent, offline, rate-limited, no matching asset, a binary
  that will not start — carries `manual_instructions()`: the release page, the asset-name pattern,
  the exact absolute directory to unzip into, and the `FORGELOOP_LLAMA_SERVER` escape hatch, which
  wins over everything including anything ForgeLoop installed itself.

**The one measured step** is the last one: `verify_install` runs the binary and reads what it says
about itself, through the same `LlamaCppAdapter` the launcher uses. A binary that will not execute
raises `RuntimeUnusable` carrying a cause slug (`missing_cuda_runtime`, `glibc_too_old`,
`illegal_instruction`, …) and the next rung, so `install_with_fallback` walks the ladder — and walks
it **only** for that failure, because a network error or a full disk retried with a different
backend just fails again more slowly on the user's bandwidth.

**`latest` is resolved from the release listing, not from `/releases/latest`.** llama.cpp publishes
its CI builds as GitHub *prereleases*, and GitHub's `latest` endpoint excludes prereleases by
definition — so on `ggml-org/llama.cpp` it answers with the repository's standing marker release
(`v0.2.0`, one `nightly-tag.txt`, no binaries). Taking that endpoint at its word is how
`fleet install` came to fail on every platform at once, with a correct-looking "no asset matched"
report and no way forward but `--version bNNNNN`. So `fetch_release` asks `GET /releases?per_page=30`
instead and walks it newest-first to the first entry that actually ships an archive
(`has_installable_asset`) — drafts skipped, prereleases *not* skipped, because on this repository the
prereleases are the builds. `/releases/latest` remains the fallback for when the listing cannot be
had at all (a rate limit, a proxy), so a repository that does ship normal releases still works.

Two consequences worth stating. A release that ships archives but none for *this* machine is still a
matching failure and is still reported as one, with the full asset listing — the listing walk only
steps over releases that ship no archive at all, never over a release whose assets simply did not
match. And a pinned `--version bNNNNN` never asks for the listing; it is one request, as before.

`forgeloop setup` — the guided conversation that drives all of this, including the install, behind a
`y/N` a language model structurally cannot forge — is documented in
**[docs/SETUP_ASSISTANT.md](./SETUP_ASSISTANT.md)**.

---

## The pipeline

Two halves. Everything above the line is a pure function — `forgeloop.fleet.plan.plan()` never
raises, never spawns a process, and returns the same `Plan` for the same five injectable inputs.
Everything below the line is the part that touches the world.

```
  forgeloop fleet serve <ref>                                       module that owns the stage
  ─────────────────────────────────────────────────────────────────────────────────────────────
  ┌───────────────────────────────────────────────────────────────┐
  │ PLAN — pure, deterministic, total (failure is a value)        │            plan.py
  └───────────────────────────────────────────────────────────────┘
   1  parse      "owner/repo:Q4_K_M" | URL | local path -> HubRef              hub.py
   2  hardware   CPU / RAM / GPUs / disk        -> HardwareProfile             hardware.py, bandwidth.py
   3  runtime    is llama-server here, and which flags does THIS build take?   runtimes/llamacpp.py
   4  resolve    repo listing or local cache    -> ModelFile[]  (shards merged) hub.py, cache.py
   5  inspect    GGUF header + tensor table     -> ModelProfile                gguf.py, inspect.py
   6  generate   <= 64 launchable configs out of ~11,520 possible              candidates.py, quant.py
   7  screen     bytes per config, then: does it fit, after the margin?        memory.py, feasibility.py
   8  predict    tok/s from bandwidth and bytes-per-token (basis="analytic")   predict.py
   9  rank       one score per Profile, plus the reasons that produced it      rank.py
                                    │
                                    ▼   Plan(chosen, alternatives[], rejected[])
  ─────────────────────────────────────────────────────────────────────────────────────────────
  ┌───────────────────────────────────────────────────────────────┐
  │ RUN — processes, sockets, gigabytes                           │            session.py
  └───────────────────────────────────────────────────────────────┘
  10  present    already on disk? else resumable, sha256-verified fetch        download.py, security.py
  11  launch     argv gated on the build's own --help; diagnose + retry        runtimes/llamacpp.py, recovery.py
  12  measure    real tok/s and TTFT off the running server                    bench.py
  13  tune       seed + coordinate descent inside a wall-clock budget          autotune.py
  14  persist    the winner, keyed on (machine, model, runtime, version)       cache.py
                                    │
                                    ▼
                     http://127.0.0.1:8080/v1  ──►  provider: fleet
```

Which stages a command runs: `plan` stops at 9. `serve` runs 1–12 (one short measurement after
launch, unless `--no-bench`). `optimize` runs the whole thing, 1–14. `bench` skips 6–9 entirely and
launches the configuration 14 already saved.

`forgeloop fleet recommend` enters at a different door: with no model reference to resolve, it
scores the curated catalog (`catalog.py` over `data/fleet/models.json`) against the machine using
`recommend.py`'s four-factor objective, then hands you a reference to feed into stage 1.

**Rejected candidates are a first-class output.** A planner that returns only its winner is
unfalsifiable. `Plan.rejected` keeps every configuration the feasibility gate dropped — closest to
fitting first — each still carrying the `Feasibility` record that dropped it, so
`forgeloop fleet plan <ref> --advanced` can answer "why not the bigger one?" with a number:

```
-- rejected (closest first) --------------------------------------------
  x q5_k_m   ctx=8192   ngl=19/28 kv=f16/f16 b=2048/512 mode=hybrid
      needs 4.4 GB VRAM, 4.0 GB usable — short by 401.7 MB
  x iq4_xs   ctx=8192   ngl=24/28 kv=f16/f16 b=2048/512 mode=hybrid
      needs 4.4 GB VRAM, 4.0 GB usable — short by 434.0 MB
```

Three numbers in the order a person asks for them — what it wanted, what there was, the gap — so
nobody has to subtract. "The next size up was 402 MB over" tells you whether a shorter context or a
different card would change the answer; "does not fit" tells you nothing.

---

## The memory model

`memory.py` answers one question: *how many bytes does this configuration need, and in which pool do
they land?* Getting it wrong is expensive in a specific way — an under-estimate does not produce a
slightly-off table, it produces a CUDA OOM at token 1 after the user waited ninety seconds for a
20 GB file to load. So the bias is deliberate and uniform: **over-estimate, never under-estimate**,
and say out loud which terms are exact arithmetic and which are calibrated priors.

Four demand terms, always the same four. What changes per execution mode is *where they land*.

### 1. Weights — a real file size whenever one exists

```
weights = file_size                                  # preferred: the hub listing or a stat()
        | params_total * bits_per_weight / 8         # fallback, and it is flagged as a fallback
```

The real size wins even though it includes GGUF metadata and alignment padding the computed figure
omits — those bytes are also really allocated, because llama.cpp maps or reads the whole file. Which
one was used lands in `MemoryEstimate.breakdown["weights_from_file_size"]` (`1` = measured file
size, `0` = derived), so the CLI prints "4.4 GB (real file size)" rather than asserting both with
equal confidence.

`bits_per_weight` splits into two very different kinds of number. The uniform formats are exact
block arithmetic — `q8_0` is 32 bytes of data plus a 2-byte f16 scale per 32 values = **8.5 bits,
not 8**; `q4_0` is 4.5, not 4. The mixed k-quant and i-quant *recipes* (`q4_K_M`, `iq3_xxs`, …) are
not a single block layout at all: they assign different types to different tensors, and the table
value is the whole-file average those recipes produce on Llama-family models. **For mixed recipes
these are PRIORS**, accurate to a few percent for llama-shaped models and less accurate the further
a model gets from that shape.

MoE note: this is `params_total`, never `params_active`. Every expert must be resident (or at least
mapped) to be routed to; only *bandwidth per token* scales with the active count.

### 2. KV cache — exact, and where `n_kv_heads` matters

```
elements_per_side = n_layers * context * n_kv_heads * kv_head_dim * parallel
K = elements_per_side * bits(cache_type_k) / 8
V = elements_per_side * bits(cache_type_v) / 8
kv = K + V
```

computed in `Fraction` arithmetic so there is no float drift at the boundary. Two details are
load-bearing:

* **`n_kv_heads`, never `n_heads`.** Grouped-query attention shares one KV head across several
  query heads. Qwen2.5-Coder-7B has 28 query heads and 4 KV heads, so the naive formula inflates its
  cache by exactly 7x — 896 MB of real cache reported as 6.1 GB, which makes the planner refuse
  configurations that would have run comfortably. This is the single most common estimator bug in
  the wild, and `_kv_dims()` exists to not have it. When metadata omits `n_kv_heads` we fall back to
  `n_heads`, which is the multi-head case and therefore the *conservative* direction.
* **K and V are sized separately.** No blanket factor of 2 — `--cache-type-k` and `--cache-type-v`
  are independent flags and the asymmetric setting (`-ctk q8_0 -ctv f16`) is real and commonly
  recommended. Quantized cache types carry block-scale overhead the same way weights do.

If `n_layers` is missing or `kv_head_dim` resolves to 0, this **raises** rather than returning 0.
"Unknown" must never silently become "free".

**Three call sites, one table.** The estimator is not the only place that sizes a cache: the
candidate screen (`candidates.kv_bytes`) needs a cheap version to prune with, and the recovery
ladder (`recovery.pressure`) needs an ordering proxy to prove a rung actually shrank the pressured
pool. All three use `n_kv_heads`, and the bit widths they use are now *derived* from
`memory.KV_TYPE_BITS` rather than copied from it — two of them used to carry their own transcription
of the same numbers, which is a disagreement waiting to happen between the estimator and the ladder
that shrinks what it estimated. `tests/test_fleet_crosscheck.py` asserts all three produce the same
byte count for a Llama-3-70B shape, and that the naive `n_heads` formula would be 8x larger.

### 3. Compute buffer — the honest weak point

llama.cpp's compute buffer is whatever its graph allocator settles on after reusing scratch between
nodes; it depends on the build, the backend, the fused-op set and the graph shape, and it cannot be
derived from the config. What *can* be derived is the shape of the dominant terms, so the model is
explicit about all of them rather than applying a fudge factor:

| Term | Formula | Note |
|---|---|---|
| `compute_logits` | `ubatch * vocab * 4` | f32 logits, worst case (every token in the micro-batch produces them). Dominates on large-vocabulary models. |
| `compute_attention` (no FA) | `ubatch * context * n_heads * 4` | The full KQ score matrix in f32. This is the term that makes long context without flash attention impossible. |
| `compute_attention` (FA on) | `ubatch * n_heads * kv_head_dim * 4 * 2` + `ubatch * context * 2` | Accumulator plus the f16 attention mask. The mask survives — flash attention makes this term ~40-60x smaller on a 32-head model, not free. |
| `compute_activations` | `ubatch * n_embd * 32` | ~8 live f32 tensors. **Not** multiplied by `n_layers`: one scratch arena is reused across layers, which is why the buffer does not scale with depth. |
| `compute_input` | `batch * n_embd * 4` | Host→device staging. |
| `compute_graph` | 32 MiB | Tensor metadata, node lists, allocator slack. |

Floored at 64 MiB. **Every constant above is a named prior**, chosen at the high end of what real
builds report, because an under-estimate here is the one that OOMs after the load. Expect this term
to over-state a real run, sometimes by tens of percent. The benchmark stage measures the real peak
and should be trusted over it whenever it exists.

### 4. Runtime overhead — what a process pays before a single weight lands

Charged to **VRAM**, and it is not bookkeeping: on an 8 GB card the CUDA context is 4% of the device
gone before the model is touched.

| Backend | Cost | Why |
|---|---|---|
| CUDA / cuBLAS | 300 MiB | Primary context, cuBLAS handle, resident kernel images. |
| ROCm / HIP | 400 MiB | hipBLASLt ships fat binaries covering several architectures. |
| SYCL / oneAPI | 300 MiB | Queue plus resident kernel bundles. |
| Vulkan / OpenCL | 192 MiB | Device, pipeline cache, descriptor pools. |
| Metal | 128 MiB | No separate device context, but the shader library and command buffers are real. |
| CPU | 64 MiB | Thread pool, ggml scratch arena, allocator slack. |
| *unrecognised* | 300 MiB | Charged at accelerator level, never CPU level. Guessing low on unknown hardware is the failure this module refuses to have. |

Plus `HOST_PROCESS_BYTES` = 192 MiB charged to RAM in **every** mode: the server binary, the
tokenizer and vocabulary, the HTTP layer, per-slot sampling state. Independent of where the weights
live, which is why it is separate from the table.

### Margins — capacity is shrunk before demand is compared to it

`nvidia-smi` reporting 8192 MiB does not mean a process may allocate 8192 MiB. The driver has taken
some; the compositor takes more; the allocator fragments; the browser you forgot about takes 400 MB
the moment you alt-tab; llama.cpp's own peak is momentarily above its steady state during graph
reservation. So (`feasibility.py`):

```
vram_margin = max(512 MiB, 8%  of total VRAM)   [+ 512 MiB on Windows]
ram_margin  = max(2 GiB,  10% of total RAM)     [+ 1 GiB   on Windows]
disk_margin = 1 GiB

usable_vram = min(vram_available, vram_total) - vram_margin    # available when detected, else total
usable_ram  = min(ram_available,  ram_total)  - ram_margin
usable_disk = free_bytes_on_roomiest_volume   - disk_margin
```

**The margin is never spent.** An estimate that lands 100 MiB under raw VRAM is infeasible, on
purpose, and the test suite asserts it rather than leaving it to good intentions.

**One owner, and only one.** `feasibility.py` computes this for every stage, including
`recommend`: `catalog.usable_memory_bytes` is a thin shape-adapter over it (it adds only the
unified-memory collapse) rather than a second implementation. It used to be a near-copy without the
platform allowances, so on a Windows desktop the recommender ran on 512 MiB more VRAM and ~3 GB more
RAM than the planner — and `fleet recommend` could hand you a model, a context length and a
next-step command that `fleet plan` then refused. `tests/test_fleet_crosscheck.py` asserts the two
agree on both a Windows and a Linux profile.

The Windows allowance is not superstition. Under WDDM the OS — not the application — owns VRAM
residency: the desktop window manager keeps a compositor surface per monitor, the driver reserves
its own paging structures, and any browser or Electron app holds hundreds of MB of GPU memory
continuously. A headless Linux box with the identical card has none of that.

On **unified memory** (Apple Silicon, iGPUs) VRAM and RAM are one physical pool and are checked as
one: a plan that "fits in 12 GB of VRAM and 10 GB of RAM" on a 16 GB M-series Mac fits neither.
`GpuInfo.unified_memory` marks it, and the derivation of the reported VRAM figure travels in
`GpuInfo.notes` so it survives serialization.

### Worked example — Qwen2.5-Coder-7B on an 8 GB laptop

A laptop with an **RTX 4060 Laptop GPU (8 GB VRAM)**, **16 GB DDR5**, Windows, 12 GB RAM free,
7.6 GB VRAM free. Model facts read off the real GGUF: 28 layers, `n_embd` 3584, 28 heads,
**4 KV heads**, head_dim 128, vocab 152,064, Q4_K_M file = 4,683,073,888 bytes.

**Capacity first:**

```
vram margin = max(512 MiB, 8% of 8 GiB = 655.4 MiB) + 512 MiB (Windows) = 1,224,065,679 B = 1.1 GB
usable VRAM = min(7.6 GiB, 8 GiB) - 1.1 GB                             = 6,936,372,183 B = 6.5 GB
ram margin  = max(2 GiB, 10% of 16 GiB = 1.6 GiB) + 1 GiB (Windows)    = 3.0 GB
usable RAM  = 12 GiB - 3 GiB                                           = 9.0 GB
```

**Demand at 32K context, full GPU, flash attention on:**

```
weights   (real file size)                       4,683,073,888  =    4.4 GB
kv        K = 28*32768*4*128*2 B =  939,524,096
          V = 28*32768*4*128*2 B =  939,524,096  ------------------------------
                                                 1,879,048,192  =    1.8 GB
compute   (FA on, ubatch 512)      PRIOR           481,296,384  =  459.0 MB
runtime   (CUDA context)           PRIOR           314,572,800  =  300.0 MB
                                                 ==============================
                                          VRAM   7,357,991,264  =    6.9 GB
```

6.9 GB demanded against 6.5 GB usable → **infeasible, short by 402.1 MB.** So the recovery ladder
takes exactly one step: halve the context.

**Demand at 16K context, everything else identical:**

```
weights                                          4,683,073,888  =    4.4 GB
kv        (K 448.0 MB + V 448.0 MB)                939,524,096  =  896.0 MB
compute   (FA on)                  PRIOR           464,519,168  =  443.0 MB
runtime   (CUDA context)           PRIOR           314,572,800  =  300.0 MB
                                                 ==============================
                                          VRAM   6,401,689,952  =    6.0 GB
                                          RAM      201,326,592  =  192.0 MB  (host process only)
```

`feasible=True — fits in full_gpu with 509.9 MB VRAM, 8.8 GB RAM to spare.` All 28 layers on the
card, 16K window, KV at f16.

**Two things this example is chosen to show:**

1. **GQA is not a rounding error.** At 16K, `n_kv_heads=4` gives 896 MB. Using `n_heads=28` gives
   **6.1 GB** — a 7x inflation that alone would push the total to 11.2 GB and make the planner
   refuse a configuration that fits with half a gigabyte to spare.
2. **Flash attention is the biggest single lever for long context.** At the same 16K the compute
   buffer is 443 MB with FA and **1.3 GB** without it, because `compute_attention` goes from 30 MB
   to 896 MB. That difference is bigger than the entire KV cache.

Two inversions of the same arithmetic are exposed as primitives, each verified against
`estimate()` itself by a bounded loop so they can never disagree with it:

* `max_context_for(model, config, budget)` — largest context whose **KV cache** fits a budget,
  floored to a multiple of 256 (llama.cpp pads the cache to 256; reporting 4000 when the machine
  allocates 4096 would be a lie of precision). Returns **0**, not "unlimited", when not even 512
  tokens fit. It inverts the KV term only — hand it a budget already net of weights, compute,
  runtime and margin.
* `max_gpu_layers_for(model, config, vram_budget)` — most repeating layers that can be offloaded.
  Each layer costs its share of the weights **plus its share of the KV cache**, because llama.cpp
  allocates the cache on the device that hosts the layer. A weights-only inversion over-promises,
  roughly doubling the marginal cost of a layer at long context.

---

## The five execution modes

The mode decides which memory bus every token's worth of weights has to cross, which makes it the
single biggest determinant of speed. `feasibility.classify_mode()` picks the natural one by sizing
the model at a nominal 4096-token window (or the model's native window if smaller) and walking the
list fastest-first, returning the first that fits *usable* capacity.

| Mode | Where the weights live | Chosen when | Honest expectation |
|---|---|---|---|
| `FULL_GPU` | All layers in VRAM | weights + KV + compute buffer + backend context all fit usable VRAM | Bound by VRAM bandwidth (hundreds of GB/s). The one you want. |
| `HYBRID` | Split by layer; **the KV follows its layer** | the GPU can hold the fixed costs plus ≥1 layer **and** the host can hold everything left over | Bound by the harmonic mean of the two legs, so it is dominated by the slow one. A 90/10 split of a 1000 GB/s GPU and a 40 GB/s CPU yields ~285 GB/s, not ~900. |
| `CPU_RAM` | All in system RAM | weights + KV + compute fit usable RAM | Tens of GB/s. A model that "fits" in RAM can still be an order of magnitude slower. |
| `MOE_STREAM` | Shared trunk + routed experts resident, rest paged | mixture-of-experts only, and only when it does *not* fit in RAM outright | The right physics — a token touches `params_active`, not `params_total` — and the **least-validated branch in the estimator**. |
| `EXTREME_SSD` | mmap'd; the OS page cache holds what it can | the floor. Nothing else fits. | Single-digit or sub-1 tok/s, honestly. Gated behind `allow_extreme` (`--make-it-run`) so nobody is handed a 0.4 tok/s endpoint by surprise. |

A MoE that fits in RAM should simply run in RAM, which is why `MOE_STREAM` sits below `CPU_RAM` and
above `EXTREME_SSD`. `classify_mode` always returns *something* — "nothing works" is a judgement for
`check()`, which can say how far short the machine falls, not for mode selection.

Two placement conventions worth stating because they materially change the answer:

* **In `HYBRID`, each layer's KV cache is allocated on the device hosting that layer.** With 20 of
  32 layers offloaded, 20/32 of the cache is in VRAM. That is llama.cpp's current behaviour, not a
  modelling choice. "All KV on the GPU" (what it did before per-layer cache buffers, and what a lot
  of online advice still assumes) over-charges VRAM and would make the planner refuse workable
  splits. "All KV on the host" is what `--no-kv-offload` does, and it is honoured when that flag is
  present in `config.extra`.
* **`-ngl` counts repeating layers.** The non-repeating `token_embd`/`output` pair moves to the GPU
  only at `layers_total + 1` — the "+1" every llama.cpp user has typed. On a large-vocabulary model
  that pair is a gigabyte-class object, so ignoring it misplaces a gigabyte.

---

## ESTIMATED vs MEASURED — the full ledger

This section is the repo's core discipline applied to the fleet. ForgeLoop's thesis is that the
judge is reality; a number that did not come from reality must say so **in the data model**, not in
a comment. Three fields carry that: `QuantProfile.measured`, `PerfPrediction.basis` ∈
{`analytic`, `measured`, `learned`}, and `MemoryEstimate.breakdown["weights_from_file_size"]`.

### Analytic priors — nothing in ForgeLoop measured these

| Quantity | Where | What it actually is |
|---|---|---|
| Bits per weight, **uniform** formats (`f16`, `q8_0`, `q4_0`, …) | `memory.QUANT_BITS_PER_WEIGHT`, `memory.KV_TYPE_BITS` | **Exact block arithmetic**, not a prior. `q8_0` = 34 bytes per 32 values = 8.5 bits. |
| Bits per weight, **mixed recipes** (`q4_K_M`, `iq3_xxs`, …) | same table | A **prior**: the whole-file average the recipe produces on Llama-family models. Shifts with architecture. |
| `quality_prior` for every quantization | `catalog.QUANT_LADDER`, `candidates.QUANT_PRIORS` | A **belief** about retained quality vs fp16. Every entry carries `measured=False`. Q4_K_M's 0.96 is not an evaluation. |
| GPU FP16 TFLOPS table (H100, RTX 4090, M3 Max, …) | `predict.GPU_FP16_TFLOPS` | **Vendor spec-sheet peaks**, dense, no sparsity. Numbers no llama.cpp build has ever reached. Unlisted GPUs get a bandwidth-derived estimate at 150 flop per byte/s. |
| `BANDWIDTH_EFFICIENCY = 0.70` | `predict.py` | The fraction of peak bandwidth a real decode loop achieves. A coarse prior inside the ~0.6–0.8 band commonly observed. **Not a ForgeLoop measurement.** |
| `PREFILL_EFFICIENCY_GPU = 0.30`, `PREFILL_EFFICIENCY_CPU = 0.35`, `PCIE_EFFICIENCY = 0.80` | `predict.py` | Same class of number, same disclaimer. The first thing a learned predictor should replace. |
| `KV_OCCUPANCY_PRIOR = 0.5` | `predict.py` | The quoted decode rate is the rate at a **half-full** window — not the first token's, not the last's. |
| RAM / VRAM / storage bandwidth fallbacks | `predict.RAM_BANDWIDTH_PRIOR_GBPS`, `UNKNOWN_GPU_BANDWIDTH_PRIOR_GBPS`, `STORAGE_BANDWIDTH_PRIOR_GBPS` | Used **only** when nothing was measured. Every use adds a note and cuts confidence. |
| `ISA_FLOPS_PER_CYCLE` per ISA tier | `predict.py` | Spec-sheet peaks (AVX2 = 32 flop/cycle). Never achieved. |
| Compute-buffer constants (32 B/embd element, 32 MiB graph, 64 MiB floor) | `memory.py` | Named priors, calibrated **high** on purpose. |
| Backend context costs (CUDA 300 MiB, ROCm 400 MiB, …) | `memory._BACKEND_OVERHEAD` | Priors from observed deployments. |
| Safety margins (8% / 512 MiB VRAM, 10% / 2 GiB RAM, Windows allowances) | `feasibility.py` | Policy, not physics. Deliberately conservative. |
| Catalog capability scores over 10 axes | `data/fleet/models.json` | **Coarse hand-set priors** encoding relative reputation. No eval was run to produce any of them. Every row's `evidence` string says so, and the loader refuses a row that cannot. |
| Catalog `confidence` per row | same | How well-characterised we believe a row is. Folded in as a **bounded 10% discount** — it breaks ties, it cannot overrule a genuine capability gap. |
| `MIN_RELATIVE_GAIN = 3%` in the autotuner | `autotune.py` | The improvement threshold that keeps the search off run-to-run noise. A prior; it is a knob because the right value is a property of *your* machine. |
| KV bytes/token **power law** (`128 KiB` at 8B, exponent `0.42`) | `recommend.kv_bytes_per_token` | A **prior**, and the weakest one in the package. The catalog carries no `n_layers`/`n_kv_heads`/`head_dim`, so the recommender fits a curve through two published Llama shapes. Honest error bar: a factor of two either way. |
| `KV_PRIOR_SAFETY_FACTOR = 1.5` | `recommend.py` | **Policy, not a fitted coefficient.** The law above is a centre line, so sizing at it leaves half of all architectures under-sized — and under-sizing a KV cache turns "won't fit" into "will fit". 1.5 moves the estimate toward the top of the law's own band. On a 6 GB card it is the difference between promising a 4B model 8K and promising it 4K, and 4K is what `plan` (which reads the real GGUF header) decides on the same machine. |
| `GPU_BANDWIDTH_EFFICIENCY = 0.75`, `DRAM_BANDWIDTH_EFFICIENCY = 0.50` | `recommend.py` | Fraction of *peak* a real decode loop sustains. Priors; the recommender takes `max(measured, peak × efficiency)` because a weak probe can only under-report and a spec figure can only over-report. |
| `UNKNOWN_VRAM_ACHIEVED_GBPS = 200`, `UNKNOWN_DRAM_ACHIEVED_GBPS = 15`, `UNKNOWN_SSD_ACHIEVED_GBPS = 1.0` | `recommend.py` | Used only when a pool reported nothing. Chosen low on purpose: over-stating bandwidth makes an unusable model look usable. Every use adds a caveat and cuts confidence. |
| `COMPUTE_FLOOR_BYTES = 192 MiB` + 4% of weights, `RUNTIME_GPU_BYTES = 600 MiB` | `recommend.py` | The recommender's coarse counterparts to `memory.py`'s named terms — it has no config to size a real graph from. Both sit *above* the estimator's figures, which is the safe direction for a stage whose job is to shortlist. |
| GGUF on-disk overhead tiers (1.18 / 1.07 / 1.035 by parameter count) | `catalog._OVERHEAD_TIERS` | A **prior** for how much bigger a real file is than `params × bits / 8`. Superseded by the real size the moment the hub stage reports one, and the caveat text changes from "~2.0 GB" to the exact figure. |
| `USABILITY_MIDPOINT_TPS = 8`, `SLOW_TPS = 5`, `QUALITY_FLOOR_PRIOR = 0.9` | `recommend.py`, `catalog.py` | Statements of taste about what "usable" means, not measurements. They decide rankings, which is exactly why they are named constants you can argue with. |
| NVIDIA driver → CUDA-major thresholds (12.x: 525.60 / 527.41; 11.x: 450.80 / 452.39), `CUDA12_MIN_COMPUTE = 5.0`, `CUDA_MIN_COMPUTE = 3.5` | `install.CUDA12_MIN_DRIVER`, `CUDA11_MIN_DRIVER` | **Documented fact** from NVIDIA's own compatibility table, not a ForgeLoop estimate — listed here because ForgeLoop did not measure it either. The one *choice* in `cuda_major_for` is that an **unparseable** driver version assumes 12; every driver since Dec 2022 supports it, and being wrong costs one rung of the ladder. The assumption is recorded in `BackendChoice.notes`, never silent. |
| `INSTALL_SPACE_MULTIPLIER = 2.4` | `install.py` | A **prior**: the archive and its expansion coexist on disk, and llama.cpp bundles are mostly already-compressed DLLs so they expand modestly. 2.4× leaves room for the downloader's own 1.15× margin on top of a ~2× expansion. Not a measurement of any particular bundle. Wrong in the safe direction costs nothing; wrong the other way fills a system drive, which is why it is not 1.1. |
| Asset-scoring weights and `MATCH_FLOOR = 60.0` | `install.WEIGHTS` | **Policy.** Chosen so the four naming vintages in `tests/fixtures/releases/` all resolve and so no wrong-platform, wrong-arch, wrong-backend or too-new-ISA asset can clear the floor. Not derived from data; they will need adjusting the next time upstream renames something — which is why every score is printed in the failure message. |
| `MAX_MEMBERS = 4096`, `MAX_TOTAL_BYTES = 8 GiB` | `install.py` | **Policy**, not a fit to any real archive. The largest real bundle is ~40 files under 500 MB; these sit orders of magnitude above it as decompression-bomb guards, and are enforced against bytes *actually written*, never the attacker-controlled header size. |
| `HIP_PREBUILT_PLATFORMS = ("win",)`, `SYCL_PREBUILT_PLATFORMS = ("win",)` | `install.py` | An **observation about upstream CI that will age**. It only affects which backend is *preferred*; `resolve_release` still finds a HIP asset on any platform if one appears, and the ladder covers the case where it has not. |
| `MAX_ASSISTANT_PARAMS = 5B`, `_MAX_ASSISTANT_FILE_BYTES = 3.5 GiB` | `assistant/backends.py` | **Priors** for "small enough to commandeer as a setup wizard", covering the catalogue's `tiny` and `small` tiers. Not derived from any measurement of assistant quality. The byte ceiling is consulted only when a file name yields no parameter count. |
| Local-assistant parameter counts | `assistant/backends.discover_local_assistant_models`, via `inspect.profile_from_name` | A **guess about a marketing string**, labelled as one on the record it returns. The scan does not open the files — the point of the path is to be fast enough to run while deciding whether to say hello. |
| `SEARCH_FIT_QUANT = "Q4_K_M"` and the `rough_fit` verdict | `assistant/tools.py` | Two estimates stacked, both labelled: a parameter count parsed from a name, times a bits-per-weight constant `quant.bytes_for` documents as a **lower bound**. Three coarse buckets and an "unknown", never a margin. Every payload carries `"basis": "estimated-from-name"`. `inspect_model` reads the real listing. `forgeloop fleet search` renders this same payload — the CLI had a private twin, `_guess_fit`, and it had already drifted by the time they were unified. |
| Mistral `FREE_TIER_MODELS` — the `free_tier` and `tool_calls` flags | `providers/mistral.py` | **Priors recorded from Mistral's documentation** at the time of writing, not a verified capability matrix. Mistral retires names, repoints `-latest` aliases and changes tier eligibility on their own schedule; nothing calls `/v1/models` to check. **A menu, not a whitelist** — any model string is accepted and the API is the judge. |
| Mistral `price_in` / `price_out` default `0.0` | same | `LLMResponse.cost_usd` therefore comes back `0.0`, and that zero means **"not priced"**, NOT "this call was free". On the free tier it is also literally free; on a paid account it is wrong until real numbers go in the model config. |
| The three setup-assistant system prompts | `assistant/prompts.py` | **No number here is tuned.** There is no harness measuring "how often does a 3B fabricate a tok/s figure with prompt A versus prompt B", so the full/short/short-native split is informed judgement, not a measured result. What *is* tested is that every phrase in `REQUIRED_RULE_PHRASES` appears in every variant — a real invariant with a real failure mode. A prompt is a request, not a constraint. |
| Conversation bounds — `DEFAULT_MAX_TURNS = 24`, `DEFAULT_MAX_TOOL_CALLS = 12`, `DEFAULT_REPEAT_LIMIT = 3`, `MAX_REPEAT_REFUSALS`/`MAX_MALFORMED_CALLS`/`MAX_UNKNOWN_TOOLS = 3`, `MAX_EMPTY_REPLIES = 2`, `MAX_TEXT_CHARS = 8000`, `MAX_ARGUMENT_ECHO_CHARS = 800` | `assistant/loop.py` | **Policy ceilings on pathology, not budgets anyone should be near** — a complete setup is eight tool-bearing turns. They are module constants rather than magic numbers so a host can read them and print them. Every one produces a plain sentence rather than a hang or an exception. |
| Argument bounds — `MAX_SEARCH_LIMIT = 50`, `MAX_TOP = 10`, `MIN_CONTEXT = 512`, `MAX_CONTEXT = 1,048,576`, `MAX_QUERY_CHARS = 200`, `MAX_REFERENCE_CHARS = 512`, `MAX_PATH_CHARS = 4096` | `assistant/tools.py` | **Policy.** The context bounds are *not* a claim about what will fit — that is the planner's job, and it shrinks the window itself. The list ceilings are about what a conversation can carry, not Hub limits. Integers are refused, never coerced and never clamped. |
| `API_TIMEOUT_S = 20.0`, `_INSTALL_PROGRESS_STEP = 0.10`, `_SETUP_MAX_TURNS = 60`, transcript `MAX_STRING_CHARS = 20,000` / `MAX_VALUE_DEPTH = 12` | `install.py`, `cli.py`, `assistant/transcript.py` | **Policy.** None of these decides a number the user reads; they bound a hang, a log's width and a REPL's length. |
| `DEFAULT_CONNECT_TIMEOUT_S = 10.0` | `gateway/server.py` | **Policy prior.** The upstream is a child process on loopback, where a real connect completes in microseconds or fails immediately with `ECONNREFUSED` — so a connect slower than this is not slow, it is gone. Not a measurement of any machine. |
| `DEFAULT_READ_TIMEOUT_S = 600.0` | `gateway/server.py` | **Policy prior**, and an **inactivity** budget rather than a total-duration one: a generation that streams for ten minutes never trips it, a wedged server trips it after this long. Deliberately generous because a large model doing prefill with CPU offload can be silent for minutes, and killing that request is worse than waiting. |
| `DEFAULT_IDLE_TIMEOUT_S = 90.0` | `gateway/server.py` | **Policy prior.** Editor plugins park keep-alive connections; without a bound, parked connections occupy worker slots forever. |
| `DEFAULT_MAX_WORKERS = 32`, `DEFAULT_OVERFLOW_WAIT_S = 0.25` | `gateway/server.py` | **Policy priors, not measurements.** Sized so an editor plugin's handful of connections, a browser tab and a couple of agent frameworks fit comfortably. At the bound the answer is an immediate 503 with `Retry-After: 1` rather than a queue — a request queued behind a sixty-second generation is indistinguishable from a hang. **A stability bound, not a rate limit**; there is no 429 anywhere in this package. |
| `DEFAULT_MAX_BODY_BYTES = 64 MiB` | `gateway/server.py` | **Policy limit.** Far above any real chat turn or embedding batch, while bounding what one authenticated client can make the gateway allocate at once. Exceeding it is a 413 that names the limit. |
| `RELAY_CHUNK_BYTES = 65,536`, `USAGE_PARSE_LIMIT_BYTES = 1 MiB`, `MAX_SSE_LINE_BYTES = 4 MiB`, `POLL_INTERVAL_S = 0.05` | `gateway/server.py` | **Policy.** A ceiling on a single relay copy (not a batch size — a 3-byte SSE delta is still forwarded as 3 bytes), the largest body worth keeping a copy of purely to parse a `usage` block out of, a guard against an unbounded line assembler, and how often teardown re-checks in-flight requests. None decides a number the user reads. |
| `KEY_ENTROPY_BYTES = 32` (256 bits), `HASH_ALGORITHM = "sha256"` | `keys.py` | **Not a tunable and not a prior** — the standard "as strong as the hash behind it" figure, matching the digest's own 256-bit output. The *choice* recorded here is the absence of a salt and of key-stretching, which is correct for a CSPRNG secret and would be badly wrong for a user-chosen one. `hash_alg` is written into every record rather than assumed, so a future move is a migration and not a guess. |
| `KEY_ID_CHARS = 12` | `keys.py` | **Policy.** 48 bits of public id over a store that will hold tens of keys. It is a hash *of the digest*, not a slice of it — the slice would be safe in practice, but "the public id is a piece of the stored secret material" is a sentence nobody should have to reason about twice. |
| `DEFAULT_REVOKED_RETENTION_S = 30 days`, `MAX_NAME_CHARS = 128`, `MAX_KEY_LIFETIME_DAYS = 36,525` | `keys.py`, `cli.py` | **Priors, not measurements.** 30 days keeps a revoked record visible through a monthly review, which is the only thing a retained record is good for — the key stopped working the instant it was revoked. The name ceiling is "long enough for a real label, short enough that a table stays a table"; the lifetime ceiling is a century, to catch `--expires` given in seconds. |
| `BARE_KEY_RE`'s 32-character floor | `keys.py` | **A deliberate trade.** A real key is 43 characters, so this never misses one, while `fl-my-long-descriptive-branch` in ordinary prose stays untouched. The cost is that a deliberately short key minted by an injected test `rng` is not matched — correct, because a test key is not a secret. |
| `PROBE_TIMEOUT_S = 0.5`, `LAN_PROBE_TARGET = ("192.0.2.1", 9)` | `cli.py` | The first is a **prior** about what "the server is gone" feels like on loopback or a LAN, where a connect completes in microseconds or is refused instantly. The second is **documented fact, not a choice**: RFC 5737 TEST-NET-1 is reserved for documentation and can never be a real host, and the socket is UDP, so `connect()` only records a routing decision locally and **no packet is ever sent**. |
| `KEY_PLACEHOLDER = "PASTE_YOUR_KEY_HERE"`, `NO_AUTH_KEY = "not-needed"` | `cli.py` | **Policy, and the visible half of a rule.** The first is deliberately *not* key-shaped, so a recipe with a hole in it cannot be mistaken for one that merely stopped working. The second exists because the OpenAI SDK refuses to construct a client with an empty `api_key`, so a recipe that omitted it would fail before reaching the server. |
| `COMFORTABLE_FRACTION = 0.70` | `residency.py` | **The single most consequential policy number added in Batch 15**, and it fills a gap we know we cannot measure. One data point exists: mmap thrashed at ~107% of available memory, and an honest allocation succeeded at ~93%. Where between those the knee sits is unknown, and one point cannot say. The boundary is drawn well below the observed failure on the strength of the **cost asymmetry** — a wrong `--no-mmap` costs one slower load (68 s here), a wrong mmap costs ~20x prefill for the life of the server. Not a measured breaking point. Anyone with a second data point should move it and say so in the file. |
| `OS_WORKING_SET_RESERVE_BYTES = 512 MiB`, `WINDOWS_EXTRA_RESERVE_BYTES = 256 MiB` | `residency.py` | **Policy, and deliberately THIN where `feasibility.py`'s margin is fat** — the two answer different questions, and this one is bounded above by a real run. `RESERVE_CALIBRATION_NOTE` records the constraint: ~15 GiB resident succeeded against ~16.3 GiB available, so a reserve past ~1.1 GiB would start calling a configuration impossible that we watched run. Declaring `OVER` is a claim of physical impossibility and is held to a higher bar than "should the planner recommend this". |
| `MMAP_RESIDENT_WARN_FRACTION = 0.85` | `placement.py` | **Policy threshold**, chosen to fire *before* the cliff rather than at it. No number in `placement.py` is derived from it; it only decides whether `MMAP_THRASH_NOTE` is raised and whether `estimate_placement` sets `breakdown["mmap_thrash_risk"]`. |
| The expert/non-expert **byte** split at ladder levels 2 and 3 | `placement.expert_bytes_detailed` | Level 1 (the GGUF tensor table) is **exact block arithmetic** and sets `ExpertSplit.measured = True`. Levels 2 (architecture) and 3 (active/total parameter algebra) convert a **parameter** share into a **byte** share, which assumes expert and non-expert tensors carry the same average bits per weight. Real k-quant recipes assign different types to different tensor names, so the byte share can differ by a few percent either way. Every output names its basis and prints `measured=False` when it estimated. |
| `SCHEME_GAIN = {dynamic: 0.12, imatrix: 0.08, plain: 0.0, unknown: 0.0}` | `quantpref.py` | **Priors, anchored to `quant.py`'s own prior curve and to nothing external.** ForgeLoop has evaluated no (quant, scheme) pair; no perplexity delta is quoted and no benchmark is cited. The imatrix gain is set so that at 2 bpw a calibrated file is worth about a *quarter* of a bit-per-weight on that curve; dynamic is 1.5x it, because a dynamic scheme is imatrix-calibrated *and* allocates per tensor, so it cannot be worse — how much better is genuinely unknown. `plain` and `unknown` are equal at exactly 1.0 on purpose, which makes conservative classification free. `set_measured_adjustment()` is the seam a real evaluation lands on, and the token `MEASURED` appears in an adjustment sentence **iff** a measurement backs it. |
| `BPW_FULL_STRENGTH = 2.0`, `BPW_NEGLIGIBLE = 6.0`, `NEGLIGIBLE_FRACTION = 0.02` (and the derived decay `k ≈ 0.978`) | `quantpref.py` | **One belief, no measurements:** the spread between a careful and a careless quantization is dominant at 2 bits and a rounding error at 6. The decay rate is *derived* from the three constants rather than chosen. `NEGLIGIBLE_MULTIPLIER_EPS = 0.005` governs the **sentence**, never the arithmetic — snapping a number to 1.0 to tidy prose is how estimates start lying. |
| `EQUAL_SIZE_TOLERANCE = 0.05` | `quantpref.py` | **Policy, chosen against the quant ladder itself.** The tightest genuinely-different pair in the registry is Q4_K_S (4.58 bpw) vs Q4_K_M (4.83), 5.5% apart, so 5% is the widest window that still cannot call two different rungs "the same size" and let a scheme preference override half a rung of real precision. |
| Acceptance rates — `same_lineage_same_tune` 0.70 (0.55–0.85), `same_lineage_mixed_tune` 0.50 (0.30–0.70), `cross_lineage` 0.30 (0.10–0.55) | `speculative.ACCEPTANCE_PRIORS` | **The least-grounded numbers in the package, and the ones with the harshest label.** No acceptance rate has been measured by this repository, on this machine or any other. `AcceptancePrior.measured` is `False` on every instance and `__post_init__` **refuses a degenerate band** (`low == high`), because a point estimate would let an unmeasured number come out of `predicted_speedup` as a confident multiplier. The bands are the width of our ignorance, not a confidence interval — there are no samples to be confident about. |
| `ACCEPTANCE_FLOOR = 0.40`, `ACCEPTANCE_BAND_HALF_WIDTH = 0.15`, `MIN_WORTHWHILE_SPEEDUP = 1.15`, `FAST_ENOUGH_TPS = 20.0` | `speculative.py` | **Policy over a prior**, which is a stack of two uncertain things and is treated as such. The floor refuses pairings we have no positive reason to believe in, not fine distinctions between 0.55 and 0.60. The band half-width wraps a caller's bare `acceptance=0.7` into 0.55–0.85 so an assumption cannot be laundered into a number. `FAST_ENOUGH_TPS` sits between the two decode measurements on this box (27 tok/s and 2.08 tok/s) and was derived from **neither**. |
| `N_MAX_CEILING = 8`, `N_MAX_FLOOR = 1`, `N_MIN_DEFAULT = 1`, `P_MIN_DEFAULT = 0.75`, `DRAFT_GPU_LAYERS_ALL = 999` | `speculative.py` | **Untuned.** No draft-length sweep has been run on this machine or any other. `--spec-draft-n-min 1` and `--spec-draft-p-min 0.75` are emitted rather than left to the build's default purely so a launch is **reproducible** — that default has changed before. `DRAFT_GPU_LAYERS_ALL` is a *record* of what the VRAM budget assumed, not a flag: no draft-specific offload flag exists in this build's verified vocabulary, so ForgeLoop cannot force the draft's placement. |
| `DRAFT_VRAM_MARGIN_BYTES = 256 MiB`, `DRAFT_ACTIVE_FRACTION_MAX = 0.60` | `speculative.py` | **A policy margin and a cheap pre-filter, not the decision.** The margin covers the draft's compute buffer and allocator slack, which this module does not model; erring costs a slower draft, erring the other way costs a server that does not start. The fraction only removes candidates that cannot win under *any* residency — the real gate is the byte-and-bandwidth arithmetic. Note the MoE trap it exists for: Qwen3-4B is 4.0B active against Qwen3-30B-A3B's 3.3B, so a "small" dense draft can exceed a large MoE's active count. |
| `CONFIDENCE_PENALTIES["speculative_acceptance_prior"] = 0.50` | `predict.py` | **Harsher than every other entry in that table**, and deliberately: it is the only penalty where an unmeasured assumption is applied **multiplicatively** to the headline number rather than sitting underneath it. A config carrying a `draft_model` that ForgeLoop could not size takes the penalty and the note **without** the speedup. |
| `DECODE_EFFICIENCY_CPU` (set **equal to** `PREFILL_EFFICIENCY_CPU = 0.35`) | `predict.py` | **A prior that was deliberately not fitted.** Batch-1 decode through `--cpu-moe` runs llama.cpp's `mul_mat_id`, which per token gathers `n_expert_used` slices out of a multi-gigabyte tensor and dequantizes every k-quant block it touches; neither the achieved DRAM bandwidth under that gather nor the achieved arithmetic rate has been measured here. A *lower* value would visibly improve the fit against the 2.08 tok/s point — which is exactly why it was not chosen. It is named separately only so a real measurement can replace it without moving the prefill model too. |
| `AGENT_PREFIX_TOKENS_PRIOR = 10,000`, `CHAT_/BATCH_PREFIX_TOKENS_PRIOR = 512` | `promptcache.py` | **Named priors.** No real agent prompt has been tokenized to obtain any of them; they are round order-of-magnitude figures for a workload class, used only to quantify a saving in `explain()` and to size a cache entry. Pass a real count to `cache_config(prefix_tokens=...)` and the output flips to "measured". |
| `CACHE_REUSE_AGENT = 64`, `CACHE_REUSE_CHAT = 256`, `CACHE_REUSE_BATCH = 0`, `AGENT_SLOTS = 2`, `BATCH_MAX_SLOTS = 8`, `KEEP_ALL = -1` | `promptcache.py` | **Policy. No sweep over N has been run on this machine.** The economics behind the agent value are the honest part: a recovered token is worth `1 / prefill_tps` seconds, and at the re-measured 231.6 tok/s that is ~4.3 **milliseconds** per token, so a 64-token chunk is worth about a quarter of a second. (An earlier revision of this row used a 0.38 tok/s prefill figure and valued the same chunk at "nearly three minutes"; that figure did not survive re-measurement — see `docs/BIG_MODELS.md`. The constants are unchanged; the justification is smaller.) `CACHE_REUSE_BATCH = 0` is a correctness choice, not a tuning one — KV shifting re-applies the positional rotation, and reproducibility is what an eval run is *for*. |
| `DISK_RESERVE_BYTES = 10 GiB`, `DISK_BUDGET_FRACTION = 0.25`, `DISK_BUDGET_CAP_BYTES = 16 GiB`, `DISK_BUDGET_FLOOR_BYTES = 256 MiB`, `SLOT_FILE_OVERHEAD_BYTES = 1 MiB` | `promptcache.py` | **Policy, expressed against real byte counts.** The *cost* side is exact (`memory.kv_cache_bytes`); what is chosen is how much of a volume a latency optimisation may claim. Failure modes are asymmetric: too conservative re-runs some prefills, too aggressive stops the machine. The floor exists because a cache too small to hold one entry is not a small cache, it is a directory that thrashes — every save evicting the previous one, and no restore ever hitting. |
| `SLOW_PREFILL_TPS = 5.0` | `promptcache.py` | **Changes a sentence, not a decision.** Named rather than inlined so the wording cannot drift. Two orders of magnitude below a GPU-resident prefill, and below every prefill rate measured on this box, so the word is never used here. It exists for hardware slower than any we have run on. |
| `LEVER_ORDER`, `LEVER_MAX = 8` | `candidates.py` | **Policy, and the order is load-bearing.** Expert offload first (it decides whether a server exists at all), `--no-mmap` immediately after it (any later position leaves a window in which the known-bad combination could be emitted), then the three genuine trades. `LEVER_MAX` is belt-and-braces — the chain cannot exceed `LEVER_ORDER` anyway — and is separate from `MAX_CANDIDATES` because lever candidates are appended **after** the cap, so one can never evict the best plain configuration of a quant. |

### Measured on your machine — real numbers from real clocks

| Quantity | How | Caveat that travels with it |
|---|---|---|
| Total / available VRAM, GPU name, driver, PCIe link | `nvidia-smi`, ROCm, CIM, NVML (`hardware.py`) | Availability is a **snapshot** — a browser tab invalidates it a second later, which is why it is excluded from the machine fingerprint. |
| CPU model, core counts, cache sizes, ISA flags | `/proc/cpuinfo`, `sysctl`, `IsProcessorFeaturePresent` | **Observed only.** An absent flag means "not observed", not "not present", so `isa_tier` is a floor. |
| Total / free RAM and disk, device class | OS calls, `shutil.disk_usage` | `nvme`/`ssd`/`hdd` gates the `EXTREME_SSD` decision; `unknown` is treated as "not viable". |
| RAM streaming bandwidth (`--bench`, `quick=False`) | `bandwidth.measure_ram_bandwidth` | **A FLOOR, and a big one.** One thread issuing ordinary loads cannot saturate a memory controller. Never print it as "this machine's memory bandwidth"; use it for relative comparison and for detecting the catastrophic case. The caveat is copied into `MemoryInfo.notes` so it survives serialization. |
| Disk sequential / 4 KiB read | `bandwidth.measure_disk_read` | The probe file was just written, so on Windows/macOS it is warm in the page cache and the sequential figure is an **upper** bound. Linux calls `posix_fadvise(DONTNEED)` first and is closest to real. QD1, single-threaded. |
| PCIe host↔device | — | **Not measured, ever.** There is no stdlib-only way to time a device copy, and deriving one from link generation and width would be exactly the fabrication this repo exists to refuse. `h2d_gbps`/`d2h_gbps` are always `None`; `p2p_gbps` is filled only from `nvidia-smi nvlink -s`, and that is a *rated* link speed. |
| **decode tok/s, prefill tok/s, TTFT, load time** | `bench.py` against the running server | Preferred source is llama.cpp's own `timings` block (server-side, excludes HTTP/JSON). Falls back to wall-clock timing of a streamed completion, whose decode rate is then a **lower** bound. Default one sample per phase; `BenchmarkResult.samples` records how many. |
| Peak RAM / VRAM of the server process | `bench.py` | Sampled at **phase boundaries**, not continuously — a transient spike between samples is missed, so these are lower bounds. VRAM attribution needs `nvidia-smi`'s per-process query, unavailable on many WDDM systems; when it cannot attribute, the value is `None`, and the machine-wide figure is deliberately **not** substituted. |
| Model load time | `runtimes/llamacpp.py` | spawn → first successful `/health` probe. A real measurement. |
| The `sane` verdict | `bench.py` | Three tiny fixed tasks with exact answers, run after timing. They catch **catastrophic breakage only** — a config that loads, serves garbage at 300 tok/s and would otherwise win the ranking on speed. **They are not a quality evaluation.** A Q3 that answers "17 + 25" can still write worse code than a Q5. |
| **The installed runtime actually runs here** | `install.verify_install`, through `LlamaCppAdapter.detect` | The one measured step in the whole installer — everything before it is a plan. It runs the binary and reads what it says about itself. Caveat: a build that runs but whose banner does not mention the backend we installed produces a **note, not an error** — llama.cpp's banner is best-effort and older builds print nothing useful, so an empty backend list means "we could not tell", never a denial. |
| **Setup progress — the six `Goal` stages** | `assistant/loop.Goal.observe` | Derived **only** from the envelope of a successful tool call; there is no method that marks a stage done by name and no path from assistant text to the object. Caveats: it records evidence and does **not enforce ordering** (a plan can succeed before anyone called `scan_machine`, because the planner detects hardware itself), and every stage is a fact about the **past** — `server_running` means a `start_model` call returned an endpoint, so a server killed by the OS, a reboot or another process is invisible here. A host that needs live truth calls the session's own health probe. |
| **Per-key request counts** — `KeyUsage.requests`, `UsageRecord.requests` / `errors` / `streams` / `stream_chunks` / bytes | `gateway/server.py`, mirrored into `keys.py` | Real counts of real requests. **Advisory, not billing:** they are written *after* the fact by whoever served the request, so a crash between serving and recording loses a count, and the keystore mirror is best-effort (a keystore that cannot write its counters must not turn a successful completion into a 500). The in-process half dies with the process; only the three keystore integers survive a restart. |
| **Per-key token counts** — `prompt_tokens` / `completion_tokens` | same | Measured **only when the upstream volunteers a `usage` block**, which non-streaming llama.cpp responses do and **streaming ones usually do not**. They stay `None` rather than becoming `0`, because "the server did not tell us" and "zero tokens" are different facts and a reader must be able to tell them apart. For a streaming-heavy client they are `None` forever, and `requests`/`stream_chunks` are the honest counters. |
| **Streamed `output_tokens` on `/v1/messages` when the upstream reports no usage** | `gateway/anthropic.OpenAIStreamToAnthropic` | **An APPROXIMATION, labelled as one.** The count falls back to the number of text fragments forwarded and `usage_basis` becomes `"chunk_count"`. One SSE chunk is usually one token and is not guaranteed to be — the same approximation, with the same caveat, that `bench.py` records as *"token count approximated by streamed chunk count"*. |
| **Is the recorded endpoint still alive** | `cli.Deps.reachable`, read by `fleet connect` and `forgeloop doctor` | A real TCP connect, bounded by `PROBE_TIMEOUT_S`. It answers "something is listening on that port", **not** "a model is loaded" — the gateway's own `/health` deliberately does not probe the upstream either. `GET /v1/models` is the authenticated question with a stronger answer. |
| **The mmap penalty** — Qwen3-Coder-30B-A3B-Instruct Q4_K_M (17.28 GiB), `--n-cpu-moe 42`, RTX 2060 6 GB / 31.8 GiB RAM (~16.3 GiB available) / NVMe / llama.cpp b10588 CUDA: **1.68 tok/s decode and 11.2 tok/s prefill with mmap, 2.08 and 231.6 with `--no-mmap`** — 1.24x on decode, 20.7x on prefill | recorded as data in `residency.MEASURED_THRASH` (a PREFILL pair, with the decode pair beside it in `MEASURED_THRASH_DECODE_TPS`), quoted verbatim by `placement.MMAP_THRASH_NOTE` | Real, reproducible, and **one machine, one model, one placement, one sample each**. It demonstrates a *mechanism* — mmap silently degrades a placement whose host-resident share approaches available memory, with no error and no warning — and it does **not** locate the knee. An earlier revision of this row claimed "0.27 vs 2.78 tok/s, a ~10x decode loss"; re-measurement did not support it, and the configuration those numbers were attributed to (`--cpu-moe --no-mmap`) does not load on this machine at all. Read it as a mechanism demonstration, never as a calibration curve. |
| **The companion negative result** — same box, *plain hybrid* `-ngl 12` with `--no-mmap`: **would not start at all** | `residency.MEASURED_OVER_CASE` (prose, because it produced no rate) | This is the observation that forces a **third** state. "If it is tight, pass `--no-mmap`" is wrong: this configuration genuinely needed more RAM than existed and the allocator said so. `TIGHT` and `OVER` want opposite things from the user, and a two-state rule would tell somebody to pass `--no-mmap` to a configuration that can only fail. The plain hybrid *with* mmap ran at 0.59 tok/s. |
| **The end-to-end rates** — Qwen3-4B Q4_K_M fully on GPU at **27 tok/s** decode; four placements of Qwen3-Coder-30B-A3B-Instruct Q4_K_M, best being `--n-cpu-moe 42 --no-mmap` at **2.08 tok/s decode / 231.6 tok/s prefill** | `predict.MEASURED_CALIBRATION_POINTS`, from `llama-server`'s own `timings` block (`predicted_per_second` / `prompt_per_second`, model load excluded and reported separately) | **A record, never an input.** No function in `predict.py` reads that table, no constant was fitted to it, and no prediction is adjusted by it — a handful of points from one machine cannot calibrate anything, and dividing every prediction by their average error would be a fabricated benchmark with extra steps. What it buys is a *testable* statement of the model's error (see below) that `tests/test_fleet_batch15_wiring.py` pins, so "roughly 3x optimistic" cannot rot into prose while the arithmetic drifts. The table now records its METHOD alongside each number, because the one figure that turned out to be fabricated (0.38 tok/s prefill) was almost certainly a prompt divided by a time that included the model load, and nothing written down at the time would have caught that. |
| **Two load FAILURES** — `--cpu-moe --no-mmap` and the plain layer-fraction hybrid with `--no-mmap`, same machine and file | `predict.MEASURED_LOAD_FAILURES`, with llama.cpp's own allocator message | A negative result is a measurement. Both fail identically: llama.cpp asks the host for the routed-expert set as one 17.7 GB contiguous buffer and the allocator refuses it against ~16.3 GiB available. This is why `residency.py` needs a third state, and why the *partial* `--n-cpu-moe N` split is not a refinement of `--cpu-moe` but the only expert placement on this machine that both loads and unmaps. |
| **`refresh_memory` costs 0.48 s where a full `hardware.detect` costs ~4.8 s** | timed on the development machine | Why the launch-time residency recheck is affordable at all. The cheap probe calls `detect(quick=True)` with a runner that executes nothing and NVML off: on Windows the totals come from `GlobalMemoryStatusEx` and on Linux from `/proc/meminfo`, neither of which goes through the runner. **Honest limit:** on macOS the figures come from `sysctl`/`vm_stat`, which the silent runner does not run, so the cheap probe returns zeros — that is **detected, not believed** (a probe reporting no total and no available memory returns `None`, the recheck is skipped, and a line says so). |

### What that means when you read the output

* Anything printed before a benchmark has run says **"estimated, not yet measured"** — including the
  speed line on `plan`, `recommend` and a fresh `serve --no-bench`.
* `--advanced` labels the blocks — `-- memory arithmetic (ESTIMATED) --`,
  `-- predicted performance (ESTIMATED, basis=analytic) --` — and prints the predictor's own
  assumption list, one line per thing it had to assume:

  ```
  -- predicted performance (ESTIMATED, basis=analytic) -------------------
    decode           10.1 tok/s
    prefill          9.2 tok/s
    time to first    111.98 s at a 1024-token prompt
    basis            analytic   confidence 23%
    assumptions:
      - KV cache assumed 50% full (rate quoted for a half-full 8192 token window)
      - system RAM bandwidth 35.0 GB/s (PRIOR for 'ddr4' memory, not measured)
      - VRAM bandwidth 300 GB/s (PRIOR: the GPU did not report one)
      - hybrid split: 57% of layers on the GPU gives an effective 49 GB/s - the HARMONIC
        combination of the two legs, because every token must traverse both
      - bandwidth efficiency prior 0.70 applied (real runtimes land well under peak; NOT
        measured here)
      - model load 1.6 s at 3.00 GB/s (PRIOR), amortized over 32 requests into TTFT
      - basis=analytic: an arithmetic upper bound, systematically optimistic; benchmark to
        replace with a measurement
  ```

* The analytic prediction is **systematically optimistic**: it ignores sampler overhead, kernel
  launch latency and thermal behaviour. Treat it as an upper bound. That is what the `confidence`
  is for — it falls as the inputs leave the region the model was built for, and 23% above is the
  honest verdict on a machine whose memory bandwidth was never measured and whose GPU reported no
  bandwidth figure at all.
* **How optimistic, measured — on the one box we can check.** Against the two real end-to-end
  figures above, on the machine they came from: the **full-GPU decode** path predicts 81.3 tok/s
  where 27 was measured (~3.0x), the **expert-offload decode** path predicts ~15 tok/s where 2.08
  was measured (~7x), and the **expert-offload prefill** path predicts ~27 tok/s where 231.6 was
  measured — **about an order of magnitude out in the PESSIMISTIC direction**, the opposite sign to
  every other error here, because prefill batches the host expert gather across hundreds of tokens
  while the model charges it the per-token decode path's efficiency. That last path is reported at
  the confidence floor with a note naming the 231.6 tok/s measurement and pointing at `fleet bench`;
  nothing should be planned against it in either direction. The decode paths are pinned to
  within one order of magnitude by `tests/test_fleet_batch15_wiring.py` — deliberately loose,
  because the bound exists to catch a **wrong mechanism** (bytes charged to the wrong memory pool, a
  placement priced as if it streamed weights over PCIe, a units error), not to certify accuracy. See
  [BIG_MODELS.md](./BIG_MODELS.md) for what all of this means when the model does not fit.
* `forgeloop fleet optimize` is the command that converts arithmetic into measurement, and
  `forgeloop fleet bench` is the one that re-measures without moving the configuration.

---

## Advanced

### Overriding any knob

The planner is a default, not a decision you cannot revisit.

| Knob | How |
|---|---|
| Which quantization | Append it to the reference: `owner/repo:Q4_K_M`. `parse_reference` recognises the tag; anything unrecognised after `:` is treated as a **revision**, and `@<sha>` always is. |
| Which exact file | Give a local path (`D:/models/x.gguf`) or a Hub file URL (`.../blob/main/…gguf`, `.../resolve/<sha>/…`). An existing path always wins over a repo id of the same spelling. |
| Objective | `--profile balanced\|quality\|speed\|efficient\|make_it_run`. Each is a named weight vector over six normalized terms (quality, decode, prefill, context, stability, efficiency) that sums to 1.0 and is checked at import. `make_it_run` is **lexicographic**, not weighted: its bands (feasibility 0.55 > stability 0.25 > decode 0.13 > quality 0.07) are each larger than the sum of everything below, so feasibility cannot be traded away. |
| Context | `--context N` on `plan` and `serve`. If it does not fit, the recovery ladder shortens it rather than failing. |
| Extreme modes | `--make-it-run` — the only thing in the CLI that sets `allow_extreme`. |
| Port | `--port N` on `serve`. Explicitly **not** a tuning knob: `InferenceConfig.key()` excludes host and port, so moving a server does not invalidate a cached benchmark. |
| Network | `--offline`, or `FORGELOOP_OFFLINE=1` (`HF_HUB_OFFLINE` is honoured too). Repo references then resolve out of the local Hugging Face cache and the fleet's own model directory, and fail with a plain explanation if they are not there. |
| Server binary | `FORGELOOP_LLAMA_SERVER=/path/to/llama-server`. |
| Everything on disk | `FORGELOOP_HOME` relocates all ForgeLoop state; the fleet lives in its `fleet` subdirectory. |
| Your own model rows | Drop a `models.json` at `<fleet cache root>/models.json` — the same root `forgeloop fleet cache --path` prints. It is validated against the same schema and merged over the shipped catalog: same id replaces, new id extends. A malformed overlay fails loudly rather than poisoning the shipped rows. |

**The fleet defines exactly five environment variables, all in the `FORGELOOP_` namespace:**
`FORGELOOP_HOME`, `FORGELOOP_OFFLINE`, `FORGELOOP_LLAMA_SERVER`, `FORGELOOP_TRUST_REMOTE_CODE`,
`FORGELOOP_TELEMETRY`. It defines no others. It *honours* three that belong to somebody else —
`HF_HUB_OFFLINE` and `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` (Hugging Face's, because users of the wider
ecosystem already set them) — and reads the standard platform path variables (`HOME`,
`USERPROFILE`, `LOCALAPPDATA`, `XDG_DATA_HOME`) to work out where things live.

### The cache, and what "stale" means

`forgeloop fleet cache` shows what is on disk; `--path` prints only the root, for scripting. The
root resolves as: `$FORGELOOP_HOME/fleet` → Windows `%LOCALAPPDATA%\forgeloop\fleet` → macOS
`~/Library/Application Support/forgeloop/fleet` → `$XDG_DATA_HOME/forgeloop/fleet` → `~/.forgeloop/fleet`.
Windows deliberately uses `%LOCALAPPDATA%`, not `%APPDATA%` — a 30 GB roaming profile is a support
ticket. Subdirectories: `models/`, `runtime/`, `benchmarks/`, `configs/`, `metadata/`, `logs/`.

There is exactly ONE implementation of that rule, `forgeloop.fleet.cache.cache_root`. The user
**catalog overlay** (`catalog.fleet_home`) and the hardware profiler's free-disk probe
(`hardware.fleet_cache_dir`) are thin aliases for it, so `fleet scan` reports free disk for the
volume the models are actually written to. They each carried a private copy of the simpler
`$FORGELOOP_HOME/fleet` → `~/.forgeloop/fleet` rule, which on Windows resolved to a different
drive than `%LOCALAPPDATA%` — so the planner could greenlight a download against the free space
of a volume it was never going to write to, and a user's `models.json` landed where the loader
did not look.

The fleet **shares the huggingface_hub cache**. `find_in_hf_cache` reads the standard
`models--org--name/snapshots/<sha>/` layout directly — no `huggingface_hub` import, no API call —
and follows the snapshot→blob indirection to confirm the bytes are really there. It returns the
**snapshot** path, not the blob: the blob store names files by hash, and handing a runtime a blob
path breaks extension sniffing and llama.cpp's discovery of sibling shards (`...-00002-of-00003.gguf`
is found by *name* in the same directory). Re-downloading 30 GB that `huggingface-cli` already put
on disk is the most user-hostile thing a tool like this can do.

**`ConfigStore` staleness.** The winning configuration is keyed on
`(machine fingerprint, model, runtime name, runtime version)`. Two lookups:

1. **Exact key hit.** If the GPU driver signature has moved since the entry was written, the copy
   comes back flagged `stale="GPU driver changed since this configuration was measured"`. The config
   still runs; the numbers attached to it were measured against a different driver.
2. **Same machine, same model, same runtime, different version.** Returned flagged
   `stale="runtime version changed b4142 -> b4300"`. Without this fallback a llama.cpp upgrade would
   present as a cold cache and silently discard an autotune you paid minutes for.

Either way you get a usable starting point **and** an explicit reason to re-validate, which is
strictly more useful than a silent hit or a silent miss.

The machine fingerprint hashes only immutable structure — CPU model, physical/logical core counts,
ISA tier, total RAM, the sorted multiset of (GPU name, total VRAM), OS name. It deliberately
excludes available RAM/VRAM, free disk, measured bandwidths, OS version and storage layout, because
a fingerprint that changes when a browser opens turns every run into a cache miss. **Honest limit:**
identical fingerprints do not guarantee identical performance. A RAM upgrade at the same capacity but
different speed, a BIOS power-limit change, or a laptop on battery all produce the same id with
different real throughput. A cached benchmark is a strong prior, not a measurement of *this* run.

The benchmark log is append-only JSONL — it is written after minutes of benchmarking, and one
corrupt line loses one result instead of the file. `BenchStore.similar()` answers "what do machines
like mine get?" over **local data only**, under a strict four-trait rule (GPU name, VRAM class, RAM
class, bandwidth class), requires both `ok` **and** `sane`, and returns `None` below 3 samples. A
median over two runs is not a median.

There is **no network upload code anywhere in `cache.py`** — not disabled, not behind a flag, not
present. `FORGELOOP_TELEMETRY` defaults to off and `redact()` exists so that *if* a user ever
chooses to share a result, the shape of a shareable record is defined and reviewable in one place.
It is an allowlist of numeric fields; it drops `BenchmarkResult.error` (runtime error text echoes
prompts) and any raw model path (which routinely contains the user's name).

### The recovery ladder

Two ladders, for two different moments.

**Before launch — `feasibility.repair()`.** The configuration does not fit on paper. Takes exactly
**one** step, deterministically, down an ordered list:

```
0. flash attention ON, if a quantized V cache demanded it   (a repair, not a degradation — it costs nothing)
1. halve the context, down to 2048                          (reversible, obvious, cheap)
2. K cache -> q8_0                                          (~47% of the K side back, a well-tolerated approximation)
3. V cache -> q8_0 (+ flash attention, which llama.cpp requires for it)
4. halve the context again, down to 512
5. drop 25% of the model's layers off the GPU — ONLY when VRAM is the binding pool
6. switch to EXTREME_SSD                                    ("it runs, technically")
```

Rung 5's condition is the interesting one: moving a layer off the GPU frees VRAM and *adds* those
bytes to the host side, so against a RAM or disk shortfall it strictly makes the situation worse.
The binding pool is recomputed from `memory.estimate()`, never parsed out of the user-facing reason
string — a repair loop that depended on prose would break the first time someone improved it.

What `repair()` deliberately never does: **switch to a worse weight quantization.** That changes
which file is on disk, may require a download, and trades away model quality. It is the caller's
decision, and the caller has the catalog.

**After a launch failure — `recovery.py`.** The runtime already printed something like
`ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4416.00 MiB on device 0 failed: out of
memory`. True, precise, and useless. `classify_failure()` is regex over lowercased log text — no ML,
no drift — onto a closed set of kinds, **in a priority order that is part of the contract** (a real
crash log contains several markers at once, and `VRAM_OOM` is tested before `RAM_OOM` because a CUDA
allocation failure also contains the bare words "out of memory"). Then a fixed per-kind sequence,
ordered *cheapest thing first*:

| Failure | Ladder |
|---|---|
| `VRAM_OOM` | smaller batch → q8_0 KV → halve context → shed layers → shed layers → CPU-only |
| `RAM_OOM` | disable mlock → enable mmap → smaller batch → q8_0 KV → halve context → halve context |
| `TIMEOUT` | halve context → smaller batch → disable mlock, then stop (past that point it is a machine problem) |
| `PORT_IN_USE` | bump port ×3 (if N..N+2 are all taken, something systematic is going on) |
| `UNKNOWN` | one shot at CPU-only, then stop and show the log |
| `UNSUPPORTED_ARCH`, `UNSUPPORTED_QUANT`, `MISSING_FILE`, `CORRUPT_MODEL`, `BINARY_MISSING` | **terminal** — no rung, `terminal_advice()` explains what the human has to do |

Termination is structural, not hopeful: each ladder is a finite list, each step is taken at most
once per kind, every produced config is checked against the set already tried, launch attempts are
capped at 4 by `session.py` and recovery steps at 6 by the ladder itself — **and the VRAM ladder ends
at a configuration that uses no VRAM at all**, so it is bounded by an outcome, not by exhaustion.
The RAM ladder deliberately contains no step that moves layers *onto* the GPU: that would free
system RAM by growing VRAM demand, trading the failure we have for the failure we do not have yet.
Recovery shrinks; the planner is the thing allowed to make a config bigger.

Whatever happened is narrated. `Session.recovery_log` carries lines like *"moved some layers off the
graphics card — noticeably slower, but it fits"*, and the default `serve` view says *"took 3 tries;
ForgeLoop had to adjust the settings (run again with --advanced to see exactly what changed)"*.

### llama.cpp capability detection

llama.cpp adds, renames and re-types flags continuously. `--flash-attn` was a boolean in 2024 and
takes `on|off|auto` in recent builds; `--cache-type-k` did not always exist; `--no-webui`, `--jinja`
and the auto-fit flag are all recent. A provisioner that hardcodes a flag list will one day hand an
unknown option to an older build, which exits with a usage error, and the user is told "ForgeLoop
could not start your model" because of an optimization they never asked for.

So the adapter **reads the binary's own `--help`** and parses it into a `HelpCapabilities` set: the
literal flag spellings this build accepts, and whether each takes a value. `build_argv()` is gated
entirely on that set — **no flag is emitted unless this build's help listed it** — and every flag it
wanted but could not use is recorded in `BuildResult.dropped`, surfacing as *"this build does not
support flash attention; ForgeLoop left it out"* rather than a silently slower server or a crash.

The recognised feature tokens are `flash_attn`, `kv_quant`, `tensor_split`, `split_mode`,
`gpu_offload`, `draft_model` and `moe_offload`. `parse_help`, `parse_version`, `build_argv` and
`classify_failure` are **pure functions over text**, which is why the test suite can run canned help
text from two build vintages and assert that the same `InferenceConfig` produces two different,
each-correct command lines.

Consequences, stated plainly: capability detection is only as good as `--help`. A build whose help
we cannot run (missing CUDA DLL, no execute permission) reports no capabilities, and the fleet then
launches with the conservative baseline flag set — slower, but a command that works. And an empty
`backends` list from the `--version` banner means "we could not tell", **not** "CPU only"; the
planner is required to treat it as unknown rather than as a negative.

### Autotuning

`forgeloop fleet optimize <ref> --budget 120` spends a fixed wall-clock budget turning estimates
into measurements: **seed** (benchmark the top candidates in the ranker's own order, so a budget
that runs out after one evaluation still leaves you with a measured configuration), then
**coordinate descent** over the neighbourhood — offload, threads, batch, one axis at a time — moving
the centre only when a neighbour beats it by more than 3%. Three independent bounds stop it:
wall-clock (checked *before* each evaluation, so the budget is "we will not start something new
after this point", not a broken promise about when the process ends), a max-evaluations count, and a
max-rounds count. Every config is evaluated at most once, deduplicated on `InferenceConfig.key()`.

No randomness anywhere: same plan plus same benchmarker gives the same evaluations in the same order
and the same winner. Coordinate descent finds a **local** optimum — the axes were chosen because
they barely interact (thread count does not change what fits in VRAM; batch size moves prefill, not
decode), which makes single-axis probing a good approximation, but a genuine interaction between,
say, offload and KV cache type is invisible to it.

`forgeloop fleet serve` also runs one short measurement after launch by default (`--no-bench` skips
it) purely so the speed line stops saying "estimated". A failed measurement is not a failed command:
the server is up and usable either way, and the status line goes on saying "estimated", which is
true.

---

## Driving the loop with it

`configs/models.fleet.yaml` is `configs/models.yaml` with `provider: fleet`:

```bash
forgeloop run examples/tasks/python_live_wired.yaml --models configs/models.fleet.yaml

forgeloop loop --repo <path> --checks "pytest -q" --out examples/tasks/generated \
               --models configs/models.fleet.yaml --no-mock
```

```yaml
models:
  local_worker:
    provider: fleet
    model: Qwen/Qwen3-8B-GGUF       # or "Qwen/Qwen3-8B-GGUF:Q4_K_M", or a local .gguf path
    profile: balanced               # balanced | quality | speed | efficient | make_it_run
    context: 16384                  # omit to let ForgeLoop choose
    autostart: true                 # false + base_url = connect to a server you started yourself
    # base_url: http://127.0.0.1:8080/v1
    # timeout: 300                  # local generation is slower than a hosted API; 120 s is too tight
    # served_model: fleet
```

The first time a role resolves to `provider: fleet`, `forgeloop/providers/registry.py` profiles the
machine, resolves the reference, plans, downloads if needed, launches a server, waits until it
actually answers, and returns an `OpenAICompatibleProvider` pointed at it. Everything a role sees is
the same provider class `provider: local` has always used — the fleet supplies the URL, it does not
replace the transport.

**One server, not four.** Sessions are cached process-wide, keyed on `(model, profile, context)` —
exactly the three things that change the *server* and nothing that does not — and torn down by an
`atexit` hook. `build_providers()` de-duplicates by `(provider, model)`, but `resolve_provider()`
(which the router calls per attempt) does not, and neither does a config that gives two roles
separate keys for the same model. Without the cache a four-role task would launch four servers and
the second would fail to allocate on any single card. Corollary: two roles that differ in `model`,
`profile` **or** `context` legitimately get two servers, which is usually a mistake on a single-GPU
box. The shipped `models.fleet.yaml` therefore points `coder`, `planner`, `reviewer` and `debugger`
at identical settings.

**The `/v1` matters.** `openai_base_url` ends in `/v1` because `openai_compatible.py` builds its
endpoint as `{base_url}/chat/completions`; a base without it produces a 404 that looks like a dead
server. `forgeloop fleet serve` prints exactly the right URL.

**No stray credentials.** A local server has no bearer token, so the `fleet` branch passes
`api_key=None` unless you explicitly name an `api_key_env`. Forwarding a stray `OPENAI_API_KEY` to
`127.0.0.1` would be a small credential leak for no benefit.

### And the honest note about roles

**A local worker is not a boss model.** ForgeLoop's role split exists because the roles have
genuinely different difficulty profiles, and a 7B at Q4 on a laptop is not going to close that gap:

* **`planner`** — decomposing an issue into a plan, deciding *what* to change and in what order, is
  the role that most rewards raw reasoning and world knowledge. It is also the cheapest role by
  volume: one or two turns per task. Sending it to Anthropic costs little and buys a lot.
* **`reviewer`** — the role whose failure mode is silent. A weak reviewer approves a patch that
  passes the tests for the wrong reason, and that trajectory then becomes training data. The
  verifier is still the judge, so this is not catastrophic, but it is the second role to promote.
* **`coder`** / **`debugger`** — high-volume, tightly scoped, and *execution-checked immediately
  afterwards*. This is where a local model earns its keep: it can be wrong, because the verifier
  catches it and the repair loop feeds the real tool output back in. Cheap, fast, verified.

The mixed setup is a four-line edit — `configs/models.fleet.yaml` ships it commented out:

```yaml
hosted_planner:
  provider: anthropic
  model: claude-sonnet-4-6
  max_tokens: 4096
```

then point your task's `agents.planner` at `hosted_planner` and leave the rest on the fleet.

One more practical note: set `timeout` generously. A local model on a modest box is genuinely slower
than a hosted API, and the `fleet` branch already defaults it to 300 s for exactly that reason.

---

## Serving it to other software — keys and the front door

Everything above ends at an endpoint ForgeLoop itself can use. `http://127.0.0.1:8080/v1` has **no
authentication at all**, which is survivable exactly as long as nothing else can reach it — and the
moment you want to point an editor plugin, OpenCode, an agent framework or a RAG indexer at that
model, it stops being survivable, because every one of those tools is built to take the two things
this endpoint does not have: a **base URL and an API key**.

Batch 14 supplies both, opt-in, through three commands:

```bash
forgeloop fleet key new --name "opencode on the laptop"   # mint one. Shown once.
forgeloop fleet serve Qwen/Qwen3-4B-GGUF --api-key        # run the model behind it.
forgeloop fleet connect                                   # the setup, from any other terminal.
```

**With none of the new flags passed, nothing about `fleet serve` has changed** — one unauthenticated
llama-server on `127.0.0.1`, no listener, no key, no keystore read. That is asserted on the
arguments handed to `start_session`, not merely on an exit code.

### The keystore — `forgeloop fleet key`

| Command | What it does |
|---|---|
| `fleet key new [--name N] [--expires DAYS]` | Mint a key, print it **once**, store only its hash. |
| `fleet key list` | Every issued key: id, name, created, last used, status. Never a key. |
| `fleet key show <id>` | One key's dates, status and usage counters. Never a key. |
| `fleet key revoke <id>` | Stop it working, effective on the **next request**. |

The one-shot display is not a UI convention — it is the only thing possible. `keys.generate`
returns the plaintext as a *separate return value* beside the record, and `ApiKey` is
`@dataclass(frozen=True, slots=True)`: no `__dict__`, so there is nowhere on the record to put a
secret. `record.plaintext = secret` raises `AttributeError` rather than working and then travelling
into `to_dict`, into `keys.json`, into a `--json` dump and into a traceback. A nullable
`plaintext: Optional[str] = None` field would have been the obvious design, and *a field that is
usually None is a field that is sometimes not* — every leak from it would then have to be prevented
by discipline held by every future edit. "Cannot" is a property of the type; "does not" is a
property of today's code.

What is stored is a hex SHA-256 digest in `<cache>/keys.json`, plus metadata. That is why `list`
and `show` cannot print a key in `--json` either, and the asymmetry with `new --json` (which does
carry the plaintext, because a programmatic mint has nowhere else to hand it over) is **arithmetic,
not policy**: there is no path from a digest back to a key.

Deliberately *not* a password hash. Slow KDFs exist because passwords come from a small guessable
distribution; a key here is 256 bits of `secrets` output (`KEY_ENTROPY_BYTES = 32`, rendered as
`fl-` plus 43 URL-safe characters) and there is no dictionary to make expensive. What a 100 ms KDF
*would* change is the hot path — verification runs on **every request** — turning a 40 ms endpoint
into a self-inflicted denial of service. All of that stops being true the day a *user-chosen*
string can be a key, which is why `generate` is the only way to mint one and never accepts a
caller-supplied secret.

### The front door — `fleet serve --api-key`

`--api-key` alone accepts every key you have issued; repeated with ids it accepts only those.
Passing the key *itself* is refused loudly, because a command line is readable by every other
process on the machine and the shell has already written it to its history. `--no-auth` is the
explicit opt-in for a keyless front door on loopback. `--lan` publishes it on the network and is
covered under [Security posture](#security-posture).

The flag starts a second process-local component, `forgeloop.fleet.gateway.Gateway`, in front of
the runtime:

```
   your editor / agent          ForgeLoop gateway               llama-server
   ───────────────────          ─────────────────               ────────────
   base URL + API key  ──►  127.0.0.1:<ephemeral>  ──►   127.0.0.1:8080  (loopback,
                            verifies every request          locked with --api-key-file)
                            against keys.json
```

`llama-server` already has an `--api-key` flag, so the gateway has to justify itself. It does so on
exactly three grounds, and if these stop being true it should be deleted rather than kept for
symmetry:

1. **Live revocation.** `llama-server` reads its key list **once, at startup**. Revoking a key there
   means restarting the server — unloading and reloading several gigabytes of weights, and dropping
   every other client — because one key leaked into a pasted log. The gateway asks the keystore per
   request, uncached, so a revoked key stops working on the *next* request. That is the difference
   between a credential system a user will actually rotate and one they will not.
2. **The Anthropic dialect.** `POST /v1/messages`, `x-api-key`, a top-level `system` string, and a
   stream of named SSE events. llama.cpp speaks none of it and never will — it is an OpenAI-shaped
   server by design. `gateway/anthropic.py` owns the translation as a pure function over dicts;
   `gateway/server.py` owns the sockets. That split is what makes the streaming state machine
   testable against recorded payloads with nothing running.
3. **Per-key accounting.** llama-server knows how many tokens it produced; it does not know *who*
   asked. The gateway is the only component that sees identity and traffic at once.

The routes are `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (byte passthrough),
`/v1/models` (the upstream's own answer, with the GGUF path reduced to its stem so a picker is
readable and your home directory is not disclosed), `/v1/messages` (translated), and `/health`
(unauthenticated, body-less, and deliberately **not** a probe of the upstream — so a green health
check with a dead model is a reachable state, and `GET /v1/models` is the authenticated probe for
the other question).

### Two locks, and the order they are installed in

When the gateway is on, ForgeLoop also mints a **separate internal key** and writes it `0600` to a
`--api-key-file` under `<cache>/run/` — never `--api-key K` on a command line, which every process
on the machine can read — so llama-server refuses anything that does not carry it. The gateway
presents that key upstream; the *client's* credential is consumed at the gateway and stops there,
so a compromised upstream learns nothing about who is calling. It is a second lock, not the primary
one: llama-server reads the file once at startup, so revocation is immediate at the gateway and
takes effect here only on a restart. If the file cannot be written, or the build has no
`--api-key-file`, that is a **note on the session, not a failure** — trading a working endpoint for
a hardening step would be the wrong direction, and the note says plainly what is missing.

Three orderings in `session.py` make this safe rather than merely working, and each is enforced
with `finally` rather than with hope:

* **The gateway starts LAST**, after the upstream is healthy and after any autotuning — because its
  upstream is fixed at construction and the tuner *relaunches* the server on a possibly different
  port.
* **A gateway that cannot bind stops the upstream** before it raises. A failure that left an orphaned
  llama-server holding several gigabytes of VRAM would cost the user their GPU until they found the
  process, which is far worse than the port conflict that caused it.
* **`Session.stop()` tears the gateway down BEFORE the runtime**, so no thread and no listening
  socket outlives the model it was fronting — and the runtime stops even if the gateway's own
  shutdown misbehaves.

### Connecting other software

`serve` prints copy-pasteable setup for the OpenAI SDK, the Anthropic SDK, `curl` and the
environment-variable form; `fleet connect` reprints it in a second terminal from the note `serve`
leaves at `<cache>/endpoint.json` (host, port, model id, public key ids — **never a key**). The rule
both obey is that *a recipe you must edit is a recipe that fails*: every value is the real one from
the running session, and the one thing ForgeLoop cannot supply — your key, because it holds only a
hash — is a conspicuous `PASTE_YOUR_KEY_HERE` with a sentence explaining why.

**The full connection guide, and the complete list of what the Anthropic translation does NOT
carry, is [docs/LOCAL_API.md](./LOCAL_API.md).** Read the incompatibility section there before
pointing a Claude-based agent at a 4B model: server-side tools, citations, the Files API, prompt
caching and the Batch API have no local counterpart, and a correct wire format does not make a
small model behave like a frontier one.

---

## Security posture

**A model repo is a stranger's files landing on your disk, and some of those formats are literally
"run this code".** The Python pickle formats (`.bin`, `.pt`, `.pth`, `.ckpt`) execute arbitrary
constructor calls on load — that is not a bug in an implementation, it is what the format *is*.
`trust_remote_code=True` does the same thing more politely: it imports the repo's own `modeling_*.py`
into your interpreter.

`security.py` therefore answers one question before anything is loaded: *does this repo contain
anything that runs?*

* **`scan_repo_files()`** runs over a file *listing*, so it works **before** the download as well as
  after it. It flags pickle formats, host executables, scripts, archives, symlinks pointing outside
  the model directory, and anything that would require `trust_remote_code` (an `auto_map` in
  `config.json`, or a `modeling_*.py`).
* **`is_safe_format()`** names the two formats that are pure data: **GGUF** and **safetensors**.
  Both are header + raw tensor bytes, loaded by mmap, with no deserialization of code objects
  anywhere in the path. Everything else is at best unaudited.
* **`trust_remote_code_allowed()` is default-deny.** Two ways to say yes, both explicit: a caller
  that asked the user (`explicit=True`), or `FORGELOOP_TRUST_REMOTE_CODE` set to `1`/`true`/`yes`/
  `on`. Any other value, including an unrecognised one, is no. "Maybe" is not consent. And
  `explicit=False` is a hard no the environment cannot override.
* **`sandbox_env()`** builds the environment handed to a launched runtime from an **allowlist**
  (`PATH`, `SYSTEMROOT`, `HOME`, `TMPDIR`, `CUDA_VISIBLE_DEVICES`, `LD_LIBRARY_PATH`,
  `OMP_NUM_THREADS`, `LANG`, the `GGML_`/`LLAMA_ARG_` prefixes, …), then applies a credential
  denylist *on top of* the result. The allowlist is the mechanism; the denylist exists only to catch
  a careless `extra_keep`, because a denylist must enumerate every secret-bearing variable that will
  ever exist and the interesting one is always the one nobody thought of. `HF_TOKEN` is re-admitted
  only for the *download* step against a gated repo — a launched inference server makes no outbound
  requests and never receives it.
* **Local-only bind.** `llama-server` has no authentication of its own. The adapter binds
  `127.0.0.1` unless you explicitly set another host; binding `0.0.0.0` publishes an unauthenticated
  model endpoint — and through it, the machine's compute — to every host on the network. The fleet
  honours an explicit override (containers, LAN dev boxes are legitimate) but emits a loud note, and
  it never chooses a non-loopback host on your behalf.
* **Authentication is opt-in and lives in front, not inside.** `fleet serve --api-key` starts the
  gateway described in [Serving it to other software](#serving-it-to-other-software--keys-and-the-front-door);
  without it nothing has changed. The keystore holds SHA-256 digests and never a key. Every denial —
  missing header, malformed header, unknown key, revoked key, expired key — returns the **same**
  401 body, because a message distinguishing "no such key" from "that key was revoked" is an oracle
  telling somebody working through a list of leaked strings which one used to be real. Keys are
  never accepted in a query string (they end up in server logs, browser history and proxy logs); the
  401 says so, and the value is never read, compared or logged.
* **The gateway's upstream is fixed at construction and validated to be loopback.** Nothing from a
  request — not a body key, not a header, not a query parameter, not the request target — builds the
  outbound call. The outbound path is a literal the router picks from `UPSTREAM_PATHS`, a
  `frozenset` of four strings, re-checked before a socket is opened. "Could this become an open
  forward proxy?" is therefore a set-membership question rather than a code-review question; an
  absolute-form request line is a 404 before routing, and `CONNECT` is refused by name. A CORS
  wildcard is refused at construction rather than offered as an opt-in.
* **`--lan` is gated four ways, and every gate is a refusal rather than a warning.** It requires
  `--api-key` (there is no flag that overrides this); it binds **one named address** discovered from
  the OS routing table via a UDP socket toward RFC 5737 TEST-NET-1 — no packet is sent — and refuses
  rather than falling back to `0.0.0.0` if it cannot name one; the keystore is re-checked at
  `start()` rather than at construction, so a gateway configured for the LAN and started after its
  last key was revoked will not open the port, and a keystore that will not say how many usable keys
  it holds counts as a refusal; and the exposure notice — who can reach it, what they can do, what
  they need, and that the key and every prompt cross the network in **plain HTTP** — is printed
  before the socket exists. `--yes` skips the question, not the paragraph.
* **Nothing about a request is logged but its shape.** One access line per request: peer address,
  method, path with the query string stripped, status, duration, the key's *public id*, a short
  note. No prompt text, no completion text, no headers, no bodies — enforced by there being no field
  to put them in (`KeyUsage` is three `int`s and `record_usage` raises on a non-integer rather than
  coercing), with `scrub()` as a backstop and not as the mechanism.
* **Downloads are verified before they are published.** sha256 runs on the `.part` file, so a file
  that fails it never appears at the destination path at all. A *short* file (dropped connection) is
  kept and resumed; a *wrong-hash* or over-long file is deleted, because "resuming" a file that is
  already provably wrong is worse than starting over.

### What this is NOT

ForgeLoop draws exactly one line about isolation, and everything above sits on the same side of it
as `LocalSandbox`. From the README: *"LocalSandbox is NOT a security boundary. It runs commands on
the host (no fs/network isolation) … LocalSandbox is not an isolation boundary — DockerSandbox is."*

**`sandbox_env()` is hygiene, not containment.** It reduces what a compromised runtime can trivially
scoop up; it does not stop anything. The launched process still runs as you, on your filesystem,
with your network. It can read `~/.ssh/id_rsa` whether or not `SSH_AUTH_SOCK` was in its
environment — and in fact `sandbox_env()` *keeps* `HOME`, because a runtime that cannot find its
home directory does not start, and `HOME` is where the credentials live. That single unavoidable
concession is the clearest demonstration available that this is defense in depth and nothing more.

The scan has matching limits: it is a **name- and metadata-level check**. It does not open weight
files, does not disassemble pickles, does not scan for known-malicious payloads, and cannot detect a
backdoor trained into the weights themselves — which no file scan can. A repo that passes contains
no file we can *identify* as executable. That is a real and useful guarantee, and it is a much
weaker statement than "safe".

**A process that must not be trusted needs a real boundary: a container, the way `DockerSandbox`
gives the verifier one.** The right response to a DANGEROUS scan verdict is not "sandbox the
environment", it is *do not run this model*.

**The authenticated endpoint sits on the same side of that line.** An API key in front of a local
model is a real access control and it is **not** a public-internet-facing server: there is no TLS,
no rate limiting (the only bound is 32 concurrent connections, past which the answer is an immediate
503 with `Retry-After` rather than a queue — a stability bound, not an abuse control), and no
tenancy (`ApiKey.scopes` exists and nothing enforces it; every valid key reaches every route). The
boundary is that the port is on `127.0.0.1`. Move it off loopback with `--lan` and what protects the
model is one bearer token travelling in plaintext over a network you are asserting you control. The
full statement is in [docs/LOCAL_API.md](./LOCAL_API.md#what-this-is-not).

---

## Limitations, and what is not built yet

Stated as a roadmap, not as a disclaimer paragraph nobody reads.

**Limitations of what ships today**

* **Every speed number before a benchmark is analytic, and analytic is optimistic.** Sampler
  overhead, kernel launch latency, thermal behaviour and prompt processing are all outside the
  model. Treat `basis="analytic"` figures as upper bounds; that is what `confidence` is for.
* **The efficiency constants were not measured by ForgeLoop.** `BANDWIDTH_EFFICIENCY = 0.70` and the
  two prefill efficiencies are documented starting points, not observations of your machine.
* **The compute-buffer term over-states**, sometimes by tens of percent. It is calibrated that way
  on purpose. The cost is some context you could have had; the alternative cost is an OOM after a
  20 GB load.
* **The per-layer weight split assumes uniform layers.** Real GGUFs keep `output.weight` and
  `token_embd.weight` at a wider type than the body. Per-tensor accuracy requires reading the GGUF
  tensor table, which the resolver *can* do — the estimator would then simply take the real number.
* **Catalog capability scores are reputation, not evaluation.** The ordering within a family (bigger
  is stronger, coder fine-tunes code better than their bases) is the part worth trusting; the
  absolute values are placeholders.
* **`MOE_STREAM` is the least-validated branch** in the estimator. The physics is right; it has not
  been measured against a real MoE offload run on this codebase.
* **Measured bandwidth is a floor**, and under the pure-Python backend the read leg comes out slower
  than the copy leg — physically impossible for real memory traffic, and the clearest proof that
  what is measured is the primitive, not the bus.
* **`fleet search`'s fit verdict is a guess about a guess** — a parameter count parsed out of a
  marketing string, at one assumed format. It says so, and carries `"basis": "estimated-from-name"`
  in JSON. `forgeloop fleet model <ref>` reads the actual listing.
* **Downloads are sequential.** Multi-connection sharding would be faster on fat links. A broken
  parallel downloader loses data, and not losing data is the module's entire job.
* **A `Session` does not survive the process.** It holds a live child, and the only honest way to
  hold one is to also be able to stop it. Daemon/attach mode is deliberately out of scope.
* **The authenticated endpoint has no TLS, no rate limiting and no scope enforcement.** It is a
  local-network convenience, not a public-internet-facing server; the full statement is in
  [docs/LOCAL_API.md](./LOCAL_API.md#what-this-is-not).
* **On Windows, the keystore read can collide with the usage-counter write.** Verification re-reads
  `keys.json` on every request (that is what makes revocation immediate) while the gateway mirrors
  usage counters into the same file with `os.replace`. Opening a file mid-replace raises `EACCES` on
  Windows, the keystore fails **closed** — correctly, since an auth store that failed *open* on a
  read error would hand the endpoint to whoever could disturb a file — and the request gets a
  spurious 401. **Measured on Windows 10 at 2 spurious 401s in 60** sequential authenticated
  requests with mirroring on, and **0 in 60** with it off. POSIX `rename` opens no window in which
  a concurrent `open()` fails this way, which is a statement about the OS contract and not a second
  measurement. The workaround today is `Gateway(..., persist_usage=False)`, which costs durable
  per-key counters and nothing else.

**Not built yet — the roadmap**

1. **A learned performance predictor.** `predict.predict_learned()` returns `None` today, on every
   input, and `feature_vector()` already names the features it would consume. Once a machine has a
   few dozen `BenchmarkResult`s keyed on `(fingerprint, config key)`, a small regressor over them
   beats any closed-form model, because it learns *this* machine's efficiency — its thermals, its
   driver, its memory timings — instead of a population prior. It returns `None` rather than a
   fabricated number, and it adds no dependency to hold a place for one.
2. **MoE expert streaming, validated.** `MOE_STREAM` exists and is modelled; what is missing is a
   measurement against a real expert-offload run, and the per-expert residency policy that a
   measurement would justify.
3. **Speculative-decode discovery.** `InferenceConfig.draft_model` exists and the llama.cpp adapter
   detects the `draft_model` capability, but **nothing chooses a draft model**. The catalog already
   tags tiny rows `draft`; what is missing is the pairing rule (same tokenizer, right size ratio) and
   the acceptance-rate measurement that decides whether it pays.
4. **MLX and vLLM adapters.** Both are registered stubs with their blockers written down.
   **MLX** inverts an assumption the fleet currently makes — on unified memory there is no VRAM/RAM
   split to divide layers across, so `gpu_layers` is meaningless and feasibility needs a
   unified-memory branch (`GpuInfo.unified_memory` already exists for it). **vLLM** wants full-GPU
   residency and paged attention across concurrent requests and has no hybrid-offload story, so most
   of the candidate space the planner enumerates is unrepresentable; it also needs safetensors model
   resolution instead of GGUF. `ollama` and `exllama` are stubs for their own documented reasons.
5. **A shared performance database.** `BenchStore.similar()` answers "what do machines like mine
   get?" today over **local records only**. Making that cross-machine is a real feature and a real
   privacy decision, which is why there is deliberately no upload code to switch on — only
   `redact()`, an allowlist defining what a shareable record would look like, reviewable in one
   place before anything ever leaves a machine.
6. **The aggregated-eval pipeline that replaces the catalog's priors.** The successor described in
   `data/fleet/README.md` populates the same schema from execution-grounded evidence: aggregate
   public results that publish their methodology (keeping source, harness version and date on every
   number), then run **ForgeLoop's own harness** — it already generates execution-verified coding
   tasks and scores them by running tests, which is the only measurement that answers the question
   the recommender is actually asking. The schema is frozen now precisely so that nothing about the
   loader, the use-case registry or the recommender changes when the numbers get better; only the
   rows do.

Until then, treat the priors the way this repo treats every number that did not come from reality:
as a starting point that should lose an argument with a measurement instantly.
