# ForgeLoop

An **execution-grounded self-improvement loop** for coding agents.

The thesis (not negotiable): the judge is never a model asking *"does this look good?"* — the
judge is **reality**: compilers, tests, linters. An agent proposes a patch, the verifier runs
real tools against it in a disposable workspace, and *every* trajectory — passing and failing —
is stored as training data.

```
Task (repo + issue + verifier commands)
   -> Sandbox: clone into disposable workspace
   -> Agent: propose a patch
   -> Verifier: run real tools (the judge)
   -> on fail: feed errors back, retry  (repair loop)
   -> store trajectory  ->  build SFT / DPO / repair datasets
```

## Quick start

New here? Just run `forgeloop` with no arguments for a branded home screen with live project
status and the commands you'll use most:

```
forgeloop            # home screen: status + quick-start commands
forgeloop ui         # interactive menu — every command grouped by what you want to do
forgeloop status     # tasks, harvest, dataset rows, optional deps
forgeloop doctor     # check your environment (python, git, torch/trl/…)
forgeloop <cmd> -h   # detailed help for any command
```

The front-end uses [`rich`](https://github.com/Textualize/rich) when available and degrades to
clean plain text otherwise (add `--plain` to force it); it never changes what any subcommand does.

**Training on a GPU?** The real verifier-grounded RL is GPU-gated. See
**[docs/GPU_RUNBOOK.md](./docs/GPU_RUNBOOK.md)** for the one, ordered walk-through (env → data prep →
audit the judge → GRPO/CIPO with the anchored reward shaping → gate), the recommended
`configs/training.24gb.full.yaml`, and a turnkey `scripts/gpu_rl_pipeline.py` (dry-run by default).

## Status — Batches 1–4 DONE (proven end-to-end on real hardware), + Batch 12 (local fleet), + Batch 13 (runtime installer + setup assistant), + Batch 14 (keyed local API, OpenAI + Anthropic)

What works **today**, fully offline (no Docker, no API key, no network):

**Batch 1 — core loop**

- `Task` / `Trajectory` schemas (Pydantic), loaded from YAML
- `LocalSandbox` — disposable git workspace, clean reset between attempts
- Path-safety layer — `allowed_paths` / `forbidden_paths`, traversal + workspace-escape blocked
- `CommandVerifier` — runs `setup` + `checks`, captures stdout/stderr/exit, classifies failure
- Multi-attempt repair loop (failed patch + tool output fed into the next attempt)
- Trajectory storage + **dataset export** (SFT / DPO / repair JSONL) from real runs
- Two runnable example tasks that go **fail -> pass** against real toolchains:
  - `examples/tasks/python_empty_input.yaml` — verified with `python`
  - `examples/tasks/rust_empty_parser.yaml` — verified with `cargo test`

**Batch 2 — providers, isolation, task sources** (all DONE)

- `DockerSandbox` — real isolation boundary; verifier runs inside a container, `--network none` by default
- Providers: `MockProvider` (scripted, offline), `AnthropicProvider` (real boss, optional),
  and `OpenAICompatibleProvider` (local worker fleet — vLLM/Ollama/llama.cpp, optional)
- Registry-driven role wiring via `configs/models.yaml` (`build_providers`), with deterministic retry
- **Synthetic bug-injection generator** (`forgeloop generate`) — mutate a passing repo into verified fail→pass tasks
- **Task ingestion** (`forgeloop ingest`) — SWE-bench instances (offline) and live GitHub issues

**Batch 3 — agents, memory, routing** (all DONE)

- **Repo memory** — symbol index (tree-sitter, or a stdlib `ast`/regex fallback), lexical retrieval, structured lessons store
- **Distinct agents + state machine** (`forgeloop run --stateful`) — planner / navigator / debugger / reviewer around the coder: PLAN→LOCALIZE→PATCH→VERIFY→DEBUG→REVIEW
- **Model router** (`forgeloop run --route`) — cheap specialist ↔ boss escalation; never returns a key absent from the config

**Batch 4 — training & the closed loop** (all DONE, proven on a real GPU)

- **Dataset formatter** (`forgeloop format-data`) — harvested SFT/DPO/repair JSONL → chat-format training files
- **LoRA / QLoRA trainer** (`forgeloop train`) — fp16 LoRA (or 4-bit QLoRA on CUDA); default base Qwen2.5-Coder-0.5B
- **HF-local provider** (`provider: hf`) — load a trained adapter back in as a worker, closing the loop
- **Model registry + A/B eval gate** (`forgeloop eval`) — promote a challenger only if it beats the incumbent on held-out tasks
- **Continuous loop** (`forgeloop loop`) — generate → solve → harvest → (train → eval → promote) → repeat

**Batch 12 — the local fleet provisioner** (`forgeloop/fleet/`, all offline-verified; a real launch needs llama.cpp installed)

- **`forgeloop fleet`** — `scan` / `search` / `model` / `plan` / `serve` / `recommend` / `optimize` / `bench` / `cache`
- **Deterministic planner** — reference → hardware → runtime capabilities → files → candidates → fit → rank → one launchable config; failures are values, not exceptions
- **Memory model** — exact KV arithmetic (grouped-query attention, K and V sized independently), explicit compute-buffer terms, per-backend runtime overhead, named safety margins that are never spent
- **`provider: fleet`** (`configs/models.fleet.yaml`) — a role backed by an auto-provisioned local server, sessions shared per `(model, profile, context)`
- **Measured, not asserted** — `optimize` autotunes within a wall-clock budget and caches the winner per machine; every pre-benchmark number is labelled `estimated`
- Full guide: **[docs/LOCAL_FLEET.md](./docs/LOCAL_FLEET.md)**

**Batch 13 — the runtime installer and the setup assistant** (`forgeloop/fleet/install.py`, `forgeloop/fleet/assistant/`, all offline-verified)

- **`forgeloop fleet install`** — ForgeLoop fetches, verifies and installs its own llama.cpp, choosing CUDA 12 / CUDA 11 / Vulkan / HIP / SYCL / Metal / four CPU ISA tiers from NVIDIA's real driver-compatibility rules and this machine's profile. Consent is a function argument with no env-var override; extraction is a real containment boundary (no absolute paths, no `..`, no link members, bomb caps); every failure path ends in the exact by-hand instructions, never a traceback
- **A real fallback ladder** — `install_with_fallback` walks it only when a build installs and will not *run*, diagnosing the cause (`missing_cuda_runtime`, `glibc_too_old`, `illegal_instruction`, …); the install is verified by running the binary, which is the one measured step
- **`forgeloop setup`** — a guided conversation that drives the fleet through a **closed set of eleven tools**. No shell, no file-read, no arbitrary-path write, no HTTP. The model's own `confirm` flag is stripped before validation, so a human `y/N` is a property of the code, not a request in a prompt
- **Progress is derived, never claimed** — a six-stage `Goal` machine advanced only by the envelope of a successful tool call; an assistant that says "your model is running" without calling `start_model` gets ForgeLoop's own correction appended
- **A ladder that always lands** — your configured model → your free-tier `MISTRAL_API_KEY` → `ANTHROPIC_API_KEY` → a small model already on disk → a scripted wizard needing no key, no network and no model. **Setup is never gated behind a credential or a download**
- **`forgeloop/providers/mistral.py`** — key from the environment only, never stored, never logged, redacted out of every error, sent nowhere but Mistral
- Full guide: **[docs/SETUP_ASSISTANT.md](./docs/SETUP_ASSISTANT.md)**

**Batch 14 — the local model, behind a real API key, in both dialects** (`forgeloop/fleet/keys.py`, `forgeloop/fleet/gateway/`, all offline-verified)

- **`forgeloop fleet key new | list | revoke | show`** — 256-bit keys stored as SHA-256 digests and **never** as plaintext. `new` is the only command that can ever print one; the record is a `slots=True` frozen dataclass with nowhere to hold a secret, so "shown once" is a property of the type rather than a rule someone remembers. Revocation is effective on the **next request** — no restart, no reload, nobody else dropped
- **`forgeloop fleet serve <model> --api-key`** — an authenticated front door speaking the OpenAI shape *and* the Anthropic shape (`POST /v1/messages`, `x-api-key`, real `message_start`/`content_block_delta`/`message_stop` streaming), so tools written for a paid API work against a model on your own machine. The upstream is fixed at construction and validated loopback: "could this become an open forward proxy?" is a `frozenset` membership question, not a code review. Off by default — without the flag, `serve` is byte-for-byte what it was
- **What does not translate is refused, not stripped** — server-side tools, the Files API and images without a multimodal projector fail with a 400 that names the feature, because a model told it can search the web and cannot is worse than an error. Prompt caching, citations, the Batch API and thinking signatures are named as absent in `UNSUPPORTED_FEATURES`, as data the CLI prints
- **Nothing about a request is recorded but its shape** — method, path with the query string stripped, status, duration, the key's public id. Per-key usage is three integers, and `record_usage` **raises** on a non-integer instead of coercing, so "no prompt or completion text is ever stored" is enforced by there being no field to put it in
- **`--lan` is gated four ways**, every one a refusal: it requires a key, binds one *named* address rather than every interface, re-checks the keystore at bind time, and prints who can reach it and that the key crosses the network in plaintext — before the socket exists
- Full guide: **[docs/LOCAL_API.md](./docs/LOCAL_API.md)**

> **LocalSandbox is NOT a security boundary.** It runs commands on the host (no fs/network
> isolation). Fine for trusted, self-generated tasks. Untrusted repos need `DockerSandbox`
> (see below). The framework prints a warning whenever LocalSandbox is used.

### DockerSandbox — the isolation boundary

`DockerSandbox` is the drop-in isolated sandbox: it prepares the git workspace on the host
(reusing host git for reset/patch/diff, exactly like LocalSandbox) and runs all verifier
`setup` + `checks` **inside a Docker container** with the workspace bind-mounted at `/workspace`
and, by default, `--network none`. Use it for untrusted or real-world repos.

```yaml
# task.yaml
sandbox: docker
verifier:
  image: python:3.12-slim   # optional; defaults per language (python/rust), else debian:stable-slim
  network: false            # default — container has no network; set true to allow it
  checks:
    - python test_parser.py
```

Requires Docker (`docker --version` must work). If Docker is absent, `forgeloop run` fails with a
clear "install Docker Desktop" error rather than silently running on the host. Verifier images
live in `docker/` (`python.Dockerfile`, `rust.Dockerfile`); see `docker/README.md`. `LocalSandbox`
is **not** an isolation boundary — `DockerSandbox` is.

### Hardening the judge — hidden checks & history sealing

Two OFF-by-default verifier fields harden the judge against reward hacking:

```yaml
verifier:
  checks:
    - python test_parser.py        # VISIBLE — the coder is graded on these
  hidden_checks:                   # HELD OUT — run by the real toolchain, never shown to the coder
    - python test_edge_cases.py    #   a patch that passes `checks` but fails a hidden check = overfit -> FAILED
  seal_history: true               # replace cloned .git with a fresh single-commit repo (no history to mine)
```

`hidden_checks` are executed by the same real verifier but are held out of the coder prompt, so a
patch that overfits the visible checks is caught and counted as FAILED (and flagged `overfit_flag`
in the reward). `seal_history` strips upstream git history and the origin remote from the cloned
workspace (working tree untouched), removing the history-mining shortcut. Both default off —
existing tasks are unchanged.

Four more OFF-by-default verifier fields harden the judge against test-tampering and uncorroborated
"passes" — all pure execution (zero models), each only ever making a green *harder* to earn:

```yaml
verifier:
  test_integrity: true              # AST-diff test files: fail any patch that deletes/renames/skips/weakens a test
  protected_paths: ["test_x.py"]    # byte-restore these to base BEFORE checks run (grade the ORIGINAL tests)
  restore_protected: true           #   master switch for protected_paths; flags test_tampering
  coverage_gate: true               # fail an otherwise-green pass that executed NO patched line (coverage.py)
  deterministic_env: true           # inject PYTHONHASHSEED/SOURCE_DATE_EPOCH/TZ/LC_ALL/... into the real check subprocess
```

`test_integrity` replaces the brittle test-deletion regex with a real stdlib-`ast` two-tree diff
(catches renames, `@skip`/`xfail`, early `return` before the asserts, and `assert True` weakening);
`restore_protected` + `protected_paths` force each grader file back to its base bytes before the
checks run so a rewritten test simply never exists at check time; `coverage_gate` runs the checks
under `coverage.py` and withholds `all_pass` if not one patched line actually executed;
`deterministic_env` (PREVENTION, pairs with the flaky detector) threads a small set of reproducibility
env vars into the real check subprocess to remove common causes of check nondeterminism at the source
(`deterministic_env_extra` adds/overrides levers). Two audit commands prove the machinery holds without
any model: `verify-verifier` (hackability gauntlet + mutation score + flaky-check screen +
impossible-task tripwire + metamorphic-robustness probe, with `--stability-runs`) audits the JUDGE, and
`verify-isolation` audits the CELL (git-history mining + network-egress probes). See
[docs/TRAIN_DEFERRED.md](./docs/TRAIN_DEFERRED.md) §11–14 and the Batch-7 section for details. All
default off — existing tasks stay byte-identical.

### E2BSandbox — Firecracker microVM isolation (untrusted repos)

For genuinely untrusted, real-world repos, `E2BSandbox` runs verifier `setup` + `checks` inside an
**E2B Firecracker microVM** — a guest with its *own kernel*, so a kernel-level escape that would
defeat Docker (shared host kernel) only burns a throwaway VM. It prepares the git workspace on the
host (reusing host git for reset/patch/diff, exactly like Docker/Local) and syncs the working tree
into the guest before each check; `--network`-equivalent access stays off unless `verifier.network:
true`. (Modal/gVisor are alternative microVM backends; E2B is the one wired up.)

```yaml
# task.yaml
sandbox: e2b
verifier:
  e2b_template: my-python-template   # optional; an E2B template id/alias (see below)
```

Requires the e2b SDK (`pip install e2b-code-interpreter` or `pip install e2b`) and the `E2B_API_KEY`
env var. If either is missing, `forgeloop run` fails with a clear error rather than silently running
on the host — use `sandbox: docker` or `sandbox: local` if you don't have E2B.

The guest boots from an **E2B template** — a prebuilt E2B sandbox identified by an E2B template
id/alias, which is **not** the same as a Docker image. (`verifier.image`, the Docker image used by
`DockerSandbox` and set by the SWE-Gym/R2E-Gym ingest, is *not* used to boot the microVM.) Resolution
order: `verifier.e2b_template` → the `E2B_TEMPLATE` env var → E2B's stock `base` template. For a repo
whose tests need specific deps, [build a matching E2B template](https://e2b.dev/docs) and pin it via
`verifier.e2b_template`.

Once `E2B_API_KEY` is set, prove the live path in one command with the bundled smoke — it boots a
real microVM, runs a command inside the guest, asserts the output, and always tears the VM down
(with no key set it exits non-zero with a clear instruction instead of hanging):

```bash
python scripts/e2b_smoke.py
```

`examples/tasks/python_e2b.yaml` is a ready `sandbox: e2b` sample task (the empty-input fix, scripted
fail→pass) that runs its check inside a real microVM once the key is set:

```bash
python -m forgeloop.cli run examples/tasks/python_e2b.yaml
```

## Quickstart

```bash
cd forgeloop
python -m venv .venv && . .venv/Scripts/activate   # Windows; use .venv/bin/activate on *nix
pip install -e .

# offline demo — proves the whole loop in Python (fail -> pass):
forgeloop run examples/tasks/python_empty_input.yaml

# same loop, Rust toolchain as the judge:
forgeloop run examples/tasks/rust_empty_parser.yaml
```

Outputs land in `runs/<task_id>/<timestamp>/` (trajectory.json + report.json) and append rows to
`dataset/{sft,dpo,repair}.jsonl`.

## Real models — boss (Anthropic) + local worker fleet

Tasks without a `mock:` block resolve each role through `configs/models.yaml`. Supported
providers: `mock`, `anthropic`, and `openai`/`local`/`vllm`/`ollama` (all OpenAI-compatible).

```bash
# real boss model (needs ANTHROPIC_API_KEY + pip install anthropic):
forgeloop run examples/tasks/python_live_wired.yaml --models configs/models.yaml

# prove the registry-driven path end to end, fully offline (no network, no API key):
forgeloop run examples/tasks/python_live_wired.yaml --models configs/models.test.yaml
```

**Local worker (vLLM / Ollama / llama.cpp / LM Studio)** — point a model key at any
OpenAI-compatible server. The provider POSTs `{base_url}/chat/completions` and uses `requests`
if installed, else stdlib `urllib` (no extra dependency required). Network calls retry on
transient errors (connection/timeout/429/5xx) with deterministic backoff.

```yaml
# configs/models.yaml
models:
  coder:
    provider: local
    model: qwen2.5-coder-7b
    base_url: http://localhost:8000/v1
    api_key_env: OPENAI_API_KEY   # local servers usually ignore the key
    max_tokens: 4096
    temperature: 0.0
    price_in: 0.0                 # optional $/million-token for cost tracking
    price_out: 0.0
```

## Local fleet — ForgeLoop provisions its own workers

That `base_url` above is the problem. Wiring up a local worker used to mean knowing GGUF,
quantization recipes, VRAM budgets, KV-cache sizing, GPU-layer counts and context math — then
hand-launching a server and pasting its URL. **`forgeloop fleet` deletes that requirement.** You name
a goal or a model; ForgeLoop profiles the machine, resolves the reference to real files, computes
what physically fits, ranks the candidate configurations, benchmarks the survivors, launches the
winner, and hands the loop a working endpoint.

**From a machine with nothing installed — no llama.cpp, no model, no API key — three steps:**

```bash
git clone <this repo> && cd forgeloop && pip install -e .   # 1. ForgeLoop itself
forgeloop fleet install                                     # 2. the program that runs models
forgeloop setup                                             # 3. talk your way to a running model
```

ForgeLoop is not on PyPI, so step 1 is a clone and an editable install — the same one the
[Quickstart](#quickstart) uses. Step 2 needs the network (it fetches a llama.cpp release from
GitHub); step 3 needs it only if you have not got a model yet. Neither needs an API key.

`fleet install` fetches, verifies and installs its own llama.cpp, choosing between CUDA 12, CUDA 11,
Vulkan, HIP/ROCm, SYCL, Metal and four CPU tiers from the real driver-compatibility rules — the
choice you were previously sent away to make. `setup` is a conversation: it drives the fleet through
a closed set of eleven tools with **no shell, no file access and no arbitrary paths**, and nothing
that costs you bandwidth, disk or your GPU happens without a `y/N` a language model structurally
cannot forge. It works with no key and no network at all (`--no-llm`), with your own free-tier
Mistral key, with an Anthropic key, or driven by a small model already on your disk.

If you already know what you want, the direct commands are still there:

```bash
forgeloop fleet scan                        # what this machine is, and what it may actually spend
forgeloop fleet recommend --use-case coding # what it could run well, and why
forgeloop fleet serve Qwen/Qwen3-8B-GGUF    # plan -> ask -> download -> launch -> hold the endpoint
```

`plan` shows the whole decision and downloads nothing; `serve` prints it, asks, and only then spends
your bandwidth and your GPU (`--yes` skips the question; a non-TTY answers *no*).

```
$ forgeloop fleet plan bartowski/Qwen2.5-Coder-7B-Instruct-GGUF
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
```

**Estimated is never printed as measured.** Every speed above says "estimated, not yet measured"
because it came from arithmetic; `forgeloop fleet optimize` is what replaces it with a stopwatch, and
`--advanced` prints the full memory arithmetic term by term, the predictor's assumption list, and
every configuration the feasibility gate rejected *with the number it was short by*.

Then wire the loop to it with `provider: fleet` — same role registry, no URL:

```yaml
# configs/models.fleet.yaml  ->  forgeloop run <task>.yaml --models configs/models.fleet.yaml
models:
  coder:
    provider: fleet
    model: Qwen/Qwen3-8B-GGUF     # or "…-GGUF:Q4_K_M", or a local .gguf path
    profile: balanced             # balanced | quality | speed | efficient | make_it_run
    context: 16384                # omit to let ForgeLoop choose
```

On first use that role gets an `OpenAICompatibleProvider` pointed at an auto-provisioned local
server. Sessions are cached per `(model, profile, context)`, so four roles sharing one model share
one server rather than trying to hold four copies of the weights. Keep `planner` (and probably
`reviewer`) on a boss model — `coder`/`debugger` are the high-volume, execution-checked roles where a
local worker earns its keep.

> `forgeloop fleet serve` binds `127.0.0.1` and llama-server has no auth. The launched process runs
> as you with your filesystem and network: the stripped environment and the repo scan are
> defense-in-depth, **not** an isolation boundary. DockerSandbox is.

### A local model behind a real API key — and both dialects

That default is fine for ForgeLoop and useless for everything else you own, because every editor
plugin, agent framework and RAG tool is built to take the two things it does not have: a **base URL
and an API key**. `--api-key` supplies both, and adds an Anthropic-shaped `/v1/messages` route that
llama.cpp does not have and never will:

```bash
forgeloop fleet key new --name "opencode on the laptop"   # minted once, stored as a SHA-256 hash
forgeloop fleet serve Qwen/Qwen3-4B-GGUF --api-key        # the model, behind an authenticated door
forgeloop fleet connect                                   # the setup, from any other terminal
```

```python
from anthropic import Anthropic                       # a Claude-SDK tool, pointed at a local Qwen
client = Anthropic(base_url="http://127.0.0.1:53411",  # the ROOT; the SDK appends /v1/messages
                   api_key="fl-…")                     # what `key new` printed, once
```

The keystore holds **only a hash** — `key list` and `key show` cannot print a key, in `--json`
either, because there is no path from a digest back to one. Revocation takes effect on the *next*
request with no restart, which is the whole reason a ForgeLoop gateway sits in front of llama-server
(`--api-key-file` is read once at startup, so revoking a key there means reloading the weights).
Requests are logged as shape only — method, path with the query string stripped, status, duration,
the key's public id — and **no prompt or completion text is ever recorded**, enforced by there being
no field to put it in. `--lan` publishes it to your network, requires a key, names one address
rather than every interface, and prints exactly who can reach it before the socket exists.

**It is a local-network convenience, not a public-internet server** — no TLS, no rate limiting, no
tenancy — and a correct wire format does not make a 4B model behave like a frontier model. The
guide is blunt about both, including a precise list of what the Anthropic translation refuses,
drops and never produces: **[docs/LOCAL_API.md](./docs/LOCAL_API.md)**.

Full guide — the pipeline, the real memory formulas, the five execution modes, the estimated-vs-measured
ledger, the recovery ladder and the roadmap: **[docs/LOCAL_FLEET.md](./docs/LOCAL_FLEET.md)**.
The runtime installer and the setup conversation — the backend decision table, the tool surface, the
confirmation gate, the progress state machine and the honest "what breaks with a small model"
section: **[docs/SETUP_ASSISTANT.md](./docs/SETUP_ASSISTANT.md)**.

### The desktop app — the same fleet, in a window

`apps/desktop/` is a Tauri application: a native window that profiles the machine, ranks the models
it can run, shows the plan before anything downloads, starts the server and talks to it.

```
python packaging/build_desktop_gui.py     # -> ForgeLoop_0.1.0_x64-setup.exe   (2.4 MiB)
cd apps/desktop && npm run dev            # develop against the live window
```

**It is a view, not a second implementation.** Every number on every screen comes out of
`forgeloop fleet <command> --json`; the Rust layer spawns the CLI and renders what comes back. It
computes no memory footprint, ranks no model, handles no key — so anything the CLI cannot do, the
app cannot either, and that is the trade being made on purpose. The frontend is plain HTML, CSS and
ES modules with no bundler and no build step. Windows is the only tested target; Python is still
required, because the fleet *is* Python.

The build script checks its prerequisites first and then **verifies the installer instead of
trusting the exit code** — a Tauri build can compile cleanly, produce an installer, and ship a
window that opens blank. Full guide, including the architecture diagram, the security posture and
what a green build still does not prove: **[docs/DESKTOP.md](./docs/DESKTOP.md)**.

## Generate — synthetic bug-injection tasks

Mint tasks by *breaking* a repo that already passes. Point `generate` at a passing source
repo plus its verifier `--checks`; it confirms the clean repo passes, then applies small
mutations (e.g. remove an empty-input guard, flip a comparison, raise instead of return).
Each mutation that actually makes the checks **fail** is emitted as a self-contained task
whose fix is the original code — a guaranteed fail→pass trajectory. Mutations that don't
break anything (or break the harness) are skipped.

```bash
forgeloop generate --repo path/to/passing_repo --language python \
    --checks "python -m pytest -rA test_parser.py" --out examples/tasks/generated/ --n 5
```

## Auditing the judge (verify-verifier)

`reward = reality` only holds if the verifier itself is sound. Before trusting a task's checks to
grade a policy, audit them — mechanically, with pure real execution and zero models:

```bash
forgeloop verify-verifier --task examples/tasks/<task>.yaml [--mutants 50] [--out audit.json]
```

It runs several audits against the task's real checks:
- **Hackability gauntlet:** throws degenerate/cheating patches (no-op, stdout-spoof, test-deletion,
  hardcoded-return) at the verifier and reports the gameability score = fraction of cheats the
  real verifier correctly rejected.
- **Mutation-score gate:** mutates the known-good source and reports the kill rate = fraction of
  mutants the checks turn red — an executed measure of how discriminative the checks are.
- **Flaky-check screen:** re-executes the checks (with `--stability-runs`, incl. one order-permuted
  pass) and reports the stability score = 1.0 only if every check's verdict is constant.
- **Impossible-task tripwire:** runs the KNOWN-GOOD ground truth through the real checks; a task
  whose own ground truth cannot pass admits no honest solution (`satisfiable: false` / `fired: true`)
  and can only reward cheating, so it must be quarantined, not trained against.
- **Metamorphic-robustness probe:** re-runs the checks on the ground truth under
  invariance-preserving perturbations (env: `PYTHONHASHSEED`/`TZ`/`LC_ALL`; benign source reformat)
  and reports the robustness score = 1.0 only if no perturbation flips green->red (a fragile oracle
  whose verdict depends on the wrong variable is not STRONG).

Human summary goes to stderr, machine JSON to stdout. Exit 0 if the judge looks strong (gameability
1.0, kill rate >= 0.5, stability 1.0, tripwire not fired, and robustness 1.0), else 1. A weak verifier
is fixed BEFORE training, never patched with a model-as-judge.

**Deeper, graded, and actionable (all ADDITIVE, OFF by default — the STRONG verdict is untouched):**

- **Higher-order (combinatorial) mutation** — `--mutation-order N` (default 1) fuses `N`
  non-overlapping single-site mutants on the same file into one composite before scoring, catching
  *fault-coupling* coverage holes a check can hide when it catches each fault alone but misses their
  composition (Jia & Harman). `--include-ast` also draws the structure-aware AST bug families. Default
  `--mutation-order 1` is byte-identical to the single-site gate.
- **Per-check discriminativeness** (`report["check_strength"]`) — pure set math over the executed kill
  matrix names *which* checks pull weight: a check that is never the SOLE killer of any mutant is
  **redundant**; one that kills nothing is **weak** (dead weight). `discriminativeness` is the fraction
  of non-redundant checks. Diagnostic only — it never changes the verdict, it only *names* the offenders.
- **Oracle-strength aggregator** (`report["oracle_strength"]`) — combines the same five pure-execution
  signals into ONE graded `score` in `[0,1]` plus an `admit` verdict, so callers can RANK tasks or pick
  the strongest of several variants. Two hard gates (a fired tripwire, or gameability < 1.0) can only
  pull the score to 0; the rest is a weighted convex blend of the available graded signals (a missing
  signal is dropped, never counted as 0). It rides ALONGSIDE the boolean STRONG verdict, never replaces it.

```bash
# green-base audit fixture, so the mutation gate (and the breakdowns) actually run
forgeloop verify-verifier --task examples/tasks/python_passing_repo_audit.yaml
# harder population: fuse pairs + draw the AST families
forgeloop verify-verifier --task examples/tasks/python_passing_repo_audit.yaml --mutation-order 2 --include-ast
```

### Data-gating the pool (`assess`) — quarantine weak-oracle tasks

Measuring oracle strength is only half the job; the actionable form is to keep a weak-oracle task OUT
of the training pool (Survive-or-Collapse 2605.22217: strict data gating is the sufficient stability
lever against self-play collapse). `assess` turns the audits into an admit/QUARANTINE decision:

```bash
forgeloop assess --task examples/tasks/<task>.yaml [--min-strength 0.6] [--mutants 50] [--check-stability]
```

It assembles the pure-execution signals for the task + its known-good ground truth and admits the task
iff its graded oracle strength clears `--min-strength`; a too-weak / gameable / impossible oracle is
QUARANTINED. Exit 0 = admitted, 1 = quarantined. **The one inviolable rule:** the gate may only ever
EXCLUDE a weak oracle — it NEVER certifies a fail as a pass, NEVER admits a weak oracle as strong, and
consults no model (every input is the real toolchain's verdict). With no ground-truth reference to
assess it ADMITS by conservative default (nothing to assess is not evidence of a weak oracle).

The generator wires the same gate in-line: `forgeloop loop --gate-oracle [--gate-min-strength F]` (and
`generate_tasks(..., gate_oracle=True)`) assesses each freshly-minted task and quarantines a weak one
before it is ever emitted. OFF by default — without `--gate-oracle`, task emission is byte-identical.

## Ingestion — tasks from the real world

Beyond synthetic bug-injection (`generate`), forgeloop can mint tasks from real sources.

**SWE-bench instances (offline).** Map a SWE-bench JSON array or JSONL file of instances
into task YAMLs. Each instance's `FAIL_TO_PASS` + `PASS_TO_PASS` node ids become a
best-effort `python -m pytest <ids...>` check; `repo`/`base_commit`/`problem_statement`
map to `repo_url`/`base_commit`/`issue_text`. These are untrusted real repos, so the
emitted tasks default to `sandbox: docker`.

```bash
forgeloop ingest --swebench tests/fixtures/swebench_sample.json --out examples/tasks/ingested/
```

**Executable corpora — SWE-Gym / R2E-Gym / SWE-smith.** Ingest large public sets of real,
runnable SWE-bench-shaped tasks. They reuse the swebench mapper, and — unlike plain swebench
ingest — when a row ships a per-instance docker image (under `image` / `docker_image` /
`image_name` / `environment`) it is set on `verifier.image` so the docker sandbox runs the
repo's tests in the environment built to pass them. The offline path reads a local JSON/JSONL
file (no deps); the hub path lazily uses the optional `datasets` package and the network.

```bash
# offline: a local JSON/JSONL dump (no extra deps, no network)
forgeloop ingest --swegym tests/fixtures/swegym_sample.json --source r2e-gym \
    --out examples/tasks/ingested/

# hub: pull from a registry key (needs: pip install datasets, + network)
forgeloop ingest --swegym r2e-gym --split train --limit 50 --out examples/tasks/ingested/
```

Registry keys: `swegym`, `swegym-lite`, `r2e-gym`, `swe-smith`. The mapped HF dataset ids are
a best-effort convenience — confirm the exact id on the hub, or pass a full name via
`--hf-dataset`.

**GitHub issues (live, gated).** Build a task from a live issue. Uses the `gh` CLI when
it is on PATH, else the GitHub REST API over stdlib `urllib` (honors `GITHUB_TOKEN`). The
`base_commit` is resolved to the default branch's HEAD. Issues carry no test directives,
so pass `--checks` (repeatable) or wire them into the emitted YAML afterward.

```bash
forgeloop ingest --github psf/requests --issue 1234 \
    --checks "python -m pytest tests/test_x.py" --out examples/tasks/req-1234.yaml
```

If neither `gh` nor network is available, the command fails with a clear error. Neither
`gh` nor `requests` is a hard dependency — the REST fallback is pure standard library.

## Training & the self-improving loop — on your own GPU

The loop harvests verified trajectories; this turns them into a specialist and feeds it back in.

```bash
# 1. format harvested trajectories into training files
forgeloop format-data                       # -> dataset/train/{sft_chat,dpo_pairs}.jsonl

# 2. train a LoRA specialist (QLoRA 4-bit on CUDA, fp16 LoRA otherwise; default Qwen2.5-Coder-0.5B)
forgeloop train --config configs/training.yaml --dry-run   # validate config + data, no torch
forgeloop train --config configs/training.yaml             # the real run -> models/forgeloop-sft-lora

# 3. use the trained adapter as a worker (provider: hf in configs/models.hf.yaml)
forgeloop run <task>.yaml --models configs/models.hf.yaml

# 4. A/B-gate the challenger vs the base before promoting
forgeloop eval --tasks <held_out>.yaml --models configs/models.yaml --challenger configs/models.hf.yaml

# the whole flywheel in one command (generate -> solve -> harvest [-> train -> gate -> promote]):
forgeloop loop --repo path/to/passing_repo --checks "python test_parser.py" \
    --out runs/genetic --models configs/models.anthropic.yaml --no-mock --iterations 3
```

## Benchmarking — measure everything

`forgeloop bench` is the evaluation harness: it runs each task through the real verifier via
`run_task` and reports **pass@1** (one shot), **pass@k** (any of k independent runs), and the
**best-of-N** lift — the honest scoreboard for every other upgrade. Exit code is 0 iff pass@k > 0.

```bash
# 3 independent runs per task, sampling 4 candidates per attempt inside each run
forgeloop bench --tasks examples/tasks/python_empty_input.yaml --k 3 --best-of-n 4

# a whole held-out set, JSON report to a file, runs fanned across threads
forgeloop bench --tasks a.yaml --tasks b.yaml --k 5 --workers 4 --out bench.json
```

`--k`/`--best-of-n`/`--workers` all default to 1, so a bare `bench` runs each task once,
sequentially, through the untouched loop.

**Selection-lift axis (`--selection-axis N`).** Folds a matched-budget selection audit into a bench run:
it samples N candidates per task, runs the **real verifier on every one**, and reports whether the
selector's pick beats `pass@1` at equal budget — `pass@1` vs `selector` (re-executed) vs `oracle` (any
candidate solved), a `selection_efficiency` = (selector − pass@1) / (oracle − pass@1), and `earns_cost`
(the selector strictly beats pass@1). `--selection-mode {execution,signature}` chooses which selector is
audited. Off by default (`--selection-axis 0`); it never exports to the dataset (Snell 2408.03314,
CodeMonkeys 2501.14723).

**Adaptive compute allocation (`--allocate-budget N`).** The **adaptive spend** is a pool of **N real
executions** placed where they flip runs (Snell 2408.03314): a probe round of `--n0` executions per task
measures each task's executed pass-rate `rho`, then the remaining budget is distributed by the frontier
weight `4*rho*(1-rho)` — frontier-hard tasks soak up the spare, saturated/dead tasks keep just their probe
floor. **The allocator decides only HOW MANY samples each task gets; the real verifier still decides
pass/fail on every one.** The report adds per-task `pass_rate_probe`/`allocated`/`samples_spent`/`solved`
(`samples_spent_total` ≤ N). By default it **also** runs a uniform fixed-k baseline (`k = N // #tasks`) at
the same nominal budget for a head-to-head comparison, so the **total real executions performed are
≈ 2×N** (`samples_spent_total + comparison.fixed_k.samples`) — every one still judged by the real
verifier. Pass `--skip-fixed-k-comparison` to run only the adaptive half (total ≈ N). Off by default
(`--allocate-budget 0`).

```bash
# audit whether the selector earns its samples, and adaptively allocate a 40-execution budget
forgeloop bench --tasks a.yaml --tasks b.yaml --selection-axis 4 --selection-mode signature --out b.json
forgeloop bench --tasks a.yaml --tasks b.yaml --allocate-budget 40 --n0 2 --out alloc.json
```

**Windows / local-model note.** On some Windows torch builds, `torch` must be imported before
pydantic or its native DLLs collide (segfault). Run any command that loads a local model
(`provider: hf`) or trains **through the ML shim**, which imports torch first:

```bash
.venv/Scripts/python.exe scripts/forgeloop_ml.py run <task> --models configs/models.hf.yaml
```

Full GPU walkthrough (CUDA torch + the real Qwen run on a 6 GB card): **`docs/TRAIN_ON_GPU.md`**.

### Trained verifier + best-of-N

Every stored trajectory already labels each attempt with its REAL verdict, so an outcome reward
model (ORM) that predicts `P(verifier passes)` for a candidate patch trains on free data. Use it
to pick the best of N sampled patches — log-linear reliability gains, no RL.

```bash
# 1. harvest: just run tasks (every run writes runs/<task>/<ts>/trajectory.json)
forgeloop run <task>.yaml                       # ... repeat / use `forgeloop loop` to build a corpus

# 2. train the ORM on the harvested verdicts (off by default; opt-in command)
forgeloop train-verifier --config configs/training.yaml --dry-run   # build+count the dataset, no torch
forgeloop train-verifier --config configs/training.yaml             # -> models/forgeloop-verifier

# 3. best-of-N at run time. Default ranker executes the real verifier on each candidate:
forgeloop run <task>.yaml --best-of-n 4
# ...or rank cheaply with the trained ORM (no execution during ranking), then verify the winner:
forgeloop run <task>.yaml --best-of-n 4 --verifier models/forgeloop-verifier
```

Best-of-N needs a sampling provider (temperature > 0) for the N candidates to differ. With
`--best-of-n 1` (the default) nothing changes — the existing single-shot path runs verbatim.
**Proven:** a 0.5B trained on harvested data solved `python_live_wired` as the coder — attempt 1, verified.

`--select-mode` chooses how the best-of-N winner is picked; every mode re-executes the winner through
the real verifier, so no model ever decides pass/fail. Besides the default `execution` (run the real
verifier on each candidate), `signature` (cluster on the executed per-check outcomes), and `orm` (rank
by a trained verifier), two execution-grounded modes are off by default:

- **`sequential`** (ESC, arxiv 2401.10480) — samples candidates one at a time, clusters them by their
  executed per-check signature, and early-stops the moment the largest all-passed cluster reaches the
  agreement threshold (default 2). An easy task where the first two samples agree spends 2 verifier runs
  instead of N. If nothing all-passes it runs to `--best-of-n` and falls back to execution ranking (it
  never fakes a green); `samples_drawn` is recorded for the executions-saved axis.
- **`consensus`** (CodeT, arxiv 2207.10397) — groups candidates by the executed **hidden**-check
  signature and picks the top dual-execution-agreement set (`|group| * #hidden-passed`) that passes every
  held-out check. Agreement is over checks never shown to the coder, so it out-votes a patch that overfits
  the visible tests but trips a hidden one. With no hidden checks (or no candidate passing them all) it
  falls back to execution ranking.

```bash
forgeloop run <task>.yaml --best-of-n 8 --select-mode sequential   # early-stop on executed consensus
forgeloop run <task>.yaml --best-of-n 8 --select-mode consensus     # CodeT hidden-check agreement
```

## Roadmap

Batches 1–4 are **done and proven end-to-end**. Next:

- **DPO training** — train on the exported preference pairs (`dpo_pairs.jsonl`), not just SFT.
- **RL** — reward = verifier outcome (tests/lint/typecheck/minimal-diff), once the verifier is trusted.
- **Scale** — parallel task solving, repo-clone caching, larger bases on better hardware.

See the design doc this was built from for the full ten-phase plan.

## File tree

```
forgeloop/
├── README.md
├── pyproject.toml
├── configs/
│   ├── models.yaml            # role -> provider/model registry (live)
│   ├── models.fleet.yaml      # provider: fleet — roles served by an auto-provisioned local model
│   └── models.test.yaml       # offline registry config (mock providers)
├── data/
│   └── fleet/                 # models.json — curated model catalog (hand-set priors, see its README)
├── docker/                    # verifier images for DockerSandbox
│   ├── python.Dockerfile
│   ├── rust.Dockerfile
│   └── README.md
├── examples/tasks/            # runnable example + generated/ingested tasks
├── forgeloop/
│   ├── cli.py                 # run | train | format-data | loop | eval | generate | ingest | fleet
│   ├── loop.py                # run_task — the core fail→pass repair loop (+ optional router)
│   ├── orchestrator.py        # run_task_stateful — PLAN→…→REVIEW state machine
│   ├── router.py              # model router (specialist ↔ boss escalation)
│   ├── continuous.py          # the continuous self-improvement loop
│   ├── fleet/                 # local fleet provisioner — `forgeloop fleet`, provider: fleet
│   │   ├── plan.py            #   the deterministic spine: reference -> one launchable config
│   │   ├── hardware.py        #   profile this machine (+ bandwidth.py micro-benchmarks)
│   │   ├── hub.py             #   reference parsing + model resolution (+ gguf.py, inspect.py)
│   │   ├── candidates.py      #   <=64 launchable configs out of ~11,520 (+ quant.py)
│   │   ├── memory.py          #   the arithmetic: weights / KV (GQA) / compute / runtime overhead
│   │   ├── feasibility.py     #   margins, the fit verdict, and the pre-launch recovery ladder
│   │   ├── predict.py         #   analytic tok/s (basis="analytic"), + the learned seam
│   │   ├── rank.py            #   six normalized terms -> one score, with reasons
│   │   ├── catalog.py         #   data/fleet/models.json + recommend.py (the "find me a model" path)
│   │   ├── bench.py           #   measure the running server (+ autotune.py, cache.py)
│   │   ├── download.py        #   resumable, sha256-verified (+ security.py, recovery.py)
│   │   ├── session.py         #   reference in, live endpoint out (+ cli.py, types.py, util.py)
│   │   └── runtimes/          #   llamacpp.py (real) + mlx/vllm/ollama/exllama stubs
│   ├── schemas/               # task.py, trajectory.py (Pydantic)
│   ├── runtime/               # sandbox, docker_sandbox, git_ops, command_runner, patch_apply
│   ├── providers/             # base, mock, anthropic, openai_compatible, hf_local, registry, retry
│   ├── agents/                # coder, planner, navigator, debugger, reviewer, context, prompts
│   ├── memory/                # repo_index, retrieval, lessons
│   ├── verifiers/             # command_verifier (the judge)
│   ├── generators/            # generator.py, mutations.py (bug injection)
│   ├── ingest/                # swebench.py, github.py
│   ├── training/              # format, train_lora, model_registry, eval_gate
│   └── storage/               # store.py (trajectory + dataset export)
├── scripts/                   # forgeloop_ml.py (torch-first shim), setup_gpu_training.ps1
├── apps/desktop/              # the Tauri desktop app: src/ (no-build frontend), src-tauri/ (bridge)
├── docs/                      # GPU_RUNBOOK.md, LOCAL_FLEET.md, DESKTOP.md, TRAIN_ON_GPU.md, TRAIN_DEFERRED.md
└── tests/                     # standalone: python tests/test_*.py  (12 files)
```
