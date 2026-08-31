# Big models on a small machine — "my box is too small for this model"

This document is about one specific, common, demoralising situation: you want to run a model that
does not fit, every calculator you can find says no, and the honest answer from most local tooling
is "buy a bigger card". ForgeLoop's answer is narrower and more useful — **sometimes it runs anyway,
and here is exactly when, exactly how fast, and exactly what it costs.**

Everything below is either arithmetic in the repository you can read, or a number measured on one
machine and labelled as such. Where a number is a policy choice, it says so. Where ForgeLoop has
measured nothing, it says that too, which is most of the time.

> The companion document is [LOCAL_FLEET.md](./LOCAL_FLEET.md) — the fleet as a whole, the memory
> model, and [the full estimated-vs-measured ledger](./LOCAL_FLEET.md#estimated-vs-measured--the-full-ledger).
> This one is the "it does not fit" chapter.

---

## The problem, with this machine's real numbers

The development machine this batch was built and measured on:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2060, **6 GB VRAM** |
| RAM | 31.8 GiB total, **~16.3 GiB actually available** |
| Disk | NVMe |
| OS | Windows 10 |
| Runtime | llama.cpp **b10588**, CUDA build |

The model: **Qwen3-Coder-30B-A3B-Instruct, Q4_K_M** — a 30B mixture-of-experts with ~3B active
parameters per token. The file is **17.28 GiB**.

Run the obvious arithmetic. 17.28 GiB of weights against 6 GB of VRAM: no. Against ~16.3 GiB of
available RAM: also no, and that is before the KV cache, the compute buffer and the CUDA context
take their cut. Every fit calculator on the internet returns the same verdict, and ForgeLoop's own
feasibility stage — which holds back `max(2 GiB, 10% of RAM)` plus a Windows allowance and so sees
about 11.9 GiB of usable RAM — would have refused it too.

**And yet it runs.** Not comfortably, but it runs, and the difference between "no" and "runs" is
four flags and one counter-intuitive fact about how Linux and Windows map files.

---

## What was actually measured

This is the heart of the document. Same model, same file, same machine, same llama.cpp build, same
context — only the placement flags differ. Every rate is `llama-server`'s own `timings` block from a
single `/completion` on a warm server: `predicted_per_second` for decode, `prompt_per_second` for
prefill. Model load is **not** in either; it is reported separately.

```
Qwen3-Coder-30B-A3B-Instruct Q4_K_M, 17.28 GiB
RTX 2060 6 GB / 31.8 GiB RAM (~16.3 GiB available) / NVMe / llama.cpp b10588 CUDA
ctx 8192, KV f16, flash-attn on, batch 2048 / ubatch 512, 6 threads
1072-token prompt, 48 tokens generated, one sample per row

                                    decode      prefill     VRAM      load
    plain hybrid -ngl 11/48, mmap    0.489       0.57        ~4.3 GB   -
    --cpu-moe, mmap                  1.17       39.4          2.4 GiB   15 s
    --n-cpu-moe 42, mmap             1.68       11.2          4.6 GiB   47 s
    --n-cpu-moe 42 --no-mmap         2.08      231.6          4.6 GiB  115 s
    --cpu-moe --no-mmap              would not load
    plain hybrid --no-mmap           would not load
```

Four of those rows are counter-intuitive.

* **The coarse flag is not enough on its own.** `--cpu-moe --no-mmap` — the combination almost every
  guide on the internet recommends — **does not load here**. llama.cpp asks the host for the entire
  routed-expert set as ONE 17.7 GB contiguous buffer and the allocator refuses it against 16.3 GiB
  of available RAM. `--n-cpu-moe N` leaves some experts on the device and asks for a smaller buffer,
  which is why the *partial* split is not a refinement but the only expert placement that both loads
  and unmaps.
* **`--no-mmap` alone would not start either.** The plain hybrid split with `--no-mmap` fails the
  same way.
* **The mmap penalty is not where it looks.** On the same placement mmap costs **1.24x on decode**
  and **20.7x on prefill**. It is a real and large effect, and it lives almost entirely in the phase
  that reads many weights at once.
* **Expert offload beats a layer-fraction split by 4.3x on decode and ~400x on prefill.** That is
  the dominance rule `plan._drop_dominated_moe_hybrids` encodes.

**2.08 tok/s runs. It is not comfortable interactive speed.** ForgeLoop's own taste constants put
`SLOW_TPS` at 5 tok/s and the usability midpoint at 8 — both statements of taste rather than
measurements, and 2.08 is below the lower one. A 500-token answer takes four minutes. This is the
`make_it_run` profile's territory — the thing you use when the alternative is not running the model
at all, or when a slow local worker grinding overnight is cheaper than a fast hosted one. It is not
a daily driver, ForgeLoop does not present it as one, and the CLI's own sentence for this placement
says "without this, a model this size would not start on this card at all" rather than promising
speed.

> ### A correction, and what produced it
>
> An earlier revision of this document reported a different table: `--cpu-moe, mmap` at 0.27 tok/s,
> `--cpu-moe --no-mmap` at **2.78 tok/s decode and 0.38 tok/s prefill**, and a "~10x" mmap effect on
> decode. **None of those three survived re-measurement.** The configuration they were attributed to
> does not load on this machine at all; the mmap decode effect is 1.24x, not 10x; and no placement
> of this model prefills anywhere near 0.38 tok/s — the slowest measured here is 11 tok/s and the
> one ForgeLoop plans reaches 232.
>
> The 0.38 figure mattered more than the others, because the entire argument for the prompt-cache
> module was built on it: at 0.38 tok/s a 10,000-token agent prefix costs 7 hours and 18 minutes,
> and that number appeared in this document, in three module docstrings and in a test. At the real
> rate it costs **43 seconds**. A prefill rate of 0.38 tok/s is what you get by dividing a prompt by
> a time that *includes the model load* (115 s here), and that is the most likely origin.
>
> The lesson has been written into the code rather than left in a commit message: a rate is a
> measurement only when its METHOD is recorded beside it.
> `predict.MEASURED_CALIBRATION_POINTS` now names the field of the `timings` block every number came
> from, and `predict.MEASURED_LOAD_FAILURES` records the configurations that were run and did not
> start, because a negative result is a measurement too.

**What is not in this table.** ForgeLoop's own solver picks the largest `N` that fits its VRAM
budget, which on this machine is `--n-cpu-moe 43` (5 of 48 expert layers on the device) rather than
the 42 measured above; the two differ by one expert layer and were not measured separately.
`forgeloop fleet bench` is what settles any of this on your own hardware.

---

## The levers, what each costs, and when ForgeLoop picks it

Five decisions ship in this batch, plus two that were already there. Each is owned by exactly one
module, each defaults to OFF, and each is applied as a **chain on top of the single best plain
candidate** rather than being multiplied into the candidate search — the search already has eight
axes, and five more switches that are off on almost every machine would turn a 64-candidate search
into a 2,048-candidate one to explore an empty space.

The chain order is fixed and is not arbitrary (`candidates.LEVER_ORDER`):

```
expert_offload  ->  no_mmap  ->  no_kv_offload  ->  speculative  ->  prompt_cache
```

Expert offload first, because on a card too small for the model it is the difference between a
server that runs and one that does not start. `--no-mmap` immediately after it, because expert
offload is what puts many gigabytes in host RAM and mmap is what silently loses a factor of ten when
those gigabytes approach the ceiling — any other position leaves a window in which ForgeLoop could
emit the known-bad combination. Then the three genuine trades, each of which leaves the
configuration *without* it in the search so the benchmark can disagree.

### 1. Expert offload — `--cpu-moe` / `--n-cpu-moe N` / `-ot`

**Module:** `forgeloop/fleet/placement.py`

A mixture-of-experts does not distribute its bytes evenly across layers. In Qwen3-30B-A3B the routed
experts are **94.6% of the bytes** and the attention/norm/router/embedding trunk is the remaining
5.4%. On the 17.28 GiB file that is **16.35 GiB of routed experts against 957 MiB of everything
else** — read from the file's own tensor table, not estimated, and verified against an independent
sum of `TensorInfo.n_bytes` over all 579 tensors.

`-ngl` cannot express that. `-ngl 12 of 48` says "put a quarter of the file on the card", which is
4.3 GiB of mostly-expert weights, and leaves the attention tensors of 36 layers in RAM. The useful
question is the other one: *the 957 MiB that is not experts fits on a 6 GB card easily; the
16.35 GiB does not.* Expert offload is the flag that cuts **inside** a layer — attention and norms
on the device, routed experts on the host.

| Flag | What it does | When ForgeLoop picks it |
|---|---|---|
| `--cpu-moe` | **All** routed experts in host RAM | The build has no finer flag, or a partial split does not fit |
| `--n-cpu-moe N` | The experts of the **first N layers** on the CPU, the rest on the GPU | Preferred whenever the build lists it — it spends VRAM `--cpu-moe` would leave empty |
| `-ot <regex>=CPU` | The same placement written as a tensor-name override | The build has `--override-tensor` but not `--n-cpu-moe`, or the placement is not a contiguous prefix |

Exactly one of the three reaches the command line, in that preference order, so a config that
somehow carries two cannot produce contradictory placements
(`runtimes/llamacpp.py`, the expert-placement block emitted immediately after `-ngl`).

On this machine, against the 4.3 GB VRAM budget the feasibility gate actually enforces,
`solve_cpu_moe` produces `--n-cpu-moe 43` — 5 of 48 expert layers on the device, 4.2 GB VRAM,
15.2 GB RAM. The measured comparison is the argument for solving the split rather than taking the
coarse flag:

```
--cpu-moe      ->  0 of 48 expert layers on the device, 2.4 GiB VRAM used, 1.17 tok/s decode
--n-cpu-moe 42 ->  6 of 48 expert layers on the device, 4.6 GiB VRAM used, 2.08 tok/s decode
```

`--cpu-moe` leaves 2.2 GiB of a 6 GiB card unused and runs 1.8x slower — and, on this machine, it
cannot be combined with `--no-mmap` at all, because the single contiguous host buffer it asks for
does not fit.

**The cost.** Every expert layer left in RAM is read by the CPU from host DRAM on every token that
touches it, at roughly an order of magnitude less bandwidth than VRAM, and the arithmetic runs on
the CPU too. Expert offload is a way to run a model you could not otherwise load. It is not a way to
run it quickly.

**The confidence ladder for the split**, best first, because everything downstream is only as good
as it. Rung 1 is what you get today for any model already on disk — `fleet plan` reads the chosen
file's own header (`plan.chosen_header`) and hands it to the solver, and the `--advanced` view
prints `split basis 'tensor_table', measured=True` when it did:

1. **The GGUF tensor table** — every expert tensor's size read from the file's own shape and type
   records. Exact. `ExpertSplit.measured` is `True` and the output says so.
2. **The architecture** — `n_layers x n_expert x 3 x n_embd x expert_ffn_width`, converted from a
   parameter share to a byte share. Requires an expert FFN width from the GGUF metadata.
3. **The active/total parameter algebra** — `routed = (params_total - params_active) * count / (count - used)`.
   No prior, no invented constant, four numbers the profile already has.

Levels 2 and 3 assume the expert and non-expert tensors carry the same average bits per weight. Real
k-quant recipes do not, so the byte share can differ from the parameter share by a few percent. That
is why level 1 is preferred and why every output that used 2 or 3 prints `estimated` and names the
basis.

On this model the difference is worth having. The algebra rung reports 893 MiB of non-expert trunk
and the tensor table reports 957 MiB — 64 MiB, or 7%, understated, all of it in the pool that must
be VRAM-resident. Worse, until this was wired the profile itself came from the repo's *first listed
file*, a **sharded BF16** whose partial tensor table gives `params_total = 24.8B` instead of 30.5B;
the algebra then reported only **754 MB** of trunk, 243 MB low, against a plan that showed 325 MB of
VRAM to spare. `plan.chosen_header` and `placement._header_describes` together close that: the
header of the file that will actually launch is used when it matches the file's size, and a header
from a different quantization or a different shard is refused rather than believed.

**One correction worth naming, because ForgeLoop had it wrong.** An earlier revision of
`predict.py` priced `--cpu-moe` as "the routed experts cross PCIe on every token". That is the wrong
mechanism. `--cpu-moe` places the expert tensors in the CPU *buffer* and ggml runs the ops that read
them on the CPU *backend*: the weights never cross the bus, the host reads them out of its own DRAM.
What crosses PCIe is the activation vector, twice per host-resident expert layer — kilobytes, not
gigabytes. `predict.expert_offload_view` now splits the per-token bytes by tensor class and by where
each class actually lives, and charges each side to the pool that owns it.

### 2. The mmap rule — `--no-mmap`

**Module:** `forgeloop/fleet/residency.py`

This one gets [its own section](#the-mmap-trap). In one line: when the resident set approaches what
the machine can actually allocate, mmap silently costs **1.24x on decode and 20.7x on prefill**, and
ForgeLoop now sorts every configuration into three states and passes `--no-mmap` for two of them.

### 3. KV offload — `--no-kv-offload` / `-nkvo`

**Module:** `forgeloop/fleet/placement.py` (`kv_offload_decision`)

`-nkvo` moves the whole KV cache from VRAM into host RAM. On a 6 GB card that is real money: the
VRAM the cache stops occupying can hold **weights** instead, and under expert offload weights are
counted in expert layers.

**The rule is one sentence: freeing VRAM you then leave empty is a pure loss.** Every byte the cache
gives up is attention traffic that now crosses the host bus on every single token. So ForgeLoop
recommends the flag only when the freed VRAM converts into **at least one more device-resident
expert layer** — and it establishes that by solving the placement *twice*, once as given and once
with `-nkvo` forced, and comparing. There is no estimate of the conversion; the comparison is
exactly as accurate as the placement solver and cannot drift away from it.

**What is not modelled, plainly:** the cost side is qualitative. This repository has not measured the
attention slowdown from a host-resident KV cache on this machine or any other, and it invents no
number for it. There is no tok/s figure attached to this decision and no threshold tuned to a
benchmark that was never run. That is precisely why the configuration *without* the flag stays in
the search — `fleet bench` is what settles whether the trade was good.

### 4. KV quantisation — `-ctk` / `-ctv q8_0`

**Module:** `forgeloop/fleet/candidates.py` (`_kv_points`), pre-dating this batch

Storing the KV cache at 8 bits instead of 16 halves it. On the 30B MoE the cache costs **~96 KiB per
token** at f16, so a 10,000-token window is ~0.9 GiB — enough that the decision moves whole expert
layers.

Two constraints ForgeLoop respects rather than discovering at launch:

* It is emitted **only when the runtime declares `kv_quant`**, probed from the build's own `--help`.
* **The asymmetry is real:** in llama.cpp a quantized *V* cache requires flash attention, a
  quantized *K* cache does not. Without FA, ForgeLoop emits `(q8_0, f16)` — the half of the saving
  that is actually legal — rather than a pair the server would reject.

`q4_0` is offered only under the `make_it_run` profile. The quality cost of a 4-bit cache is a trade
nobody asked for unless they explicitly said "I just want this to run".

### 5. Quantization scheme — imatrix and dynamic quants

**Module:** `forgeloop/fleet/quantpref.py`

At a given file size, not every quant file is equal. Three schemes:

* **plain** — the format's recipe applied uniformly, each block's scale decided from the weights
  alone;
* **imatrix** — an importance matrix built by running a calibration corpus through the model first,
  so the quantizer spends its error budget where activations are most sensitive. Same layout, same
  bytes, different rounding;
* **dynamic** (unsloth's `UD-`, bartowski's `_L`/`_XL` mixes) — varies the format *per tensor*,
  keeping embeddings, attention and the output head wider while compressing the bulk harder.

**Why it matters most exactly here.** At 5–6 bits every scheme is close to the fp16 original and the
difference is a rounding error. At 2–3 bits the quantization error *is* the model's behaviour and how
you allocate it is most of the outcome. Someone fitting a 30B MoE onto a 6 GB card is choosing
between 2- and 3-bit files. So the adjustment is scaled by bit depth: full strength at and below
2 bpw, ~2% of full strength by 6 bpw.

Everything numeric here is a **prior**. `SCHEME_GAIN` is `{dynamic: 0.12, imatrix: 0.08, plain: 0.0,
unknown: 0.0}`, anchored so that at 2 bits an imatrix file is worth about a quarter of a
bit-per-weight on `quant.py`'s own prior curve, and dynamic is 1.5x that. ForgeLoop has evaluated no
pair, quotes no perplexity delta, and cites no benchmark. `set_measured_adjustment()` is the seam a
real evaluation lands on, and the token `MEASURED` appears in an adjustment sentence **if and only
if** a real measurement backs it — a machine-checkable invariant that `tests/test_fleet_quantpref.py`
checks.

Detection returns `unknown` readily and that is the safety story: evidence is positive-only (absence
of a marker is never evidence of a plain file), read in a fixed precedence (filename, then repo file
list, then model card), and contradictory evidence at the winning level resolves to `unknown`, never
to the flattering reading. `plain` and `unknown` get the same multiplier (exactly 1.0), so resolving
an ambiguity conservatively costs a sentence and never a byte.

> **Honest wiring note, and what changed.** As shipped, `quantpref.py` was complete, tested, and
> called by **nothing at all** — no module in `forgeloop/` imported it. It now has exactly one
> production call path, and it is a narrow one on purpose: `plan._quant_scheme_line` prints the
> detected recipe of the chosen file, with its evidence, in `fleet plan --advanced`.
>
> **The multiplier is still not applied to ranking, and that is deliberate rather than pending.**
> Detection repeats a fact about a filename and a repo listing; `SCHEME_GAIN` is a prior nobody has
> evaluated a single quantization pair against, and letting it reorder which multi-gigabyte file a
> user downloads is a much larger claim. The printed line says both halves in one breath.
>
> One rough edge worth knowing, found by pointing the module at the files it was written for:
> `quality_adjustment()` raises `KeyError` for publisher mixes such as unsloth's `UD-Q4_K_XL`,
> because those are not rungs of `quant.py`'s ladder and so have no bits-per-weight to scale the
> adjustment by. The `--advanced` line reports the detection and names the missing half rather than
> swallowing it.

### 6. Speculative decoding — `-md` + `--spec-draft-n-max`

**Module:** `forgeloop/fleet/speculative.py`

Decode at batch 1 is memory-bandwidth bound: emitting one token reads every weight it touches and
does about two floating-point operations per byte read, which idles the ALUs of any modern
accelerator. A forward pass over `k+1` positions costs almost exactly what a forward pass over one
position costs, because the weights are read once either way.

Speculative decoding turns that idle compute into tokens. A small **draft** model proposes `k`
tokens cheaply; the **target** verifies all `k` in one forward pass and keeps the longest matching
prefix plus one free token of its own. The output distribution is unchanged — the acceptance test is
constructed so the result is distributed exactly as the target alone would have produced.
**Speculation buys latency, never quality.**

The whole arithmetic, in full:

```
E[accepted] = 1 + a + a^2 + ... + a^k = (1 - a^(k+1)) / (1 - a)
cost        = 1 + k * r                 where r = (one draft pass) / (one target pass)
speedup     = E[accepted] / (1 + k * r)
```

`r` is arithmetic ForgeLoop can actually do — it is a ratio of bytes-read-per-token, and the
efficiency prior that makes absolute predictions uncertain *cancels* in a ratio. **`a` is not.**
Acceptance depends on how well the draft's distribution matches the target's on your prompts, and
**ForgeLoop has never measured it, on this machine or any other.** Every acceptance rate in the
module is a named `AcceptancePrior` with a deliberately wide band, every derived number comes back as
a range, and a `predict()` that used one takes a **0.50 confidence multiplier** —
`CONFIDENCE_PENALTIES["speculative_acceptance_prior"]`, harsher than any other penalty in that table,
because it is the only one where an unmeasured assumption multiplies the headline number rather than
sitting underneath it.

The priors:

| Prior | Rate | Band | What it covers |
|---|---|---|---|
| `same_lineage_same_tune` | 0.70 | 0.55–0.85 | Same lineage, same finetune style, same publisher |
| `same_lineage_mixed_tune` | 0.50 | 0.30–0.70 | Same tokenizer, different post-training |
| `cross_lineage` | 0.30 | 0.10–0.55 | Compatible tokenizer, unrelated models — **below the 0.40 floor, so this class is refused** |

`should_speculate` enumerates the losing cases and refuses each by name: the build cannot do it, no
draft was found, **the pairing cannot be verified** (an exact vocabulary-size match, an architecture
family match, and a tokenizer-model match when the GGUF metadata was read — anything unverifiable is
`False`), the target is already faster than the 20 tok/s policy threshold, the acceptance prior is
below the floor, **the draft would have to displace target weights from VRAM**, or the arithmetic
does not clear a 1.15x speedup even at the optimistic end of the band.

**Flag spellings are gated on the build's own `--help`, never assumed.** On b10588 the spellings are
`-md`/`--spec-draft-model`, `--spec-draft-n-max`, `--spec-draft-n-min`, `--spec-draft-p-min`. The
previous generation's `--draft-max` / `--draft-min` are **gone** and passing one is a hard argument
error — the server does not start. So `RETIRED_SPEC_FLAGS` (`--draft`, `--draft-n`, `--draft-max`,
`--draft-min`, `--draft-p-min`) appears in no spelling tuple anywhere in the launcher, and one
arriving through `extra` is **dropped with that reason** rather than passed through. Both halves are
tested.

You can force a pairing with `forgeloop fleet plan --draft MODEL` (a local path or a repo already on
disk — nothing here reaches the network). `--draft` overrides ForgeLoop's *policy* gates; it does
**not** override the tokenizer check, because a mismatched draft does not fail loudly, it produces
wrong tokens.

### 7. Prompt caching — seconds per turn, not hours

**Module:** `forgeloop/fleet/promptcache.py`

Every other lever makes decode faster. This one makes **prefill not happen**. On the measured
configuration prefill is **231.6 tok/s**, so a 10,000-token agent prefix costs **43 seconds** to
recompute — real dead time before every turn, and worth removing, but not the headline this section
used to carry.

It used to say "the largest win on this box" and cost that prefix at **7h 18m**, on the strength of
a 0.38 tok/s prefill figure. That figure was wrong (see the correction box above), and with it goes
the claim that this is the largest lever in the batch. What survives is smaller and still true: a
coding agent resends a large, nearly identical prompt every turn — system instructions, tool
definitions, repository context, then the conversation — and without a prefix cache all of it is
re-prefilled from token 0 every time. **ForgeLoop still refuses to quantify the total saving**,
because no cache hit rate has been measured here or anywhere by this repository, and the saving is
"43 seconds" multiplied by a number nobody knows.

Two different mechanisms, and conflating them is the usual mistake:

1. **In-memory slot reuse** — free and automatic. `llama-server` keeps each slot's KV between
   requests; a request landing on the same slot that shares a prefix skips re-prefilling it.
   `--cache-reuse N` extends this past the *exact* common prefix: after the first divergence, chunks
   of at least N tokens that match at a shifted position are moved into place with a KV shift instead
   of being recomputed. That is what recovers the tail of a prompt when a tool result is inserted in
   the middle. At 231.6 tok/s a recovered 64-token chunk is worth **0.28 s** — the earlier revision
   of this line said "2m 48s", from the same bad prefill figure. `--cache-reuse 64` stays aggressive
   for the agent profile because the *shiftable tail* is long, not because each chunk is worth
   minutes.
2. **On-disk slot persistence** — `--slot-save-path PATH`. The only thing that carries a prefix
   across a restart or an eviction. Also large: at ~96 KiB/token, a 10,000-token prefix is a ~0.9 GiB
   file, which is why `disk_budget()` and `prune_slot_cache()` are not optional.

Three workloads, three genuinely different answers (`--workload chat|agent|batch`):

| Workload | `--cache-reuse` | Slots | Persistence | Why |
|---|---|---|---|---|
| `chat` | 256 | 1 | off | Append-only growth; exact-prefix reuse already covers it |
| `agent` | 64 | 2 | on | A long stable prefix worth a full re-prefill; the second slot exists so an interleaved request cannot evict it (the solver grants 1 on this machine — the KV cache does not fit twice) |
| `batch` | **0 (off)** | up to 8 | off | Independent prompts share a header, not a tail — and KV shifting makes results non-reproducible, which for an eval is the product |

**Slot arithmetic is the trap.** llama.cpp's `-c` is the **aggregate** context that `--parallel N`
slots divide between them. "4 slots at 8K" is `-c 32768`, not `-c 8192`; getting that wrong gives
every slot a silently truncated 2K window rather than an error. So `solve_slots` does not contain a
KV formula at all — it calls `memory.estimate` with the candidate `parallel` value and asks whether
the answer fits, which is why it cannot drift from the estimator.

And the honest limits, which `explain()` prints (`promptcache.LIMITS`): reuse needs a genuine shared
**prefix** and goes to zero — not degrades — the moment you edit the system prompt or reorder a tool
definition; `--cache-reuse` re-applies the positional rotation so recovered tokens are close to but
not bit-identical with a fresh prefill; `--slot-save-path` only *enables* persistence (a client still
has to call the endpoints); saved slots are tied to an exact configuration signature and live
unencrypted in the fleet cache; and **no cache hit rate has been measured, here or anywhere, by this
repository.**

---

## The mmap trap

This is the most surprising finding in the batch, and the one most likely to be costing somebody
reading this a factor of ten right now.

### What happens

`mmap` maps the model file into the process's address space instead of copying it into memory. It is
the right default and llama.cpp uses it by default: the pages are shared with the OS page cache, the
model does not have to be copied at load, and a warm second start is nearly instant.

**The failure is that mmap does not refuse to map a file larger than free memory.** It maps it
happily. The kernel then services every page fault from the NVMe. Since a decode step touches
weights spread across the whole file, and the working set is larger than the page cache can hold, the
same pages are evicted and re-read continuously.

On this machine, same model, same placement (`--n-cpu-moe 42`), only mmap differing:

```
                    decode      prefill
mmap                 1.68        11.2 tok/s
--no-mmap            2.08       231.6 tok/s
                    1.24x       20.7x
```

**A 20x prefill loss.** And here is why it is a trap rather than a bug:

* **There is no error.** The server starts cleanly.
* **There is no warning.** llama.cpp logs nothing about it.
* **The output is correct.** The model answers exactly as it should.
* **It hides in the phase people do not time.** Decode is what a `tok/s` number usually means, and
  decode barely moves. What collapses is the time before the first token, which reads as "the model
  is thinking" rather than as a misconfiguration.
* **Nothing in the ecosystem tells you.** No fit calculator models it, no README mentions it, and
  every piece of "how to run a big MoE on a small card" advice you will find says `--cpu-moe` and
  stops there — which on this machine cannot even be combined with `--no-mmap`, because the single
  contiguous host buffer it asks for does not fit.

That is the entire reason this section exists.

### Why it needs three states, not two

The obvious rule is "if it is tight, pass `--no-mmap`". That rule is wrong, and two rows of the
measured table are why: on the same box both `--cpu-moe --no-mmap` and the **plain hybrid** with
`--no-mmap` **would not start at all.** They genuinely needed more contiguous host memory than the
machine had, and the allocator said so:

```
ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 17728192512
alloc_tensor_range: failed to allocate CUDA_Host buffer of size 17728192512
llama_model_load: error loading model: unable to allocate CUDA_Host buffer
```

mmap had been hiding that too, by pretending the file was memory.

So one number — the resident set — is sorted into three buckets with three different actions
(`residency.classify`):

```
allocatable  = max(0, available_ram - reserve)
comfortable  = floor(allocatable * COMFORTABLE_FRACTION)

resident >  allocatable  ->  OVER          cannot run as specified; shrink something
resident <= comfortable  ->  COMFORTABLE   mmap is fine, and mildly better
otherwise                ->  TIGHT         pass --no-mmap
```

`OVER` still gets `--no-mmap`, and that is not a typo: a configuration that cannot fit should fail at
startup with an allocation error rather than start successfully and run at a tenth of its speed with
nothing in the log.

On this machine the boundaries land here:

| | |
|---|---|
| available | ~16.3 GiB |
| reserve (512 MiB + 256 MiB Windows) | 768 MiB |
| **allocatable** | ~15.3 GiB |
| **comfortable** (0.70 x allocatable) | ~10.7 GiB |

The `--cpu-moe` placement's ~15 GiB resident set therefore classifies as **TIGHT** — it fits, barely,
which is exactly what happened — and the full 17.28 GiB classifies as **OVER**, which is also exactly
what happened.

### The thresholds are policy, and are named as such

We have **one pair of runs**. Two points do not define a curve, and `residency.py` does not pretend
otherwise: it does not model the page cache, the readahead window, the NVMe queue depth or the
kernel's eviction policy.

`COMFORTABLE_FRACTION = 0.70` is a **policy**, and its whole justification is the cost asymmetry. The
only thrash we measured was at ~107% of available memory. The only honest allocation we watched
succeed was at ~93% of available. We do not know where between "safe" and "thrashing" the knee sits.
So the boundary is placed well below the observed failure, because **choosing `--no-mmap` when mmap
would have been fine costs one slower load — 68 extra seconds, once, at startup on this machine.
Choosing mmap when it thrashes costs ~20x prefill for the life of the server, undiagnosably.**
Anyone with a second data point should move that constant and say so in the file.

The reserve is deliberately **thin** (512 MiB, plus 256 MiB on Windows for a desktop session's
twitchier baseline), and that thinness is bounded from above by a real run: ~15 GiB resident
succeeded against ~16.1 GiB available, so a reserve large enough to call that `OVER` would contradict
a measurement. `RESERVE_CALIBRATION_NOTE` says so next to the constants, and the test suite pins both
cases.

**This is deliberately not the feasibility margin.** `feasibility.py` holds back
`max(2 GiB, 10% of total RAM)` plus a Windows allowance, which on this box leaves ~11.9 GiB usable and
would have declared the ~15 GiB `--cpu-moe` configuration infeasible. That configuration
**demonstrably ran.** Both modules are right, because they answer different questions: feasibility
asks "should the planner *recommend* this?", where a fat margin costs the user a configuration they
can still ask for explicitly. Residency asks "is this physically *impossible*?", a much stronger
claim, so it is measured against a thin reserve.

### How ForgeLoop detects it now

Four places, deliberately:

1. **At estimate time.** `placement.estimate_placement` sets a `mmap_thrash_risk` flag in the
   breakdown whenever the host-resident share is at or above `MMAP_RESIDENT_WARN_FRACTION` (0.85) of
   available RAM while `mmap` is on, and raises `MMAP_THRASH_NOTE` — which quotes both measurements
   verbatim, as measurements, rather than asserting a rule.
2. **At candidate time.** `candidates._lever_no_mmap` runs `residency.decide` against the
   configuration *as it stands after expert offload* — which is what put the gigabytes in host RAM in
   the first place — and emits `mmap=False` for TIGHT and OVER. A COMFORTABLE configuration keeps
   mmap.
3. **At launch time, again.** This is the hard-won part. **Available memory moves.** The plan is
   computed when the machine is idle and 20 GiB is free; the launch happens after a consent prompt, a
   17 GiB download and a runtime install, with 14 GiB free. Nothing in the plan is stale except the
   one input that decides mmap. So `session.recheck_residency` re-judges the verdict immediately
   after `ensure_model` and before the process is spawned, against a fresh snapshot
   (`session.refresh_memory` — a memory-only probe, 0.48 s on this machine against ~4.8 s for a full
   `hardware.detect`, because re-running four subprocess probes to learn one number is a real tax on
   every launch).
4. **In the sentence.** "using `--no-mmap`" on its own reads as superstition and invites the next
   person to delete the flag. The verdict's sentence names the resident set, the ceiling, the silence
   of the failure mode and the measured cost, so the decision survives contact with somebody who did
   not read the module.

The launch-time recheck is asymmetric on purpose. A flip **to** `--no-mmap` is always taken: memory
got tighter, and being wrong costs a slower load. A flip **to** mmap — the machine freed up — is
taken only when the flag still agrees with the plan-time verdict, i.e. nobody has overridden it by
hand. Turning a user's explicit `--no-mmap` back on because a browser closed is not adaptation, it is
ignoring an instruction. Either way the change is **narrated** onto the session's notes: a launch
that does not match the plan printed two minutes ago has to say so.

### What ForgeLoop will never suggest

`--mlock` and `--load-mode mmap+mlock` pin pages so the OS cannot evict them, which is precisely the
wrong instrument on a machine where the model nearly fills RAM — it converts "the model is slow" into
"the machine is unusable", and on Windows it needs a privilege (`SeLockMemoryPrivilege`) an ordinary
user process does not hold. `dio` (DirectIO) may well help on NVMe and this repository has not
measured it once. All three are in `NEVER_SUGGESTED_LOAD_MODES`.

On b10588 `--mmap`/`--no-mmap`/`--mlock`/`--direct-io` are all marked *deprecated in favour of
`--load-mode`*. `residency.load_mode_hint` maps the decision onto that flag — and emits nothing at
all unless the runtime probe actually reported the flag, because an empty feature set means "we could
not tell" and the planner must avoid a flag rather than assume it.

---

## The decision table

Given a model, a card and a machine, this is what ForgeLoop does and why. `L` is the layer count;
"budget" is `candidates.vram_budget_bytes` (available-or-total VRAM scaled by a usable fraction), and
resident/allocatable are `residency`'s figures above.

| Situation | What ForgeLoop does | Why |
|---|---|---|
| Dense model, weights + KV + compute fit in VRAM | `-ngl L+1`, mmap, nothing from this batch applies | Everything is on the device; there is nothing to place and nothing to trade |
| Dense model, does not fit VRAM, comfortable RAM | Ordinary hybrid `-ngl N`, mmap kept | The layer fraction is the *correct* model for a dense transformer. No lever here helps |
| Dense model, does not fit VRAM **or** RAM | Refused, with the deficit sized exactly | No flag in this batch makes a dense model fit. Manufacturing a candidate would replace an honest refusal with a failed launch |
| **MoE**, experts do not fit VRAM, trunk does | `--n-cpu-moe N` (or `--cpu-moe`, or `-ot`) solved for the largest N that fits the budget | ~95% of the bytes are experts; the ~5% trunk fits on almost any card. This is the case the batch exists for |
| MoE, machine has no accelerator | Expert offload not applicable, with a sentence | There is no device to keep the trunk on |
| MoE, geometry unreadable (no tensor table, no FFN width, no active/total algebra) | Lever does not apply; the reason names what was missing | The solver refuses to guess at a model whose split it cannot derive |
| Resident set <= 0.70 x allocatable | mmap **kept** | Room to spare; mapping skips a full copy at load and warms the page cache |
| Resident set between comfortable and allocatable (**TIGHT**) | **`--no-mmap`** | The measured 20x prefill penalty, and the failure is silent. Cost of being wrong: one slower load |
| Resident set > allocatable (**OVER**) | **`--no-mmap`**, plus advice on what to shrink, cheapest first | Fail fast at the allocator instead of starting successfully and running at a tenth speed |
| Available RAM changed between plan and launch | Verdict re-judged; flip to `--no-mmap` always taken, flip back only if the flag was not overridden | The one planning input that moves. Narrated either way |
| Freed KV VRAM would buy >= 1 more device-resident expert layer | `--no-kv-offload` **and** the configuration without it, both kept in the search | The trade buys resident weights. Its cost is unmeasured, so the benchmark decides |
| Freed KV VRAM would buy 0 more expert layers | No `-nkvo`, with the reason | Freeing VRAM you leave empty is a pure loss |
| Runtime declares `kv_quant`, flash attention on | `q8_0`/`q8_0` KV offered as a candidate | Halves a cache that can be gigabyte-class |
| Runtime declares `kv_quant`, flash attention off | `q8_0`/`f16` only | A quantized V cache requires FA in llama.cpp; emitting the pair would be rejected at launch |
| Target already decodes >= 20 tok/s | No speculation | Above that the model outruns a reader; a second model file and a second failure mode buy nothing perceptible |
| Draft's tokenizer cannot be **proved** to match | No speculation, refused by name | A mismatched draft produces wrong tokens rather than an error — the worst failure in the feature |
| Draft would have to evict target weights from VRAM | No speculation | The draft stops being cheap the moment it is not resident where the compute is |
| Acceptance prior below 0.40, or best-case speedup below 1.15x | No speculation, with the arithmetic | Nothing to trade the extra forward passes against |
| `--workload agent` | `--cache-reuse 64`, 2 slots, `--slot-save-path` on, disk budget solved | A long stable prefix is worth hours of prefill on this box |
| `--workload batch` | `--cache-reuse 0`, up to 8 slots, no persistence | Independent prompts share a header, not a tail; KV shifting breaks reproducibility |
| No workload given, use-case is not agent-shaped | Prompt cache lever does not apply | Inferring "agent" from "the user mentioned code" would be inventing an intent |

**What you see.** By default `forgeloop fleet plan` and `serve` print only the levers that applied,
each as a jargon-free sentence — "Keeping the expert layers in system memory so the graphics card can
hold the rest", never `--n-cpu-moe 39`. `--advanced` prints all five with their literal flags, their
arithmetic, the owning module's reason and every note it produced, **including the refusals** — "why
is ForgeLoop not using a draft model" is a question the advanced view has to be able to answer, and it
cannot answer it from a filtered list. `--json` carries the same data as a `levers` array. On a
machine where nothing applies, the output is unchanged to the character.

---

## Honest limits

**Measured on one machine, once.** Every tok/s figure in this document comes from a single RTX 2060
box running llama.cpp b10588 on Windows 10, with one model at one quantization. The *mechanisms* —
mmap thrashing when the mapped file exceeds available memory, expert tensors dominating a MoE's
bytes, prefill collapsing when the experts are host-resident — generalise. The *numbers* do not. Your
machine's thrash boundary is somewhere else, and `COMFORTABLE_FRACTION = 0.70` is a guess placed on
the safe side of ours — which we also cannot locate, because we have exactly one point.

**The predictor still overestimates decode, badly, and knows it — and underestimates expert-offload
prefill by about as much.** Run against the points we have, on the machine they were measured on:

| Path | Predicted | Measured | Off by |
|---|---|---|---|
| 4B dense, fully on GPU, decode | 81.3 tok/s | **27 tok/s** | ~3.0x optimistic |
| 30B MoE, expert offload, decode | ~15 tok/s | **2.08 tok/s** | ~7x optimistic |
| 30B MoE, expert offload, **prefill** | ~27 tok/s | **231.6 tok/s** | **~9x PESSIMISTIC** |

**What this means for the numbers you see before a benchmark runs.** Everything printed by `plan`,
`recommend` and a fresh `serve --no-bench` is `basis="analytic"` — an arithmetic upper bound over
unmeasured hardware constants, labelled "estimated, not yet measured" wherever it appears. Treat a
decode figure as an optimistic ceiling with a factor of several in it. Treat an **expert-offload
prefill** figure as not usable either — it is the one path that errs the other way, because prefill
batches the host expert gather across hundreds of tokens while the model charges it the per-token
decode path's efficiency. ForgeLoop reports that path at the confidence floor and attaches a note
naming the 231.6 tok/s measurement and telling you to run `fleet bench`.
`tests/test_fleet_batch15_wiring.py` pins the decode paths to
within one order of magnitude of the measurements — deliberately loose, because the point is to catch
a **wrong mechanism** (bytes charged to the wrong pool, a placement priced as if it streamed weights
over PCIe, a units error), not to certify accuracy.

**Nothing was fitted to those points.** `predict.MEASURED_CALIBRATION_POINTS` records them as
data, and no function in the module reads it. A handful of points from one machine cannot calibrate anything,
and dividing every prediction by their average error would be a fabricated benchmark with extra
steps. The one constant that would obviously have improved the fit — `DECODE_EFFICIENCY_CPU` — is set
*equal to* the prefill constant precisely so it cannot be a fitted coefficient wearing a prior's
clothes; it is named separately only so a real measurement can replace it without moving the prefill
model too.

**Speculative decoding's acceptance rate is unmeasured here.** Not "approximately known", not
"estimated from the literature" — **unmeasured, by this repository, on every machine.** Every
acceptance number in `speculative.py` is an `AcceptancePrior` ForgeLoop chose, with a band chosen wide
to reflect ignorance rather than to summarise a distribution, and any prediction that used one takes
the harshest confidence penalty in the table. No draft-length sweep has been run either;
`--spec-draft-n-min 1` and `--spec-draft-p-min 0.75` are emitted for reproducibility, not because
they were tuned.

**The KV-offload cost is unmeasured.** ForgeLoop knows what `-nkvo` *buys* (it solves the placement
both ways) and has no number at all for what it *costs* in attention bandwidth. That is why both
configurations stay in the search.

**MoE expert streaming from disk remains unbuilt.** `--cpu-moe` and `--n-cpu-moe` place experts in
**host RAM**, statically, at load time — a contiguous prefix of layers, decided once. There is no
per-expert residency policy, no hot/cold expert tracking, and no on-demand streaming of individual
experts from NVMe. `ExecutionMode.MOE_STREAM` is the mode label these placements report; the
streaming it is named for is roadmap, not shipped.

**The split is usually estimated, not read.** When the GGUF tensor table is available the expert/
non-expert division is exact. When it is not, ForgeLoop falls back to architecture arithmetic or the
active/total parameter algebra, both of which convert a *parameter* share into a *byte* share and can
be a few percent out because k-quant recipes assign different types to different tensor names. Every
output names its basis and prints `measured=False` when it estimated.

**`quantpref`'s quality adjustment is not wired into ranking.** The module's scheme DETECTION is
now on a production path — `fleet plan --advanced` prints which quantization recipe the chosen file
appears to use and where that reading came from — but the multiplier it computes is deliberately not
fed to the ranker. `SCHEME_GAIN` is a prior nobody has evaluated a single quantization pair against,
and letting an unevaluated prior reorder which file a user downloads is a larger claim than this
repository can support. Quantization ranking today is still bits-per-weight alone, and the
`--advanced` note says so in the same breath as the detection.

**The exact `--n-cpu-moe 43` the solver picks has not been benchmarked.** The measured 2.08 tok/s is
`--n-cpu-moe 42`, one expert layer more on the host. The two are a layer apart and were not measured
separately; the solver's own arithmetic says 43 is what fits its VRAM budget. Nobody has timed the
difference.

**No prompt-cache hit rate has been measured.** Every saving `promptcache.explain()` quantifies is
"what one avoided prefill is worth", multiplied by nothing. Whether your prompts actually hit is a
property of your client, not of this module.

**Every measurement here is one sample.** No configuration was run twice, no variance is reported,
and the two significant figures quoted throughout are generous. `forgeloop fleet bench` is the thing
that takes repeated samples and certifies them; this document is what one careful afternoon on one
machine produced.

---

## Doing it yourself

```bash
# what would ForgeLoop do with this model on this machine, and why
forgeloop fleet plan Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M --advanced

# the same, told to expect an agent workload (long stable prefix, resent every turn)
forgeloop fleet plan <ref> --workload agent --advanced

# run it, then replace every estimate above with a measurement
forgeloop fleet serve <ref> --workload agent
forgeloop fleet bench
```

`plan` downloads nothing and starts nothing, which is exactly why it exists: it is the thing you read
before agreeing to either. `--advanced` is where the flags, the arithmetic and the refusals live.
`bench` is the only command in this document that turns any of it into a fact.
