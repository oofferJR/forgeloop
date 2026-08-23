# Hardware fixtures — the fleet's shared test corpus

These six JSON files are `forgeloop.fleet.types.HardwareProfile` documents, written with
`HardwareProfile.to_json()` so they load back through `HardwareProfile.from_json()` unchanged.
They are the corpus every `forgeloop/fleet` phase tests against: the memory estimator, the
candidate generator, the ranker, the launcher planner. One shared corpus means a change in the
optimizer shows up as a diff in *the same six machines* rather than in whatever profile each test
happened to invent.

## READ THIS FIRST: these numbers are not measurements

**Every value in these files is a PLAUSIBLE, SPEC-DERIVED FIXTURE. None of it was measured on a
real machine.** The core counts, cache sizes, VRAM capacities, memory-bus figures and driver
version strings were assembled from published product specifications to be internally consistent
and typical of the machine named in the filename. They were not produced by running
`forgeloop.fleet.hardware.detect()` on that hardware, and no claim is made that a real RTX 4090 box
would report exactly these bytes.

This matters because the repository's rule is that a number which did not come from reality must
say so. Here is what that rule means for each field:

* `memory.measured_read_gbps` / `measured_copy_gbps` and `storage[*].measured_*_gbps` are present in
  only two fixtures (`rtx4090-24gb-64gb`, `cpu-only-256gb`), to exercise the code paths that consume
  them. They are *invented values in the range the micro-benchmarks in `forgeloop/fleet/bandwidth.py`
  actually produce* — which is to say, floors far below the hardware's rated bandwidth. The `notes`
  field on those records carries the same caveat the real benchmark would have written. Everywhere
  else these fields are `null`, which is the normal state after `detect(quick=True)` and the state
  the planner must handle without falling back to a spec-sheet guess.
* `gpus[*].bandwidth_gbps` is the vendor's published memory-bandwidth figure for that part. It is a
  spec sheet number, never observed, and the detector does not populate this field at all today.
* `m4-max-128gb-unified`'s `vram_total_bytes` is DERIVED: `APPLE_UNIFIED_VRAM_FRACTION` (0.70) times
  system RAM, exactly as `forgeloop/fleet/hardware.py` derives it, with the derivation spelled out
  in that GPU's `notes`. macOS reports no VRAM for Apple Silicon because there is none to report.
* `vram_available_bytes` and `memory.available_bytes` are snapshots of a machine with a normal
  desktop running. They are deliberately not equal to the totals, because code that only ever sees
  an idle machine tends to forget the difference.
* `detected_at` timestamps are fabricated and fixed, so the files are byte-stable in git.

If you need real numbers, run `forgeloop fleet detect` on real hardware. Do not add a measurement
taken from one machine into this directory and leave it looking like the rest.

## The six machines

| File | Machine | Why it is in the corpus |
| --- | --- | --- |
| `rtx2080-mobile-8gb-16gb.json` | Gaming laptop: i7-9750H, 16 GB DDR4-2666, RTX 2080 Super Max-Q 8 GB, NVMe, Windows | The squeeze. 8 GB VRAM and only 16 GB of system RAM to spill into, so most models force a hybrid split and context length is the first thing that has to give. |
| `rtx4090-24gb-64gb.json` | Enthusiast desktop: Ryzen 9 7950X (AVX-512), 64 GB DDR5-6000, RTX 4090 24 GB, 4 TB NVMe, Linux | The comfortable case, and the only fully benchmarked one: measured RAM and disk figures present, so paths that consume `measured_*` are covered. |
| `rtx3060-12gb-32gb.json` | Mid-range desktop: Ryzen 5 5600, 32 GB DDR4-3200, RTX 3060 12 GB, SATA SSD, Windows | The most common real configuration. 12 GB of VRAM against 32 GB of RAM is where hybrid offload decisions are genuinely close, and the SATA `ssd` (not `nvme`) storage class is what gates the EXTREME_SSD mode. |
| `m4-max-128gb-unified.json` | Apple M4 Max, 128 GB unified, macOS | Unified memory. `unified_memory=True`, `memory.kind="unified"`, a derived VRAM figure, `numa_nodes=1`, NEON-class ISA flags, and zeroed clock/channel fields because macOS publishes none of them. Any code that sums VRAM and RAM as independent pools fails here, which is the point. |
| `cpu-only-256gb.json` | Dual Xeon Gold 6438Y+ server: 64 cores / 128 threads, 256 GB DDR5-4800 (8 channels), 2 NUMA nodes, no GPU, Linux | Zero accelerators is a valid machine, not an error. Also the AMX ISA tier and the only multi-NUMA entry, plus pure-Python-backend benchmark numbers (note the read figure below the copy figure — see `bandwidth.py` on why that is expected of a floor). |
| `dual-rtx3090-48gb.json` | Threadripper 3960X workstation, 128 GB DDR4, 2x RTX 3090 24 GB, NVLink, Linux | Multi-GPU. Two identical cards with *different* free VRAM and different PCIe widths (x16 and x8), and a non-null `interconnect.p2p_gbps` (56.25 GB/s, the NVLink rated per-direction figure — a link rate, not a measured transfer). |

## Invariants worth preserving

`tests/test_fleet_hardware.py` asserts these; keep them true if you edit a fixture.

1. Every file parses with `HardwareProfile.from_json` and round-trips to identical `to_dict()`.
2. All six `fingerprint()` values are distinct — they are used as cache keys, so a collision in the
   corpus would let one machine's cached results silently satisfy another's lookup.
3. `vram_available_bytes <= vram_total_bytes` and `memory.available_bytes <= memory.total_bytes` on
   every entry; `free_bytes <= total_bytes` on every storage entry.
4. Exactly one fixture has zero GPUs, exactly one has two, and exactly one is unified-memory.
5. Any non-null `measured_*` value is accompanied by a `notes` string saying what kind of number it
   is.

## Regenerating

These files are checked in as data, not generated at test time — a corpus that rebuilds itself
cannot fail a review. To change one, edit the JSON directly (or build the dataclass and call
`to_json()`), keep the key order that `to_dict()` emits, and re-run `pytest tests/test_fleet_hardware.py`.
