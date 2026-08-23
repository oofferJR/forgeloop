# Hub fixtures — HAND-AUTHORED, NOT CAPTURED TRAFFIC

Every JSON file in this directory was **written by hand to be shaped like** a Hugging Face Hub API
response. **None of it is a recording of a real request**, and nothing in it should be treated as a
fact about any real repository.

That distinction matters enough to spell out, because these files are the only "Hub" the fleet's
test suite ever sees (`tests/test_fleet_hub.py` injects a fake `fetch` into `HubClient`, so no test
can reach the network):

* **The repo ids are real-world *shapes*, borrowed so the parsing rules are exercised against
  realistic naming** (`bartowski/Qwen_Qwen3-8B-GGUF`'s owner-prefixed filenames, `unsloth`'s sharded
  70B layout). The numbers attached to them — downloads, likes, file sizes, commit shas — are
  invented. Do not cite them for anything.
* **Every `oid` / `sha256` is fabricated** (obvious repeating hex patterns). They exist to prove the
  client puts a 64-hex LFS hash into `ModelFile.sha256` and refuses to put a 40-hex git blob SHA-1
  there. They authenticate nothing. Never copy one into a verification path.
* **File sizes are plausible, not measured.** They were chosen so that `size * 8 / params` lands
  near the published effective bits-per-weight for that quant, which makes them useful for asserting
  that shard sums and unit formatting are right — and useless as evidence about real file sizes.

## What each fixture is for

| File | Shape | Exercises |
| --- | --- | --- |
| `model_info_multiquant.json` | model-info (`/api/models/{repo}?blobs=true`) with `siblings` | the multi-quant single-file repo: one file per quant, plus non-GGUF files that must be filtered |
| `tree_multiquant.json` | tree listing (`/api/models/{repo}/tree/{rev}?recursive=true`) for the same repo | the tree path, and that the *same* parser handles both response shapes |
| `model_info_sharded_70b.json` | model-info with `siblings` | multi-file (`-00001-of-00002`) models, shard grouping and size summing, and the quant-as-subfolder layout where the basename carries no tag |
| `search_models.json` | search (`/api/models?search=...`) — a JSON array | trust ranking: a first-party repo, two allowlisted quantizers, a gated repo, and a community repo with implausibly many downloads that must still rank below the first-party one |
| `model_info_safetensors_only.json` | model-info with `siblings` | a repo llama.cpp cannot serve — `list_files(..., gguf_only=True)` must return nothing rather than something wrong |

## Deliberately awkward cases baked in

These are not sloppiness; each one reproduces a real API shape that broke a real assumption:

1. **An LFS entry whose top-level `size` is the *pointer* size** (`Qwen_Qwen3-8B-Q6_K.gguf`, top-level
   135 bytes, `lfs.size` 6.7 GB). If a client prefers the top-level `size`, a 6.7 GB model looks like
   it fits in a cache line. `lfs.size` must win.
2. **A GGUF with no `lfs` block and a 40-hex `oid`** (`Qwen_Qwen3-8B-Q2_K.gguf`). The size must come
   from the top-level `size`, and `sha256` must be `None` — a git blob SHA-1 is a hash of different
   bytes and must never be presented as a content hash.
3. **A shard set whose tag lives only in the directory name** (`Q2_K/Llama-3.3-70B-Instruct-...`),
   so the quant parser is forced past the basename.
4. **A `type: "directory"` entry** in the tree listing, which must be skipped rather than turned into
   a zero-byte file.
5. **`"gated": "manual"`** rather than `true` — the Hub returns the gating *mode* as a string, and a
   client that only checks `is True` silently recommends a repo the user cannot download.
