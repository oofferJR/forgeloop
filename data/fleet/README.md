# `data/fleet/models.json` — a seed prior, not a measurement

**Every `capability` number in this file is a coarse hand-set prior. None of them is a benchmark
result, none is derived from one, and no evaluation was run to produce any of them.** They are a
placeholder: something for the fleet recommender to rank with until ForgeLoop can replace them with
numbers that came from reality.

That is not an apology, it is the design. ForgeLoop's whole thesis is that *the judge is reality* —
a reward comes from a test that ran, not from a model's opinion — and this file is the one place in
`forgeloop/fleet` where a subjective judgement is unavoidable. "Is Qwen2.5-Coder-32B better at code
than Qwen3-32B?" has no arithmetic answer the way "does 19.8 GB fit in 21.5 GB?" does. So the
judgement is made explicitly, written down, labelled a prior on every single row, and discounted by
a per-row `confidence` the recommender actually consults.

What you *can* rely on here is the **ordering**: bigger is stronger within a family, a coder
fine-tune codes better than the base it came from, a mixture-of-experts row is cheap per token, a
text-only model scores 0.0 on vision. The absolute values exist so that ordering can be arithmetic.

## Future work: the aggregated-eval pipeline that replaces this file

The intended successor is a `forgeloop fleet eval` pipeline that populates the same schema from
execution-grounded evidence rather than from reputation:

1. **Aggregate** public per-model results from sources that publish their methodology, keeping the
   source, the harness version and the date alongside every number, and never averaging across
   incomparable harnesses.
2. **Run ForgeLoop's own harness.** ForgeLoop already generates execution-verified coding tasks and
   scores them by running tests. A model that is going to serve ForgeLoop's agents can be scored on
   ForgeLoop's own task distribution, which is the only measurement that answers the question the
   recommender is actually asking.
3. **Emit** rows with `evidence` naming the harness, the task set, the sample count and the date,
   and `confidence` derived from sample size and spread instead of from a guess.
4. **Keep the schema.** Nothing about the loader, the use-case registry or the recommender changes
   when the numbers get better — only the rows do. That is the point of freezing the schema now.

Until then: treat this file as a starting point that lets the fleet rank *something*, and as a file
that should lose an argument with a measurement instantly.

## The honesty rules for this file

These are enforced where they can be, and are the review standard where they cannot:

* **Never write a number here and attribute it to a benchmark.** Not in `evidence`, not in `notes`,
  not in a comment. If a number came from an eval, the eval, its harness and its date must be named
  — and then it is not a prior any more and its `confidence` should say so.
* **`evidence` is required and is validated** (`forgeloop/fleet/catalog.py` refuses a row whose
  `evidence` is missing or trivially short). A row that cannot say how it was scored does not load.
* **`confidence` is not quality.** It is how well characterised the row is believed to be. The
  recommender folds it in as a *bounded* 10% discount, so a poorly-characterised row loses a tie and
  nothing more.
* **`hf_repo` and `gguf_repos` are pointers, not verified facts.** The catalog never touches the
  network. A renamed, gated or deleted repo surfaces later, in the hub stage, with a clear error.
* **`params_total` / `params_active` / `context_native` / `license` / `released` are facts**, and
  should be corrected like facts. Parameter counts are rounded to roughly 0.1B; `released` is
  month-granularity and exists only to order rows by recency.

## Schema

The file is a JSON object:

```json
{
  "schema_version": 1,
  "kind": "forgeloop-fleet-model-catalog",
  "disclaimer": "...",
  "capability_axes": ["reasoning", "..."],
  "models": [ { ...row... } ]
}
```

A bare JSON array of rows is also accepted (convenient for a small user overlay).

### Row fields

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable lowercase id, `[a-z0-9][a-z0-9._-]*`. Appears in CLI arguments and cache paths. Unique within a file. |
| `display_name` | string | What a human calls it. |
| `hf_repo` | string | Source repo for the original weights. A pointer, not verified. |
| `gguf_repos` | string[] | One or more repos that publish GGUF conversions, best first. Non-empty. Pointers, not verified. |
| `params_total` | int | Total parameters. Drives footprint: every expert has to be stored somewhere. |
| `params_active` | int | Parameters read per token. Equals `params_total` for dense models (validated); smaller for MoE. Drives speed. |
| `kind` | `"dense"` \| `"moe"` | |
| `context_native` | int | Native context window in tokens. The fleet never recommends beyond it — extending needs RoPE scaling, which changes behaviour in ways it cannot predict. |
| `license` | string | Free-form. Spell out a non-commercial restriction in the string (e.g. `"mnpl-0.1 (non-commercial)"`); the recommender attaches a caveat when it sees one. |
| `released` | string | `YYYY-MM` or `YYYY-MM-DD`. |
| `family` | string | Grouping key for `Catalog.by_family()`. |
| `tags` | string[] | Optional free-form search tags (`coder`, `moe`, `vision`, `agentic`, ...). |
| `capability` | object | **All ten axes required**, each a number in `[0, 1]`. See below. |
| `evidence` | string | Required, non-trivial. How these numbers were set. Must say they are priors. |
| `confidence` | number | `[0, 1]`. How well characterised this row is. |
| `notes` | string | Optional free text. |

### The ten capability axes

All ten are required on every row. `0.0` is a legitimate and correct value — it is what a text-only
model scores on `vision`.

| Axis | What it means |
| --- | --- |
| `reasoning` | Multi-step deduction, planning, holding a chain of constraints. |
| `coding` | Writing and repairing code. The axis ForgeLoop itself cares most about. |
| `math` | Symbolic and numeric problem solving. |
| `knowledge` | Breadth of memorised world facts. Scales hard with parameter count. |
| `writing` | Prose quality, voice, style control. |
| `instruction_following` | Doing what was asked, in the format asked, without drifting. |
| `tool_use` | Emitting well-formed tool calls and using the results. |
| `vision` | Image understanding. `0.0` for text-only models. |
| `long_context` | Staying coherent and retrieving accurately deep into a long window. |
| `speed_efficiency` | Disposition toward cheap tokens *by construction*: small active-parameter count, small KV, no mandatory chain-of-thought preamble. **Not** a speed prediction — the recommender computes tokens/second from the real machine's memory bandwidth. |

A rough calibration for the 0-1 range, so rows stay comparable: `0.9+` is the strongest open-weight
row in the catalog on that axis; `0.5` is competent-but-unremarkable; `0.15` is present but not
usable for real work; `0.0` means cannot do this at all.

## Contributing a row

1. **Add it to the catalog you can edit without forking.** Drop a `models.json` under the fleet
   cache root — `~/.forgeloop/fleet/models.json`, honouring `FORGELOOP_HOME` — containing just your
   rows. `catalog.load()` merges it over the shipped file: a matching `id` **replaces** the shipped
   row in place, a new `id` appends. You never have to edit this file to change what the fleet
   recommends on your machine.
2. **Score it relative to rows that already exist**, not on an absolute scale you carry in your
   head. Pick the two or three nearest rows and place yours between them. Consistency of ordering is
   what the recommender consumes; absolute values are almost meaningless on their own.
3. **Write `evidence` honestly.** Say it is a prior, say what you compared it against, and say what
   you did not check. If you *did* run an evaluation, name the harness, the task set, the sample
   count and the date — and then say so rather than calling it a prior.
4. **Set `confidence` for how well you know the row**, not for how good the model is. A model you
   have run for a month deserves a higher confidence than one you read about yesterday, regardless
   of which is better.
5. **Check it loads**: `python -c "from forgeloop.fleet.catalog import load; print(len(load()))"`.
   Validation errors name the file, the row and the field.
6. **To upstream it**, open a PR against this file with the same row. Rows that add a family or a
   size tier the catalog does not cover are the most useful; rows that duplicate an existing shape
   mostly add ranking noise.
