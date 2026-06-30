"""Ready-made executable task corpora -> forgeloop `Task`s (SWE-Gym / R2E-Gym / SWE-smith).

The thesis of forgeloop is that *reward = reality*: the judge is the real verifier — the
compiler and the test suite — never a model opinion. Synthetic bug-injection (`generate`)
mints verified tasks, but it is bounded by the seed repos we own. SWE-Gym, R2E-Gym and
SWE-smith are large, public sets of *real, runnable* coding tasks shaped exactly like
SWE-bench: each row pins a `repo` at a `base_commit`, carries a natural-language
`problem_statement`, and names the `FAIL_TO_PASS` / `PASS_TO_PASS` tests that decide truth.
Ingesting them scales the gym up by orders of magnitude with zero new synthesis.

These corpora are SWE-bench-shaped with only minor field-name drift, so we *reuse* the
swebench mapper (`forgeloop.ingest.swebench.task_from_swebench_instance`) rather than
re-derive the verifier heuristics. Two things this module adds on top of plain swebench
ingest:

  1. Per-instance docker images. The swebench ingest leaves `VerifierSpec.image` as a TODO
     because the public SWE-bench dump doesn't carry one. SWE-Gym / R2E-Gym / SWE-smith rows
     frequently *do* ship a per-instance image (under varying keys: "image", "docker_image",
     "image_name", "environment"). When we find one we set it on the Task's verifier so the
     docker sandbox runs the repo's tests in the environment that was built to pass them —
     the difference between a real green run and a spurious import error.

  2. A hub loader. The offline path reads a local JSON/JSONL file (pure stdlib, no deps).
     The online path lazily imports the optional `datasets` package and pulls from the HF
     hub. As with every heavy dep in forgeloop, `datasets` is imported INSIDE the function
     that needs it — the module imports and the offline path runs with it absent and with no
     network.

Field-mapping is deliberately conservative and documented in `_normalize_instance`: we only
rename keys we recognize, and we never invent test directives. Anything we can't map cleanly
falls through to the swebench mapper's own best-effort handling.
"""
from __future__ import annotations

from pathlib import Path

from forgeloop.ingest.swebench import _parse_instances, task_from_swebench_instance
from forgeloop.schemas.task import Task


# Short registry keys -> (hf_dataset_name, source-tag). The source-tag selects the
# field-normalization heuristics in `_normalize_instance`.
#
# NOTE: these HF ids are a best-effort CONVENIENCE map, not authoritative. Dataset ids on the
# hub get renamed/reorganized; CONFIRM the exact id (e.g. on https://huggingface.co/datasets)
# before a real pull, or bypass the registry entirely by passing a full HF name via
# `--hf-dataset` / `load_swegym_hf(<full name>)`. We do NOT hard-fail on a missing/renamed id
# here — the failure (if any) surfaces from `datasets.load_dataset` at pull time, online.
DATASETS: dict[str, tuple[str, str]] = {
    "swegym": ("SWE-Gym/SWE-Gym", "swegym"),
    "swegym-lite": ("SWE-Gym/SWE-Gym-Lite", "swegym"),
    "r2e-gym": ("R2E-Gym/R2E-Gym-Subset", "r2e-gym"),
    "swe-smith": ("SWE-bench/SWE-smith", "swe-smith"),
}


def get_dataset_ref(key: str) -> tuple[str, str]:
    """Resolve a short registry key to (hf_dataset_name, source). Raises KeyError with the
    list of known keys if `key` is not registered — callers that want to bypass the registry
    should pass a full HF dataset name to `load_swegym_hf` directly."""
    try:
        return DATASETS[key]
    except KeyError as exc:
        known = ", ".join(sorted(DATASETS))
        raise KeyError(
            f"unknown dataset key {key!r}; known keys: {known}. "
            "Pass a full HF dataset name instead to bypass the registry."
        ) from exc


# Source-specific aliases for the problem statement. The canonical swebench key is
# "problem_statement"; corpora variants sometimes call it "issue" / "text" / "problem".
_PROBLEM_KEYS: tuple[str, ...] = ("problem_statement", "problem", "issue", "issue_text", "text")

# Keys a per-instance docker image may appear under. First non-empty wins.
_IMAGE_KEYS: tuple[str, ...] = ("image", "docker_image", "image_name", "instance_image", "environment")

# Identity keys.
_ID_KEYS: tuple[str, ...] = ("instance_id", "id")

# Test-directive keys, allowing for case drift across dumps.
_FAIL_KEYS: tuple[str, ...] = ("FAIL_TO_PASS", "fail_to_pass", "Fail_to_pass")
_PASS_KEYS: tuple[str, ...] = ("PASS_TO_PASS", "pass_to_pass", "Pass_to_pass")


def _first_nonempty(row: dict, keys: tuple[str, ...]):
    """Return the first present, non-empty value among `keys` (or None). 'Empty' means None
    or an all-whitespace string; an empty list is treated as absent so a later alias can win."""
    for k in keys:
        if k in row:
            v = row[k]
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            if isinstance(v, (list, tuple)) and len(v) == 0:
                continue
            return v
    return None


def _normalize_instance(row: dict, source: str = "swegym") -> dict:
    """Map a source-specific row onto the swebench-canonical keys that
    `task_from_swebench_instance` understands.

    The mapping is intentionally conservative — we only rename keys we recognize and copy any
    discovered docker image through under a stable "image" key. Unrecognized keys are passed
    through untouched, so the swebench mapper still sees `repo`, `base_commit`, `version`, etc.

    Canonical keys produced (when available in the row):
      instance_id, repo, base_commit, problem_statement, FAIL_TO_PASS, PASS_TO_PASS, image.

    Source heuristics:
      * swegym    — already SWE-bench-shaped; mostly an identity map plus image carry-through.
      * r2e-gym   — problem statement often under "problem"/"text"; test fields may be
                    JSON-encoded strings (decoded downstream by the swebench mapper).
      * swe-smith — synthetic-from-real; same shape, image under "image"/"image_name".
    All sources share the same alias tables; `source` is kept for documentation and future
    divergence rather than branching behavior we don't yet need.
    """
    out = dict(row)  # never mutate the caller's row

    instance_id = _first_nonempty(row, _ID_KEYS)
    if instance_id is not None:
        out["instance_id"] = str(instance_id)

    problem = _first_nonempty(row, _PROBLEM_KEYS)
    if problem is not None:
        out["problem_statement"] = problem

    fail = _first_nonempty(row, _FAIL_KEYS)
    if fail is not None:
        out["FAIL_TO_PASS"] = fail
    passes = _first_nonempty(row, _PASS_KEYS)
    if passes is not None:
        out["PASS_TO_PASS"] = passes

    image = _first_nonempty(row, _IMAGE_KEYS)
    if image is not None:
        # Stable key consumed by task_from_swegym_instance below. We DON'T set it on the
        # verifier here — that's the swegym task builder's job after the base Task exists.
        out["image"] = str(image)

    return out


def task_from_swegym_instance(row: dict, source: str = "swegym") -> Task:
    """Map one corpus row to a forgeloop `Task`.

    Normalize source-specific field names, delegate to the swebench mapper to build the base
    Task (which already defaults `sandbox="docker"` for these untrusted real repos), then —
    the improvement over plain swebench ingest — if the row carried a per-instance docker
    image, set it on `task.verifier.image` so the docker sandbox uses the right environment.
    """
    norm = _normalize_instance(row, source)
    task = task_from_swebench_instance(norm)
    image = norm.get("image")
    if image:
        task.verifier.image = str(image)
    return task


def load_swegym_file(path: str | Path, source: str = "swegym") -> list[Task]:
    """Load a local JSON (array / single object) or JSONL file of corpus rows -> list[Task].

    Pure stdlib: reuses the swebench file parser (`_parse_instances`, which accepts a JSON
    array, a single JSON object, or JSONL) and maps each row through `task_from_swegym_instance`.
    No `datasets` dependency, no network.
    """
    text = Path(path).read_text(encoding="utf-8")
    instances, _skipped = _parse_instances(text)
    return [task_from_swegym_instance(inst, source) for inst in instances]


def load_swegym_hf(
    dataset_name: str,
    split: str = "train",
    limit: int | None = None,
    source: str = "swegym",
) -> list[Task]:
    """Pull a corpus from the HuggingFace hub and map each row -> Task.

    Lazily imports the optional `datasets` package; if it is absent, raises a clear
    RuntimeError naming the pip install line (this path also needs network). Iterates the
    split (honoring `limit`) and maps each row via `task_from_swegym_instance`.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "hub ingest needs: pip install datasets  (and network access to "
            "huggingface.co). For an offline run, point --swegym at a local JSON/JSONL "
            "file instead. Missing: " + str(exc)
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    tasks: list[Task] = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        tasks.append(task_from_swegym_instance(dict(row), source))
    return tasks


def load_swegym(
    source_or_path: str | Path,
    split: str = "train",
    limit: int | None = None,
    source: str = "swegym",
) -> list[Task]:
    """Convenience dispatcher: pick the offline file loader or the hub loader.

      * an existing local path            -> `load_swegym_file` (offline, no deps)
      * a known registry key (DATASETS)   -> resolve to its HF id + source, then `load_swegym_hf`
      * anything else                     -> treat it as a full HF dataset name, `load_swegym_hf`

    A registry key supplies its own `source` tag; an explicit `source` argument still wins for
    the local-file and full-name paths.
    """
    key = str(source_or_path)

    if Path(source_or_path).exists():
        return load_swegym_file(source_or_path, source)

    if key in DATASETS:
        hf_name, registry_source = get_dataset_ref(key)
        return load_swegym_hf(hf_name, split=split, limit=limit, source=registry_source)

    # Treat it as a full HF dataset name.
    return load_swegym_hf(key, split=split, limit=limit, source=source)
