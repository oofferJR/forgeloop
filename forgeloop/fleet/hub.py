"""Hugging Face Hub client — the fleet's front door for "here is the model I want".

A user provisioning a local worker has exactly one thing in their clipboard, and there is no telling
what it is: ``Qwen/Qwen3-8B-GGUF``, a browser URL with ``/blob/main/`` in the middle of it, an
``hf.co`` short link, an ``owner/repo:Q4_K_M`` shorthand, or the absolute path of a file they already
downloaded last week. :func:`parse_reference` accepts all of them and produces one
:class:`HubRef`, so every stage after it deals with a single normalized shape. That function is the
single highest-traffic surface in this module and is tested accordingly.

The rest of the module is a small read-only client for the public Hub API: search for repos, list
the GGUF files in one, group those files by quantization, and turn a (repo, file, revision) triple
into a download URL. It never downloads weights and never writes anything — resolution only.

**Transport.** Exactly the pattern already established in
:mod:`forgeloop.providers.openai_compatible`: ``requests`` is used if it happens to be importable
and stdlib ``urllib.request`` is used otherwise, so the fleet adds no dependency to a repo whose
only runtime deps are pydantic and pyyaml. That choice is buried behind
:meth:`HubClient._default_fetch`, and the whole of it is INJECTABLE: ``HubClient(fetch=...)`` takes
any ``(url, headers) -> (status, bytes)`` callable. Every test in ``tests/test_fleet_hub.py`` injects
one, which is why the suite is hermetic and finishes in milliseconds — there is no monkeypatching of
``urllib`` internals anywhere, and no test can accidentally reach the network.

**Offline-first.** ``FORGELOOP_OFFLINE`` (or ``HF_HUB_OFFLINE``, honoured because users of the wider
HF ecosystem already set it) makes every network method raise ``HubError`` *immediately*. This is
not a nicety: the failure mode it prevents is a laptop on a captive-portal wifi where a socket
connect neither succeeds nor fails for 75 seconds, repeated per API call, which looks exactly like
the tool having hung. Fail in microseconds with a message naming the variable instead.

**Errors.** Every non-200 becomes a :class:`HubError` (a ``FleetError``) carrying the status and a
prefix of the response body, because the Hub's own JSON error messages are usually the actual
explanation ("Repository not found", "Access to model X is restricted"). 401/403/404/429 get an
extra sentence of interpretation, since those four cover almost every real failure: no token, gated
repo, typo, rate limit. Retries are bounded and delegated to
:func:`forgeloop.providers.retry.with_retries` (transient 429/5xx and connection errors only) —
nothing here retries forever.

**Trust ranking.** :func:`rank_repos` answers "twelve people re-quantized this model, whose file
should I pull?" with a deliberately simple, deliberately editable heuristic: first-party GGUF from
the model's own author, then a NAMED allowlist of prolific quantizers, then everything else ordered
by popularity. Read :data:`KNOWN_QUANTIZERS`'s comment before treating that list as meaningful — it
is a convenience heuristic, not an endorsement and not a security control.

Honest limitations:

  * Sizes and hashes are whatever the API reports. ``sha256`` is populated ONLY from the LFS
    ``oid``/``sha256`` field (and only when it is 64 hex chars), never from a small file's git blob
    ``oid``, which is a SHA-1 of different bytes entirely and would be a dangerous thing to hand to
    a verifier as if it were a content hash.
  * The synthetic whole-model entry :meth:`HubClient.get_quantizations` builds for a sharded model
    sums the sizes of the shards the API actually listed. If the API listing is partial, the sum is
    a lower bound; nothing here can tell the difference.
  * No repo metadata is validated for truthfulness. A repo can claim any tag it likes, and
    ``downloads``/``likes`` are gameable. The ranking is a prior over sources, and like every other
    prior in this package it is labelled as one.
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote, urlencode, urlsplit

from forgeloop import __version__ as _FORGELOOP_VERSION
from forgeloop.fleet.quant import QUANT_NAMES, parse_quant, parse_shard, strip_shard_suffix
from forgeloop.fleet.quant import has as _known_quant
from forgeloop.fleet.security import HF_TOKEN_VARS as _HF_TOKEN_VARS
from forgeloop.fleet.types import FleetError, ModelFile
from forgeloop.providers.retry import with_retries

# =============================================================================================
# Module constants
# =============================================================================================
#: Public Hub. Overridable via ``HF_ENDPOINT``, which is the variable the official client uses and
#: which enterprise mirrors are already configured with.
DEFAULT_ENDPOINT = "https://huggingface.co"

#: Environment variables consulted for a bearer token, in priority order. Which names count as an
#: HF credential is owned by :data:`forgeloop.fleet.security.HF_TOKEN_VARS` — the same list the
#: sandbox sanitizer re-admits for the download step — so the set this client READS and the set
#: that survives sanitization cannot drift apart. They had: this module spelled the legacy
#: variable ``HUGGINGFACE_HUB_TOKEN``, which is not a Hugging Face variable at all (the real one
#: is ``HUGGING_FACE_HUB_TOKEN``, with the underscore), so a user whose only credential was the
#: legacy name had it carefully preserved through the sanitizer and then ignored here — an
#: anonymous request and a 401 on a gated repo.
TOKEN_ENV_VARS: Tuple[str, ...] = _HF_TOKEN_VARS

#: Environment variables that force offline mode. ``FORGELOOP_OFFLINE`` is ours (the fleet's naming
#: rule is FORGELOOP_* only); ``HF_HUB_OFFLINE`` is honoured because a user who set it meant it.
OFFLINE_ENV_VARS: Tuple[str, ...] = ("FORGELOOP_OFFLINE", "HF_HUB_OFFLINE")

#: Sent on every request. Naming the client and version is basic API hygiene — it is what lets the
#: other side attribute traffic and, if we ever misbehave, tell us rather than blanket-block us.
USER_AGENT = (
    f"forgeloop/{_FORGELOOP_VERSION} (forgeloop-fleet; "
    f"python/{platform.python_version()}; {platform.system() or 'unknown'})"
)

#: Sort fields the Hub's model search accepts. Validated rather than passed through, because a
#: typo'd sort is silently ignored by the API and returns arbitrary results that look plausible.
SORT_FIELDS: Tuple[str, ...] = ("downloads", "likes", "lastModified", "createdAt", "trendingScore")

# ---------------------------------------------------------------------------------------------
# EDITABLE HEURISTIC ALLOWLIST — NOT AN ENDORSEMENT AND NOT A SECURITY CONTROL.
#
# These are accounts that publish GGUF conversions of other people's models at high volume and with
# enough consistency that, absent a first-party GGUF, they are a reasonable default. That is the
# entire claim. It does not assert the files are correct, are not malicious, or are better than a
# community upload; it asserts only "if you have no other signal, start here". Users should feel
# free to edit this set, and any UI surfacing the ranking must say WHY a repo ranked where it did
# (see RepoScore.reasons) rather than presenting the order as authority.
#
# Lowercased owner names; matching is case-insensitive.
# ---------------------------------------------------------------------------------------------
KNOWN_QUANTIZERS: frozenset = frozenset({
    "bartowski",
    "thebloke",
    "unsloth",
    "qwen",
    "ggml-org",
    "mradermacher",
    "lmstudio-community",
})

#: Key used by :func:`group_files` for GGUF files whose name carries no recognizable quant tag.
#: They are kept rather than dropped: a repo with a single ``model.gguf`` is a real thing, and
#: silently returning "this repo has no quantizations" would be worse than saying "one, unlabelled".
UNKNOWN_QUANT = "UNKNOWN"

# URL path segments that mean "what follows is a revision, not part of the repo id".
_REF_MARKERS = frozenset({"blob", "resolve", "raw", "tree", "commit", "blame"})
_FILE_MARKERS = frozenset({"blob", "resolve", "raw"})

# Hosts we recognize as the Hub (scheme-less forms are accepted too, e.g. "hf.co/owner/repo").
_HUB_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"})

# A Hub owner/repo segment. The Hub is stricter than this; we are permissive on purpose and let the
# API reject what it dislikes, because a client-side rule that is too tight rejects valid repos.
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Windows drive-letter prefix ("C:\models" / "C:/models"), needed so the ":quant" suffix rule below
# never gets a chance to eat a drive letter.
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

_FetchFn = Callable[[str, Dict[str, str]], Tuple[int, bytes]]

__all__ = [
    "DEFAULT_ENDPOINT", "KNOWN_QUANTIZERS", "OFFLINE_ENV_VARS", "SORT_FIELDS", "TOKEN_ENV_VARS",
    "UNKNOWN_QUANT", "USER_AGENT",
    "HubClient", "HubError", "HubRef", "RepoScore",
    "group_files", "is_offline", "parse_reference", "rank_repos", "score_repo",
]


# =============================================================================================
# Errors and the offline guard
# =============================================================================================
class HubError(FleetError):
    """Any failure resolving a model reference against the Hub.

    Carries ``status`` (the HTTP status, or ``None`` for offline/parse/validation failures) and
    ``url``. ``status`` is deliberately named so that
    :func:`forgeloop.providers.retry.is_transient` can read it: a 429/5xx HubError is retried by
    :func:`~forgeloop.providers.retry.with_retries`, and everything else — including offline, where
    a retry is guaranteed to fail identically — is raised on the first attempt."""

    def __init__(self, message: str, *, status: Optional[int] = None, url: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.url = url


def _env_flag(name: str) -> bool:
    """True when env var ``name`` is set to something that means yes.

    Explicitly listing the false-y spellings matters: ``HF_HUB_OFFLINE=0`` is a thing people write
    to mean "definitely online", and treating any non-empty value as True would strand them."""
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_offline() -> bool:
    """True when the fleet must not touch the network (``FORGELOOP_OFFLINE`` / ``HF_HUB_OFFLINE``).

    Read at CALL time, not at import time, so a process can flip the flag (and so tests can set it
    with ``monkeypatch.setenv``) without re-importing the module."""
    return any(_env_flag(var) for var in OFFLINE_ENV_VARS)


def _offline_error(url: Optional[str] = None) -> HubError:
    """The one offline failure, with the variable that caused it named in the message."""
    culprit = next((v for v in OFFLINE_ENV_VARS if _env_flag(v)), OFFLINE_ENV_VARS[0])
    return HubError(
        f"offline: {culprit} is set, so the fleet will not contact the Hub. Unset it, or point "
        f"the reference at a local .gguf file or directory.",
        status=None,
        url=url,
    )


# =============================================================================================
# References
# =============================================================================================
@dataclass
class HubRef:
    """A normalized model reference — the single shape every later stage consumes.

    ``kind`` is one of:

    * ``"repo"``       — a Hub repository; the file still has to be chosen (by quant, by size).
    * ``"file"``       — one specific file in a Hub repository.
    * ``"local_file"`` — a ``.gguf`` on this machine. No network needed for anything.
    * ``"local_dir"``  — a directory on this machine (a downloaded repo, or a folder of shards).

    ``revision`` is a branch, tag or commit sha for the Hub kinds and is empty for the local ones,
    where it has no meaning. ``quant`` is filled in whenever the reference names one — either
    explicitly (``owner/repo:Q4_K_M``) or implicitly from a filename — and is ``None`` when the
    reference does not constrain it, which is the signal that the planner is free to choose."""

    kind: str
    repo_id: str = ""
    filename: Optional[str] = None
    revision: str = "main"
    quant: Optional[str] = None
    path: Optional[str] = None

    @property
    def is_local(self) -> bool:
        """True for ``local_file`` / ``local_dir`` — i.e. nothing here needs the network."""
        return self.kind in ("local_file", "local_dir")


def _looks_like_local_path(text: str) -> bool:
    """Heuristic: does this string want to be a filesystem path rather than a repo id?

    Applied only AFTER an existence check has failed, so it is answering "the file is not there —
    did the user nonetheless mean a path?". Saying yes produces a clear "no such file" downstream;
    saying no produces a confusing "repo not found" for a typo'd local path, so the bias is towards
    yes whenever the string carries any path-ness at all."""
    if _DRIVE_RE.match(text) or "\\" in text:
        return True
    if text.startswith(("~", "/", "./", "../")):
        return True
    if text.lower().endswith(".gguf"):
        # "owner/repo/blob/main/x.gguf" is a scheme-less Hub URL, not a path; everything else that
        # ends in .gguf and is not a two-segment repo id is a path.
        parts = [p for p in text.split("/") if p]
        return not any(p in _FILE_MARKERS for p in parts)
    return False


def _split_suffix(text: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Split ``owner/repo:Q4_K_M`` / ``owner/repo@sha`` into (base, quant, revision).

    ``@`` always means a revision. ``:`` is ambiguous by convention — Ollama-style tags are quants,
    but people also write ``:main`` — so it is resolved by ASKING THE QUANT REGISTRY: a recognized
    quant name becomes ``quant``, anything else becomes ``revision``. Only the final path segment is
    inspected, so a colon elsewhere (a scheme, a drive letter) cannot be mistaken for a tag."""
    base, quant, revision = text, None, None
    head, sep, tail = base.rpartition("/")
    segment = tail if sep else base
    if "@" in segment:
        seg, _, rev = segment.rpartition("@")
        if seg and rev:
            revision = rev
            segment = seg
            base = f"{head}/{seg}" if sep else seg
    if ":" in segment:
        seg, _, tag = segment.rpartition(":")
        if seg and tag:
            if _known_quant(tag):
                quant = tag.strip().upper()
            else:
                revision = tag
            base = f"{head}/{seg}" if sep else seg
    return base, quant, revision


def _validate_repo_id(repo_id: str) -> str:
    """Return ``repo_id`` unchanged, or raise HubError explaining the accepted forms.

    Accepts ``owner/repo`` and the bare canonical ids the Hub still hosts (``gpt2``,
    ``bert-base-uncased``). Rejects three-segment strings, empty segments and whitespace — every one
    of which is a paste that lost part of a URL, and all of which produce a far more confusing
    404 if allowed through to the API."""
    parts = repo_id.split("/")
    if len(parts) > 2 or not all(_SEGMENT_RE.match(p or "") for p in parts):
        raise HubError(
            f"cannot parse {repo_id!r} as a model reference. Accepted: 'owner/repo', "
            f"'owner/repo:Q4_K_M', a https://huggingface.co/... URL, a local .gguf path, "
            f"or a local directory."
        )
    return repo_id


def _from_url(text: str) -> HubRef:
    """Parse a Hub URL (with or without scheme) into a :class:`HubRef`.

    Handles the three shapes a browser produces — the repo page, ``/tree/<rev>/<subdir>`` and
    ``/blob|resolve|raw/<rev>/<path>`` — plus query strings and fragments, which are dropped. A
    ``/tree/`` URL that points at a quant subfolder keeps the quant, because that subfolder layout
    is exactly how the big sharded repos are organized."""
    raw = text if "://" in text else f"https://{text}"
    parts_url = urlsplit(raw)
    host = (parts_url.hostname or "").lower()
    if host not in _HUB_HOSTS:
        raise HubError(
            f"{text!r} is not a Hugging Face URL (host {host or '?'!r}). Expected one of: "
            f"{', '.join(sorted(_HUB_HOSTS))}."
        )
    segments = [p for p in parts_url.path.split("/") if p]
    if not segments:
        raise HubError(f"{text!r} has no repository path (expected .../owner/repo)")
    if len(segments) >= 2 and segments[1] not in _REF_MARKERS:
        repo_id, rest = f"{segments[0]}/{segments[1]}", segments[2:]
    else:
        repo_id, rest = segments[0], segments[1:]
    _validate_repo_id(repo_id)

    if rest and rest[0] in _FILE_MARKERS:
        revision = rest[1] if len(rest) > 1 else "main"
        filename = "/".join(rest[2:])
        if filename:
            return HubRef(kind="file", repo_id=repo_id, filename=filename, revision=revision,
                          quant=parse_quant(filename))
        return HubRef(kind="repo", repo_id=repo_id, revision=revision)
    if rest and rest[0] == "tree":
        revision = rest[1] if len(rest) > 1 else "main"
        subdir = "/".join(rest[2:])
        return HubRef(kind="repo", repo_id=repo_id, revision=revision,
                      quant=parse_quant(subdir) if subdir else None)
    return HubRef(kind="repo", repo_id=repo_id, revision="main")


def parse_reference(text: str) -> HubRef:
    """Turn anything a user might paste into one :class:`HubRef`. The fleet's front door.

    Accepted, in the order they are tried:

    1. A Hub URL — ``https://huggingface.co/owner/repo``, ``.../blob/main/model-Q4_K_M.gguf``,
       ``.../resolve/<sha>/...``, ``.../tree/main/Q4_K_M``, or the scheme-less ``hf.co/owner/repo``.
       Query strings (``?download=true``) and fragments are discarded.
    2. An existing local path — a directory becomes ``local_dir``, a file becomes ``local_file``.
       **An existing path wins over a repo id of the same spelling**, because a thing on your disk
       is unambiguously what you meant.
    3. A path-shaped string that does NOT exist (``C:\\models\\x.gguf``, ``./x.gguf``, ``~/m.gguf``)
       — also ``local_file``, as long as it names a ``.gguf``; the stage that opens the file gives
       a far better error than "repository not found" would. A path-shaped string with no ``.gguf``
       and no directory on disk is unclassifiable and raises.
    4. ``owner/repo``, optionally suffixed ``:Q4_K_M`` (a recognized quant), ``:some-branch`` or
       ``@<sha>`` (anything unrecognized is treated as a revision), or a bare canonical id.

    Raises :class:`HubError` — never returns a half-parsed ref — with a message listing the accepted
    forms. Purely local and side-effect free apart from the ``exists()`` probe in step 2: no
    network, no offline guard needed, and it works with ``FORGELOOP_OFFLINE`` set."""
    raw = str(text or "").strip().strip('"').strip("'").strip()
    if not raw:
        raise HubError("empty model reference: expected 'owner/repo', a Hub URL, or a local path")

    lowered = raw.lower()
    if lowered.startswith(("http://", "https://")) or any(
        lowered.startswith(h + "/") for h in _HUB_HOSTS
    ):
        return _from_url(raw)

    # An existing path is unambiguous. expanduser first so "~/models" works.
    candidate = Path(raw).expanduser()
    try:
        exists, is_dir = candidate.exists(), candidate.is_dir()
    except OSError:  # pragma: no cover - e.g. a path too long for the platform
        exists, is_dir = False, False
    if exists:
        if is_dir:
            return HubRef(kind="local_dir", revision="", path=str(candidate))
        return HubRef(kind="local_file", revision="", path=str(candidate),
                      filename=candidate.name, quant=parse_quant(str(candidate)))

    if _looks_like_local_path(raw):
        # A path-shaped string that is not there. If it names a .gguf we still return a
        # ``local_file``: the extension is an unambiguous statement of intent, and the stage that
        # opens the file produces a far better error than we could here. Anything else — a
        # directory that does not exist — we cannot classify, and saying so is more useful than
        # guessing "file".
        if raw.lower().endswith(".gguf"):
            return HubRef(kind="local_file", revision="", path=str(candidate),
                          filename=candidate.name, quant=parse_quant(str(candidate)))
        raise HubError(
            f"no such file or directory: {candidate} — it looks like a filesystem path but does "
            f"not exist. If you meant a Hub repository, write it as 'owner/repo'."
        )

    base, quant, revision = _split_suffix(raw)
    repo_id = _validate_repo_id(base.strip("/"))
    return HubRef(kind="repo", repo_id=repo_id, revision=revision or "main", quant=quant)


# =============================================================================================
# File grouping (pure, no network — the testable core of get_quantizations)
# =============================================================================================
def _quant_rank(name: str) -> Tuple[int, str]:
    """Sort key placing known quants in registry order (best bits-per-weight first), unknown last."""
    try:
        return (QUANT_NAMES.index(name), name)
    except ValueError:
        return (len(QUANT_NAMES), name)


def group_files(files: Iterable[ModelFile]) -> Dict[str, List[ModelFile]]:
    """Group GGUF files by quant tag, collapsing each shard set into ONE whole-model entry.

    A sharded model is N files that are useless individually, so returning them individually would
    make every consumer re-derive the same grouping and, worse, invite a "this 70B Q4_K_M is 4.7 GB"
    display bug. Instead each ``-00001-of-00009`` family collapses into a synthetic
    :class:`~forgeloop.fleet.types.ModelFile` whose:

    * ``filename`` is the FIRST shard — which is what you actually pass to ``llama-server -m``,
      since llama.cpp discovers the siblings itself;
    * ``size_bytes`` is the SUM over the shards the caller handed us (a lower bound if the listing
      was partial — nothing here can detect a missing shard beyond comparing the count, so the
      count is reflected honestly in ``shard_total``);
    * ``sha256`` is ``None``, because a set of files does not have one content hash. Verifying a
      sharded download means verifying each shard, and the per-shard hashes are still available
      from :meth:`HubClient.list_files`.

    Grouping is keyed on the full path with the shard suffix stripped, so the same quant appearing
    in two different subfolders stays two entries. Unlabelled files land under
    :data:`UNKNOWN_QUANT`. Output ordering is deterministic: quants best-first by registry order,
    files by name."""
    buckets: Dict[str, Dict[str, List[ModelFile]]] = {}
    for f in files:
        quant = (f.quant or UNKNOWN_QUANT).upper()
        family = strip_shard_suffix(f.filename)
        buckets.setdefault(quant, {}).setdefault(family, []).append(f)

    out: Dict[str, List[ModelFile]] = {}
    for quant in sorted(buckets, key=_quant_rank):
        entries: List[ModelFile] = []
        for family in sorted(buckets[quant]):
            group = sorted(buckets[quant][family], key=lambda m: (m.shard_index or 0, m.filename))
            if len(group) == 1 and not group[0].is_sharded:
                entries.append(group[0])
                continue
            first = group[0]
            entries.append(ModelFile(
                repo_id=first.repo_id,
                filename=first.filename,
                size_bytes=sum(int(m.size_bytes or 0) for m in group),
                sha256=None,
                quant=first.quant,
                shard_index=1,
                shard_total=first.shard_total if first.shard_total else len(group),
            ))
        out[quant] = sorted(entries, key=lambda m: m.filename)
    return out


# =============================================================================================
# Trust ranking
# =============================================================================================
@dataclass
class RepoScore:
    """Why one repo ranked where it did — the explanation :func:`rank_repos` owes the user.

    ``tier`` is ``"official"`` / ``"known_quantizer"`` / ``"community"``; ``score`` is a total order
    within and across tiers (tier dominates by construction); ``reasons`` is human-readable and is
    meant to be printed next to the choice. Every number in here is a HEURISTIC — see
    :data:`KNOWN_QUANTIZERS`."""

    repo_id: str
    tier: str = "community"
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)


_TIER_WEIGHT = {"official": 300.0, "known_quantizer": 200.0, "community": 100.0}


def _repo_id_of(repo: Any) -> str:
    """The repo id out of a search hit (``id``, else ``modelId``), or a bare string."""
    if isinstance(repo, str):
        return repo
    if isinstance(repo, dict):
        for key in ("id", "modelId", "model_id"):
            val = repo.get(key)
            if isinstance(val, str) and val:
                return val
    return ""


def _norm(text: str) -> str:
    """Lowercase and strip every non-alphanumeric character.

    Owner and model spellings differ only in punctuation far too often ("meta-llama" vs
    "MetaLlama", "Qwen3-8B" vs "qwen3_8b") for a raw string comparison to be useful."""
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _int_of(value: Any) -> int:
    """Best-effort non-negative int from untrusted JSON (``None``/garbage -> 0)."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def score_repo(repo: Any, model_name: str) -> RepoScore:
    """Score one candidate repo against the model the user asked for.

    The preference order the fleet implements, highest first:

    1. **First-party.** The repo owner is the model's own author (``Qwen`` publishing
       ``Qwen/Qwen3-8B-GGUF`` for ``Qwen/Qwen3-8B``), detected either by matching the requested
       owner or by the model name starting with the owner's name when the user gave no owner.
    2. **A recognized quantizer** — :data:`KNOWN_QUANTIZERS`, an editable heuristic allowlist.
    3. **Everything else**, ordered by how closely the name matches and then by popularity.

    Popularity contributes on a LOG scale and is capped, so a repo with ten million downloads cannot
    outrank a better-matching one on volume alone — downloads measure how long something has been
    popular, not whether it is the file you want. A gated repo is penalized, because it cannot be
    fetched at all without the user accepting terms in a browser first; that is a real cost, not a
    quality judgement."""
    repo_id = _repo_id_of(repo)
    owner, _, name = repo_id.partition("/")
    if not name:
        owner, name = "", repo_id
    meta = repo if isinstance(repo, dict) else {}
    reasons: List[str] = []

    want_owner, _, want_name = str(model_name or "").partition("/")
    if not want_name:
        want_owner, want_name = "", str(model_name or "")

    tier = "community"
    if owner and want_owner and _norm(owner) == _norm(want_owner):
        tier = "official"
        reasons.append(f"first-party: published by the model's own author ({owner})")
    elif owner and not want_owner and want_name and _norm(want_name).startswith(_norm(owner)):
        tier = "official"
        reasons.append(f"first-party: repo owner {owner!r} matches the model name")
    elif owner.lower() in KNOWN_QUANTIZERS:
        tier = "known_quantizer"
        reasons.append(f"recognized quantizer {owner!r} (heuristic allowlist, not an endorsement)")
    else:
        reasons.append("community upload (no first-party or allowlisted source matched)")

    score = _TIER_WEIGHT[tier]

    ratio = SequenceMatcher(None, _norm(want_name), _norm(name)).ratio() if want_name else 0.0
    score += 40.0 * ratio
    if ratio >= 0.85:
        reasons.append("name closely matches the requested model")

    downloads, likes = _int_of(meta.get("downloads")), _int_of(meta.get("likes"))
    score += min(60.0, 10.0 * math.log10(1 + downloads))
    score += min(20.0, 5.0 * math.log10(1 + likes))
    if downloads or likes:
        reasons.append(f"{downloads} downloads, {likes} likes (log-scaled, capped)")

    if bool(meta.get("gated")):
        score -= 25.0
        reasons.append("gated: needs terms accepted in a browser before it can be downloaded")

    return RepoScore(repo_id=repo_id, tier=tier, score=round(score, 4), reasons=reasons)


def rank_repos(repos: Sequence[Any], model_name: str) -> List[Any]:
    """Order candidate repos best-first for ``model_name``. Returns the SAME objects, reordered.

    Ties break on downloads, then likes, then repo id, so the result is a total order and identical
    on every run — the fleet's ranking path must never wobble between invocations. See
    :func:`score_repo` for the preference being implemented and
    :meth:`HubClient.search_models` for where the input usually comes from."""
    scored = [(score_repo(r, model_name), r) for r in repos]

    def key(item: Tuple[RepoScore, Any]) -> Tuple[float, int, int, str]:
        rs, repo = item
        meta = repo if isinstance(repo, dict) else {}
        return (-rs.score, -_int_of(meta.get("downloads")), -_int_of(meta.get("likes")), rs.repo_id)

    return [repo for _, repo in sorted(scored, key=key)]


# =============================================================================================
# The client
# =============================================================================================
class HubClient:
    """Read-only Hugging Face Hub client: search, inspect, list files, resolve URLs.

    Every network method funnels through :meth:`_json`, which (a) refuses to run at all when
    :func:`is_offline`, (b) calls the INJECTED ``fetch`` callable, (c) turns any non-200 into a
    :class:`HubError` with the status and a body prefix, and (d) retries only transient failures, a
    bounded number of times. Nothing else in the class touches the network, which is what makes the
    whole test suite hermetic: inject ``fetch`` and the class is a pure function of its inputs.

    ``fetch`` is ``(url, headers) -> (status_code, body_bytes)``. Note the contract: an HTTP error
    is a RETURN VALUE, not an exception. Transport failures (DNS, refused connection, timeout) are
    still exceptions, and are the ones :func:`~forgeloop.providers.retry.with_retries` retries."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        token: Optional[str] = None,
        *,
        fetch: Optional[_FetchFn] = None,
        timeout: float = 30.0,
        user_agent: str = USER_AGENT,
        retries: int = 3,
        retry_base_delay: float = 0.5,
    ) -> None:
        """``endpoint`` defaults to ``HF_ENDPOINT`` then the public Hub; ``token`` to the first of
        :data:`TOKEN_ENV_VARS` that is set. Pass ``token=""`` to force anonymous access even when the
        environment has one — useful for reproducing what an unauthenticated user sees.

        ``retry_base_delay`` exists so tests can set it to 0.0: the retry path is worth covering,
        and a suite that sleeps 1.5 real seconds to cover it will get deleted by the next person."""
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        if token is None:
            token = next((os.environ.get(v) for v in TOKEN_ENV_VARS if os.environ.get(v)), None)
        self.token = (token or "").strip() or None
        self.fetch: _FetchFn = fetch or self._default_fetch
        self.timeout = float(timeout)
        self.user_agent = user_agent
        if int(retries) < 1:
            raise ValueError(f"HubClient: retries must be >= 1 (got {retries!r})")
        self.retries = int(retries)
        self.retry_base_delay = float(retry_base_delay)

    # -- transport ----------------------------------------------------------------------------
    def headers(self) -> Dict[str, str]:
        """Request headers: JSON, our User-Agent, and a bearer token when one is configured."""
        out = {"Accept": "application/json", "User-Agent": self.user_agent}
        if self.token:
            out["Authorization"] = f"Bearer {self.token}"
        return out

    def _default_fetch(self, url: str, headers: Dict[str, str]) -> Tuple[int, bytes]:
        """``requests`` if importable, else stdlib ``urllib.request``.

        Mirrors :mod:`forgeloop.providers.openai_compatible` exactly, including the reason: the
        fleet must add no dependency, but must also not be worse than the rest of the repo on a
        machine where ``requests`` happens to exist. Only the IMPORT is guarded — a live requests
        failure is not silently retried through urllib, it propagates.

        HTTP error statuses are RETURNED (with their body, which is where the Hub puts its
        explanation), never raised; connection-level failures propagate to the retry wrapper."""
        try:
            import requests  # type: ignore
        except ImportError:
            pass  # No `requests` -> stdlib path below.
        else:
            resp = requests.get(url, headers=headers, timeout=self.timeout)
            return int(resp.status_code), resp.content or b""

        import urllib.error
        import urllib.request

        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return int(getattr(r, "status", 200) or 200), r.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read()
            except Exception:  # pragma: no cover - body already consumed
                body = b""
            return int(exc.code), body or b""

    @staticmethod
    def _body_prefix(body: bytes, limit: int = 200) -> str:
        """A one-line, length-capped, encoding-safe excerpt of a response body for an error message.

        Newlines are collapsed because these end up in single-line CLI errors, and decoding is
        ``errors="replace"`` because an error body is exactly where invalid UTF-8 shows up (a proxy
        interstitial, a gzipped page mislabelled) and a UnicodeDecodeError while REPORTING an error
        is the worst possible failure mode."""
        text = (body or b"")[: limit * 4].decode("utf-8", errors="replace")
        text = " ".join(text.split())
        return text[:limit]

    def _http_error(self, status: int, body: bytes, url: str) -> HubError:
        """Build the HubError for a non-200, with an interpretation for the four common statuses."""
        hint = {
            401: " (authentication required or the token is invalid — set HF_TOKEN)",
            403: " (access denied: the repo is gated or private — accept its terms on the Hub, or "
                 "set HF_TOKEN to an account that can read it)",
            404: " (no such repository, file or revision — or it is private and the token cannot "
                 "see it)",
            429: " (rate limited by the Hub)",
        }.get(int(status), "")
        return HubError(
            f"Hub request failed: HTTP {status}{hint} for {url}: {self._body_prefix(body)}",
            status=int(status),
            url=url,
        )

    def _json(self, url: str) -> Any:
        """GET ``url`` and return parsed JSON. The single choke point for offline, errors, retries.

        A 200 with an unparseable body raises a non-transient HubError: it is a proxy or a broken
        mirror, and retrying it just wastes the user's time to arrive at the same place."""
        if is_offline():
            raise _offline_error(url)

        def attempt() -> Any:
            status, body = self.fetch(url, self.headers())
            if int(status) != 200:
                raise self._http_error(int(status), body, url)
            try:
                return json.loads((body or b"").decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise HubError(
                    f"Hub returned HTTP 200 with a body that is not JSON for {url}: "
                    f"{self._body_prefix(body)}",
                    status=200,
                    url=url,
                ) from exc

        return with_retries(attempt, attempts=self.retries, base_delay=self.retry_base_delay)

    # -- URLs ---------------------------------------------------------------------------------
    def _api_url(self, path: str, params: Optional[Sequence[Tuple[str, Any]]] = None) -> str:
        """Compose ``{endpoint}/api/{path}`` with an ORDERED query string.

        Ordered, not dict-ordered-by-accident, because these URLs are used as cache keys later and a
        query string that permutes between runs would silently multiply the cache."""
        url = f"{self.endpoint}/api/{path.lstrip('/')}"
        if params:
            pairs = [(k, v) for k, v in params if v is not None and v != []]
            if pairs:
                url = f"{url}?{urlencode(pairs, doseq=True)}"
        return url

    def resolve_url(self, repo_id: str, filename: str, revision: str = "main") -> str:
        """The download URL for one file: ``{endpoint}/{repo}/resolve/{revision}/{filename}``.

        Pure string composition — no network, works offline. ``revision`` may be a branch, tag or
        commit sha; pinning to a sha (see :meth:`resolve_revision`) is what makes a download
        reproducible, since ``main`` moves. Path separators inside ``filename`` are preserved so
        the quant-subfolder layout resolves, but every other character is percent-encoded."""
        repo = _validate_repo_id(str(repo_id or "").strip("/"))
        name = str(filename or "").strip().lstrip("/")
        if not name:
            raise HubError(f"resolve_url({repo_id!r}): filename must not be empty")
        rev = str(revision or "main").strip() or "main"
        return f"{self.endpoint}/{repo}/resolve/{quote(rev, safe='')}/{quote(name, safe='/')}"

    # -- API calls ----------------------------------------------------------------------------
    def search_models(
        self,
        query: str,
        *,
        limit: int = 20,
        gguf: bool = True,
        sort: Optional[str] = "downloads",
        author: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Search Hub models, returning the RAW hit dicts (id, downloads, likes, tags, gated, ...).

        ``gguf=True`` adds the ``gguf`` filter, which is almost always what the fleet wants: a repo
        of safetensors is not something llama.cpp can serve, and surfacing it as a candidate wastes
        the user's attention. Set it False to see everything (e.g. to tell a user "this exists but
        only as safetensors — it would need converting").

        Results come back in the API's order; feed them to :func:`rank_repos` to apply the fleet's
        trust preference. ``sort`` is validated against :data:`SORT_FIELDS` because the API silently
        ignores an unknown sort key, which looks like working code producing arbitrary results."""
        q = str(query or "").strip()
        if not q and not author and not tags:
            raise HubError("search_models: needs a query, an author, or at least one tag")
        n = int(limit)
        if n < 1:
            raise ValueError(f"search_models: limit must be >= 1 (got {limit!r})")
        if sort is not None and sort not in SORT_FIELDS:
            raise ValueError(
                f"search_models: sort must be one of {', '.join(SORT_FIELDS)} (got {sort!r})"
            )
        filters: List[str] = (["gguf"] if gguf else []) + [str(t) for t in (tags or [])]
        params: List[Tuple[str, Any]] = [("search", q or None), ("author", author or None),
                                         ("filter", filters), ("limit", n)]
        if sort:
            params += [("sort", sort), ("direction", -1)]
        payload = self._json(self._api_url("models", params))
        if not isinstance(payload, list):
            raise HubError(
                f"search_models({q!r}): expected a JSON list of models, got "
                f"{type(payload).__name__}"
            )
        return [p for p in payload if isinstance(p, dict)]

    def get_model(self, repo_id: str) -> Dict[str, Any]:
        """Raw model info: ``siblings``, ``tags``, ``gated``, ``downloads``, ``likes``, ``sha``...

        Requested with ``blobs=true`` so the ``siblings`` entries carry ``size`` and ``lfs``
        instead of just a filename — without it the response is useless for capacity planning, and
        the fleet would have to make a second call per repo to learn how big anything is."""
        repo = _validate_repo_id(str(repo_id or "").strip("/"))
        payload = self._json(self._api_url(f"models/{repo}", [("blobs", "true")]))
        if not isinstance(payload, dict):
            raise HubError(
                f"get_model({repo!r}): expected a JSON object, got {type(payload).__name__}"
            )
        return payload

    def list_files(
        self, repo_id: str, revision: str = "main", gguf_only: bool = True
    ) -> List[ModelFile]:
        """List a repo's files as :class:`~forgeloop.fleet.types.ModelFile` records, sizes included.

        Uses the ``/tree/{revision}?recursive=true`` endpoint, because it is revision-aware and
        always carries sizes. If the tree endpoint 404s — some mirrors and older self-hosted Hub
        deployments do not implement it — it falls back to the model-info ``siblings`` list, which
        describes the default revision only. Both shapes are parsed by the same code
        (:meth:`_files_from_payload`), since both use ``size`` / ``lfs.size`` / ``lfs.oid``.

        ``gguf_only`` is the default because a llama.cpp fleet cannot serve anything else; pass
        False to see the whole repo (which is how you discover a safetensors-only repo, and can
        then say so instead of reporting "no files")."""
        repo = _validate_repo_id(str(repo_id or "").strip("/"))
        rev = str(revision or "main").strip() or "main"
        tree_url = self._api_url(f"models/{repo}/tree/{quote(rev, safe='')}",
                                 [("recursive", "true")])
        try:
            payload = self._json(tree_url)
        except HubError as exc:
            if exc.status != 404:
                raise
            payload = self.get_model(repo)
        return self._files_from_payload(repo, payload, gguf_only=gguf_only)

    @staticmethod
    def _files_from_payload(repo_id: str, payload: Any, gguf_only: bool = True) -> List[ModelFile]:
        """Parse either a tree listing (a list) or a model-info object (``siblings``) into files.

        Size precedence is ``lfs.size`` then ``size``: for an LFS file the top-level ``size`` is
        sometimes the size of the *pointer* (a few hundred bytes), and using it would make a 40 GB
        model look like it fits anywhere. ``sha256`` is taken ONLY from the LFS block, and only when
        it is 64 hex characters — a non-LFS entry's ``oid`` is a git blob SHA-1 over different bytes
        and must never be handed to a verifier as a content hash. Output is sorted by filename so
        the listing is deterministic regardless of API ordering."""
        if isinstance(payload, dict):
            entries = payload.get("siblings") or []
        elif isinstance(payload, list):
            entries = payload
        else:
            raise HubError(
                f"list_files({repo_id!r}): unexpected payload type {type(payload).__name__}"
            )

        out: List[ModelFile] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("type") or "").lower() == "directory":
                continue
            name = entry.get("rfilename") or entry.get("path")
            if not isinstance(name, str) or not name:
                continue
            if gguf_only and not name.lower().endswith(".gguf"):
                continue
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
            size = lfs.get("size")
            if size is None:
                size = entry.get("size")
            oid = lfs.get("sha256") or lfs.get("oid")
            is_sha256 = isinstance(oid, str) and re.fullmatch(r"[0-9a-fA-F]{64}", oid) is not None
            sha = oid.lower() if is_sha256 else None
            index, total = parse_shard(name)
            out.append(ModelFile(
                repo_id=repo_id,
                filename=name,
                size_bytes=_int_of(size),
                sha256=sha,
                quant=parse_quant(name),
                shard_index=index,
                shard_total=total,
            ))
        return sorted(out, key=lambda m: m.filename)

    def get_quantizations(self, repo_id: str, revision: str = "main") -> Dict[str, List[ModelFile]]:
        """Quant tag -> whole-model entries, best quant first. Shard sets are SUMMED into one entry.

        This is the call that answers "what can I actually download from this repo, and how big is
        each option?" — the input to the feasibility stage. See :func:`group_files` for the grouping
        rules and for why a sharded set becomes a single synthetic entry pointing at shard 1."""
        return group_files(self.list_files(repo_id, revision=revision, gguf_only=True))

    def resolve_revision(self, repo_id: str, revision: str = "main") -> str:
        """Resolve a branch/tag to the commit sha it currently points at.

        Why bother: ``main`` moves. A benchmark cached against "Qwen/X @ main" is worthless the day
        the repo is re-uploaded, and a download pinned to a sha is reproducible while one pinned to
        a branch is not. Falls back to the plain model endpoint if the revision endpoint 404s, and
        **returns the requested revision unchanged when the API gives no ``sha``** rather than
        inventing one — an unresolvable revision is a known-unknown, and the caller can still use
        the branch name; it just does not get reproducibility."""
        repo = _validate_repo_id(str(repo_id or "").strip("/"))
        rev = str(revision or "main").strip() or "main"
        try:
            payload = self._json(self._api_url(f"models/{repo}/revision/{quote(rev, safe='')}"))
        except HubError as exc:
            if exc.status != 404:
                raise
            payload = self.get_model(repo)
        sha = payload.get("sha") if isinstance(payload, dict) else None
        return sha if isinstance(sha, str) and sha else rev
