"""Fleet security — every model repo is untrusted input, and a weight file is not a program.

A model download is a stranger's files landing in a directory on the user's machine, and some of
those file formats are literally "run this code". The Python pickle formats (``.bin``, ``.pt``,
``.pth``, ``.ckpt``) execute arbitrary constructor calls on load — that is not a bug in an
implementation, it is what the format IS. ``trust_remote_code=True`` does the same thing more
politely: it imports the repo's own ``modeling_*.py`` into your interpreter. So this module exists
to answer one question before anything is loaded: *does this repo contain anything that runs?*

What it does:

* :func:`scan_repo_files` produces a :class:`ScanReport` over a file listing — which can come from a
  hub API response, a catalog entry or a directory on disk, so the check runs BEFORE the download as
  well as after it. It flags pickle formats, host executables and scripts, symlinks that point
  outside the model directory, archives, and anything that would require ``trust_remote_code``.
* :func:`is_safe_format` names the two formats that are pure data: **GGUF** and **safetensors**.
  Both are load-by-mmap tensor containers with no code path. Everything else is at best unexamined.
* :func:`explain` turns the report into a warning a non-technical user can act on, because a risk
  report nobody understands is a risk report nobody acts on.
* :func:`trust_remote_code_allowed` is **default-deny** and takes an explicit opt-in.
* :func:`sandbox_env` builds the minimal environment handed to a launched runtime process.

**What this is NOT — read this before trusting it.** ForgeLoop already draws exactly one line about
isolation, and this module sits on the same side of it as ``LocalSandbox``. From the README:
*"LocalSandbox is NOT a security boundary. It runs commands on the host (no fs/network isolation)
... LocalSandbox is not an isolation boundary — DockerSandbox is."* :func:`sandbox_env` is the same
kind of thing: **hygiene, not containment.** It reduces what a compromised runtime can trivially
scoop up — it does not stop anything. The launched process still runs as the user, on the user's
filesystem, with the user's network. It can read ``~/.ssh/id_rsa`` whether or not ``SSH_AUTH_SOCK``
was in its environment; in fact :func:`sandbox_env` *keeps* ``HOME``, because a runtime that cannot
find its home directory does not start — and ``HOME`` is where the credentials live. That single
concession is the clearest possible demonstration that this is defense in depth and nothing more.
A process that must not be trusted needs a real boundary: a container, the way ``DockerSandbox``
gives the verifier one. The right response to a DANGEROUS scan is not "sandbox the environment", it
is "do not run this model".

**Honest limits of the scan itself.** It is a NAME- and METADATA-level check. It does not open
weight files, does not disassemble pickles, does not scan for known-malicious payloads, and cannot
detect a backdoor trained into the weights themselves (which no file scan can). A repo that passes
this scan is one that contains no file we can identify as executable — that is a real and useful
guarantee, and it is a much weaker statement than "safe".
"""
from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Mapping as _ABCMapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from forgeloop.fleet.types import ModelFile
from forgeloop.fleet.util import join_nonempty

# =============================================================================================
# Formats
# =============================================================================================
#: The only two static tensor containers the fleet treats as data. GGUF and safetensors are both
#: header + raw tensor bytes, loaded by mmap, with no deserialization of code objects anywhere in
#: the path. Everything not on this list is, at best, a format we have not audited.
SAFE_EXTENSIONS: Tuple[str, ...] = (".gguf", ".safetensors")

#: Formats that are Python pickles, or contain one. Loading any of these calls ``__reduce__`` on
#: whatever the author put inside, which is arbitrary code execution by design — ``torch.load`` has
#: shipped a warning about it for years. ``.bin`` is here because ``pytorch_model.bin`` is the
#: single most common weight file on the hub and it is a pickle.
PICKLE_EXTENSIONS: Tuple[str, ...] = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".npy",
                                      ".npz", ".joblib", ".dill", ".msgpack")

#: Files the host will execute directly. A weights repo has no innocent reason to ship a Windows
#: DLL or a shell wrapper, so these are flagged at the highest level even in isolation.
BINARY_EXTENSIONS: Tuple[str, ...] = (".exe", ".dll", ".so", ".dylib", ".com", ".scr", ".msi",
                                      ".bat", ".cmd", ".ps1", ".vbs", ".jar", ".app")

#: Interpreted scripts. Flagged one level lower than a native binary because a ``.py`` sitting in a
#: directory does nothing until something imports it — unless it matches
#: :data:`REMOTE_CODE_PATTERNS`, in which case ``transformers`` will import it FOR you.
SCRIPT_EXTENSIONS: Tuple[str, ...] = (".py", ".pyc", ".pyo", ".sh", ".bash", ".zsh", ".fish",
                                      ".pl", ".rb", ".lua")

#: Archives. Not executable themselves, but they are the classic way to smuggle one past a
#: name-based check, and extracting a tar with ``../`` entries writes outside the target directory.
ARCHIVE_EXTENSIONS: Tuple[str, ...] = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
                                       ".rar", ".zst", ".lz4", ".whl")

#: Files that are ordinary companions to a set of weights: configuration, tokenizers, licences,
#: documentation. Matched as glob patterns against the BASENAME. Present so the report can stay
#: quiet about the twelve boring files in every repo and loud about the one that is not.
BENIGN_PATTERNS: Tuple[str, ...] = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "vocab.txt",
    "preprocessor_config.json", "chat_template.json", "chat_template.jinja", "*.jinja",
    "*.md", "*.txt", "LICENSE*", "NOTICE*", ".gitattributes", ".gitignore",
    "*.model", "*.spm", "*.tiktoken", "*.safetensors.index.json", "*.json.index",
    "model.safetensors.index.json", "*.png", "*.jpg", "*.jpeg", "*.svg", "*.gif",
)

#: Filenames ``transformers`` will import when ``trust_remote_code=True``. These are the actual
#: mechanism of remote code execution on the hub: the repo ships a class, the config points at it,
#: and loading the model runs it. Matched against the basename.
REMOTE_CODE_PATTERNS: Tuple[str, ...] = (
    "modeling_*.py", "configuration_*.py", "tokenization_*.py", "processing_*.py",
    "image_processing_*.py", "feature_extraction_*.py", "video_processing_*.py",
    "*_modeling.py", "custom_*.py",
)

#: The key in ``config.json`` that wires a repo's own classes into the loader. Its presence means
#: the model CANNOT be loaded by ``transformers`` without ``trust_remote_code=True``.
AUTO_MAP_KEY = "auto_map"

#: Explicit per-run opt-in for remote code. FORGELOOP_-prefixed, like every other fleet switch.
TRUST_REMOTE_CODE_ENV = "FORGELOOP_TRUST_REMOTE_CODE"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


# =============================================================================================
# Risk model
# =============================================================================================
class RiskLevel(str, Enum):
    """How much of a problem a file (or a whole repo) is.

    Three levels, not five, because the user only has three responses available: use it, look at it
    first, or do not use it.

    * ``SAFE``      — nothing found that can execute. Data files only.
    * ``CAUTION``   — nothing that runs on its own, but something we could not vouch for: an
                      unrecognised extension, a script that only runs if invoked, an archive.
    * ``DANGEROUS`` — a file that executes code as part of being loaded, or a host binary, or a
                      symlink escaping the model directory. Default action is to refuse."""

    SAFE = "safe"
    CAUTION = "caution"
    DANGEROUS = "dangerous"


_LEVEL_ORDER: Dict[str, int] = {RiskLevel.SAFE.value: 0, RiskLevel.CAUTION.value: 1,
                               RiskLevel.DANGEROUS.value: 2}


def max_level(levels: Iterable[RiskLevel]) -> RiskLevel:
    """The worst level in ``levels`` (``SAFE`` for an empty iterable).

    A repo's risk is its worst file, never an average. Averaging would let nineteen safe files
    dilute one pickle, which is precisely backwards: the attacker only needs the one."""
    worst = RiskLevel.SAFE
    for level in levels:
        if _LEVEL_ORDER[level.value] > _LEVEL_ORDER[worst.value]:
            worst = level
    return worst


# Finding kinds. Short stable slugs so a caller can branch on them without string-matching prose.
KIND_PICKLE = "pickle"
KIND_BINARY = "executable"
KIND_SCRIPT = "script"
KIND_REMOTE_CODE = "remote_code"
KIND_ARCHIVE = "archive"
KIND_SYMLINK_ESCAPE = "symlink_escape"
KIND_UNKNOWN_FORMAT = "unknown_format"


@dataclass
class Finding:
    """One thing found in one file. ``advice`` is what the user should DO about it.

    Findings carry their own advice rather than leaving :func:`explain` to switch on ``kind``,
    because the advice for "this is a pickle" ("ask for the GGUF build") is specific knowledge that
    belongs next to the rule that produced the finding."""

    path: str = ""
    kind: str = ""
    level: RiskLevel = RiskLevel.CAUTION
    detail: str = ""
    advice: str = ""


@dataclass
class ScanReport:
    """The verdict on a set of files.

    ``requires_trust_remote_code`` is separate from the findings list because it is a different KIND
    of statement: not "this file is suspicious" but "this model cannot be loaded at all without
    handing the repo your interpreter". A caller may reasonably accept a CAUTION report and still
    refuse on this flag alone."""

    findings: List[Finding] = field(default_factory=list)
    files_scanned: int = 0
    requires_trust_remote_code: bool = False
    safe_format_files: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def level(self) -> RiskLevel:
        """The worst finding's level; ``SAFE`` when there are none."""
        return max_level(f.level for f in self.findings)

    @property
    def ok(self) -> bool:
        """True when nothing dangerous was found. CAUTION is still ``ok`` — it means "look first",
        and a tool that refuses on every unrecognised file is a tool users disable."""
        return self.level is not RiskLevel.DANGEROUS

    def by_level(self, level: RiskLevel) -> List[Finding]:
        """Findings at exactly ``level``, in scan order."""
        return [f for f in self.findings if f.level is level]

    def to_dict(self) -> Dict[str, Any]:
        """Plain-data form, for logs and for embedding in a command's ``--json`` output.

        No ``forgeloop fleet`` subcommand surfaces a scan report yet; this module is a library the
        download/serve path can gate on. Named as a promise it does not keep, it would send a user
        looking for a command that does not exist."""
        return {
            "level": self.level.value,
            "ok": self.ok,
            "files_scanned": self.files_scanned,
            "safe_format_files": self.safe_format_files,
            "requires_trust_remote_code": self.requires_trust_remote_code,
            "notes": list(self.notes),
            "findings": [{"path": f.path, "kind": f.kind, "level": f.level.value,
                          "detail": f.detail, "advice": f.advice} for f in self.findings],
        }


# =============================================================================================
# Scanning
# =============================================================================================
def _basename(name: str) -> str:
    """Last path component of a forward-slash-normalized name."""
    return name.rsplit("/", 1)[-1]


def _extension(name: str) -> str:
    """Lowercase extension including the dot, or ``""``. Uses the basename, so a directory called
    ``weights.gguf/`` cannot lend its extension to the file inside it."""
    base = _basename(name)
    dot = base.rfind(".")
    return base[dot:].lower() if dot > 0 else ""


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    """Case-insensitive glob match of the basename against any pattern."""
    base = _basename(name).lower()
    return any(fnmatch.fnmatch(base, pattern.lower()) for pattern in patterns)


def is_safe_format(filename: str) -> bool:
    """True only for GGUF and safetensors — the two formats that cannot execute code on load.

    Deliberately a whitelist of two. Not "is not a pickle", not "is not on a blocklist": the set of
    formats that are provably inert is small, known, and does not grow by accident. A new container
    format joins this list after somebody reads its loader, not because it looks harmless."""
    return _extension(str(filename)) in SAFE_EXTENSIONS


def _normalize(entry: Union[str, Path, ModelFile], root: Optional[Path]) -> Tuple[str, Optional[Path]]:
    """Turn a listing entry into ``(display name, on-disk path or None)``.

    Accepts the three shapes a file listing arrives in: a
    :class:`~forgeloop.fleet.types.ModelFile` from a catalog or hub listing (name only — the point
    is to scan BEFORE downloading), a :class:`~pathlib.Path` from a directory walk, or a bare
    string. Names are forward-slash normalized so one rule set covers Windows."""
    if isinstance(entry, ModelFile):
        raw = str(entry.filename)
    elif isinstance(entry, Path):
        raw = entry.as_posix()
    else:
        raw = str(entry)
    name = raw.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    path: Optional[Path] = None
    if isinstance(entry, Path):
        path = entry
        if root is not None and entry.is_absolute():
            try:
                name = entry.relative_to(Path(root)).as_posix()
            except ValueError:
                name = entry.name
    elif root is not None:
        path = Path(root) / name
    return name, path


def _symlink_finding(name: str, path: Path, root: Path) -> Optional[Finding]:
    """Flag a symlink whose target escapes ``root``, or ``None``.

    The attack is old and still works: ship ``config.json`` as a symlink to ``~/.ssh/id_rsa``, and
    any tool that reads the model directory and uploads a "config" exfiltrates a private key. It
    also works in reverse — a link to ``/etc/cron.d/x`` turns "unpack the model" into "write a cron
    job". Containment is decided on the RESOLVED paths of both sides, so a chain of links through a
    directory symlink cannot smuggle the target back out.

    A link we cannot resolve at all (dangling, or a permission error) is reported too: an
    unverifiable link in an untrusted repo is not a link to trust."""
    try:
        if not path.is_symlink():
            return None
    except OSError:
        return None
    try:
        target = path.resolve()
        base = Path(root).resolve()
    except OSError:
        return Finding(path=name, kind=KIND_SYMLINK_ESCAPE, level=RiskLevel.DANGEROUS,
                       detail="this file is a shortcut (symlink) whose target could not be read",
                       advice="delete this file; a model has no reason to ship an unreadable link")
    try:
        target.relative_to(base)
        return None
    except ValueError:
        return Finding(
            path=name, kind=KIND_SYMLINK_ESCAPE, level=RiskLevel.DANGEROUS,
            detail=f"this file is a shortcut (symlink) pointing OUTSIDE the model folder, at {target}",
            advice="delete this model folder; a legitimate model never links to files elsewhere "
                   "on your computer")


def _file_finding(name: str) -> Optional[Finding]:
    """Classify one filename. Returns the single most specific finding, or ``None`` if it is fine.

    Rule order matters and is most-specific-first, so each file produces at most ONE finding:

    1. remote-code loader names (``modeling_*.py``) — the dangerous subset of scripts,
    2. pickle formats — code execution on load,
    3. host binaries — code execution on double-click,
    4. other scripts — code that needs something to invoke it,
    5. archives — a wrapper that could contain any of the above,
    6. the safe formats and the ordinary companion files — no finding,
    7. anything left — CAUTION, because "we have never seen this extension" is a real answer and a
       better one than a silent pass."""
    ext = _extension(name)
    if _matches_any(name, REMOTE_CODE_PATTERNS):
        return Finding(
            path=name, kind=KIND_REMOTE_CODE, level=RiskLevel.DANGEROUS,
            detail="this repository ships its own model code, which the loader would import and run",
            advice="only load this model if you trust its publisher; ForgeLoop will not enable "
                   "trust_remote_code for you")
    if ext in PICKLE_EXTENSIONS:
        return Finding(
            path=name, kind=KIND_PICKLE, level=RiskLevel.DANGEROUS,
            detail="this is a Python pickle file; opening one runs whatever code is stored inside it",
            advice="look for the GGUF or safetensors version of this model — same weights, no code")
    if ext in BINARY_EXTENSIONS:
        return Finding(
            path=name, kind=KIND_BINARY, level=RiskLevel.DANGEROUS,
            detail="this is a program, shipped alongside the model weights",
            advice="do not use this model; a set of weights never needs to include a program")
    if ext in SCRIPT_EXTENSIONS:
        return Finding(
            path=name, kind=KIND_SCRIPT, level=RiskLevel.CAUTION,
            detail="this is a script; it does nothing on its own, but it is code, not weights",
            advice="fine to leave in place as long as nothing runs it; read it if you are curious")
    if ext in ARCHIVE_EXTENSIONS:
        return Finding(
            path=name, kind=KIND_ARCHIVE, level=RiskLevel.CAUTION,
            detail="this is a compressed archive, which could contain anything once unpacked",
            advice="do not unpack it; ForgeLoop only needs the model file itself")
    if ext in SAFE_EXTENSIONS or _matches_any(name, BENIGN_PATTERNS):
        return None
    return Finding(
        path=name, kind=KIND_UNKNOWN_FORMAT, level=RiskLevel.CAUTION,
        detail=f"unrecognised file type ({ext or 'no extension'})",
        advice="probably harmless, but ForgeLoop cannot vouch for it; it will not be loaded")


def _load_config_mapping(config_json: Any, root: Optional[Path]) -> Optional[Mapping[str, Any]]:
    """Get a ``config.json`` mapping from whatever the caller supplied, or ``None``.

    Accepts an already-parsed mapping (the hermetic path the tests use), JSON *text*, a
    :class:`~pathlib.Path` to a file, or nothing at all — in which case ``<root>/config.json`` is
    read if it exists. A ``str`` is always treated as JSON text, never as a filename: a one-line
    JSON document and a path are not reliably distinguishable, and guessing wrong would turn a
    config check into a filesystem probe. Any parse or read failure yields ``None`` and a note on
    the report rather than an exception — a repo with an unparseable config is suspicious, but the
    scan's job is to report, not to crash."""
    if isinstance(config_json, _ABCMapping):
        return config_json
    if isinstance(config_json, (str, bytes)):
        text = config_json.decode("utf-8", "replace") if isinstance(config_json, bytes) else config_json
        try:
            data = json.loads(text)
        except ValueError:
            return None
        return data if isinstance(data, _ABCMapping) else None
    if isinstance(config_json, Path):
        try:
            data = json.loads(config_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, _ABCMapping) else None
    if config_json is None and root is not None:
        candidate = Path(root) / "config.json"
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return data if isinstance(data, _ABCMapping) else None
    return None


def scan_repo_files(files: Iterable[Union[str, Path, ModelFile]], root: Optional[Path] = None,
                    config_json: Any = None) -> ScanReport:
    """Scan a model repo's file listing and report what could execute.

    ``files`` may be catalog/hub entries (names only), paths from a directory walk, or plain
    strings — because the most valuable time to run this is BEFORE the download, when all we have
    is a listing. Pass ``root`` when the files are really on disk: it enables the symlink-escape
    check, which is the one rule that cannot be decided from a name, and it lets ``config.json`` be
    read for an ``auto_map``.

    ``config_json`` may be a parsed mapping, JSON text, or a :class:`~pathlib.Path`; when omitted
    and ``root`` is given, ``<root>/config.json`` is read if present.

    The report is advisory. It never deletes, quarantines or refuses anything — the caller decides,
    with :func:`explain` to tell the user why."""
    report = ScanReport()
    base = Path(root) if root is not None else None
    seen: List[str] = []
    for entry in files:
        name, path = _normalize(entry, base)
        if not name:
            continue
        seen.append(name)
        report.files_scanned += 1
        if is_safe_format(name):
            report.safe_format_files += 1
        if base is not None and path is not None:
            link_finding = _symlink_finding(name, path, base)
            if link_finding is not None:
                report.findings.append(link_finding)
                continue  # an escaping link is the whole story about that file
        finding = _file_finding(name)
        if finding is not None:
            report.findings.append(finding)
            if finding.kind == KIND_REMOTE_CODE:
                report.requires_trust_remote_code = True

    config = _load_config_mapping(config_json, base)
    if config is not None and AUTO_MAP_KEY in config:
        report.requires_trust_remote_code = True
        report.findings.append(Finding(
            path="config.json", kind=KIND_REMOTE_CODE, level=RiskLevel.DANGEROUS,
            detail=f"config.json contains an '{AUTO_MAP_KEY}', which tells the loader to import "
                   f"code from this repository",
            advice="this model cannot be loaded without trust_remote_code; ForgeLoop will not "
                   "enable it for you"))
    elif config_json is not None and config is None:
        report.notes.append("config.json could not be parsed; it was not checked for an auto_map")

    if report.files_scanned and not report.safe_format_files:
        report.notes.append("no GGUF or safetensors file was found in this listing")
    return report


def explain(report: ScanReport) -> str:
    """Render a :class:`ScanReport` as a warning a non-technical user can act on.

    Deliberately written for somebody who does not know what a pickle is. Three parts, in the order
    a worried person reads them: the verdict, what it means for them in one sentence, then the
    specific files with the specific thing to do about each. No jargon in the summary line, no
    hex, no CVE numbers, and — importantly — no advice that amounts to "be careful"."""
    if report.files_scanned == 0:
        return "ForgeLoop had no files to check."

    level = report.level
    headline = {
        RiskLevel.SAFE: "Looks fine.",
        RiskLevel.CAUTION: "Worth a look before you use this.",
        RiskLevel.DANGEROUS: "ForgeLoop recommends NOT using this model.",
    }[level]
    meaning = {
        RiskLevel.SAFE: ("Every file in this model is data — numbers the runtime reads. Nothing in "
                         "it can run on your computer."),
        RiskLevel.CAUTION: ("Nothing in this model runs by itself, but it contains files ForgeLoop "
                            "could not identify as plain model data."),
        RiskLevel.DANGEROUS: ("This model contains files that can run code on your computer when "
                              "the model is loaded. A model is supposed to be data, not a program. "
                              "There is no setting that makes this safe."),
    }[level]

    lines = [
        f"ForgeLoop checked {report.files_scanned} file(s) in this model. {headline}",
        "",
        meaning,
    ]
    if report.requires_trust_remote_code:
        lines += [
            "",
            "This model also asks to run its own Python code when it loads "
            "(\"trust_remote_code\"). ForgeLoop never enables that automatically, so this model "
            "will not start unless you turn it on yourself.",
        ]
    ordered = report.by_level(RiskLevel.DANGEROUS) + report.by_level(RiskLevel.CAUTION)
    if ordered:
        lines += ["", "What was found:"]
        for finding in ordered:
            tag = "DANGER " if finding.level is RiskLevel.DANGEROUS else "check  "
            lines.append(f"  {tag} {finding.path}")
            lines.append(f"          {finding.detail}")
            if finding.advice:
                lines.append(f"          -> {finding.advice}")
    for note in report.notes:
        lines.append(f"  note    {note}")
    if level is RiskLevel.DANGEROUS:
        lines += [
            "",
            "What to do: look for the same model published as GGUF or safetensors — those formats "
            "hold the same weights and cannot contain code. If only this version exists, and you "
            "do not know and trust whoever published it, use a different model.",
        ]
    return "\n".join(lines)


def trust_remote_code_allowed(explicit: Optional[bool] = None,
                              env: Optional[Mapping[str, str]] = None) -> bool:
    """Is ``trust_remote_code`` permitted? **False**, unless somebody said otherwise on purpose.

    Default-deny, and the default is the whole feature. ``trust_remote_code=True`` means "import
    this stranger's Python into my interpreter"; the only defensible default for a tool that
    downloads models on a user's behalf is no. Two ways to say yes, both of them explicit:

    * ``explicit=True`` — a caller that asked the user and got an answer (a ``--trust-remote-code``
      flag, a confirmation prompt). ``explicit=False`` is a hard no that the environment cannot
      override, so a caller can always force the safe answer.
    * ``FORGELOOP_TRUST_REMOTE_CODE`` set to ``1``/``true``/``yes``/``on`` — a standing decision by
      somebody who read this docstring.

    Any other value, including an unrecognised one, is no. "maybe" is not consent."""
    if explicit is not None:
        return bool(explicit)
    e = os.environ if env is None else env
    return str(e.get(TRUST_REMOTE_CODE_ENV, "")).strip().lower() in _TRUE_VALUES


# =============================================================================================
# Process environment
# =============================================================================================
#: Variables passed through to a launched runtime, matched case-insensitively. Every entry is here
#: because something breaks without it:
#:
#: * ``PATH`` / ``PATHEXT`` / ``COMSPEC`` — finding and starting the binary at all.
#: * ``SYSTEMROOT`` / ``WINDIR`` / ``SYSTEMDRIVE`` — Winsock refuses to initialise without
#:   SystemRoot, so a Windows server process silently fails to bind its port. This one is famous.
#: * ``HOME`` / ``USERPROFILE`` — most runtimes resolve a config or cache path from it and abort
#:   when it is missing. Also, and unavoidably, where the user's credentials live: see the module
#:   docstring for why that makes this hygiene rather than isolation.
#: * ``TMPDIR`` / ``TMP`` / ``TEMP`` — scratch space for mmap and CUDA JIT caches.
#: * ``CUDA_VISIBLE_DEVICES`` and friends — how the fleet PINS a model to a specific GPU. Dropping
#:   these would silently give a run the wrong device.
#: * ``LD_LIBRARY_PATH`` / ``DYLD_LIBRARY_PATH`` / ``VK_ICD_FILENAMES`` — locating the CUDA/ROCm/
#:   Vulkan runtime libraries the binary links against.
#: * ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` — thread counts the planner sets deliberately.
#: * ``LANG`` / ``LC_*`` — a runtime that decodes a UTF-8 prompt under the C locale mangles it.
KEEP_ENV_VARS: Tuple[str, ...] = (
    "PATH", "PATHEXT", "COMSPEC", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE",
    "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "TMPDIR", "TMP", "TEMP",
    "LANG", "LC_ALL", "LC_CTYPE",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "VK_ICD_FILENAMES",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "LD_PRELOAD_DISABLED",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
)

#: Prefixes kept in addition to :data:`KEEP_ENV_VARS`: the runtimes' own tuning knobs, which the
#: planner sets and which carry no secrets by convention.
KEEP_ENV_PREFIXES: Tuple[str, ...] = ("GGML_", "LLAMA_ARG_")

#: Substrings that mark a variable as a credential regardless of anything else. This is a SECOND
#: filter applied after the allowlist — redundant by construction today, since none of the kept
#: names contain any of these. It is here so that a future ``extra_keep`` of ``"MY_SERVICE_TOKEN"``
#: is dropped rather than quietly forwarded. A denylist can never be complete, which is exactly why
#: it is the backup and the allowlist is the mechanism.
CREDENTIAL_SUBSTRINGS: Tuple[str, ...] = (
    "TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "APIKEY", "ACCESS_KEY",
    "PRIVATE_KEY", "CREDENTIAL", "SESSION", "COOKIE", "AUTH",
)

#: Prefixes whose entire namespace is credential-bearing.
CREDENTIAL_PREFIXES: Tuple[str, ...] = (
    "AWS_", "AZURE_", "GCP_", "GOOGLE_", "SSH_", "GPG_", "DOCKER_", "KUBE",
    "NPM_", "PYPI_", "TWINE_", "OPENAI_", "ANTHROPIC_", "HF_", "HUGGING",
    "GITHUB_", "GITLAB_", "GH_", "SLACK_", "STRIPE_",
)

#: The one credential the DOWNLOAD step legitimately needs (gated repos). Never passed to a launched
#: inference process — that process talks to nobody and has no use for it.
HF_TOKEN_VARS: Tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN")


def is_credential_like(name: str) -> bool:
    """True when a variable name looks like it carries a secret.

    Name-based and therefore imperfect in both directions — it will not catch ``MY_KEY_2`` and it
    will drop a harmless ``AUTH_STYLE``. That asymmetry is chosen: a false positive costs a runtime
    an environment variable it did not need, a false negative hands a stranger's process a token."""
    upper = str(name).upper()
    if any(upper.startswith(prefix) for prefix in CREDENTIAL_PREFIXES):
        return True
    return any(marker in upper for marker in CREDENTIAL_SUBSTRINGS)


def sandbox_env(base_env: Optional[Mapping[str, str]] = None, keep_hf_token: bool = False,
                extra_keep: Sequence[str] = ()) -> Dict[str, str]:
    """Build the minimal environment for a launched runtime process.

    An ALLOWLIST (:data:`KEEP_ENV_VARS` + :data:`KEEP_ENV_PREFIXES` + ``extra_keep``), then the
    credential denylist (:func:`is_credential_like`) applied on top of the result. The allowlist is
    the mechanism; the denylist only exists to catch a careless ``extra_keep``. A denylist alone
    cannot work — it must enumerate every secret-bearing variable that will ever exist, and the
    interesting one is always the one nobody thought of.

    Matching is case-insensitive because Windows environment variables are, while the ORIGINAL
    spelling of each kept variable is preserved in the output, so a process that reads ``Path``
    still finds it.

    ``keep_hf_token=True`` re-admits ``HF_TOKEN`` after the denylist, for the download step against
    a gated repo. It is a deliberate exception with a narrow scope: a launched inference server
    makes no outbound requests and must never receive it.

    **This is not a sandbox.** It is the same class of measure as ``LocalSandbox`` in the README —
    useful hygiene on the host, not an isolation boundary. The process still runs as the user with
    full filesystem and network access, and :data:`KEEP_ENV_VARS` keeps ``HOME``, which is where
    ``~/.aws`` and ``~/.ssh`` are. Everything here raises the effort required to grab a secret from
    "read an environment variable" to "read a file". If that difference is not enough for the model
    you are about to run, do not run it — no environment scrubbing substitutes for a container."""
    source: Mapping[str, str] = os.environ if base_env is None else base_env
    keep_exact = {name.upper() for name in KEEP_ENV_VARS}
    keep_exact.update(str(name).upper() for name in extra_keep)

    out: Dict[str, str] = {}
    for key, value in source.items():
        upper = str(key).upper()
        allowed = upper in keep_exact or any(upper.startswith(p) for p in KEEP_ENV_PREFIXES)
        if not allowed:
            continue
        if is_credential_like(upper):
            continue
        out[str(key)] = str(value)

    if keep_hf_token:
        for key, value in source.items():
            if str(key).upper() in HF_TOKEN_VARS:
                out[str(key)] = str(value)
    return out


def sandbox_env_summary(base_env: Mapping[str, str], sanitized: Mapping[str, str]) -> str:
    """One line naming how many variables were dropped, for a ``--verbose`` launch log.

    Prints the COUNT and the credential-like names it removed, never their values. Seeing
    ``dropped 34 variables (incl. AWS_SECRET_ACCESS_KEY, GITHUB_TOKEN)`` is what makes a user
    believe the scrubbing happened; printing the values would defeat it."""
    dropped = [k for k in base_env if k not in sanitized]
    credentials = sorted(k for k in dropped if is_credential_like(k))
    shown = ", ".join(credentials[:3])
    more = f" and {len(credentials) - 3} more" if len(credentials) > 3 else ""
    detail = f" (incl. {shown}{more})" if credentials else ""
    return join_nonempty([
        f"runtime environment: kept {len(sanitized)} variable(s), dropped {len(dropped)}{detail}",
        "this is hygiene, not isolation — the process still runs as you",
    ], sep="; ")


__all__ = [
    "ARCHIVE_EXTENSIONS", "AUTO_MAP_KEY", "BENIGN_PATTERNS", "BINARY_EXTENSIONS",
    "CREDENTIAL_PREFIXES", "CREDENTIAL_SUBSTRINGS", "HF_TOKEN_VARS", "KEEP_ENV_PREFIXES",
    "KEEP_ENV_VARS", "PICKLE_EXTENSIONS", "REMOTE_CODE_PATTERNS", "SAFE_EXTENSIONS",
    "SCRIPT_EXTENSIONS", "TRUST_REMOTE_CODE_ENV",
    "KIND_ARCHIVE", "KIND_BINARY", "KIND_PICKLE", "KIND_REMOTE_CODE", "KIND_SCRIPT",
    "KIND_SYMLINK_ESCAPE", "KIND_UNKNOWN_FORMAT",
    "Finding", "RiskLevel", "ScanReport",
    "explain", "is_credential_like", "is_safe_format", "max_level", "sandbox_env",
    "sandbox_env_summary", "scan_repo_files", "trust_remote_code_allowed",
]
