"""GGUF header reader — learn what a model IS without downloading it, in pure stdlib.

Everything downstream in ``forgeloop/fleet`` (how much VRAM this needs, how many layers can be
offloaded, how fast a token will come out) is arithmetic over a handful of numbers — layer count,
embedding width, KV head count, parameter count, bits per weight. Those numbers are already written
into every GGUF file, in a length-prefixed key/value block that sits at byte 0. This module reads
that block and nothing else.

**The mechanism.** A GGUF file is::

    "GGUF"                       4 bytes, ASCII magic
    version                      u32  (2 or 3; v1 used u32 counts and is refused)
    tensor_count                 u64
    metadata_kv_count            u64
    kv_count x {                 the metadata block
        key                      u64 length + that many UTF-8 bytes (no NUL)
        value_type               u32, one of GGUFValueType
        value                    per type; ARRAY = elem u32 + count u64 + count values, nestable
    }
    tensor_count x {             the tensor info table
        name                     u64 length + UTF-8 bytes
        n_dims                   u32 (ggml allows at most 4)
        dims                     n_dims x u64
        ggml_type                u32, one of GGML_TYPES
        offset                   u64, relative to the start of the tensor data section
    }
    padding                      to `general.alignment` (default 32)
    tensor data                  gigabytes of it, which we NEVER touch

The tensor info table is the part that makes this worth doing properly. It gives an EXACT parameter
count (sum of the products of the dims — no name-based guessing, no rounding "8B" to 8e9), an exact
byte size per tensor (element count / block size x type size, using the ggml block layout table
below), and — decisively for mixture-of-experts models — it names which tensors are experts, so
``inspect.py`` can compute active parameters instead of pretending a 671B/37B-active model is a
dense 671B.

**Why parse it ourselves.** ForgeLoop's only runtime dependencies are pydantic and pyyaml, and the
fleet must import cleanly on a machine with no CUDA, no drivers, no network and no ``gguf`` package.
The format is small, stable and fully specified; a few hundred lines of ``struct`` is a smaller
liability than a dependency.

**Why it is safe.** Every length in this file is an attacker-controlled u64: the KV count, each
string length, each array count, the tensor count, each dimension. A naive reader does
``f.read(length)`` and a malformed (or hostile) file asks for 2^64 bytes. So every length is checked
against a cap BEFORE it is used to read or allocate — see the ``MAX_*`` constants — and the whole
parse runs under a byte budget (``max_bytes``) that the cursor enforces on every single read. Array
counts additionally get a "could this many elements even fit in the budget at the smallest possible
element size?" pre-check, which rejects ``count = 2**60`` in constant time rather than after an hour
of appending to a list. A malformed file raises :class:`GGUFError`; it never allocates, never hangs,
and never raises ``MemoryError``.

**Why it is cheap.** Reading is incremental over a file object through a 1 MiB refill buffer. We
never call ``f.read()`` with no argument, so pointing this at a 400 GB sharded MoE costs the same
few megabytes as pointing it at a 1 GB Q4 file. And because the header is at offset 0, the same
parser runs over the first N MiB pulled by an HTTP Range request — :func:`read_header_from_url`
inspects a model on a hub WITHOUT downloading it, growing the window 1 -> 4 -> 16 -> 64 MiB when a
big tokenizer (a 256k-token vocab plus its merge list can exceed 1 MiB) pushes the header past the
first pull. The fetcher is injected, so the tests exercise the ladder against an in-memory synthetic
file and this module stays hermetic.

**The test helper is deliberately part of the public surface.** :func:`build_synthetic_gguf`
constructs byte-exact valid (and deliberately invalid) GGUF files in memory. That is how you test a
binary parser without committing a binary blob to the repo: the tests state the bytes they mean, in
Python, and can construct the pathological cases (a 2^60-element array, a truncated tensor table, a
big-endian file) that no real file will hand you.

**Honest limitations.**

* We read metadata only. Nothing here validates weights; a file whose header is perfect and whose
  tensor data is corrupt parses fine. Authenticating bytes is sha256's job, not this module's.
* Byte totals UNDER-count if the file uses a ggml type newer than :data:`GGML_TYPES`. Unknown types
  are kept (parameter counts stay exact, since those come from the dims) but contribute 0 bytes, and
  :attr:`GGUFHeader.unknown_type_ids` reports them so a caller can refuse to size such a file.
* :attr:`GGUFHeader.quant_label` prefers ``general.file_type``, which is llama.cpp's coarse
  ``llama_ftype`` enum — a *label* the quantizer wrote, not a measurement. The per-tensor histogram
  (:meth:`GGUFHeader.dtype_bytes`) is the ground truth, and it will show you that a "Q4_K_M" file is
  really a mixture of Q4_K, Q6_K and F32. When the ftype is missing or unrecognized the label falls
  back to the dominant tensor type, which is honest but coarser (it cannot distinguish Q4_K_S from
  Q4_K_M — they differ only in which tensors got the bigger type).
* Strings decode with ``errors="replace"``. Tokenizer vocabularies legitimately contain byte
  sequences that are not valid UTF-8; we need their COUNT, not their exact bytes, so lossy decoding
  is the right trade. Do not round-trip a vocabulary through this module.
* The full KV block is materialized, including the token list. For a 256k-entry vocab that is tens
  of megabytes of Python strings, live for as long as the :class:`GGUFHeader` is. Drop the header
  once you have built a ``ModelProfile`` from it.
* Big-endian GGUF is detected (by byte-swapped version) and parsed, but this has only been exercised
  against synthetic files built by this module — no real big-endian GGUF was available to test.
"""
from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from forgeloop.fleet.types import FleetError
from forgeloop.fleet.util import MIB

# =============================================================================================
# Errors
# =============================================================================================


class GGUFError(FleetError):
    """A GGUF file could not be parsed: bad magic, unsupported version, malformed structure, or a
    declared length that exceeds the guard rails. Subclasses :class:`~forgeloop.fleet.types.FleetError`
    so one ``except FleetError`` still catches the whole provisioning path."""


class GGUFTruncatedError(GGUFError):
    """The bytes ran out mid-header — the structure so far was VALID, there just was not enough.

    Distinguished from a plain :class:`GGUFError` because it is the one failure that is worth
    retrying: over an HTTP Range read it means "pull a bigger window", not "this file is broken".
    Over a local file it means the file really is truncated."""


# =============================================================================================
# Format constants and guard rails
#
# Every cap here exists because the corresponding field is an attacker-controlled u64. The values
# are chosen to be far above anything a real model produces and far below anything that could
# exhaust memory: a real GGUF has ~30 KV pairs and ~1000 tensors, and the largest real string
# (a chat template) is a few tens of kilobytes.
# =============================================================================================
GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS: Tuple[int, ...] = (2, 3)

MAX_KV_PAIRS = 4096              # real files: ~20-60
MAX_TENSORS = 1 << 20            # real files: ~200-2000 (MoE fuses experts into one tensor/layer)
MAX_STRING_BYTES = 64 * MIB      # real max: a chat template, tens of KB
MAX_ARRAY_LEN = 1 << 26          # 67M; a 256k-token vocab plus merges is the real high-water mark
MAX_ARRAY_DEPTH = 8              # arrays nest in the spec; nothing real nests past 2
MAX_DIMS = 4                     # GGML_MAX_DIMS
MAX_DIM = 1 << 40                # a single dimension of a trillion is already absurd
MAX_ELEMENTS = 1 << 52           # per-tensor element count sanity bound
MAX_ALIGNMENT = 1 << 20          # general.alignment must be a power of two no larger than this

#: Default byte budget for a local read. The header of a 671B MoE with a 128k vocab is a few MiB;
#: 128 MiB is roomy enough that no real file trips it and small enough that a hostile one cannot
#: make us read a gigabyte.
DEFAULT_MAX_HEADER_BYTES = 128 * MIB

#: Hard cap for the HTTP path. Lower than the local cap on purpose: every byte here is a byte pulled
#: over the network for a model the user has not even chosen yet.
URL_MAX_HEADER_BYTES = 64 * MIB

#: Range-request window ladder. Start at 1 MiB (enough for the overwhelming majority of files),
#: quadruple on truncation, stop at the hard cap. Four pulls worst case.
URL_WINDOW_LADDER: Tuple[int, ...] = (1 * MIB, 4 * MIB, 16 * MIB, 64 * MIB)

_REFILL_CHUNK = 1 * MIB          # cursor read-ahead; keeps syscalls off a 200k-iteration string loop

# Minimum encoded size of one KV pair (u64 key length + u32 type + a 1-byte value) and one tensor
# info record (u64 name length + u32 n_dims + u32 type + u64 offset). Used for the constant-time
# "could this count even fit?" pre-checks.
_MIN_KV_BYTES = 8 + 4 + 1
_MIN_TENSOR_BYTES = 8 + 4 + 4 + 8


class GGUFValueType(IntEnum):
    """The 13 metadata value types, exactly as numbered by the GGUF specification."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# struct format character per scalar type. STRING and ARRAY are absent — they are length-prefixed
# and handled structurally, which is exactly the distinction the reader branches on.
_SCALAR_FMT: Dict[GGUFValueType, str] = {
    GGUFValueType.UINT8: "B",
    GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H",
    GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I",
    GGUFValueType.INT32: "i",
    GGUFValueType.FLOAT32: "f",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "Q",
    GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT64: "d",
}
_SCALAR_SIZE: Dict[GGUFValueType, int] = {t: struct.calcsize(f) for t, f in _SCALAR_FMT.items()}

# Smallest possible encoded size of one array element, per element type. A STRING is at minimum its
# 8-byte length prefix; a nested ARRAY is at minimum its 4-byte type + 8-byte count. These power the
# pre-check that rejects `count = 2**60` before a single element is read.
_MIN_ELEMENT_BYTES: Dict[GGUFValueType, int] = dict(_SCALAR_SIZE)
_MIN_ELEMENT_BYTES[GGUFValueType.STRING] = 8
_MIN_ELEMENT_BYTES[GGUFValueType.ARRAY] = 12


# =============================================================================================
# GGML tensor types
#
# block_size / type_size are the ggml block layout: a tensor of N elements of a blocked type
# occupies (N / block_size) * type_size bytes, with the blocking running along dimension 0. These
# are the numbers that make a size estimate EXACT rather than a bits-per-weight approximation --
# Q4_K is not "4 bits", it is 144 bytes per 256 weights = 4.5 bpw once you count the super-block
# scales, and that 12.5% difference is the difference between fitting in 24 GB and not.
# =============================================================================================
@dataclass(frozen=True)
class GGMLTypeInfo:
    """One ggml tensor type: its id, its name, and its exact block layout."""

    ident: int
    name: str
    block_size: int
    type_size: int

    @property
    def bits_per_weight(self) -> float:
        """Exact storage cost in bits per weight, including block scales/mins."""
        return (self.type_size * 8.0) / float(self.block_size)

    @property
    def is_quantized(self) -> bool:
        """True for anything that is not a plain float/int element type."""
        return self.block_size > 1


GGML_TYPES: Dict[int, GGMLTypeInfo] = {
    t.ident: t
    for t in (
        GGMLTypeInfo(0, "F32", 1, 4),
        GGMLTypeInfo(1, "F16", 1, 2),
        GGMLTypeInfo(2, "Q4_0", 32, 18),
        GGMLTypeInfo(3, "Q4_1", 32, 20),
        # 4 and 5 (Q4_2, Q4_3) were removed from ggml long ago and are intentionally absent.
        GGMLTypeInfo(6, "Q5_0", 32, 22),
        GGMLTypeInfo(7, "Q5_1", 32, 24),
        GGMLTypeInfo(8, "Q8_0", 32, 34),
        GGMLTypeInfo(9, "Q8_1", 32, 36),
        GGMLTypeInfo(10, "Q2_K", 256, 84),
        GGMLTypeInfo(11, "Q3_K", 256, 110),
        GGMLTypeInfo(12, "Q4_K", 256, 144),
        GGMLTypeInfo(13, "Q5_K", 256, 176),
        GGMLTypeInfo(14, "Q6_K", 256, 210),
        GGMLTypeInfo(15, "Q8_K", 256, 292),
        GGMLTypeInfo(16, "IQ2_XXS", 256, 66),
        GGMLTypeInfo(17, "IQ2_XS", 256, 74),
        GGMLTypeInfo(18, "IQ3_XXS", 256, 98),
        GGMLTypeInfo(19, "IQ1_S", 256, 50),
        GGMLTypeInfo(20, "IQ4_NL", 32, 18),
        GGMLTypeInfo(21, "IQ3_S", 256, 110),
        GGMLTypeInfo(22, "IQ2_S", 256, 82),
        GGMLTypeInfo(23, "IQ4_XS", 256, 136),
        GGMLTypeInfo(24, "I8", 1, 1),
        GGMLTypeInfo(25, "I16", 1, 2),
        GGMLTypeInfo(26, "I32", 1, 4),
        GGMLTypeInfo(27, "I64", 1, 8),
        GGMLTypeInfo(28, "F64", 1, 8),
        GGMLTypeInfo(29, "IQ1_M", 256, 56),
        GGMLTypeInfo(30, "BF16", 1, 2),
        # 31-33 were the Q4_0_4_4/4_8/8_8 repacked variants, since replaced by runtime repacking.
        GGMLTypeInfo(34, "TQ1_0", 256, 54),
        GGMLTypeInfo(35, "TQ2_0", 256, 66),
    )
}

#: Name -> id, for callers (and :func:`build_synthetic_gguf`) that would rather say ``"Q4_K"``.
GGML_TYPE_IDS: Dict[str, int] = {t.name: t.ident for t in GGML_TYPES.values()}


def ggml_type_name(ident: int) -> str:
    """Name for a ggml type id; ``"UNKNOWN(<id>)"`` for a type newer than our table.

    Deliberately does not raise: a GGUF written by a newer llama.cpp is a file we can still count
    parameters in (dims are dims), and refusing to open it because of one unrecognized enum value
    would be a worse failure than reporting an incomplete byte total."""
    info = GGML_TYPES.get(int(ident))
    return info.name if info is not None else f"UNKNOWN({int(ident)})"


# llama.cpp's `llama_ftype` enum -> the quantization LABEL the quantizer stamped on the file.
# This is a label, not a measurement: an ftype of 15 ("Q4_K_M") describes a RECIPE (most tensors
# Q4_K, attention-v and feed-forward-down Q6_K, embeddings often Q4_K or F16), so the file's real
# per-tensor histogram will always show several types. Values absent from this table fall back to
# the dominant tensor type; that is coarser but never wrong.
GGUF_FILE_TYPES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    4: "Q4_1_SOME_F16",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}


# =============================================================================================
# Records
# =============================================================================================
@dataclass(frozen=True)
class TensorInfo:
    """One row of the tensor info table: what it is called, its shape, its type, where it starts.

    ``offset`` is relative to the start of the tensor DATA section (i.e. to
    :attr:`GGUFHeader.data_offset`), not to the start of the file. That is the format's convention
    and re-basing it here would silently break anyone who cross-checks against ``gguf-dump``."""

    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def type_name(self) -> str:
        """Human name of the ggml type (``"Q4_K"``), or ``"UNKNOWN(<id>)"``."""
        return ggml_type_name(self.ggml_type)

    @property
    def n_elements(self) -> int:
        """Product of the dimensions — the exact parameter count of this tensor.

        Exact, not estimated: it comes from the file's own shape record. An empty dims tuple gives
        0 rather than the empty product 1, because a zero-dimensional tensor is malformed input and
        should not contribute a phantom parameter."""
        if not self.dims:
            return 0
        total = 1
        for d in self.dims:
            total *= int(d)
        return total

    @property
    def n_bytes(self) -> int:
        """Exact on-disk size of this tensor, or 0 if its ggml type is not in our table.

        ggml blocks along dimension 0: the size is ``(ne0 / block) * type_size * ne1 * ne2 * ne3``.
        ``ne0`` is always a multiple of the block size in a well-formed file (the quantizer enforces
        it); we round UP if it is not, so a malformed file over-reports rather than under-reports the
        space it needs. A 0 here means "unknown type", never "free" — see
        :attr:`GGUFHeader.unknown_type_ids`."""
        info = GGML_TYPES.get(int(self.ggml_type))
        if info is None or not self.dims:
            return 0
        ne0 = int(self.dims[0])
        blocks = -(-ne0 // info.block_size)  # ceil-div; exact for well-formed files
        rest = 1
        for d in self.dims[1:]:
            rest *= int(d)
        return blocks * info.type_size * rest


@dataclass
class GGUFHeader:
    """Everything the header of a GGUF file says, and nothing it does not.

    ``kv`` is the metadata block as plain Python (ints, floats, bools, strings, lists — arrays
    become lists, nested arrays become nested lists). ``tensors`` is the full tensor info table.
    ``data_offset`` is where the weights begin, already aligned; ``header_bytes`` is the same number
    named for the thing a range-fetcher cares about (how much of the file we had to read).
    ``origin`` is where these bytes came from (a path, a URL, ``<stream>``) and exists for error
    messages -- it is NOT ``ModelProfile.source``, which records provenance QUALITY.

    Nothing on this record is estimated. Everything is what the bytes said."""

    version: int = 3
    tensor_count: int = 0
    kv_count: int = 0
    kv: Dict[str, Any] = field(default_factory=dict)
    tensors: List[TensorInfo] = field(default_factory=list)
    alignment: int = 32
    data_offset: int = 0
    header_bytes: int = 0
    byte_order: str = "little"
    origin: str = ""
    file_size: Optional[int] = None

    # -- metadata access ----------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        """``kv.get`` — present so callers never have to reach into the dict directly."""
        return self.kv.get(key, default)

    @property
    def architecture(self) -> str:
        """``general.architecture`` (``"llama"``, ``"qwen3moe"``, ...), or ``""``.

        This is the prefix for nearly every architectural key in the file, which is why it must be
        read first and why a file without it degrades to "we know the tensors, not the shape"."""
        value = self.kv.get("general.architecture", "")
        return str(value) if isinstance(value, str) else ""

    def arch_get(self, suffix: str, default: Any = None) -> Any:
        """Read ``{general.architecture}.{suffix}``; ``default`` when the arch or key is missing."""
        arch = self.architecture
        if not arch:
            return default
        return self.kv.get(f"{arch}.{suffix}", default)

    # -- derived tensor facts -----------------------------------------------------------------
    @property
    def n_params(self) -> int:
        """Exact total parameter count: the sum of every tensor's element count.

        Includes token embeddings and the output head, matching what llama.cpp prints and what
        model cards mean by "8B". Zero when the tensor table is absent (a metadata-only GGUF, or a
        shard other than the first) — the caller must then fall back to an analytic estimate and
        say that it did."""
        return sum(t.n_elements for t in self.tensors)

    @property
    def tensor_bytes(self) -> int:
        """Sum of every tensor's on-disk size. Under-counts if :attr:`unknown_type_ids` is non-empty."""
        return sum(t.n_bytes for t in self.tensors)

    @property
    def unknown_type_ids(self) -> List[int]:
        """Sorted ggml type ids present in the file but missing from :data:`GGML_TYPES`.

        Non-empty means every byte total on this header is a LOWER bound. Callers that size memory
        must check this and refuse rather than plan against an under-count."""
        return sorted({int(t.ggml_type) for t in self.tensors if int(t.ggml_type) not in GGML_TYPES})

    def dtype_counts(self) -> Dict[str, int]:
        """Histogram of tensor COUNT per ggml type name, key-sorted for deterministic output."""
        out: Dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items()))

    def dtype_bytes(self) -> Dict[str, int]:
        """Histogram of BYTES per ggml type name, key-sorted.

        The ground truth about a file's quantization — far more informative than the ftype label,
        because it shows the actual mixture the quantizer produced."""
        out: Dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + t.n_bytes
        return dict(sorted(out.items()))

    @property
    def dominant_type(self) -> str:
        """Name of the ggml type holding the most BYTES, or ``""`` with no tensor table.

        Bytes, not tensor count: a file has hundreds of tiny F32 norm tensors and a handful of huge
        Q4_K weight matrices, so counting tensors would report "F32" for a 4-bit model. Ties break
        on the name so the answer is deterministic."""
        by_bytes = self.dtype_bytes()
        if not by_bytes:
            return ""
        return max(sorted(by_bytes.items()), key=lambda kv: kv[1])[0]

    @property
    def file_type(self) -> Optional[int]:
        """Raw ``general.file_type`` (llama.cpp's ``llama_ftype``), or ``None`` if absent."""
        value = self.kv.get("general.file_type")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return int(value)

    @property
    def quant_label(self) -> str:
        """A short quantization label (``"Q4_K_M"``), from the ftype enum when it is recognized.

        Falls back to :attr:`dominant_type` (``"Q4_K"``) when ``general.file_type`` is missing or
        newer than :data:`GGUF_FILE_TYPES`. The fallback is honest but coarser — it cannot tell
        Q4_K_S from Q4_K_M, which differ only in which tensors got the larger type."""
        ft = self.file_type
        if ft is not None and ft in GGUF_FILE_TYPES:
            return GGUF_FILE_TYPES[ft]
        return self.dominant_type

    @property
    def bits_per_weight(self) -> float:
        """Measured average bits per weight over the whole file: ``tensor_bytes * 8 / n_params``.

        Not a nominal figure from a quant name — the real number for this exact file, including its
        F32 norms and possibly-unquantized embeddings. 0.0 when either side is unknown."""
        params = self.n_params
        if params <= 0:
            return 0.0
        return (self.tensor_bytes * 8.0) / float(params)

    def summary(self) -> str:
        """One dense line for CLI output. Purely cosmetic; never parse it."""
        arch = self.architecture or "?"
        parts = [
            f"GGUF v{self.version}",
            f"arch={arch}",
            f"tensors={len(self.tensors)}",
            f"params={self.n_params}",
        ]
        label = self.quant_label
        if label:
            parts.append(f"quant={label}")
        if self.bits_per_weight:
            parts.append(f"bpw={self.bits_per_weight:.2f}")
        if self.unknown_type_ids:
            parts.append(f"unknown-types={self.unknown_type_ids}")
        return " ".join(parts)


# =============================================================================================
# The cursor: incremental, budgeted, endian-aware reading
# =============================================================================================
class _Cursor:
    """A byte cursor over a binary file object with a hard budget and a refill buffer.

    Two jobs, both load-bearing:

    1. **Never slurp.** Data is pulled in :data:`_REFILL_CHUNK` blocks, so parsing the header of a
       400 GB file reads a few MiB. (The buffer exists because a 256k-token vocabulary is ~500k
       tiny reads, and one syscall each would dominate the runtime.)
    2. **Never over-read.** ``pos + n > max_bytes`` raises before the read happens, so no declared
       length — however large — can turn into an allocation. Running out of actual bytes raises
       :class:`GGUFTruncatedError`, which the range-fetch ladder treats as "pull more" and a local
       read treats as "this file is truncated"."""

    __slots__ = ("_fp", "_buf", "_bpos", "pos", "max_bytes", "order", "origin")

    def __init__(self, fp: BinaryIO, max_bytes: int, origin: str = "", order: str = "<") -> None:
        self._fp = fp
        self._buf = b""
        self._bpos = 0
        self.pos = 0
        self.max_bytes = int(max_bytes)
        self.order = order
        self.origin = origin

    # -- primitives ---------------------------------------------------------------------------
    def read(self, n: int) -> bytes:
        """Exactly ``n`` bytes, or raise. Budget checked BEFORE any allocation."""
        if n < 0:
            raise GGUFError(f"{self.where()}: negative read length {n}")
        if n == 0:
            return b""
        if self.pos + n > self.max_bytes:
            raise GGUFError(
                f"{self.where()}: header would need {self.pos + n} bytes, over the "
                f"{self.max_bytes}-byte budget (malformed file, or raise max_bytes)"
            )
        while len(self._buf) - self._bpos < n:
            want = max(_REFILL_CHUNK, n - (len(self._buf) - self._bpos))
            chunk = self._fp.read(want)
            if not chunk:
                raise GGUFTruncatedError(
                    f"{self.where()}: wanted {n} more bytes, the data ended"
                )
            if self._bpos:
                self._buf = self._buf[self._bpos:]
                self._bpos = 0
            self._buf += chunk
        out = self._buf[self._bpos:self._bpos + n]
        self._bpos += n
        self.pos += n
        if self._bpos >= _REFILL_CHUNK:
            self._buf = self._buf[self._bpos:]
            self._bpos = 0
        return out

    def where(self) -> str:
        """``origin@offset`` for error messages — a parser error you cannot locate is a bad error."""
        return f"{self.origin or 'gguf'}@{self.pos}"

    def scalar(self, vtype: GGUFValueType) -> Any:
        """One fixed-width scalar of ``vtype``, in the cursor's byte order."""
        fmt = _SCALAR_FMT[vtype]
        raw = self.read(struct.calcsize(fmt))
        return struct.unpack(self.order + fmt, raw)[0]

    def u32(self) -> int:
        return int(struct.unpack(self.order + "I", self.read(4))[0])

    def u64(self) -> int:
        return int(struct.unpack(self.order + "Q", self.read(8))[0])

    def string(self) -> str:
        """A length-prefixed UTF-8 string. The length is capped before it is used to read."""
        n = self.u64()
        if n > MAX_STRING_BYTES:
            raise GGUFError(
                f"{self.where()}: string of {n} bytes exceeds the {MAX_STRING_BYTES}-byte cap"
            )
        if n == 0:
            return ""
        return self.read(n).decode("utf-8", errors="replace")


def _read_value(cur: _Cursor, vtype_raw: int, depth: int = 0) -> Any:
    """Read one metadata value of type ``vtype_raw``, recursing into arrays.

    The array branch is where the guard rails matter. Before reading a single element we check that
    ``count`` is within :data:`MAX_ARRAY_LEN` and that ``count * smallest-possible-element`` still
    fits in the remaining budget. That second check is what makes ``count = 2**60`` fail in constant
    time instead of after an hour of list appends, and it is exact enough to never reject a real
    file (whose elements are all at least their minimum size, by definition)."""
    try:
        vtype = GGUFValueType(int(vtype_raw))
    except ValueError as exc:
        raise GGUFError(f"{cur.where()}: unknown metadata value type {vtype_raw}") from exc

    if vtype is GGUFValueType.STRING:
        return cur.string()

    if vtype is GGUFValueType.ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            raise GGUFError(f"{cur.where()}: array nesting deeper than {MAX_ARRAY_DEPTH}")
        elem_raw = cur.u32()
        try:
            elem = GGUFValueType(int(elem_raw))
        except ValueError as exc:
            raise GGUFError(f"{cur.where()}: unknown array element type {elem_raw}") from exc
        count = cur.u64()
        if count > MAX_ARRAY_LEN:
            raise GGUFError(
                f"{cur.where()}: array of {count} elements exceeds the {MAX_ARRAY_LEN} cap"
            )
        need = count * _MIN_ELEMENT_BYTES[elem]
        if cur.pos + need > cur.max_bytes:
            raise GGUFError(
                f"{cur.where()}: array of {count} {elem.name} elements needs at least {need} "
                f"bytes, over the {cur.max_bytes}-byte budget"
            )
        return [_read_value(cur, int(elem), depth + 1) for _ in range(count)]

    return cur.scalar(vtype)


def _detect_order(raw_version: bytes, origin: str) -> Tuple[str, int]:
    """Decide byte order from the version field and return ``(struct_prefix, version)``.

    GGUF's magic is ASCII and therefore identical in both byte orders, so the version word is the
    only discriminator available: a little-endian file reads as 2 or 3, and a big-endian one reads
    as 33554432 or 50331648 until you swap it. Anything that is neither is either GGUF v1 (u32
    counts, a format llama.cpp itself no longer writes) or not a GGUF at all."""
    little = int(struct.unpack("<I", raw_version)[0])
    if little in SUPPORTED_VERSIONS:
        return "<", little
    big = int(struct.unpack(">I", raw_version)[0])
    if big in SUPPORTED_VERSIONS:
        return ">", big
    seen = little if little < big else big
    raise GGUFError(
        f"{origin}: unsupported GGUF version {seen} (this reader handles "
        f"{', '.join(str(v) for v in SUPPORTED_VERSIONS)}; v1 used 32-bit counts and is obsolete)"
    )


def _align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to the next multiple of ``alignment``."""
    return ((value + alignment - 1) // alignment) * alignment


def _parse(fp: BinaryIO, max_bytes: int, origin: str, file_size: Optional[int]) -> GGUFHeader:
    """The parser proper. Reads magic -> version -> counts -> KV block -> tensor table -> padding."""
    cur = _Cursor(fp, max_bytes=max_bytes, origin=origin)

    magic = cur.read(4)
    if magic != GGUF_MAGIC:
        raise GGUFError(
            f"{origin}: not a GGUF file (magic {magic!r}, expected {GGUF_MAGIC!r})"
        )
    cur.order, version = _detect_order(cur.read(4), origin)

    tensor_count = cur.u64()
    kv_count = cur.u64()
    if kv_count > MAX_KV_PAIRS:
        raise GGUFError(f"{origin}: {kv_count} metadata pairs exceeds the {MAX_KV_PAIRS} cap")
    if tensor_count > MAX_TENSORS:
        raise GGUFError(f"{origin}: {tensor_count} tensors exceeds the {MAX_TENSORS} cap")
    if cur.pos + kv_count * _MIN_KV_BYTES + tensor_count * _MIN_TENSOR_BYTES > max_bytes:
        raise GGUFError(
            f"{origin}: {kv_count} metadata pairs + {tensor_count} tensors need at least "
            f"{kv_count * _MIN_KV_BYTES + tensor_count * _MIN_TENSOR_BYTES} bytes, over the "
            f"{max_bytes}-byte budget"
        )

    kv: Dict[str, Any] = {}
    for _ in range(kv_count):
        key = cur.string()
        vtype = cur.u32()
        # Duplicate keys are malformed; last-wins matches llama.cpp and is not worth failing over.
        kv[key] = _read_value(cur, vtype)

    alignment = 32
    raw_alignment = kv.get("general.alignment")
    if raw_alignment is not None:
        if isinstance(raw_alignment, bool) or not isinstance(raw_alignment, (int, float)):
            raise GGUFError(f"{origin}: general.alignment is not a number ({raw_alignment!r})")
        alignment = int(raw_alignment)
        if alignment < 1 or alignment > MAX_ALIGNMENT or (alignment & (alignment - 1)) != 0:
            raise GGUFError(
                f"{origin}: general.alignment {alignment} is not a power of two in "
                f"[1, {MAX_ALIGNMENT}]"
            )

    tensors: List[TensorInfo] = []
    for _ in range(tensor_count):
        name = cur.string()
        n_dims = cur.u32()
        if n_dims > MAX_DIMS:
            raise GGUFError(
                f"{cur.where()}: tensor {name!r} declares {n_dims} dimensions (ggml allows "
                f"at most {MAX_DIMS})"
            )
        dims: List[int] = []
        for axis in range(n_dims):
            d = cur.u64()
            if d > MAX_DIM:
                raise GGUFError(
                    f"{cur.where()}: tensor {name!r} dim{axis} = {d} exceeds the {MAX_DIM} cap"
                )
            dims.append(d)
        ggml_type = cur.u32()
        offset = cur.u64()
        info = TensorInfo(name=name, dims=tuple(dims), ggml_type=ggml_type, offset=offset)
        if info.n_elements > MAX_ELEMENTS:
            raise GGUFError(
                f"{cur.where()}: tensor {name!r} claims {info.n_elements} elements, over the "
                f"{MAX_ELEMENTS} cap"
            )
        tensors.append(info)

    data_offset = _align_up(cur.pos, alignment)
    return GGUFHeader(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        kv=kv,
        tensors=tensors,
        alignment=alignment,
        data_offset=data_offset,
        header_bytes=data_offset,
        byte_order="little" if cur.order == "<" else "big",
        origin=origin,
        file_size=file_size,
    )


# =============================================================================================
# Public entry points
# =============================================================================================
SourceLike = Union[str, "os.PathLike[str]", Path, BinaryIO]


def read_header(
    source: SourceLike,
    *,
    max_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    file_size: Optional[int] = None,
) -> GGUFHeader:
    """Read the GGUF header from a path or an already-open binary file object.

    Reads only what the header needs — a few MiB for even the largest real model — so this is safe
    to call on a 400 GB file sitting on a slow disk. ``max_bytes`` is the hard budget: the parse
    raises :class:`GGUFError` rather than reading past it, which is what stops a malformed length
    field from becoming an allocation.

    When ``source`` is a path we ``stat`` it and record ``file_size``; when it is a file object we
    try ``fstat`` and accept ``None`` (a ``BytesIO`` has no size we should trust). Pass ``file_size``
    explicitly if you know the real on-disk size — for a sharded model it is the total across
    shards, which no single file can tell us.

    Raises :class:`GGUFTruncatedError` if the data ends mid-header, and :class:`GGUFError` for bad
    magic, an unsupported version, a structurally invalid field, or a guard-rail violation."""
    if hasattr(source, "read"):
        fp = source  # type: ignore[assignment]
        origin = str(getattr(fp, "name", "") or "<stream>")
        if file_size is None:
            try:
                file_size = os.fstat(fp.fileno()).st_size  # type: ignore[union-attr]
            except (OSError, AttributeError, io.UnsupportedOperation, ValueError):
                file_size = None
        return _parse(fp, max_bytes=max_bytes, origin=origin, file_size=file_size)

    path = Path(os.fspath(source))  # type: ignore[arg-type]
    if file_size is None:
        try:
            file_size = path.stat().st_size
        except OSError:
            file_size = None
    try:
        with path.open("rb") as handle:
            return _parse(handle, max_bytes=max_bytes, origin=str(path), file_size=file_size)
    except FileNotFoundError as exc:
        raise GGUFError(f"{path}: no such file") from exc
    except IsADirectoryError as exc:
        raise GGUFError(f"{path}: is a directory, not a GGUF file") from exc
    except PermissionError as exc:
        raise GGUFError(f"{path}: permission denied") from exc


def read_header_from_bytes(
    blob: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    origin: str = "<bytes>",
    file_size: Optional[int] = None,
) -> GGUFHeader:
    """Parse a header out of an in-memory blob (a range-fetched window, or a synthetic test file)."""
    return _parse(io.BytesIO(blob), max_bytes=max_bytes, origin=origin, file_size=file_size)


#: The injectable fetcher contract: ``fetch(url, start, length) -> bytes``. It must return AT MOST
#: ``length`` bytes beginning at absolute offset ``start``, and fewer only when the object itself
#: ends first — a short return is how :func:`read_header_from_url` learns the object's true size.
FetchRange = Callable[[str, int, int], bytes]


def urllib_range_fetcher(url: str, start: int, length: int) -> bytes:
    """Default :data:`FetchRange`: one HTTP Range request via ``urllib``. Pure stdlib.

    Refuses outright when ``FORGELOOP_OFFLINE`` is set, because "offline" must mean offline
    everywhere in ForgeLoop, not just in the places someone remembered. Honest limitation: a server
    that ignores ``Range`` will answer 200 with the WHOLE object; we slice the response to
    ``length``, so correctness is preserved but the bytes were still transferred. There is nothing a
    client can do about that beyond refusing to ask, which would break inspection for those hosts."""
    if os.environ.get("FORGELOOP_OFFLINE", "").strip().lower() not in ("", "0", "false", "no"):
        raise GGUFError(
            f"FORGELOOP_OFFLINE is set; refusing to range-fetch {url}"
        )
    import urllib.error
    import urllib.request

    end = start + length - 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    try:
        with urllib.request.urlopen(request) as response:  # noqa: S310 - caller-supplied URL
            return response.read(length)
    except urllib.error.URLError as exc:
        raise GGUFError(f"range fetch of {url} failed: {exc}") from exc


def read_header_from_url(
    url: str,
    fetch_range: Optional[FetchRange] = None,
    *,
    windows: Sequence[int] = URL_WINDOW_LADDER,
    max_bytes: int = URL_MAX_HEADER_BYTES,
) -> GGUFHeader:
    """Inspect a remote GGUF by pulling only its first few MiB — no download.

    The header lives at offset 0, so one Range request answers every question the fleet planner has
    about a model the user has not chosen yet. We start with the first window (1 MiB by default,
    which covers the overwhelming majority of files), parse, and grow only on
    :class:`GGUFTruncatedError` — i.e. only when the header genuinely did not fit, which in practice
    means a large tokenizer (a 256k-token vocabulary plus its merge list runs to several MiB).

    Two stopping rules keep this from becoming a slow download in disguise:

    * If a fetch returns FEWER bytes than requested, we have the whole object. A truncation now is a
      property of the file, not of the window, so we raise instead of asking for more.
    * The ladder is finite and ``max_bytes`` is a hard cap. A file whose header does not fit in the
      largest window is refused with a message that says so, rather than escalating forever.

    ``fetch_range`` is injected (default :func:`urllib_range_fetcher`) so this function is testable
    with zero network: the tests back it with :func:`build_synthetic_gguf` bytes."""
    fetcher = fetch_range if fetch_range is not None else urllib_range_fetcher
    if not windows:
        raise GGUFError("read_header_from_url: the window ladder is empty")

    ladder = [min(int(w), int(max_bytes)) for w in windows if int(w) > 0]
    if not ladder:
        raise GGUFError("read_header_from_url: no usable window sizes")

    last_error: Optional[GGUFTruncatedError] = None
    for window in ladder:
        blob = fetcher(url, 0, window)
        if not blob:
            raise GGUFError(f"{url}: range fetch returned no bytes")
        try:
            return read_header_from_bytes(
                blob, max_bytes=max_bytes, origin=url, file_size=None
            )
        except GGUFTruncatedError as exc:
            last_error = exc
            if len(blob) < window:
                # The server gave us everything it has: the object itself is shorter than the
                # header claims. Growing the window cannot help.
                raise GGUFTruncatedError(
                    f"{url}: the object is only {len(blob)} bytes and its header is incomplete"
                ) from exc
    raise GGUFError(
        f"{url}: the GGUF header did not fit in {ladder[-1]} bytes "
        f"(hard cap {max_bytes}); last error: {last_error}"
    )


# =============================================================================================
# Synthetic file builder — a TEST HELPER that is deliberately public
#
# A binary parser is only as good as the bytes you can point at it, and committing real GGUF files
# to a repo is both huge and unmaintainable. So the tests state the bytes they mean, in Python: this
# builder emits byte-exact valid files (both versions, both byte orders, every value type) and, via
# its override parameters, the pathological ones a real file will never give you -- a count field
# that claims 2^60 elements, a truncated tensor table, a wrong magic.
# =============================================================================================
@dataclass(frozen=True)
class GGUFValue:
    """An explicitly-typed metadata value, for when inference would pick the wrong type.

    ``build_synthetic_gguf({"n": 7})`` writes a UINT32; ``{"n": GGUFValue(GGUFValueType.INT8, 7)}``
    writes an INT8. The tests need this to cover all 13 types."""

    type: GGUFValueType
    value: Any


@dataclass(frozen=True)
class GGUFArray:
    """An explicitly-typed metadata array. ``values`` may hold nested :class:`GGUFArray` instances
    when ``element_type`` is ``ARRAY``.

    ``count_override`` writes a count field that disagrees with the number of elements actually
    emitted. It exists for exactly one purpose: proving that the reader rejects an absurd declared
    count in constant time instead of trying to honour it."""

    element_type: GGUFValueType
    values: Sequence[Any] = ()
    count_override: Optional[int] = None


def _infer_type(value: Any) -> GGUFValueType:
    """Pick a GGUF type for a plain Python value. Deterministic; documented in the builder docstring."""
    if isinstance(value, bool):
        return GGUFValueType.BOOL
    if isinstance(value, int):
        if 0 <= value < 2 ** 32:
            return GGUFValueType.UINT32
        if -(2 ** 31) <= value < 0:
            return GGUFValueType.INT32
        if 0 <= value < 2 ** 64:
            return GGUFValueType.UINT64
        return GGUFValueType.INT64
    if isinstance(value, float):
        return GGUFValueType.FLOAT32
    if isinstance(value, (str, bytes)):
        return GGUFValueType.STRING
    if isinstance(value, (list, tuple)):
        return GGUFValueType.ARRAY
    raise GGUFError(f"build_synthetic_gguf: cannot infer a GGUF type for {value!r}")


def _write_string(out: bytearray, text: Union[str, bytes], order: str) -> None:
    raw = text if isinstance(text, bytes) else str(text).encode("utf-8")
    out += struct.pack(order + "Q", len(raw))
    out += raw


def _write_value(out: bytearray, vtype: GGUFValueType, value: Any, order: str) -> None:
    """Write one value of ``vtype``. Mirrors :func:`_read_value` exactly."""
    if vtype is GGUFValueType.STRING:
        _write_string(out, value, order)
        return
    if vtype is GGUFValueType.ARRAY:
        if isinstance(value, GGUFArray):
            array = value
        elif isinstance(value, (list, tuple)):
            elem = _infer_type(value[0]) if value else GGUFValueType.INT32
            array = GGUFArray(element_type=elem, values=list(value))
        else:
            raise GGUFError(f"build_synthetic_gguf: {value!r} is not an array")
        count = array.count_override if array.count_override is not None else len(array.values)
        out += struct.pack(order + "I", int(array.element_type))
        out += struct.pack(order + "Q", int(count))
        for item in array.values:
            _write_value(out, array.element_type, item, order)
        return
    out += struct.pack(order + _SCALAR_FMT[vtype], value)


def _resolve_ggml_type(spec: Any) -> int:
    """Accept a ggml type as an int id or a (case-insensitive) name."""
    if isinstance(spec, GGMLTypeInfo):
        return spec.ident
    if isinstance(spec, int) and not isinstance(spec, bool):
        return int(spec)
    name = str(spec).strip().upper()
    if name not in GGML_TYPE_IDS:
        raise GGUFError(f"build_synthetic_gguf: unknown ggml type {spec!r}")
    return GGML_TYPE_IDS[name]


def build_synthetic_gguf(
    kv: Optional[Mapping[str, Any]] = None,
    tensors: Optional[Sequence[Any]] = None,
    *,
    version: int = 3,
    alignment: Optional[int] = None,
    byte_order: str = "little",
    magic: bytes = GGUF_MAGIC,
    kv_count_override: Optional[int] = None,
    tensor_count_override: Optional[int] = None,
    include_data: bool = False,
    truncate_at: Optional[int] = None,
) -> bytes:
    """Build a byte-exact GGUF file in memory. **Test helper**, exported on purpose.

    ``kv`` maps metadata keys to values. Plain Python values are typed by this rule, which is fixed
    so tests can rely on it: ``bool`` -> BOOL, ``str``/``bytes`` -> STRING, ``float`` -> FLOAT32,
    ``int`` -> UINT32 / INT32 / UINT64 / INT64 (smallest that holds it, unsigned preferred),
    ``list``/``tuple`` -> ARRAY whose element type is inferred from the first element (an empty list
    becomes an array of INT32 with count 0). Wrap a value in :class:`GGUFValue` or
    :class:`GGUFArray` for exact control — that is how the tests cover all 13 types and nesting.

    ``tensors`` is a sequence of mappings (``{"name": ..., "dims": [...], "type": "Q4_K"}``) or
    ``(name, dims, type)`` tuples or :class:`TensorInfo` instances. ``type`` accepts an id or a
    name. Offsets are assigned sequentially with correct alignment unless the entry supplies one, so
    a caller only has to state the shape it cares about.

    The override parameters build files that no quantizer would ever produce, which is the point:
    ``magic`` (bad magic), ``version`` (unsupported), ``kv_count_override`` /
    ``tensor_count_override`` (a count that lies about how many records follow — the allocation
    guard rails), ``truncate_at`` (cut the file short — the truncation path and the URL window
    ladder), ``byte_order="big"`` (the byte-swap detector).

    ``include_data`` appends zeroed tensor data after the aligned header; leave it False (the
    default) unless a test genuinely needs a file whose size matches its tensor table, since the
    data section is as large as the tensors say."""
    if byte_order not in ("little", "big"):
        raise GGUFError(f"build_synthetic_gguf: byte_order must be 'little' or 'big', got {byte_order!r}")
    order = "<" if byte_order == "little" else ">"

    kv_map: Dict[str, Any] = dict(kv or {})
    if alignment is not None:
        kv_map["general.alignment"] = GGUFValue(GGUFValueType.UINT32, int(alignment))
        align = int(alignment)
    else:
        # An alignment already present in `kv` must drive the padding we emit, or the file we build
        # would not agree with the file we parse.
        declared = kv_map.get("general.alignment")
        if isinstance(declared, GGUFValue):
            declared = declared.value
        align = int(declared) if isinstance(declared, int) and not isinstance(declared, bool) else 32

    # The DECLARED alignment goes into the metadata verbatim (tests deliberately declare illegal
    # ones to prove the reader rejects them); the alignment we actually pad WITH has to be sane, or
    # building the test file would divide by zero / allocate a terabyte before the reader ever
    # got a chance to complain.
    pad_align = align if (1 <= align <= MAX_ALIGNMENT and (align & (align - 1)) == 0) else 32

    raw_tensors: List[Tuple[str, Tuple[int, ...], int, Optional[int]]] = []
    for spec in tensors or ():
        if isinstance(spec, TensorInfo):
            raw_tensors.append((spec.name, tuple(spec.dims), int(spec.ggml_type), int(spec.offset)))
            continue
        if isinstance(spec, Mapping):
            name = str(spec.get("name", ""))
            dims = tuple(int(d) for d in spec.get("dims", spec.get("shape", ())))
            ttype = _resolve_ggml_type(spec.get("type", spec.get("ggml_type", "F32")))
            offset = spec.get("offset")
            raw_tensors.append((name, dims, ttype, None if offset is None else int(offset)))
            continue
        if isinstance(spec, (list, tuple)) and len(spec) >= 2:
            name = str(spec[0])
            dims = tuple(int(d) for d in spec[1])
            ttype = _resolve_ggml_type(spec[2]) if len(spec) > 2 else GGML_TYPE_IDS["F32"]
            offset = int(spec[3]) if len(spec) > 3 else None
            raw_tensors.append((name, dims, ttype, offset))
            continue
        raise GGUFError(f"build_synthetic_gguf: cannot read a tensor spec from {spec!r}")

    out = bytearray()
    out += magic
    out += struct.pack(order + "I", int(version))
    out += struct.pack(
        order + "Q",
        len(raw_tensors) if tensor_count_override is None else int(tensor_count_override),
    )
    out += struct.pack(
        order + "Q",
        len(kv_map) if kv_count_override is None else int(kv_count_override),
    )

    for key, value in kv_map.items():
        _write_string(out, key, order)
        if isinstance(value, GGUFValue):
            vtype, payload = value.type, value.value
        elif isinstance(value, GGUFArray):
            vtype, payload = GGUFValueType.ARRAY, value
        else:
            vtype, payload = _infer_type(value), value
        out += struct.pack(order + "I", int(vtype))
        _write_value(out, vtype, payload, order)

    cursor = 0
    data_len = 0
    for name, dims, ttype, offset in raw_tensors:
        info = TensorInfo(name=name, dims=dims, ggml_type=ttype, offset=0)
        placed = cursor if offset is None else offset
        _write_string(out, name, order)
        out += struct.pack(order + "I", len(dims))
        for d in dims:
            out += struct.pack(order + "Q", int(d))
        out += struct.pack(order + "I", int(ttype))
        out += struct.pack(order + "Q", int(placed))
        cursor = _align_up(placed + info.n_bytes, pad_align)
        data_len = max(data_len, placed + info.n_bytes)

    out += b"\x00" * (_align_up(len(out), pad_align) - len(out))
    if include_data:
        out += b"\x00" * data_len

    blob = bytes(out)
    return blob if truncate_at is None else blob[:int(truncate_at)]


__all__ = [
    "DEFAULT_MAX_HEADER_BYTES",
    "GGML_TYPES",
    "GGML_TYPE_IDS",
    "GGMLTypeInfo",
    "GGUF_FILE_TYPES",
    "GGUF_MAGIC",
    "GGUFArray",
    "GGUFError",
    "GGUFHeader",
    "GGUFTruncatedError",
    "GGUFValue",
    "GGUFValueType",
    "MAX_ARRAY_LEN",
    "MAX_KV_PAIRS",
    "MAX_STRING_BYTES",
    "MAX_TENSORS",
    "SUPPORTED_VERSIONS",
    "TensorInfo",
    "URL_MAX_HEADER_BYTES",
    "URL_WINDOW_LADDER",
    "build_synthetic_gguf",
    "ggml_type_name",
    "read_header",
    "read_header_from_bytes",
    "read_header_from_url",
    "urllib_range_fetcher",
]
