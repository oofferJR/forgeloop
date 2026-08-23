"""Batch-12: the GGUF header reader (forgeloop/fleet/gguf.py).

Testing a binary parser needs bytes, and committing a real GGUF to the repo is both enormous and
unmaintainable. So every file here is constructed in memory by ``build_synthetic_gguf`` — the tests
state the bytes they mean, in Python, and can build the pathological cases no real quantizer would
ever produce: an array claiming 2^60 elements, a key whose length field is 2^60, a truncated tensor
table, a big-endian file.

Hermetic and fast by construction: no network (the range-fetch ladder is exercised against an
injected fetcher over an in-memory blob), no GPU, no model files, no subprocesses."""
from __future__ import annotations

import io
import struct

import pytest

from forgeloop.fleet.gguf import (
    GGML_TYPES,
    GGUF_MAGIC,
    GGUFArray,
    GGUFError,
    GGUFHeader,
    GGUFTruncatedError,
    GGUFValue,
    GGUFValueType,
    build_synthetic_gguf,
    ggml_type_name,
    read_header,
    read_header_from_bytes,
    read_header_from_url,
)
from forgeloop.fleet.types import FleetError
from forgeloop.fleet.util import MIB

VT = GGUFValueType


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _tiny_kv() -> dict:
    """The smallest metadata block that still identifies an architecture."""
    return {"general.architecture": "llama", "llama.block_count": 4}


def _fetcher(blob: bytes, log: list | None = None):
    """A :data:`FetchRange` backed by an in-memory blob, recording every window it was asked for.

    Mirrors a well-behaved HTTP server: it returns AT MOST ``length`` bytes and fewer only when the
    object itself ends first, which is precisely the signal the window ladder uses to stop."""

    def fetch(url: str, start: int, length: int) -> bytes:
        if log is not None:
            log.append((url, start, length))
        return blob[start:start + length]

    return fetch


# ---------------------------------------------------------------------------------------------
# Magic, version, byte order
# ---------------------------------------------------------------------------------------------
def test_bad_magic_is_rejected():
    blob = build_synthetic_gguf(_tiny_kv(), magic=b"GGML")
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "not a GGUF file" in str(exc.value)


def test_gguf_error_is_a_fleet_error():
    """One ``except FleetError`` must catch the whole provisioning path."""
    assert issubclass(GGUFError, FleetError)
    assert issubclass(GGUFTruncatedError, GGUFError)


@pytest.mark.parametrize("version", [2, 3])
def test_both_supported_versions_round_trip(version):
    blob = build_synthetic_gguf(_tiny_kv(), version=version)
    header = read_header_from_bytes(blob)
    assert header.version == version
    assert header.architecture == "llama"
    assert header.kv["llama.block_count"] == 4


@pytest.mark.parametrize("version", [0, 1, 4, 99])
def test_unsupported_versions_are_refused(version):
    blob = build_synthetic_gguf(_tiny_kv(), version=version)
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "unsupported GGUF version" in str(exc.value)


def test_big_endian_is_detected_from_the_byte_swapped_version():
    """The ASCII magic is identical in both orders, so the version word is the only discriminator."""
    blob = build_synthetic_gguf(
        {"general.architecture": "llama", "llama.embedding_length": 4096},
        [("blk.0.attn_q.weight", (4096, 4096), "Q4_K")],
        byte_order="big",
    )
    header = read_header_from_bytes(blob)
    assert header.byte_order == "big"
    assert header.kv["llama.embedding_length"] == 4096
    assert header.tensors[0].dims == (4096, 4096)


# ---------------------------------------------------------------------------------------------
# Metadata value types
# ---------------------------------------------------------------------------------------------
def test_every_scalar_value_type_round_trips():
    """All 13 GGUF value types, written explicitly and read back."""
    kv = {
        "t.u8": GGUFValue(VT.UINT8, 200),
        "t.i8": GGUFValue(VT.INT8, -120),
        "t.u16": GGUFValue(VT.UINT16, 65000),
        "t.i16": GGUFValue(VT.INT16, -32000),
        "t.u32": GGUFValue(VT.UINT32, 4_000_000_000),
        "t.i32": GGUFValue(VT.INT32, -2_000_000_000),
        "t.f32": GGUFValue(VT.FLOAT32, 0.5),
        "t.bool_true": GGUFValue(VT.BOOL, True),
        "t.bool_false": GGUFValue(VT.BOOL, False),
        "t.str": GGUFValue(VT.STRING, "hello ünïcode"),
        "t.u64": GGUFValue(VT.UINT64, 2 ** 63 + 7),
        "t.i64": GGUFValue(VT.INT64, -(2 ** 62)),
        "t.f64": GGUFValue(VT.FLOAT64, 1.0 / 3.0),
        "t.arr": GGUFArray(VT.INT32, [1, -2, 3]),
    }
    header = read_header_from_bytes(build_synthetic_gguf(kv))
    assert header.kv["t.u8"] == 200
    assert header.kv["t.i8"] == -120
    assert header.kv["t.u16"] == 65000
    assert header.kv["t.i16"] == -32000
    assert header.kv["t.u32"] == 4_000_000_000
    assert header.kv["t.i32"] == -2_000_000_000
    assert header.kv["t.f32"] == pytest.approx(0.5)
    assert header.kv["t.bool_true"] is True
    assert header.kv["t.bool_false"] is False
    assert header.kv["t.str"] == "hello ünïcode"
    assert header.kv["t.u64"] == 2 ** 63 + 7
    assert header.kv["t.i64"] == -(2 ** 62)
    assert header.kv["t.f64"] == pytest.approx(1.0 / 3.0)
    assert header.kv["t.arr"] == [1, -2, 3]
    assert header.kv_count == len(kv)


def test_inferred_types_follow_the_documented_rule():
    """Plain Python values must type deterministically, since the tests rely on that mapping."""
    header = read_header_from_bytes(
        build_synthetic_gguf(
            {
                "a.flag": True,
                "a.small": 7,
                "a.negative": -7,
                "a.huge": 2 ** 40,
                "a.real": 2.5,
                "a.text": "x",
                "a.list": ["p", "q"],
                "a.empty": [],
            }
        )
    )
    assert header.kv["a.flag"] is True
    assert header.kv["a.small"] == 7
    assert header.kv["a.negative"] == -7
    assert header.kv["a.huge"] == 2 ** 40
    assert header.kv["a.real"] == pytest.approx(2.5)
    assert header.kv["a.text"] == "x"
    assert header.kv["a.list"] == ["p", "q"]
    assert header.kv["a.empty"] == []


def test_string_arrays_and_a_realistic_vocabulary():
    tokens = [f"tok{i}" for i in range(512)]
    header = read_header_from_bytes(
        build_synthetic_gguf({"tokenizer.ggml.tokens": tokens})
    )
    assert header.kv["tokenizer.ggml.tokens"] == tokens
    assert len(header.kv["tokenizer.ggml.tokens"]) == 512


def test_nested_arrays_round_trip():
    """ARRAY may carry ARRAY; the reader must recurse and the builder must mirror it."""
    nested = GGUFArray(
        VT.ARRAY,
        [
            GGUFArray(VT.INT32, [1, 2]),
            GGUFArray(VT.INT32, [3, 4, 5]),
            GGUFArray(VT.ARRAY, [GGUFArray(VT.STRING, ["deep"])]),
        ],
    )
    header = read_header_from_bytes(build_synthetic_gguf({"n.nested": nested}))
    assert header.kv["n.nested"] == [[1, 2], [3, 4, 5], [["deep"]]]


def test_nesting_deeper_than_the_cap_is_rejected():
    array = GGUFArray(VT.INT32, [1])
    for _ in range(12):
        array = GGUFArray(VT.ARRAY, [array])
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(build_synthetic_gguf({"n.deep": array}))
    assert "nesting" in str(exc.value)


def test_unknown_value_type_is_rejected():
    blob = bytearray(build_synthetic_gguf({"k": GGUFValue(VT.UINT8, 1)}))
    # The value type u32 sits after the magic(4) + version(4) + counts(16) + key length(8) + "k"(1).
    type_at = 4 + 4 + 8 + 8 + 8 + 1
    blob[type_at:type_at + 4] = struct.pack("<I", 77)
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(bytes(blob))
    assert "unknown metadata value type" in str(exc.value)


# ---------------------------------------------------------------------------------------------
# Allocation guard rails — a hostile file must raise, never allocate
# ---------------------------------------------------------------------------------------------
def test_absurd_kv_count_is_refused_in_constant_time():
    blob = build_synthetic_gguf(_tiny_kv(), kv_count_override=2 ** 60)
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    message = str(exc.value)
    assert "metadata pairs" in message


def test_absurd_tensor_count_is_refused():
    blob = build_synthetic_gguf(_tiny_kv(), tensor_count_override=2 ** 62)
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "tensors exceeds" in str(exc.value)


def test_absurd_array_count_is_refused_before_any_element_is_read():
    """``count`` is an attacker-controlled u64; the pre-check must reject it without looping."""
    blob = build_synthetic_gguf(
        {"bad": GGUFArray(VT.UINT32, [1, 2, 3], count_override=2 ** 60)}
    )
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "array of" in str(exc.value)


def test_array_count_within_the_cap_but_over_the_budget_is_refused():
    """Even a "plausible" count must not be honoured past the byte budget."""
    blob = build_synthetic_gguf(
        {"bad": GGUFArray(VT.UINT64, [1], count_override=10_000_000)}
    )
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob, max_bytes=64 * 1024)
    assert "budget" in str(exc.value)


def test_absurd_string_length_is_refused():
    """Hand-built bytes: a key whose length field claims 2^60. No allocation may happen."""
    blob = (
        GGUF_MAGIC
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)          # tensor_count
        + struct.pack("<Q", 1)          # kv_count
        + struct.pack("<Q", 2 ** 60)    # key length
        + b"xxxx"
    )
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "exceeds" in str(exc.value)


def test_max_bytes_budget_is_enforced():
    tokens = [f"token-{i:05d}" for i in range(2000)]
    blob = build_synthetic_gguf({"tokenizer.ggml.tokens": tokens})
    assert read_header_from_bytes(blob, max_bytes=len(blob)).kv_count == 1
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob, max_bytes=1024)
    assert "budget" in str(exc.value)


def test_too_many_dimensions_is_refused():
    blob = build_synthetic_gguf(
        _tiny_kv(), [("weird", (2, 2, 2, 2, 2), "F32")]
    )
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "dimensions" in str(exc.value)


def test_absurd_dimension_is_refused():
    blob = build_synthetic_gguf(_tiny_kv(), [("huge", (2 ** 50,), "F32")])
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "exceeds" in str(exc.value)


@pytest.mark.parametrize("alignment_value", [0, 3, 100, 2 ** 40])
def test_invalid_alignment_is_refused(alignment_value):
    blob = build_synthetic_gguf(
        {
            "general.architecture": "llama",
            "general.alignment": GGUFValue(VT.UINT32, alignment_value)
            if alignment_value < 2 ** 32
            else GGUFValue(VT.UINT64, alignment_value),
        }
    )
    with pytest.raises(GGUFError) as exc:
        read_header_from_bytes(blob)
    assert "alignment" in str(exc.value)


# ---------------------------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cut", [0, 2, 4, 8, 16, 24, 40, 60])
def test_truncation_anywhere_raises_truncated_not_something_worse(cut):
    blob = build_synthetic_gguf(
        {"general.architecture": "llama", "llama.block_count": 32},
        [("blk.0.attn_q.weight", (4096, 4096), "Q4_K")],
    )
    assert cut < len(blob)
    with pytest.raises(GGUFError):
        read_header_from_bytes(blob[:cut])


def test_truncated_mid_tensor_table_is_a_truncation_error():
    """alignment=1 means no trailing padding, so the cut lands inside the last tensor record."""
    blob = build_synthetic_gguf(
        _tiny_kv(),
        [("a", (32,), "F32"), ("b", (32,), "F32"), ("c", (32,), "F32")],
        alignment=1,
    )
    with pytest.raises(GGUFTruncatedError):
        read_header_from_bytes(blob[:len(blob) - 12])


def test_truncate_at_helper_matches_a_manual_slice():
    kv = _tiny_kv()
    full = build_synthetic_gguf(kv)
    assert build_synthetic_gguf(kv, truncate_at=17) == full[:17]


# ---------------------------------------------------------------------------------------------
# Tensor table: sizes, histograms, parameter counts
# ---------------------------------------------------------------------------------------------
def test_ggml_type_table_block_layouts_are_exact():
    """Spot-check the block layout constants that make byte sizes exact rather than approximate."""
    expected = {
        "F32": (1, 4),
        "F16": (1, 2),
        "BF16": (1, 2),
        "Q4_0": (32, 18),
        "Q8_0": (32, 34),
        "Q4_K": (256, 144),
        "Q6_K": (256, 210),
        "IQ4_XS": (256, 136),
        "TQ2_0": (256, 66),
    }
    by_name = {t.name: t for t in GGML_TYPES.values()}
    for name, (block, size) in expected.items():
        assert (by_name[name].block_size, by_name[name].type_size) == (block, size), name
    # Q4_K is 4.5 bits per weight once the super-block scales are counted, not 4.
    assert by_name["Q4_K"].bits_per_weight == pytest.approx(4.5)
    assert by_name["F16"].bits_per_weight == pytest.approx(16.0)


def test_tensor_sizes_use_the_block_layout():
    blob = build_synthetic_gguf(
        _tiny_kv(),
        [
            ("a.f32", (256,), "F32"),
            ("a.f16", (256,), "F16"),
            ("a.q4k", (256,), "Q4_K"),
            ("a.q6k", (512, 2), "Q6_K"),
        ],
    )
    header = read_header_from_bytes(blob)
    sizes = {t.name: t.n_bytes for t in header.tensors}
    assert sizes["a.f32"] == 256 * 4
    assert sizes["a.f16"] == 256 * 2
    assert sizes["a.q4k"] == 144                      # one 256-element super-block
    assert sizes["a.q6k"] == (512 // 256) * 210 * 2   # blocks along dim 0, times dim 1


def test_parameter_count_is_the_exact_sum_of_shapes():
    blob = build_synthetic_gguf(
        _tiny_kv(),
        [
            ("token_embd.weight", (4096, 32000), "Q4_K"),
            ("blk.0.attn_q.weight", (4096, 4096), "Q4_K"),
            ("blk.0.attn_norm.weight", (4096,), "F32"),
        ],
    )
    header = read_header_from_bytes(blob)
    assert header.n_params == 4096 * 32000 + 4096 * 4096 + 4096
    assert header.tensor_count == 3


def test_dtype_histograms_and_dominant_type():
    """The dominant type is chosen by BYTES: hundreds of tiny F32 norms must not outvote the weights."""
    tensors = [("blk.%d.norm.weight" % i, (4096,), "F32") for i in range(200)]
    tensors.append(("blk.0.ffn_down.weight", (4096, 11008), "Q4_K"))
    header = read_header_from_bytes(build_synthetic_gguf(_tiny_kv(), tensors))
    counts = header.dtype_counts()
    assert counts == {"F32": 200, "Q4_K": 1}
    assert header.dominant_type == "Q4_K"
    assert header.dtype_bytes()["Q4_K"] > header.dtype_bytes()["F32"]
    # Deterministic ordering: histograms are key-sorted so output diffs cleanly.
    assert list(counts) == sorted(counts)


def test_bits_per_weight_is_measured_from_this_file():
    header = read_header_from_bytes(
        build_synthetic_gguf(_tiny_kv(), [("w", (4096, 4096), "Q4_K")])
    )
    assert header.bits_per_weight == pytest.approx(4.5, abs=0.01)


def test_unknown_ggml_type_is_tolerated_and_reported():
    """A file from a newer llama.cpp must still yield exact parameter counts."""
    blob = build_synthetic_gguf(_tiny_kv(), [("future", (1024, 1024), 61)])
    header = read_header_from_bytes(blob)
    assert header.n_params == 1024 * 1024          # dims are dims, regardless of type
    assert header.tensors[0].n_bytes == 0          # size unknown, reported as such
    assert header.unknown_type_ids == [61]
    assert ggml_type_name(61) == "UNKNOWN(61)"
    assert "unknown-types" in header.summary()


def test_alignment_drives_the_data_offset():
    for alignment in (32, 64, 4096):
        blob = build_synthetic_gguf(
            _tiny_kv(), [("w", (64,), "F32")], alignment=alignment
        )
        header = read_header_from_bytes(blob)
        assert header.alignment == alignment
        assert header.data_offset % alignment == 0
        assert header.data_offset == header.header_bytes
        assert header.data_offset >= len(blob) - alignment


def test_default_alignment_is_32_when_unstated():
    header = read_header_from_bytes(build_synthetic_gguf(_tiny_kv()))
    assert header.alignment == 32


def test_tensor_offsets_are_assigned_with_alignment():
    header = read_header_from_bytes(
        build_synthetic_gguf(
            _tiny_kv(),
            [("a", (100,), "F32"), ("b", (100,), "F32")],
            alignment=64,
        )
    )
    assert header.tensors[0].offset == 0
    assert header.tensors[1].offset == 448   # ceil(400 / 64) * 64


def test_empty_file_has_no_tensors_and_no_params():
    header = read_header_from_bytes(build_synthetic_gguf({}, []))
    assert header.tensors == []
    assert header.n_params == 0
    assert header.tensor_bytes == 0
    assert header.dominant_type == ""
    assert header.bits_per_weight == 0.0
    assert header.architecture == ""


# ---------------------------------------------------------------------------------------------
# Quantization labels
# ---------------------------------------------------------------------------------------------
def test_file_type_supplies_the_quant_label():
    header = read_header_from_bytes(
        build_synthetic_gguf(
            {"general.architecture": "llama", "general.file_type": GGUFValue(VT.UINT32, 15)},
            [("w", (4096, 4096), "Q4_K")],
        )
    )
    assert header.file_type == 15
    assert header.quant_label == "Q4_K_M"


def test_quant_label_falls_back_to_the_dominant_tensor_type():
    header = read_header_from_bytes(
        build_synthetic_gguf(_tiny_kv(), [("w", (4096, 4096), "Q6_K")])
    )
    assert header.file_type is None
    assert header.quant_label == "Q6_K"


def test_unrecognized_file_type_falls_back_rather_than_lying():
    header = read_header_from_bytes(
        build_synthetic_gguf(
            {"general.architecture": "llama", "general.file_type": GGUFValue(VT.UINT32, 999)},
            [("w", (4096, 4096), "Q5_K")],
        )
    )
    assert header.quant_label == "Q5_K"


# ---------------------------------------------------------------------------------------------
# Reading from paths and streams
# ---------------------------------------------------------------------------------------------
def test_read_header_from_a_path(tmp_path):
    blob = build_synthetic_gguf(_tiny_kv(), [("w", (32,), "F32")])
    path = tmp_path / "model.gguf"
    path.write_bytes(blob)
    header = read_header(path)
    assert header.architecture == "llama"
    assert header.file_size == len(blob)
    assert header.origin == str(path)


def test_read_header_from_a_string_path(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(build_synthetic_gguf(_tiny_kv()))
    assert read_header(str(path)).architecture == "llama"


def test_read_header_from_an_open_file_object(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(build_synthetic_gguf(_tiny_kv()))
    with path.open("rb") as handle:
        header = read_header(handle)
    assert header.architecture == "llama"
    assert header.file_size == path.stat().st_size


def test_read_header_from_a_bytesio_has_no_file_size():
    header = read_header(io.BytesIO(build_synthetic_gguf(_tiny_kv())))
    assert header.file_size is None


def test_missing_file_and_directory_raise_gguf_error(tmp_path):
    with pytest.raises(GGUFError) as exc:
        read_header(tmp_path / "nope.gguf")
    assert "no such file" in str(exc.value)
    with pytest.raises(GGUFError):
        read_header(tmp_path)


def test_reading_does_not_consume_the_data_section(tmp_path):
    """The header parse must stop at the data section — this is what makes a 40 GB file cheap."""
    blob = build_synthetic_gguf(
        _tiny_kv(), [("w", (2048, 2048), "F32")], include_data=True
    )
    path = tmp_path / "big.gguf"
    path.write_bytes(blob)
    header = read_header(path)
    assert header.data_offset < 1024
    assert header.file_size == len(blob)
    assert len(blob) > header.data_offset + 16_000_000  # the data section really is there


class _CountingStream(io.BytesIO):
    """A BytesIO that records how many bytes the parser actually pulled."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:  # type: ignore[override]
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk


def test_parser_reads_only_a_bounded_prefix_of_a_large_file():
    data = build_synthetic_gguf(
        _tiny_kv(), [("w", (4096, 4096), "F16")], include_data=True
    )
    stream = _CountingStream(data)
    header = read_header(stream)
    assert header.n_params == 4096 * 4096
    # 1 MiB refill buffer plus the header itself; nowhere near the 32 MiB of tensor data.
    assert stream.bytes_read <= 2 * MIB
    assert len(data) > 30 * MIB


# ---------------------------------------------------------------------------------------------
# HTTP range reads — inspect a model without downloading it
# ---------------------------------------------------------------------------------------------
def test_range_read_parses_from_the_first_window():
    blob = build_synthetic_gguf(
        {"general.architecture": "llama", "llama.block_count": 32},
        [("w", (4096, 4096), "Q4_K")],
        include_data=True,
    )
    log: list = []
    header = read_header_from_url("https://example.invalid/m.gguf", _fetcher(blob, log))
    assert header.architecture == "llama"
    assert header.kv["llama.block_count"] == 32
    assert len(log) == 1                       # one request, no growth needed
    assert log[0] == ("https://example.invalid/m.gguf", 0, 1 * MIB)


def test_range_read_grows_the_window_when_the_header_does_not_fit():
    """A large tokenizer pushes the header past the first window; the ladder must widen."""
    tokens = [f"token-{i:06d}" for i in range(60_000)]  # ~1.2 MiB of header
    blob = build_synthetic_gguf(
        {"general.architecture": "llama", "tokenizer.ggml.tokens": tokens},
        [("w", (4096, 4096), "Q4_K")],
    )
    assert len(blob) > 1 * MIB
    log: list = []
    header = read_header_from_url("https://example.invalid/m.gguf", _fetcher(blob, log))
    assert len(header.kv["tokenizer.ggml.tokens"]) == 60_000
    assert [entry[2] for entry in log] == [1 * MIB, 4 * MIB]


def test_range_read_stops_when_the_object_is_smaller_than_the_window():
    """A short response means we already have the whole object: growing cannot help."""
    blob = build_synthetic_gguf(_tiny_kv(), [("a", (32,), "F32")])[:40]
    log: list = []
    with pytest.raises(GGUFTruncatedError) as exc:
        read_header_from_url("https://example.invalid/m.gguf", _fetcher(blob, log))
    assert "incomplete" in str(exc.value)
    assert len(log) == 1


def test_range_read_gives_up_at_the_hard_cap():
    """The ladder is finite: a header that never fits is refused, not chased forever."""
    blob = build_synthetic_gguf({f"pad.key.{i:04d}": f"value-{i:04d}" for i in range(200)})
    assert len(blob) > 512
    log: list = []
    with pytest.raises(GGUFError) as exc:
        read_header_from_url(
            "https://example.invalid/m.gguf", _fetcher(blob, log), windows=(256, 512)
        )
    assert "did not fit" in str(exc.value)
    assert [entry[2] for entry in log] == [256, 512]


def test_range_read_refuses_a_header_that_cannot_fit_the_hard_cap():
    """A declared length larger than ``max_bytes`` is refused outright, not chased up the ladder."""
    tokens = [f"token-{i:06d}" for i in range(50_000)]
    blob = build_synthetic_gguf({"tokenizer.ggml.tokens": tokens})
    log: list = []
    with pytest.raises(GGUFError) as exc:
        read_header_from_url(
            "https://example.invalid/m.gguf",
            _fetcher(blob, log),
            windows=(1024, 4096),
            max_bytes=4096,
        )
    assert "budget" in str(exc.value)
    assert len(log) == 1


def test_range_read_rejects_an_empty_response():
    with pytest.raises(GGUFError) as exc:
        read_header_from_url("https://example.invalid/m.gguf", _fetcher(b""))
    assert "no bytes" in str(exc.value)


def test_range_read_refuses_an_empty_ladder():
    with pytest.raises(GGUFError):
        read_header_from_url("https://example.invalid/m.gguf", _fetcher(b"x"), windows=())


def test_default_fetcher_refuses_when_forgeloop_offline_is_set(monkeypatch):
    """FORGELOOP_OFFLINE must mean offline everywhere, including here."""
    from forgeloop.fleet.gguf import urllib_range_fetcher

    monkeypatch.setenv("FORGELOOP_OFFLINE", "1")
    with pytest.raises(GGUFError) as exc:
        urllib_range_fetcher("https://example.invalid/m.gguf", 0, 1024)
    assert "FORGELOOP_OFFLINE" in str(exc.value)


# ---------------------------------------------------------------------------------------------
# Determinism and the record itself
# ---------------------------------------------------------------------------------------------
def test_builder_is_deterministic():
    kv = {"general.architecture": "llama", "tokenizer.ggml.tokens": ["a", "b", "c"]}
    tensors = [("w", (256, 256), "Q4_K"), ("n", (256,), "F32")]
    assert build_synthetic_gguf(kv, tensors) == build_synthetic_gguf(kv, tensors)


def test_header_defaults_are_a_valid_empty_record():
    header = GGUFHeader()
    assert header.architecture == ""
    assert header.arch_get("block_count") is None
    assert header.get("anything", "fallback") == "fallback"
    assert header.n_params == 0
    assert header.summary().startswith("GGUF v3")


def test_arch_get_uses_the_architecture_prefix():
    header = read_header_from_bytes(
        build_synthetic_gguf({"general.architecture": "qwen3moe", "qwen3moe.expert_count": 128})
    )
    assert header.arch_get("expert_count") == 128
    assert header.arch_get("nope", 0) == 0
