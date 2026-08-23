"""Batch-12: the fleet downloader (forgeloop/fleet/download.py).

Not one socket is opened by this file. Everything reaches the network through the injectable
``fetch`` callable, so the fake below can play every server behaviour that matters — honouring a
Range, ignoring a Range, dropping the connection mid-body, serving a corrupt file, refusing a range
as unsatisfiable — deterministically and in milliseconds.

The cases here are the ones that cost a user real time or real bytes when they are wrong: a resume
that silently produces a corrupt file, a checksum failure that leaves the bad file in place for the
next run to "resume", and a 100 GB download that starts on a 40 GB volume."""
from __future__ import annotations

import hashlib

import pytest

from forgeloop.fleet import download as dl
from forgeloop.fleet.types import ModelFile


# ---------------------------------------------------------------------------------------------
# A fake HTTP server
# ---------------------------------------------------------------------------------------------
class FakeResponse:
    """The minimal response surface :func:`download` uses: ``status``, ``headers``, ``read(n)``.

    Deliberately the shape of ``http.client.HTTPResponse``, which is what makes the real fetcher
    and this fake interchangeable without an adapter."""

    def __init__(self, status: int, headers: dict, body: bytes) -> None:
        self.status = status
        self.headers = dict(headers)
        self._body = body
        self._pos = 0
        self.read_sizes: list = []
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if size is None or size < 0:
            chunk = self._body[self._pos:]
        else:
            chunk = self._body[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class FakeServer:
    """A one-file HTTP server with configurable misbehaviour.

    ``supports_range=False`` reproduces the server that answers a Range request with the whole body
    and a 200 — the case that corrupts a naive resumer. ``truncate_at`` reproduces a dropped
    connection: the declared Content-Length is honest, the body is short."""

    def __init__(self, content: bytes = b"", supports_range: bool = True,
                 truncate_at: int = None, status: int = None, declared_delta: int = 0) -> None:
        self.content = content
        self.supports_range = supports_range
        self.truncate_at = truncate_at
        self.status = status
        self.declared_delta = declared_delta
        self.requests: list = []
        self.responses: list = []

    def __call__(self, url: str, headers: dict = None, timeout: float = None) -> FakeResponse:
        request_headers = dict(headers or {})
        self.requests.append((url, request_headers))
        if self.status is not None:
            response = FakeResponse(self.status, {}, b"")
            self.responses.append(response)
            return response

        start = 0
        ranged = "Range" in request_headers and self.supports_range
        if ranged:
            start = int(request_headers["Range"].split("=", 1)[1].split("-", 1)[0])
            if start >= len(self.content):
                response = FakeResponse(416, {"Content-Range": f"bytes */{len(self.content)}"}, b"")
                self.responses.append(response)
                return response

        body = self.content[start:] if ranged else self.content
        head = {"Content-Length": str(len(body) + self.declared_delta)}
        if ranged:
            head["Content-Range"] = f"bytes {start}-{len(self.content) - 1}/{len(self.content)}"
        if self.truncate_at is not None:
            body = body[:self.truncate_at]
        response = FakeResponse(206 if ranged else 200, head, body)
        self.responses.append(response)
        return response


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


CONTENT = bytes(range(256)) * 40  # 10240 bytes, non-repeating enough to catch a mis-splice


# ---------------------------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------------------------
def test_download_writes_verifies_and_renames_atomically(tmp_path):
    server = FakeServer(CONTENT)
    dest = tmp_path / "model.gguf"
    out = dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT),
                      sha256=_sha(CONTENT), fetch=server)
    assert out == dest
    assert dest.read_bytes() == CONTENT
    assert not (tmp_path / "model.gguf.part").exists()  # the .part is consumed by the rename
    assert server.responses[0].closed


def test_download_streams_in_chunks_and_never_reads_the_whole_body(tmp_path):
    """A 70 GB model must download on a 16 GB machine: every read is bounded by chunk_size."""
    server = FakeServer(CONTENT)
    dl.download("https://h/m", tmp_path / "m", fetch=server, chunk_size=512,
                expected_size=len(CONTENT))
    sizes = server.responses[0].read_sizes
    assert sizes and max(sizes) == 512
    assert len(sizes) >= len(CONTENT) // 512


def test_download_is_idempotent_when_the_file_is_already_correct(tmp_path):
    dest = tmp_path / "model.gguf"
    dest.write_bytes(CONTENT)
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert server.requests == []  # not one byte, not one request


def test_download_replaces_a_file_that_fails_verification(tmp_path):
    dest = tmp_path / "model.gguf"
    dest.write_bytes(b"stale garbage")
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert dest.read_bytes() == CONTENT
    assert len(server.requests) == 1


def test_progress_reports_absolute_bytes_and_a_finite_rate(tmp_path):
    ticks = iter([float(i) for i in range(1000)])
    seen: list = []
    server = FakeServer(CONTENT)
    dl.download("https://h/m", tmp_path / "m", expected_size=len(CONTENT), fetch=server,
                chunk_size=1024, progress=lambda d, t, r: seen.append((d, t, r)),
                clock=lambda: next(ticks))
    assert [d for d, _, _ in seen] == sorted(d for d, _, _ in seen)  # monotone
    assert seen[-1][0] == len(CONTENT)
    assert all(total == len(CONTENT) for _, total, _ in seen)
    assert all(rate >= 0.0 for _, _, rate in seen)
    assert seen[-1][2] > 0.0


# ---------------------------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------------------------
def test_download_resumes_from_a_partial_file(tmp_path):
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(CONTENT[:4096])
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert dest.read_bytes() == CONTENT
    assert server.requests[0][1]["Range"] == "bytes=4096-"
    assert server.responses[0].status == 206


def test_download_restarts_when_the_server_ignores_the_range(tmp_path):
    """A 200 in answer to a Range means the body is the WHOLE file. Appending it to the partial
    would produce a file of exactly the wrong size and, with no checksum, a silent corruption."""
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(CONTENT[:4096])
    server = FakeServer(CONTENT, supports_range=False)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert dest.read_bytes() == CONTENT


def test_resume_false_discards_the_partial_file(tmp_path):
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(b"junk")
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), fetch=server,
                resume=False)
    assert dest.read_bytes() == CONTENT
    assert "Range" not in server.requests[0][1]


def test_416_with_a_complete_partial_file_is_finalized_not_refetched(tmp_path):
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(CONTENT)
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert dest.read_bytes() == CONTENT
    assert server.responses[0].status == 416
    assert len(server.requests) == 1  # no second transfer


def test_416_with_a_stale_oversized_partial_file_restarts(tmp_path):
    """A .part longer than the file belongs to different content served at the same URL."""
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(b"Q" * (len(CONTENT) + 500))
    server = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=server)
    assert dest.read_bytes() == CONTENT
    assert [r.status for r in server.responses] == [416, 200]


# ---------------------------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------------------------
def test_truncated_download_keeps_the_partial_file_for_a_retry(tmp_path):
    dest = tmp_path / "model.gguf"
    server = FakeServer(CONTENT, truncate_at=3000)
    with pytest.raises(dl.TruncatedDownload):
        dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), fetch=server)
    part = tmp_path / "model.gguf.part"
    assert part.exists() and part.read_bytes() == CONTENT[:3000]
    assert not dest.exists()

    # ...and the retry resumes from exactly there, producing the correct file.
    good = FakeServer(CONTENT)
    dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT), sha256=_sha(CONTENT),
                fetch=good)
    assert dest.read_bytes() == CONTENT
    assert good.requests[0][1]["Range"] == "bytes=3000-"


def test_checksum_mismatch_deletes_the_corrupt_file_and_never_publishes_it(tmp_path):
    dest = tmp_path / "model.gguf"
    server = FakeServer(b"wrong bytes entirely")
    with pytest.raises(dl.ChecksumMismatch) as excinfo:
        dl.download("https://h/model.gguf", dest, sha256=_sha(CONTENT), fetch=server)
    assert not dest.exists()                              # never appears at the destination
    assert not (tmp_path / "model.gguf.part").exists()    # and is not left as resume state
    assert "sha256" in str(excinfo.value)


def test_a_body_longer_than_declared_is_deleted(tmp_path):
    """More bytes than the Content-Length promised: nothing about this response is trustworthy."""
    dest = tmp_path / "model.gguf"
    server = FakeServer(CONTENT, declared_delta=-100)
    with pytest.raises(dl.DownloadError) as excinfo:
        dl.download("https://h/model.gguf", dest, fetch=server)
    assert "longer than declared" in str(excinfo.value)
    assert not (tmp_path / "model.gguf.part").exists()
    assert not dest.exists()


def test_a_server_that_declares_a_different_size_is_refused(tmp_path):
    """The catalog says 10 GB, the server says 4 GB: one of them is describing other content, and
    guessing which would hand the user a plausible file nobody asked for."""
    dest = tmp_path / "model.gguf"
    server = FakeServer(CONTENT)
    with pytest.raises(dl.DownloadError) as excinfo:
        dl.download("https://h/model.gguf", dest, expected_size=len(CONTENT) - 100, fetch=server)
    assert "expected" in str(excinfo.value)
    assert not (tmp_path / "model.gguf.part").exists()
    assert not dest.exists()


def test_http_error_status_is_reported_with_its_code(tmp_path):
    server = FakeServer(CONTENT, status=404)
    with pytest.raises(dl.HttpError) as excinfo:
        dl.download("https://h/model.gguf", tmp_path / "m", fetch=server)
    assert excinfo.value.status == 404


def test_every_download_error_is_a_fleet_error():
    """One ``except FleetError`` still catches the whole fleet."""
    from forgeloop.fleet.types import FleetError
    for cls in (dl.DownloadError, dl.ChecksumMismatch, dl.TruncatedDownload,
                dl.InsufficientDiskSpace, dl.HttpError):
        assert issubclass(cls, FleetError)


# ---------------------------------------------------------------------------------------------
# Disk space
# ---------------------------------------------------------------------------------------------
def test_download_refuses_to_start_without_room(tmp_path, monkeypatch):
    """Never start a 100 GB download on a 40 GB volume — and never open the socket to find out."""
    monkeypatch.setattr(dl, "free_bytes", lambda path: 1000)
    server = FakeServer(CONTENT)
    with pytest.raises(dl.InsufficientDiskSpace) as excinfo:
        dl.download("https://h/model.gguf", tmp_path / "m", expected_size=100_000, fetch=server)
    assert server.requests == []
    assert "free" in str(excinfo.value)


def test_disk_check_accounts_for_the_bytes_already_downloaded(tmp_path, monkeypatch):
    """Resuming the last megabyte of a 100 GB file must not demand 100 GB of free space."""
    monkeypatch.setattr(dl, "free_bytes", lambda path: 4096)
    (tmp_path / "m.part").write_bytes(CONTENT[:-1024])
    server = FakeServer(CONTENT)
    dl.download("https://h/m", tmp_path / "m", expected_size=len(CONTENT), fetch=server)
    assert (tmp_path / "m").read_bytes() == CONTENT


def test_disk_check_applies_the_safety_multiplier(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "free_bytes", lambda path: 1100)
    with pytest.raises(dl.InsufficientDiskSpace):
        dl.check_disk_space(tmp_path, 1000, min_free_multiplier=1.15)
    dl.check_disk_space(tmp_path, 900, min_free_multiplier=1.15)  # 1035 < 1100: fine


def test_unknown_size_skips_the_check_rather_than_inventing_one(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "free_bytes", lambda path: 0)
    dl.check_disk_space(tmp_path, None)
    dl.check_disk_space(tmp_path, 0)


def test_unmeasurable_free_space_does_not_block_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "free_bytes", lambda path: None)
    dl.check_disk_space(tmp_path, 10 ** 12)


def test_free_bytes_walks_up_to_an_existing_ancestor(tmp_path):
    assert dl.free_bytes(tmp_path / "a" / "b" / "c") is not None


# ---------------------------------------------------------------------------------------------
# The default opener (still no network: both paths raise before any socket)
# ---------------------------------------------------------------------------------------------
def test_urlopen_fetch_refuses_a_non_http_scheme():
    with pytest.raises(dl.DownloadError):
        dl.urlopen_fetch("file:///etc/passwd")
    with pytest.raises(dl.DownloadError):
        dl.urlopen_fetch("ftp://h/x")


def test_offline_switch_blocks_the_default_opener(monkeypatch):
    monkeypatch.setenv(dl.OFFLINE_ENV, "1")
    assert dl.offline() is True
    with pytest.raises(dl.DownloadError) as excinfo:
        dl.urlopen_fetch("https://huggingface.co/x")
    assert dl.OFFLINE_ENV in str(excinfo.value)


def test_offline_does_not_override_an_injected_fetcher(tmp_path, monkeypatch):
    """An explicit fetch is an explicit statement about where the bytes come from."""
    monkeypatch.setenv(dl.OFFLINE_ENV, "1")
    server = FakeServer(CONTENT)
    dl.download("https://h/m", tmp_path / "m", expected_size=len(CONTENT), fetch=server)
    assert (tmp_path / "m").read_bytes() == CONTENT


def test_offline_recognises_only_affirmative_values(monkeypatch):
    assert dl.offline(env={}) is False
    assert dl.offline(env={dl.OFFLINE_ENV: "0"}) is False
    assert dl.offline(env={dl.OFFLINE_ENV: "yes"}) is True


# ---------------------------------------------------------------------------------------------
# Sharded models
# ---------------------------------------------------------------------------------------------
def test_parse_shard():
    assert dl.parse_shard("model-00002-of-00005.gguf") == (2, 5)
    assert dl.parse_shard("Qwen3-30B-Q4_K_M-00001-of-00003.gguf") == (1, 3)
    assert dl.parse_shard("model-00001-of-00002.safetensors") == (1, 2)
    assert dl.parse_shard("model.gguf") is None
    assert dl.parse_shard("q4-0-of-1") is None  # index 0: 1-based, so this is not a shard marker


def test_parse_shard_is_the_same_rule_the_hub_grouped_with():
    """This module and forgeloop.fleet.quant must agree on what a shard set is.

    They once did not, in both directions, and each direction was a silent data loss:

    * A hand-rolled ``model-1-of-3.gguf`` set was grouped by the hub but called UNSHARDED here, so
      ``verify_shard_set`` skipped the completeness check on exactly the repos most likely to ship
      an incomplete split.
    * Nonsense the owner rejects was accepted here — ``-00-of-05`` as ``(0, 5)`` and
      ``-00007-of-00003`` as ``(7, 3)`` — putting an index of 0 or an out-of-range part into the
      grouping that decides whether a download may proceed."""
    from forgeloop.fleet import quant as fq

    for name in ("model-1-of-3.gguf", "model_1_of_3.gguf", "m-00001-OF-00003.bin",
                 "m-00-of-05.gguf", "m-00007-of-00003.gguf", "model.gguf", "q4-0-of-1",
                 "Qwen3-30B-Q4_K_M-00001-of-00003.gguf"):
        index, total = fq.parse_shard(name)
        want = None if index is None else (index, total)
        assert dl.parse_shard(name) == want, name

    assert dl.parse_shard("model-1-of-3.gguf") == (1, 3), "narrow suffixes are real shard sets"
    assert dl.parse_shard("m-00-of-05.gguf") is None, "index 0 is malformed, not shard zero"
    assert dl.parse_shard("m-00007-of-00003.gguf") is None, "part 7 of 3 is malformed"


def test_verify_shard_set_catches_a_missing_part_of_a_narrow_suffix_set():
    """The completeness check must cover hand-rolled ``-1-of-3`` sets, not just zero-padded ones."""
    files = [ModelFile(filename=f"m-{i}-of-3.gguf") for i in (1, 3)]
    with pytest.raises(dl.DownloadError, match="shard"):
        dl.verify_shard_set(files)
    dl.verify_shard_set([ModelFile(filename=f"m-{i}-of-3.gguf") for i in (1, 2, 3)])


def test_shard_group_separates_two_different_splits():
    assert dl.shard_group("a-00001-of-00002.gguf") == dl.shard_group("a-00002-of-00002.gguf")
    assert dl.shard_group("a-00001-of-00002.gguf") != dl.shard_group("b-00001-of-00002.gguf")


def test_shard_info_prefers_the_contract_fields(tmp_path):
    explicit = ModelFile(filename="weights.gguf", shard_index=2, shard_total=3)
    assert dl.shard_info(explicit) == (2, 3)
    assert dl.shard_info(ModelFile(filename="m-00002-of-00003.gguf")) == (2, 3)
    assert dl.shard_info(ModelFile(filename="m.gguf")) is None


def test_verify_shard_set_catches_a_missing_part():
    files = [ModelFile(filename=f"m-0000{i}-of-00003.gguf") for i in (1, 3)]
    with pytest.raises(dl.DownloadError) as excinfo:
        dl.verify_shard_set(files)
    assert "missing part(s) 2" in str(excinfo.value)


def test_verify_shard_set_catches_two_mixed_splits():
    files = [ModelFile(filename="m-00001-of-00002.gguf", shard_index=1, shard_total=2),
             ModelFile(filename="m-00002-of-00002.gguf", shard_index=2, shard_total=3)]
    with pytest.raises(dl.DownloadError) as excinfo:
        dl.verify_shard_set(files)
    assert "disagrees" in str(excinfo.value)


def test_verify_shard_set_accepts_a_complete_set_and_ignores_plain_files():
    dl.verify_shard_set([ModelFile(filename=f"m-0000{i}-of-00003.gguf") for i in (1, 2, 3)]
                        + [ModelFile(filename="config.json")])


def test_hf_file_url():
    url = dl.hf_file_url(ModelFile(repo_id="Qwen/Q", filename="m.gguf"))
    assert url == "https://huggingface.co/Qwen/Q/resolve/main/m.gguf"


# ---------------------------------------------------------------------------------------------
# download_all
# ---------------------------------------------------------------------------------------------
class FakeHost:
    """A multi-file fake server: a dict of url -> bytes."""

    def __init__(self, files: dict) -> None:
        self.files = files
        self.requests: list = []

    def __call__(self, url: str, headers: dict = None, timeout: float = None) -> FakeResponse:
        self.requests.append(url)
        body = self.files[url]
        return FakeResponse(200, {"Content-Length": str(len(body))}, body)


def _shards(count: int = 3) -> list:
    return [ModelFile(repo_id="org/m", filename=f"m-0000{i}-of-0000{count}.gguf",
                      size_bytes=len(CONTENT), sha256=_sha(CONTENT))
            for i in range(1, count + 1)]


def test_download_all_fetches_every_shard(tmp_path):
    files = _shards()
    host = FakeHost({dl.hf_file_url(f): CONTENT for f in files})
    paths = dl.download_all(files, tmp_path, fetch=host)
    assert [p.name for p in paths] == [f.filename for f in files]
    assert all(p.read_bytes() == CONTENT for p in paths)
    assert len(host.requests) == 3


def test_download_all_reports_progress_across_the_whole_set(tmp_path):
    files = _shards()
    host = FakeHost({dl.hf_file_url(f): CONTENT for f in files})
    seen: list = []
    dl.download_all(files, tmp_path, fetch=host, chunk_size=4096,
                    progress=lambda d, t, r: seen.append((d, t)))
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert seen[-1] == (3 * len(CONTENT), 3 * len(CONTENT))


def test_download_all_refuses_an_incomplete_set_before_downloading_anything(tmp_path):
    files = [_shards()[0], _shards()[2]]
    host = FakeHost({})
    with pytest.raises(dl.DownloadError):
        dl.download_all(files, tmp_path, fetch=host)
    assert host.requests == []


def test_download_all_checks_room_for_the_whole_set_not_one_file(tmp_path, monkeypatch):
    """Per-file checks would happily fill the volume with four of five shards."""
    files = _shards()
    monkeypatch.setattr(dl, "free_bytes", lambda path: int(len(CONTENT) * 2))
    host = FakeHost({dl.hf_file_url(f): CONTENT for f in files})
    with pytest.raises(dl.InsufficientDiskSpace):
        dl.download_all(files, tmp_path, fetch=host)
    assert host.requests == []


def test_download_all_skips_shards_that_are_already_present(tmp_path):
    files = _shards()
    (tmp_path / files[0].filename).write_bytes(CONTENT)
    host = FakeHost({dl.hf_file_url(f): CONTENT for f in files})
    dl.download_all(files, tmp_path, fetch=host)
    assert len(host.requests) == 2
    assert files[0].filename not in " ".join(host.requests)


def test_download_all_accepts_an_injected_url_builder(tmp_path):
    files = _shards(2)
    host = FakeHost({f"https://mirror/{f.filename}": CONTENT for f in files})
    dl.download_all(files, tmp_path, url_for=lambda f: f"https://mirror/{f.filename}", fetch=host)
    assert all(url.startswith("https://mirror/") for url in host.requests)
