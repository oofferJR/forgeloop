"""Batch-12: the fleet's Hugging Face Hub client (forgeloop/fleet/hub.py).

**Nothing here touches the network.** Every :class:`HubClient` in this file is constructed with an
injected ``fetch`` callable that serves bytes from ``tests/fixtures/hub/`` (hand-authored, API-shaped
JSON — see the README there), records the URLs it was asked for, and returns whatever status the
test wants. That is the whole reason ``fetch`` is a constructor argument rather than an
implementation detail: a suite that has to monkeypatch ``urllib`` internals to stay offline is one
refactor away from silently making real requests.

The bulk of the file is :func:`parse_reference`, because it is the fleet's front door and the only
component whose input is literally "whatever was in the user's clipboard". The rest covers the four
things that are easy to get quietly wrong: LFS sizes (a pointer size where a 6.7 GB file should be),
shard grouping (nine files that are one model), the trust ranking (popularity must not beat
provenance), and the offline guard (which exists to convert a 75-second hang into an instant,
explained failure)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeloop.fleet import hub as fh
from forgeloop.fleet.hub import TOKEN_ENV_VARS, HubClient, HubError, HubRef
from forgeloop.fleet.types import FleetError, ModelFile

FIXTURES = Path(__file__).parent / "fixtures" / "hub"

MULTIQUANT = "bartowski/Qwen_Qwen3-8B-GGUF"
SHARDED = "unsloth/Llama-3.3-70B-Instruct-GGUF"
SAFETENSORS = "Qwen/Qwen3-8B"


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class RecordingFetch:
    """A fake ``fetch(url, headers) -> (status, body)`` that routes on URL substrings.

    Routes are tried in order; the first whose needle appears in the URL wins. Everything else gets
    ``default``, which is a Hub-shaped 404 — so a test that forgets to stub an endpoint fails with
    the same error a typo'd repo id would produce, rather than with a KeyError."""

    def __init__(self, *routes, default=(404, b'{"error":"Repository not found"}')):
        self.routes = list(routes)
        self.default = default
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        for needle, status, body in self.routes:
            if needle in url:
                return status, body
        return self.default

    @property
    def urls(self):
        return [u for u, _ in self.calls]


def make_client(fetch, **kwargs) -> HubClient:
    """A client that never sleeps: the retry path is worth covering, real backoff is not."""
    kwargs.setdefault("retries", 3)
    kwargs.setdefault("retry_base_delay", 0.0)
    return HubClient(fetch=fetch, **kwargs)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """The developer's own HF_TOKEN / offline flags must not change what these tests assert.

    Clears every name in ``TOKEN_ENV_VARS`` rather than a hard-coded pair. The pair used to
    include ``HUGGINGFACE_HUB_TOKEN``, which is not a Hugging Face variable, and to omit the real
    legacy ``HUGGING_FACE_HUB_TOKEN`` — so a developer authenticated the legacy way leaked a live
    Authorization header into the tests that assert there is none."""
    for var in tuple(TOKEN_ENV_VARS) + ("HF_ENDPOINT", "FORGELOOP_OFFLINE", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def tree_client():
    """Multi-quant repo served through the tree endpoint (the primary path)."""
    fetch = RecordingFetch(("/tree/", 200, fixture("tree_multiquant.json")),
                           ("/api/models/", 200, fixture("model_info_multiquant.json")))
    return make_client(fetch), fetch


@pytest.fixture
def siblings_client():
    """Sharded repo whose tree endpoint 404s — exercises the model-info ``siblings`` fallback."""
    fetch = RecordingFetch(("/tree/", 404, b'{"error":"Not found"}'),
                           ("/api/models/", 200, fixture("model_info_sharded_70b.json")))
    return make_client(fetch), fetch


# =============================================================================================
# parse_reference — the front door
# =============================================================================================
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Qwen/Qwen3-8B", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("  Qwen/Qwen3-8B  ", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ('"Qwen/Qwen3-8B"', HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("gpt2", HubRef(kind="repo", repo_id="gpt2")),
        ("https://huggingface.co/Qwen/Qwen3-8B",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("https://huggingface.co/Qwen/Qwen3-8B/",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("https://huggingface.co/Qwen/Qwen3-8B?library=transformers#usage",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("http://huggingface.co/Qwen/Qwen3-8B", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("hf.co/Qwen/Qwen3-8B", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("https://hf.co/Qwen/Qwen3-8B", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        ("www.huggingface.co/Qwen/Qwen3-8B", HubRef(kind="repo", repo_id="Qwen/Qwen3-8B")),
        # A file, the way a browser hands it to you.
        ("https://huggingface.co/bartowski/Q-GGUF/blob/main/Q-Q4_K_M.gguf",
         HubRef(kind="file", repo_id="bartowski/Q-GGUF", filename="Q-Q4_K_M.gguf",
                revision="main", quant="Q4_K_M")),
        ("https://huggingface.co/bartowski/Q-GGUF/resolve/main/Q-Q4_K_M.gguf?download=true",
         HubRef(kind="file", repo_id="bartowski/Q-GGUF", filename="Q-Q4_K_M.gguf",
                revision="main", quant="Q4_K_M")),
        # A pinned revision and a file in a subfolder — both must survive.
        ("https://huggingface.co/u/r/resolve/abc123/sub/dir/m-IQ4_XS.gguf",
         HubRef(kind="file", repo_id="u/r", filename="sub/dir/m-IQ4_XS.gguf",
                revision="abc123", quant="IQ4_XS")),
        ("https://huggingface.co/u/r/blob/main/README.md",
         HubRef(kind="file", repo_id="u/r", filename="README.md", revision="main", quant=None)),
        # A canonical (owner-less) repo id inside a URL.
        ("https://huggingface.co/gpt2/blob/main/m-Q4_0.gguf",
         HubRef(kind="file", repo_id="gpt2", filename="m-Q4_0.gguf", revision="main",
                quant="Q4_0")),
        # Tree URLs are repos; a quant subfolder is a real constraint and is kept.
        ("https://huggingface.co/u/r/tree/main/Q4_K_M",
         HubRef(kind="repo", repo_id="u/r", revision="main", quant="Q4_K_M")),
        ("https://huggingface.co/u/r/tree/dev",
         HubRef(kind="repo", repo_id="u/r", revision="dev")),
        # Shorthand suffixes.
        ("Qwen/Qwen3-8B-GGUF:Q4_K_M",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B-GGUF", quant="Q4_K_M")),
        ("Qwen/Qwen3-8B-GGUF:q4_k_m",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B-GGUF", quant="Q4_K_M")),
        ("gpt2:IQ4_XS", HubRef(kind="repo", repo_id="gpt2", quant="IQ4_XS")),
        # An unrecognized ":tag" is a revision, not a quant — the registry decides which.
        ("Qwen/Qwen3-8B:refs-pr-3",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B", revision="refs-pr-3")),
        ("Qwen/Qwen3-8B@abc123",
         HubRef(kind="repo", repo_id="Qwen/Qwen3-8B", revision="abc123")),
    ],
)
def test_parse_reference_hub_forms(text, expected):
    assert fh.parse_reference(text) == expected


def test_parse_reference_local_file(tmp_path):
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    path.write_bytes(b"GGUF")
    ref = fh.parse_reference(str(path))
    assert ref.kind == "local_file"
    assert ref.is_local
    assert ref.filename == "Qwen3-8B-Q4_K_M.gguf"
    assert ref.quant == "Q4_K_M"
    assert Path(ref.path) == path
    assert ref.revision == ""  # a revision is meaningless for a file on your disk


def test_parse_reference_local_dir(tmp_path):
    ref = fh.parse_reference(str(tmp_path))
    assert ref.kind == "local_dir" and ref.is_local
    assert Path(ref.path) == tmp_path
    assert ref.repo_id == "" and ref.filename is None


def test_an_existing_path_beats_a_repo_id_of_the_same_spelling(tmp_path, monkeypatch):
    (tmp_path / "Qwen" / "Qwen3-8B").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert fh.parse_reference("Qwen/Qwen3-8B").kind == "local_dir"


@pytest.mark.parametrize(
    "text,quant",
    [
        (r"C:\models\llama-Q4_K_M.gguf", "Q4_K_M"),
        (r"C:/models/llama-IQ4_XS.gguf", "IQ4_XS"),
        ("/opt/models/llama-Q4_0.gguf", "Q4_0"),
        ("./m-Q6_K.gguf", "Q6_K"),
        ("../m.gguf", None),
        (r"relative\windows\m-Q8_0.gguf", "Q8_0"),
        ("plain-name-Q5_K_M.gguf", "Q5_K_M"),  # bare .gguf with no separators is still a path
    ],
)
def test_parse_reference_paths_that_do_not_exist_are_still_paths(text, quant):
    """Reporting "no such file" for a typo'd path beats reporting "repository not found"."""
    ref = fh.parse_reference(text)
    assert ref.kind == "local_file"
    assert ref.quant == quant
    assert ref.path


def test_parse_reference_expands_the_home_shortcut():
    ref = fh.parse_reference("~/models/m-Q6_K.gguf")
    assert ref.kind == "local_file"
    assert "~" not in ref.path
    assert ref.quant == "Q6_K"


def test_a_scheme_less_hub_blob_path_is_not_mistaken_for_a_local_file():
    ref = fh.parse_reference("hf.co/u/r/blob/main/m-Q4_K_M.gguf")
    assert ref.kind == "file" and ref.repo_id == "u/r" and ref.quant == "Q4_K_M"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "a/b/c",                                  # three segments: a URL that lost its host
        "not a repo id!",
        "https://example.com/owner/repo",         # a real URL, wrong site
        "https://huggingface.co/",                # no repo at all
        "/no-such-forgeloop-dir/models",          # path-shaped, absent, and not a .gguf
    ],
)
def test_parse_reference_rejects_what_it_cannot_parse(text):
    with pytest.raises(HubError):
        fh.parse_reference(text)


def test_hub_errors_are_fleet_errors():
    """One `except FleetError` must catch the entire provisioning path."""
    assert issubclass(HubError, FleetError)
    with pytest.raises(FleetError):
        fh.parse_reference("a/b/c")


def test_parse_reference_works_offline(monkeypatch):
    monkeypatch.setenv("FORGELOOP_OFFLINE", "1")
    assert fh.parse_reference("Qwen/Qwen3-8B").repo_id == "Qwen/Qwen3-8B"


# =============================================================================================
# Listing files
# =============================================================================================
def test_list_files_uses_the_tree_endpoint_and_filters_to_gguf(tree_client):
    client, fetch = tree_client
    files = client.list_files(MULTIQUANT)
    assert "/tree/main" in fetch.urls[0] and "recursive=true" in fetch.urls[0]
    assert all(isinstance(f, ModelFile) for f in files)
    assert [f.quant for f in files] == ["IQ4_XS", "Q2_K", "Q4_K_M", "Q6_K", "Q8_0"]
    assert all(f.repo_id == MULTIQUANT for f in files)


def test_list_files_skips_directories_and_non_gguf(tree_client):
    client, _ = tree_client
    names = [f.filename for f in client.list_files(MULTIQUANT)]
    assert "README.md" not in names and "imatrix" not in names
    every = [f.filename for f in client.list_files(MULTIQUANT, gguf_only=False)]
    assert "README.md" in every and "imatrix" not in every  # the directory is still skipped


def test_lfs_size_beats_the_pointer_size(tree_client):
    """The fixture's Q6_K entry reports a 135-byte top-level size (the LFS pointer) next to a
    6.7 GB lfs.size. Preferring the wrong one makes a 6.7 GB model look like it fits anywhere."""
    client, _ = tree_client
    q6 = next(f for f in client.list_files(MULTIQUANT) if f.quant == "Q6_K")
    assert q6.size_bytes == 6_725_062_400


def test_sha256_comes_only_from_lfs_and_is_lowercased(tree_client):
    client, _ = tree_client
    by_quant = {f.quant: f for f in client.list_files(MULTIQUANT)}
    assert by_quant["Q8_0"].sha256 == (
        "22222222a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4"
    )
    # A non-LFS entry's `oid` is a 40-hex git blob SHA-1 over different bytes. It must NOT be
    # presented as a content hash.
    assert by_quant["Q2_K"].sha256 is None
    assert by_quant["Q2_K"].size_bytes == 3_281_283_072  # size still comes from the top level


def test_uppercase_lfs_sha256_field_is_normalized():
    fetch = RecordingFetch(("/tree/", 404, b"{}"),
                           ("/api/models/", 200, fixture("model_info_multiquant.json")))
    client = make_client(fetch)
    q4 = next(f for f in client.list_files(MULTIQUANT) if f.quant == "Q4_K_M")
    assert q4.sha256 == "55555555a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4a1b2c3d4"


def test_list_files_falls_back_to_model_info_siblings_when_tree_404s(siblings_client):
    client, fetch = siblings_client
    files = client.list_files(SHARDED)
    assert "/tree/" in fetch.urls[0]
    assert "blobs=true" in fetch.urls[1]  # the fallback asks for sizes, not just filenames
    assert len(files) == 8
    assert all(f.filename.lower().endswith(".gguf") for f in files)


def test_shards_are_parsed_off_the_filename(siblings_client):
    client, _ = siblings_client
    shard = next(f for f in client.list_files(SHARDED) if "Q8_0-00002" in f.filename)
    assert (shard.shard_index, shard.shard_total) == (2, 3)
    assert shard.is_sharded
    single = next(f for f in client.list_files(SHARDED) if f.quant == "IQ2_XXS")
    assert (single.shard_index, single.shard_total) == (None, None)
    assert not single.is_sharded


def test_a_safetensors_only_repo_reports_no_gguf():
    fetch = RecordingFetch(("/tree/", 404, b"{}"),
                           ("/api/models/", 200, fixture("model_info_safetensors_only.json")))
    client = make_client(fetch)
    assert client.list_files(SAFETENSORS) == []
    assert client.get_quantizations(SAFETENSORS) == {}
    # ...but the repo is not empty, which is what lets a caller say "this needs converting"
    # instead of "not found".
    assert len(client.list_files(SAFETENSORS, gguf_only=False)) == 11


# =============================================================================================
# Quantization grouping
# =============================================================================================
def test_get_quantizations_groups_shards_and_sums_their_sizes(siblings_client):
    client, _ = siblings_client
    quants = client.get_quantizations(SHARDED)

    # Ordered best-first by the quant registry, not by the API's ordering.
    assert list(quants) == ["Q8_0", "Q4_K_M", "Q2_K", "IQ2_XXS"]

    q4 = quants["Q4_K_M"][0]
    assert q4.size_bytes == 24_999_845_632 + 17_509_345_280
    assert q4.filename.endswith("-00001-of-00002.gguf")  # what you pass to llama-server
    assert (q4.shard_index, q4.shard_total) == (1, 2)
    assert q4.sha256 is None  # a set of files has no single content hash

    q8 = quants["Q8_0"][0]
    assert q8.size_bytes == 26_843_545_600 + 26_843_545_600 + 21_290_848_256
    assert q8.shard_total == 3


def test_a_shard_set_collapses_to_exactly_one_entry(siblings_client):
    client, _ = siblings_client
    quants = client.get_quantizations(SHARDED)
    assert all(len(entries) == 1 for entries in quants.values())


def test_quant_tag_in_a_subfolder_is_still_found(siblings_client):
    """unsloth-style layout: the basename carries no tag, only the directory does."""
    client, _ = siblings_client
    q2 = client.get_quantizations(SHARDED)["Q2_K"][0]
    assert q2.filename == "Q2_K/Llama-3.3-70B-Instruct-00001-of-00002.gguf"
    assert q2.size_bytes == 16_106_127_360 + 13_421_772_800


def test_unsharded_files_pass_through_untouched(siblings_client):
    client, _ = siblings_client
    iq2 = client.get_quantizations(SHARDED)["IQ2_XXS"][0]
    assert iq2.size_bytes == 18_179_950_592
    assert iq2.sha256 is not None  # a single file DOES have a content hash


def test_group_files_is_pure_and_keeps_unlabelled_files():
    files = [
        ModelFile(repo_id="u/r", filename="model.gguf", size_bytes=10),
        ModelFile(repo_id="u/r", filename="m-Q4_K_M.gguf", size_bytes=20, quant="Q4_K_M"),
    ]
    grouped = fh.group_files(files)
    assert list(grouped) == ["Q4_K_M", fh.UNKNOWN_QUANT]
    assert grouped[fh.UNKNOWN_QUANT][0].filename == "model.gguf"


def test_group_files_keeps_the_same_quant_in_two_folders_separate():
    files = [
        ModelFile(repo_id="u/r", filename="a/m-00001-of-00002.gguf", size_bytes=5,
                  quant="Q4_K_M", shard_index=1, shard_total=2),
        ModelFile(repo_id="u/r", filename="a/m-00002-of-00002.gguf", size_bytes=5,
                  quant="Q4_K_M", shard_index=2, shard_total=2),
        ModelFile(repo_id="u/r", filename="b/m-00001-of-00002.gguf", size_bytes=7,
                  quant="Q4_K_M", shard_index=1, shard_total=2),
        ModelFile(repo_id="u/r", filename="b/m-00002-of-00002.gguf", size_bytes=7,
                  quant="Q4_K_M", shard_index=2, shard_total=2),
    ]
    entries = fh.group_files(files)["Q4_K_M"]
    assert [e.size_bytes for e in entries] == [10, 14]


def test_grouping_is_deterministic(siblings_client):
    client, _ = siblings_client
    first = client.get_quantizations(SHARDED)
    second = client.get_quantizations(SHARDED)
    assert list(first) == list(second)
    assert [f.filename for f in first["Q8_0"]] == [f.filename for f in second["Q8_0"]]


# =============================================================================================
# Search, model info, URLs, revisions
# =============================================================================================
def test_search_models_builds_the_query_the_api_expects():
    fetch = RecordingFetch(("/api/models?", 200, fixture("search_models.json")))
    hits = make_client(fetch).search_models("qwen3 8b", limit=5)
    url = fetch.urls[0]
    assert "search=qwen3+8b" in url
    assert "filter=gguf" in url
    assert "sort=downloads" in url and "direction=-1" in url
    assert "limit=5" in url
    assert len(hits) == 5 and hits[0]["id"]


def test_search_models_optional_filters():
    fetch = RecordingFetch(("/api/models?", 200, b"[]"))
    client = make_client(fetch)
    client.search_models("q", gguf=False, author="bartowski", tags=["imatrix"], sort=None)
    url = fetch.urls[0]
    assert "author=bartowski" in url
    assert "filter=imatrix" in url and "filter=gguf" not in url
    assert "sort=" not in url


def test_search_models_validates_its_inputs():
    client = make_client(RecordingFetch())
    with pytest.raises(ValueError, match="sort"):
        client.search_models("q", sort="popularity")
    with pytest.raises(ValueError, match="limit"):
        client.search_models("q", limit=0)
    with pytest.raises(HubError):
        client.search_models("   ")


def test_search_models_rejects_a_non_list_payload():
    client = make_client(RecordingFetch(("/api/models?", 200, b'{"error":"nope"}')))
    with pytest.raises(HubError, match="expected a JSON list"):
        client.search_models("q")


def test_get_model_asks_for_blobs_so_sizes_come_back(tree_client):
    client, fetch = tree_client
    info = client.get_model(MULTIQUANT)
    assert "blobs=true" in fetch.urls[0]
    assert info["id"] == MULTIQUANT
    assert info["siblings"] and info["downloads"] == 481203


def test_resolve_url_is_pure_string_composition(monkeypatch):
    client = make_client(RecordingFetch())
    assert client.resolve_url("u/r", "m-Q4_K_M.gguf") == (
        "https://huggingface.co/u/r/resolve/main/m-Q4_K_M.gguf"
    )
    # Subfolders survive; everything else is percent-encoded.
    assert client.resolve_url("u/r", "Q4_K_M/m 1.gguf", "abc123") == (
        "https://huggingface.co/u/r/resolve/abc123/Q4_K_M/m%201.gguf"
    )
    monkeypatch.setenv("FORGELOOP_OFFLINE", "1")
    assert client.resolve_url("u/r", "m.gguf")  # composition needs no network


def test_resolve_url_validates():
    client = make_client(RecordingFetch())
    with pytest.raises(HubError):
        client.resolve_url("u/r", "")
    with pytest.raises(HubError):
        client.resolve_url("a/b/c", "m.gguf")


def test_resolve_revision_returns_the_commit_sha(tree_client):
    client, fetch = tree_client
    fetch.routes.insert(0, ("/revision/main", 200, b'{"sha":"deadbeefcafe"}'))
    assert client.resolve_revision(MULTIQUANT) == "deadbeefcafe"


def test_resolve_revision_falls_back_to_model_info(siblings_client):
    client, fetch = siblings_client
    fetch.routes.insert(0, ("/revision/", 404, b'{"error":"Not found"}'))
    assert client.resolve_revision(SHARDED) == "2" * 40


def test_resolve_revision_returns_the_request_when_the_api_gives_no_sha():
    """An unresolvable revision is a known-unknown. Returning the branch name keeps the download
    working; inventing a sha would fake reproducibility."""
    client = make_client(RecordingFetch(("/revision/", 200, b"{}")))
    assert client.resolve_revision("u/r", "dev") == "dev"


# =============================================================================================
# Errors and retries
# =============================================================================================
def test_non_200_becomes_a_hub_error_carrying_status_and_body():
    body = b'{"error":"Repository Not Found for url: https://huggingface.co/api/models/u/r"}'
    client = make_client(RecordingFetch(("/api/", 404, body)))
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert exc.value.status == 404
    assert "HTTP 404" in str(exc.value)
    assert "Repository Not Found" in str(exc.value)  # the Hub's own message is the explanation


@pytest.mark.parametrize(
    "status,needle",
    [(401, "HF_TOKEN"), (403, "gated"), (404, "no such repository"), (429, "rate limited")],
)
def test_common_statuses_get_an_interpretation(status, needle):
    client = make_client(RecordingFetch(("/api/", status, b"{}")), retries=1)
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert needle in str(exc.value)


def test_a_200_with_a_non_json_body_is_not_retried():
    """A captive portal or a broken mirror. Retrying arrives at the same place, slower."""
    fetch = RecordingFetch(("/api/", 200, b"<html>captive portal</html>"))
    client = make_client(fetch)
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert "not JSON" in str(exc.value)
    assert "captive portal" in str(exc.value)  # the body prefix is what identifies the culprit
    assert len(fetch.calls) == 1


def test_an_undecodable_body_still_produces_a_readable_error():
    client = make_client(RecordingFetch(("/api/", 500, b"\xff\xfe\x00garbage")), retries=1)
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert "HTTP 500" in str(exc.value)  # reporting an error must never itself raise


def test_transient_failures_are_retried_then_succeed():
    class Flaky(RecordingFetch):
        def __call__(self, url, headers):
            self.calls.append((url, dict(headers)))
            if len(self.calls) < 3:
                return 503, b"upstream busy"
            return 200, fixture("model_info_multiquant.json")

    fetch = Flaky()
    client = make_client(fetch, retries=3)
    assert client.get_model(MULTIQUANT)["id"] == MULTIQUANT
    assert len(fetch.calls) == 3


def test_retries_are_bounded():
    fetch = RecordingFetch(("/api/", 503, b"still busy"))
    client = make_client(fetch, retries=3)
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert exc.value.status == 503
    assert len(fetch.calls) == 3  # bounded: never "retry forever"


def test_non_transient_failures_are_not_retried_at_all():
    fetch = RecordingFetch(("/api/", 404, b"nope"))
    with pytest.raises(HubError):
        make_client(fetch, retries=5).get_model("u/r")
    assert len(fetch.calls) == 1


def test_retries_must_be_at_least_one():
    with pytest.raises(ValueError):
        HubClient(fetch=RecordingFetch(), retries=0)


# =============================================================================================
# The offline guard
# =============================================================================================
@pytest.mark.parametrize("var", ["FORGELOOP_OFFLINE", "HF_HUB_OFFLINE"])
@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_offline_flags(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    assert fh.is_offline() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "", "  "])
def test_offline_is_off_for_falsey_spellings(monkeypatch, value):
    """`HF_HUB_OFFLINE=0` is a thing people write to mean "definitely online"."""
    monkeypatch.setenv("FORGELOOP_OFFLINE", value)
    assert fh.is_offline() is False


def test_every_network_method_fails_instantly_when_offline(monkeypatch):
    monkeypatch.setenv("FORGELOOP_OFFLINE", "1")
    fetch = RecordingFetch(("/api/", 200, b"[]"))
    client = make_client(fetch)
    for call in (
        lambda: client.search_models("q"),
        lambda: client.get_model("u/r"),
        lambda: client.list_files("u/r"),
        lambda: client.get_quantizations("u/r"),
        lambda: client.resolve_revision("u/r"),
    ):
        with pytest.raises(HubError, match="offline"):
            call()
    assert fetch.calls == []  # the point: nothing was even attempted


def test_the_offline_error_names_the_variable_that_caused_it(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = make_client(RecordingFetch())
    with pytest.raises(HubError) as exc:
        client.get_model("u/r")
    assert "HF_HUB_OFFLINE" in str(exc.value)
    assert exc.value.status is None  # not an HTTP failure, so not retryable


# =============================================================================================
# Configuration: endpoint, token, headers
# =============================================================================================
def test_endpoint_and_token_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.internal.example/")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    client = HubClient()
    assert client.endpoint == "https://hub.internal.example"  # trailing slash normalized
    assert client.headers()["Authorization"] == "Bearer hf_secret"
    assert client.resolve_url("u/r", "m.gguf").startswith("https://hub.internal.example/u/r/")


def test_every_fallback_token_variable_is_honoured(monkeypatch):
    """Each name the sandbox sanitizer bothers to preserve must actually be read here.

    These are the real Hugging Face spellings, and they are the SAME tuple
    ``security.sandbox_env(keep_hf_token=True)`` re-admits. A token that survives sanitization
    and is then ignored by the client is a 401 on a gated repo that the user cannot explain."""
    from forgeloop.fleet.security import HF_TOKEN_VARS

    assert TOKEN_ENV_VARS == HF_TOKEN_VARS, "one owner for HF credential names"
    assert "HUGGING_FACE_HUB_TOKEN" in TOKEN_ENV_VARS, "the real legacy name, with underscore"
    assert "HUGGINGFACE_HUB_TOKEN" not in TOKEN_ENV_VARS, "not a Hugging Face variable"

    for var in TOKEN_ENV_VARS[1:]:
        monkeypatch.setenv(var, f"tok_{var.lower()}")
        assert HubClient().headers()["Authorization"] == f"Bearer tok_{var.lower()}"
        monkeypatch.delenv(var)


def test_the_token_variables_are_consulted_in_priority_order(monkeypatch):
    for var in TOKEN_ENV_VARS:
        monkeypatch.setenv(var, f"tok_{var.lower()}")
    assert HubClient().headers()["Authorization"] == f"Bearer tok_{TOKEN_ENV_VARS[0].lower()}"


def test_an_explicit_empty_token_forces_anonymous_access(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    assert "Authorization" not in HubClient(token="").headers()


def test_headers_identify_forgeloop():
    headers = HubClient().headers()
    assert headers["User-Agent"].startswith("forgeloop/")
    assert "Authorization" not in headers
    assert headers["Accept"] == "application/json"


def test_the_default_transport_is_installed_but_never_called_here():
    """The stdlib/requests transport exists; no test in this file is allowed to reach it."""
    client = HubClient()
    assert client.fetch == client._default_fetch


# =============================================================================================
# Trust ranking
# =============================================================================================
@pytest.fixture
def search_hits():
    return json.loads(fixture("search_models.json").decode("utf-8"))


def test_first_party_outranks_a_far_more_popular_community_repo(search_hits):
    """The community repo in the fixture has 9.1M downloads against the official repo's 120k.
    Provenance must still win — downloads measure age and momentum, not fitness."""
    ranked = fh.rank_repos(search_hits, "Qwen/Qwen3-8B")
    assert [r["id"] for r in ranked] == [
        "Qwen/Qwen3-8B-GGUF",
        "unsloth/Qwen3-8B-GGUF",
        "bartowski/Qwen_Qwen3-8B-GGUF",
        "some-random-user/qwen3-8b-gguf-my-special-mix",
        "walled-garden-labs/Qwen3-8B-GGUF-licensed",
    ]


def test_ranking_is_deterministic(search_hits):
    once = [r["id"] for r in fh.rank_repos(search_hits, "Qwen/Qwen3-8B")]
    twice = [r["id"] for r in fh.rank_repos(list(reversed(search_hits)), "Qwen/Qwen3-8B")]
    assert once == twice


def test_tiers_are_assigned_for_the_stated_reasons(search_hits):
    by_id = {r["id"]: r for r in search_hits}
    official = fh.score_repo(by_id["Qwen/Qwen3-8B-GGUF"], "Qwen/Qwen3-8B")
    quantizer = fh.score_repo(by_id["bartowski/Qwen_Qwen3-8B-GGUF"], "Qwen/Qwen3-8B")
    community = fh.score_repo(by_id["some-random-user/qwen3-8b-gguf-my-special-mix"],
                              "Qwen/Qwen3-8B")
    assert official.tier == "official"
    assert quantizer.tier == "known_quantizer"
    assert community.tier == "community"
    assert official.score > quantizer.score > community.score
    assert any("first-party" in r for r in official.reasons)
    assert any("not an endorsement" in r for r in quantizer.reasons)


def test_first_party_is_detected_without_an_owner_in_the_request(search_hits):
    by_id = {r["id"]: r for r in search_hits}
    assert fh.score_repo(by_id["Qwen/Qwen3-8B-GGUF"], "Qwen3-8B").tier == "official"


def test_a_gated_repo_is_penalized_and_says_why(search_hits):
    by_id = {r["id"]: r for r in search_hits}
    gated = fh.score_repo(by_id["walled-garden-labs/Qwen3-8B-GGUF-licensed"], "Qwen/Qwen3-8B")
    ungated = fh.score_repo(
        {"id": "walled-garden-labs/Qwen3-8B-GGUF-licensed", "downloads": 5210, "likes": 7},
        "Qwen/Qwen3-8B",
    )
    assert gated.score < ungated.score
    assert any("gated" in r for r in gated.reasons)


def test_gating_is_reported_as_a_mode_string_not_a_boolean():
    """The Hub returns `"gated": "manual"`. A client that only checks `is True` recommends a repo
    the user cannot actually download."""
    assert any("gated" in r for r in fh.score_repo({"id": "u/r", "gated": "manual"}, "r").reasons)
    assert not any("gated" in r for r in fh.score_repo({"id": "u/r", "gated": False}, "r").reasons)


def test_ranking_tolerates_junk_metadata():
    repos = [
        {"id": "a/b"},                                        # no counters at all
        {"modelId": "c/d", "downloads": None, "likes": "x"},  # wrong types
        "e/f",                                                # a bare string
        {},                                                   # nothing usable
    ]
    ranked = fh.rank_repos(repos, "b")
    assert len(ranked) == 4
    assert fh.score_repo({}, "b").repo_id == ""


def test_the_quantizer_allowlist_is_a_named_editable_constant():
    assert isinstance(fh.KNOWN_QUANTIZERS, frozenset)
    assert {"bartowski", "thebloke", "unsloth", "qwen", "ggml-org", "mradermacher",
            "lmstudio-community"} <= fh.KNOWN_QUANTIZERS
    assert all(name == name.lower() for name in fh.KNOWN_QUANTIZERS)
