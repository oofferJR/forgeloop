"""Batch-12: the fleet security scanner (forgeloop/fleet/security.py).

Every case here is a name-level or metadata-level check, so the whole suite runs on a file listing
and a handful of temp files — no downloads, no model loading, no network. The symlink tests skip on
a machine that cannot create symlinks (Windows without developer mode) rather than pretending to
pass.

Two assertions carry most of the weight: that a poisoned environment really is cleaned, and that the
default answer to ``trust_remote_code`` is no. Both are the kind of thing that regresses silently
and is discovered by a user, once."""
from __future__ import annotations

from pathlib import Path

import pytest

from forgeloop.fleet import security as sec
from forgeloop.fleet.types import ModelFile


def _supports_symlinks(tmp_path: Path) -> bool:
    target = tmp_path / "_target"
    target.write_text("x", encoding="utf-8")
    try:
        (tmp_path / "_link").symlink_to(target)
        return True
    except (OSError, NotImplementedError):
        return False


GOOD_REPO = ["model-q4_k_m.gguf", "config.json", "tokenizer.json", "tokenizer_config.json",
             "README.md", "LICENSE", ".gitattributes"]


# ---------------------------------------------------------------------------------------------
# is_safe_format
# ---------------------------------------------------------------------------------------------
def test_only_gguf_and_safetensors_are_safe_formats():
    assert sec.is_safe_format("model.gguf")
    assert sec.is_safe_format("MODEL.GGUF")
    assert sec.is_safe_format("model-00001-of-00003.safetensors")
    for name in ("pytorch_model.bin", "model.pt", "model.ckpt", "model.onnx", "weights.zip",
                 "model", "model.gguf.part"):
        assert not sec.is_safe_format(name), name


def test_a_directory_cannot_lend_its_extension_to_a_file():
    assert not sec.is_safe_format("weights.gguf/README.md")


# ---------------------------------------------------------------------------------------------
# scan_repo_files
# ---------------------------------------------------------------------------------------------
def test_a_clean_gguf_repo_is_safe():
    report = sec.scan_repo_files(GOOD_REPO)
    assert report.level is sec.RiskLevel.SAFE
    assert report.ok
    assert report.findings == []
    assert report.safe_format_files == 1
    assert report.requires_trust_remote_code is False


def test_pickle_weights_are_dangerous():
    report = sec.scan_repo_files(["pytorch_model.bin", "config.json"])
    assert report.level is sec.RiskLevel.DANGEROUS
    assert not report.ok
    kinds = {f.kind for f in report.findings}
    assert sec.KIND_PICKLE in kinds
    assert "gguf" in sec.explain(report).lower()  # the advice names the alternative


@pytest.mark.parametrize("name", ["model.pt", "model.pth", "checkpoint.ckpt", "state.pkl",
                                  "data.pickle", "adapter.bin"])
def test_every_pickle_extension_is_flagged(name):
    report = sec.scan_repo_files([name])
    assert report.level is sec.RiskLevel.DANGEROUS
    assert report.findings[0].kind == sec.KIND_PICKLE


@pytest.mark.parametrize("name", ["setup.exe", "cudart64.dll", "libggml.so", "libx.dylib",
                                  "install.bat", "run.ps1"])
def test_host_binaries_are_dangerous(name):
    report = sec.scan_repo_files(["model.gguf", name])
    assert report.level is sec.RiskLevel.DANGEROUS
    assert any(f.kind == sec.KIND_BINARY for f in report.findings)


def test_a_plain_script_is_caution_not_danger():
    """A .py that nothing imports does nothing. Flagging it as DANGEROUS would train users to
    ignore the word."""
    report = sec.scan_repo_files(["model.gguf", "convert.py", "run.sh"])
    assert report.level is sec.RiskLevel.CAUTION
    assert report.ok
    assert {f.kind for f in report.findings} == {sec.KIND_SCRIPT}


def test_remote_code_loaders_are_dangerous_and_set_the_flag():
    """``modeling_*.py`` is the file transformers imports for you — the actual mechanism."""
    report = sec.scan_repo_files(["model.safetensors", "modeling_custom.py",
                                  "configuration_custom.py"])
    assert report.level is sec.RiskLevel.DANGEROUS
    assert report.requires_trust_remote_code is True
    assert all(f.kind == sec.KIND_REMOTE_CODE for f in report.findings)


def test_auto_map_in_config_json_sets_the_flag():
    report = sec.scan_repo_files(["model.safetensors", "config.json"],
                                 config_json={"architectures": ["X"],
                                              "auto_map": {"AutoModel": "modeling_x.XModel"}})
    assert report.requires_trust_remote_code is True
    assert report.level is sec.RiskLevel.DANGEROUS
    assert "trust_remote_code" in sec.explain(report)


def test_auto_map_is_read_from_a_config_on_disk(tmp_path):
    (tmp_path / "config.json").write_text('{"auto_map": {"AutoModel": "modeling_x.X"}}',
                                          encoding="utf-8")
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    report = sec.scan_repo_files(["model.gguf", "config.json"], root=tmp_path)
    assert report.requires_trust_remote_code is True


def test_a_config_without_auto_map_does_not_set_the_flag():
    report = sec.scan_repo_files(["model.gguf", "config.json"],
                                 config_json={"architectures": ["LlamaForCausalLM"]})
    assert report.requires_trust_remote_code is False
    assert report.level is sec.RiskLevel.SAFE


def test_an_unparseable_config_is_noted_not_raised():
    report = sec.scan_repo_files(["model.gguf"], config_json="{not json")
    assert report.requires_trust_remote_code is False
    assert any("config.json" in note for note in report.notes)


def test_archives_are_caution():
    report = sec.scan_repo_files(["model.gguf", "extras.zip"])
    assert report.level is sec.RiskLevel.CAUTION
    assert report.findings[0].kind == sec.KIND_ARCHIVE


def test_an_unrecognised_extension_is_caution_not_silence():
    report = sec.scan_repo_files(["model.gguf", "weights.novelformat"])
    assert report.findings[0].kind == sec.KIND_UNKNOWN_FORMAT
    assert report.level is sec.RiskLevel.CAUTION


def test_scan_accepts_model_files_paths_and_strings(tmp_path):
    """The most valuable time to scan is BEFORE the download, when all we have is a listing."""
    from_catalog = sec.scan_repo_files([ModelFile(repo_id="o/r", filename="pytorch_model.bin")])
    assert from_catalog.level is sec.RiskLevel.DANGEROUS
    (tmp_path / "pytorch_model.bin").write_bytes(b"\x80\x04")
    from_disk = sec.scan_repo_files([tmp_path / "pytorch_model.bin"], root=tmp_path)
    assert from_disk.level is sec.RiskLevel.DANGEROUS
    assert from_disk.findings[0].path == "pytorch_model.bin"


def test_a_repo_with_no_safe_format_is_noted():
    report = sec.scan_repo_files(["config.json", "tokenizer.json"])
    assert any("GGUF" in note for note in report.notes)


def test_an_empty_listing_says_so():
    assert sec.explain(sec.ScanReport()) == "ForgeLoop had no files to check."


def test_worst_file_wins_the_verdict():
    """A repo's risk is its worst file, never an average — the attacker only needs the one."""
    report = sec.scan_repo_files(GOOD_REPO + ["helper.py", "pytorch_model.bin"])
    assert report.level is sec.RiskLevel.DANGEROUS
    assert sec.max_level([]) is sec.RiskLevel.SAFE
    assert sec.max_level([sec.RiskLevel.CAUTION, sec.RiskLevel.SAFE]) is sec.RiskLevel.CAUTION


def test_report_to_dict_is_plain_data():
    data = sec.scan_repo_files(["pytorch_model.bin"]).to_dict()
    assert data["level"] == "dangerous"
    assert data["findings"][0]["kind"] == sec.KIND_PICKLE
    import json
    json.dumps(data)  # must be JSON-serializable for --json output


# ---------------------------------------------------------------------------------------------
# Symlinks
# ---------------------------------------------------------------------------------------------
def test_a_symlink_escaping_the_model_folder_is_dangerous(tmp_path):
    if not _supports_symlinks(tmp_path):
        pytest.skip("this filesystem/user cannot create symlinks")
    outside = tmp_path / "secrets"
    outside.mkdir()
    (outside / "id_rsa").write_text("PRIVATE KEY", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "model.gguf").write_bytes(b"GGUF")
    (repo / "config.json").symlink_to(outside / "id_rsa")

    report = sec.scan_repo_files(["model.gguf", "config.json"], root=repo)
    assert report.level is sec.RiskLevel.DANGEROUS
    assert report.findings[0].kind == sec.KIND_SYMLINK_ESCAPE


def test_a_symlink_inside_the_model_folder_is_fine(tmp_path):
    if not _supports_symlinks(tmp_path):
        pytest.skip("this filesystem/user cannot create symlinks")
    repo = tmp_path / "repo"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "deadbeef").write_bytes(b"GGUF")
    (repo / "model.gguf").symlink_to(repo / "blobs" / "deadbeef")
    report = sec.scan_repo_files(["model.gguf"], root=repo)
    assert report.level is sec.RiskLevel.SAFE


# ---------------------------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------------------------
def test_explain_is_written_for_a_non_technical_reader():
    report = sec.scan_repo_files(["pytorch_model.bin", "install.exe", "notes.md"])
    text = sec.explain(report)
    assert "NOT using this model" in text
    assert "pytorch_model.bin" in text and "install.exe" in text
    assert "run code on your computer" in text
    # The advice must be an action, not "be careful".
    assert "safetensors" in text
    assert "CVE" not in text and "0x" not in text


def test_explain_of_a_clean_repo_is_reassuring_and_short():
    text = sec.explain(sec.scan_repo_files(GOOD_REPO))
    assert "Looks fine" in text
    assert "DANGER" not in text


def test_explain_mentions_trust_remote_code_when_it_applies():
    report = sec.scan_repo_files(["model.safetensors", "modeling_x.py"])
    assert "will not start unless you turn it on yourself" in sec.explain(report)


# ---------------------------------------------------------------------------------------------
# trust_remote_code
# ---------------------------------------------------------------------------------------------
def test_trust_remote_code_is_denied_by_default():
    assert sec.trust_remote_code_allowed(env={}) is False
    assert sec.trust_remote_code_allowed(env={"FORGELOOP_TRUST_REMOTE_CODE": "maybe"}) is False
    assert sec.trust_remote_code_allowed(env={"FORGELOOP_TRUST_REMOTE_CODE": "0"}) is False


def test_trust_remote_code_needs_an_explicit_opt_in():
    for value in ("1", "true", "YES", "on"):
        assert sec.trust_remote_code_allowed(env={"FORGELOOP_TRUST_REMOTE_CODE": value}) is True
    assert sec.trust_remote_code_allowed(explicit=True, env={}) is True


def test_an_explicit_no_beats_the_environment():
    """A caller must always be able to force the safe answer."""
    assert sec.trust_remote_code_allowed(
        explicit=False, env={"FORGELOOP_TRUST_REMOTE_CODE": "1"}) is False


def test_the_opt_in_env_var_is_forgeloop_prefixed():
    assert sec.TRUST_REMOTE_CODE_ENV.startswith("FORGELOOP_")


# ---------------------------------------------------------------------------------------------
# sandbox_env
# ---------------------------------------------------------------------------------------------
POISONED = {
    "PATH": "/usr/bin",
    "SystemRoot": r"C:\Windows",
    "HOME": "/home/alice",
    "TMPDIR": "/tmp",
    "CUDA_VISIBLE_DEVICES": "1",
    "GGML_CUDA_NO_PINNED": "1",
    "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
    "OMP_NUM_THREADS": "8",
    # ...and everything a stranger's process must never see:
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
    "AWS_SECRET_ACCESS_KEY": "s3cr3t",
    "GITHUB_TOKEN": "ghp_example",
    "ANTHROPIC_API_KEY": "sk-ant-example",
    "OPENAI_API_KEY": "sk-example",
    "HF_TOKEN": "hf_example",
    "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
    "SSH_PRIVATE_KEY": "-----BEGIN",
    "DOCKER_PASSWORD": "hunter2",
    "DATABASE_URL": "postgres://user:pw@host/db",
    "MY_SERVICE_SECRET": "shhh",
    "NPM_TOKEN": "npm_example",
}


def test_a_poisoned_environment_is_cleaned():
    clean = sec.sandbox_env(POISONED)
    leaked = [k for k in POISONED if k in clean]
    assert "AWS_SECRET_ACCESS_KEY" not in clean
    assert "GITHUB_TOKEN" not in clean
    assert "ANTHROPIC_API_KEY" not in clean
    assert "OPENAI_API_KEY" not in clean
    assert "HF_TOKEN" not in clean
    assert "SSH_AUTH_SOCK" not in clean and "SSH_PRIVATE_KEY" not in clean
    assert "DOCKER_PASSWORD" not in clean and "NPM_TOKEN" not in clean
    assert "MY_SERVICE_SECRET" not in clean
    assert "DATABASE_URL" not in clean  # not on the allowlist, so it never had to be denied
    # No secret VALUE survives anywhere, under any key.
    for secret in ("AKIAEXAMPLE", "s3cr3t", "ghp_example", "sk-ant-example", "hf_example",
                   "hunter2", "shhh"):
        assert secret not in "".join(clean.values())
    assert {k.upper() for k in leaked} <= {k.upper() for k in sec.KEEP_ENV_VARS} | \
        {"GGML_CUDA_NO_PINNED"}


def test_the_runtime_keeps_what_it_needs_to_start():
    clean = sec.sandbox_env(POISONED)
    for needed in ("PATH", "SystemRoot", "HOME", "TMPDIR", "CUDA_VISIBLE_DEVICES",
                   "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "GGML_CUDA_NO_PINNED"):
        assert needed in clean, needed
    assert clean["CUDA_VISIBLE_DEVICES"] == "1"  # GPU pinning must survive


def test_matching_is_case_insensitive_but_the_spelling_is_preserved():
    """Windows environment names are case-insensitive; a process reading ``Path`` must find it."""
    clean = sec.sandbox_env({"Path": "C:/bin", "SYSTEMROOT": r"C:\Windows"})
    assert clean["Path"] == "C:/bin"
    assert clean["SYSTEMROOT"] == r"C:\Windows"


def test_hf_token_is_admitted_only_for_the_download_step():
    assert "HF_TOKEN" not in sec.sandbox_env(POISONED)
    with_token = sec.sandbox_env(POISONED, keep_hf_token=True)
    assert with_token["HF_TOKEN"] == "hf_example"
    # ...and nothing else came along with it.
    assert "AWS_SECRET_ACCESS_KEY" not in with_token
    assert "GITHUB_TOKEN" not in with_token


def test_extra_keep_cannot_smuggle_a_credential_through():
    """The denylist exists exactly for a careless addition here."""
    clean = sec.sandbox_env({"MY_SERVICE_TOKEN": "x", "MY_TUNING_FLAG": "y"},
                            extra_keep=["MY_SERVICE_TOKEN", "MY_TUNING_FLAG"])
    assert "MY_SERVICE_TOKEN" not in clean
    assert clean["MY_TUNING_FLAG"] == "y"


def test_an_empty_environment_produces_an_empty_one():
    assert sec.sandbox_env({}) == {}


def test_is_credential_like():
    for name in ("AWS_REGION", "GITHUB_TOKEN", "MY_API_KEY", "db_password", "SSH_AUTH_SOCK",
                 "HF_TOKEN", "OPENAI_BASE_URL", "SOMETHING_SECRET"):
        assert sec.is_credential_like(name), name
    for name in ("PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "LANG", "TMPDIR"):
        assert not sec.is_credential_like(name), name


def test_summary_names_dropped_credentials_but_never_their_values():
    clean = sec.sandbox_env(POISONED)
    summary = sec.sandbox_env_summary(POISONED, clean)
    assert "dropped" in summary
    assert "not isolation" in summary
    for secret in ("s3cr3t", "ghp_example", "sk-ant-example", "hunter2"):
        assert secret not in summary


def test_sandbox_env_is_documented_as_hygiene_not_a_boundary():
    """The repo draws exactly one isolation line (LocalSandbox vs DockerSandbox) and this module
    must stay on the honest side of it, in writing."""
    source = Path(sec.__file__).read_text(encoding="utf-8")
    assert "LocalSandbox" in source and "DockerSandbox" in source
    assert "not a sandbox" in source.lower() or "not an isolation boundary" in source.lower()
