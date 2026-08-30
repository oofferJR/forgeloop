"""Batch-14: the fleet keystore (forgeloop/fleet/keys.py).

Hermetic and fast by construction: no network, no GPU, no model, no real home directory. Every
store gets an explicit ``path`` under ``tmp_path``, every clock is injected as a ``now=`` float, and
the one thing that must genuinely be random — key generation — is exercised both with the real
:func:`secrets.token_urlsafe` (for entropy and uniqueness) and with an injected ``rng`` (for
everything that needs to be deterministic).

Four things here are worth more scrutiny than ordinary tests, because they are the four claims a
reader has to be able to trust without reading the implementation:

1. **The record cannot hold the plaintext.** Asserted as a property of the type — no instance
   ``__dict__``, assignment blocked, the attribute does not come into existence — not as a property
   of today's control flow.
2. **Verification is uniform.** There is deliberately **no timing assertion** anywhere in this file;
   see :func:`test_verify_performs_one_comparison_per_record_whatever_is_presented` for why a
   wall-clock test would be flaky in both directions. What is asserted instead is the *structure*:
   the parsed syntax tree of ``KeyStore.verify`` contains no early exit from the comparison loop and
   exactly one ``hmac.compare_digest`` call inside it, and the call is counted at runtime to be sure
   the tree and the behaviour agree.
3. **The store fails closed.** A corrupt keystore must stop every key working, not start every
   request succeeding.
4. **Nothing textual can enter usage accounting.** Asserted against the signature and the field
   types, so it stays true for code nobody has written yet.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import os
import re
import secrets
import stat
import textwrap
from pathlib import Path

import pytest

from forgeloop.fleet import keys as fk
from forgeloop.fleet import security as fs
from forgeloop.fleet.types import FleetError

POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits do not exist on Windows")


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _store(tmp_path: Path) -> fk.KeyStore:
    return fk.KeyStore(path=tmp_path / "keys.json")


def _fixed_rng(*tokens: str):
    """An ``rng(nbytes) -> str`` that returns the given tokens in order, then repeats the last.

    Repeating rather than raising on exhaustion keeps a test that only cares about the first key
    from having to count how many times generation happens."""
    box = list(tokens)

    def rng(_nbytes: int) -> str:
        return box.pop(0) if len(box) > 1 else box[0]

    return rng


def _raw(store: fk.KeyStore) -> dict:
    return json.loads(store.path.read_text(encoding="utf-8"))


# =============================================================================================
# Generation: entropy, prefix, uniqueness
# =============================================================================================
def test_a_generated_key_carries_the_prefix_and_256_bits_of_entropy():
    """``fl-`` + 43 URL-safe base64 characters, i.e. 32 bytes from the OS CSPRNG.

    The length is checked rather than assumed because it is the only externally visible evidence of
    the entropy: 32 bytes base64url-encodes to exactly 43 characters (ceil(32*4/3), unpadded)."""
    record, plaintext = fk.generate("laptop")
    assert plaintext.startswith(fk.KEY_PREFIX)
    token = plaintext[len(fk.KEY_PREFIX):]
    assert len(token) == 43, f"expected 43 chars from {fk.KEY_ENTROPY_BYTES} bytes, got {len(token)}"
    assert fk.KEY_ENTROPY_BYTES >= 32
    assert re.fullmatch(r"[A-Za-z0-9_-]+", token)
    assert record.key_hash == fk.key_digest(plaintext)


def test_generation_uses_the_injected_rng_with_the_documented_byte_count():
    """The rng is called as ``rng(KEY_ENTROPY_BYTES)`` — the same contract ``token_urlsafe`` has."""
    seen: list = []

    def rng(nbytes: int) -> str:
        seen.append(nbytes)
        return "TOKEN_deadbeef"

    _record, plaintext = fk.generate("laptop", rng=rng)
    assert seen == [fk.KEY_ENTROPY_BYTES]
    assert plaintext == "fl-TOKEN_deadbeef"


def test_the_default_rng_is_secrets_not_random():
    """The default must be :func:`secrets.token_urlsafe`. ``random`` is state-recoverable."""
    source = inspect.getsource(fk.generate)
    assert "secrets.token_urlsafe" in source
    assert fk.secrets is secrets
    # And nothing in the module reaches for the predictable generator.
    assert "import random" not in inspect.getsource(fk)


def test_generated_keys_are_unique_across_many_draws():
    """200 real draws, all distinct — a smoke test against a fixed seed or a truncated token."""
    keys = {fk.generate(f"key {i}")[1] for i in range(200)}
    assert len(keys) == 200
    ids = {fk.generate(f"key {i}")[0].id for i in range(200)}
    assert len(ids) == 200


def test_two_stores_with_the_same_injected_rng_produce_the_same_key(tmp_path):
    """Determinism where it is injected — the property every other test in this file relies on."""
    rng = _fixed_rng("AAAAbbbbCCCCddddEEEE")
    first, plain_a = fk.KeyStore(path=tmp_path / "a.json").create("x", rng=rng, now=1000.0)
    second, plain_b = fk.KeyStore(path=tmp_path / "b.json").create("x", rng=rng, now=1000.0)
    assert plain_a == plain_b == "fl-AAAAbbbbCCCCddddEEEE"
    assert first.id == second.id
    assert first.created_at == second.created_at == "1970-01-01T00:16:40Z"


def test_an_rng_returning_a_format_breaking_token_is_refused_without_echoing_it():
    """A newline, a leading ``#`` or a comma would each break the ``--api-key-file`` line format.

    Both halves matter: the generation is refused, AND the offending value never appears in the
    exception message. An exception message is a log line, and this module's whole point is that a
    key does not reach one."""
    for bad in ("has space", "has\nnewline", "#comment", "a,b", "semi;colon", 'quo"te'):
        with pytest.raises(fk.KeyStoreError) as excinfo:
            fk.generate("laptop", rng=lambda _n, v=bad: v)
        message = str(excinfo.value)
        assert bad not in message, f"the token leaked into the error: {message}"
        assert "[A-Za-z0-9_-]" in message


def test_an_rng_returning_bytes_is_refused_with_a_useful_message():
    """``secrets.token_bytes`` is the obvious wrong function to reach for; say so."""
    with pytest.raises(fk.KeyStoreError, match="token_bytes"):
        fk.generate("laptop", rng=lambda _n: b"\x00\x01")


def test_an_rng_with_the_wrong_arity_is_refused():
    with pytest.raises(fk.KeyStoreError, match="rng\\(nbytes\\)"):
        fk.generate("laptop", rng=lambda: "abc")  # type: ignore[misc,arg-type]


@pytest.mark.parametrize("span", [0, -1, -3600.0, float("nan")])
def test_a_non_positive_expiry_is_refused_rather_than_creating_a_dead_key(span):
    with pytest.raises(fk.KeyStoreError, match="positive number of seconds"):
        fk.generate("laptop", expires_in_s=span)


@pytest.mark.parametrize("span", [1e11, 1e20, float("inf")])
def test_an_unrepresentable_expiry_fails_as_a_fleeterror_not_an_overflowerror(span):
    """``--expires-in 100000000000`` is seconds where the user meant days. It must not escape as a
    bare ``OverflowError`` from ``time.gmtime`` — the package contract is that failures are
    ``FleetError``, and the message has to name the units."""
    with pytest.raises(FleetError, match="SECONDS"):
        fk.generate("laptop", expires_in_s=span, now=0.0)


def test_a_non_numeric_expiry_is_refused():
    with pytest.raises(fk.KeyStoreError, match="number of seconds"):
        fk.generate("laptop", expires_in_s="tomorrow")  # type: ignore[arg-type]


# =============================================================================================
# Names and scopes
# =============================================================================================
@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_a_key_needs_a_name(name):
    with pytest.raises(fk.KeyStoreError, match="needs a name"):
        fk.generate(name)


def test_a_name_that_is_actually_a_pasted_key_is_refused():
    """The commonest way a secret ends up in a listing: the key is shown once, the user copies it,
    and the next prompt asks for a name."""
    _record, plaintext = fk.generate("real key")
    with pytest.raises(fk.KeyStoreError, match="looks like an API key"):
        fk.generate(plaintext)


def test_a_name_with_a_control_character_is_refused():
    """A newline in a label is the cheapest log injection there is."""
    with pytest.raises(fk.KeyStoreError, match="control character"):
        fk.generate("legit\x00name")


def test_an_over_long_name_is_refused():
    with pytest.raises(fk.KeyStoreError, match="limit is"):
        fk.generate("x" * (fk.MAX_NAME_CHARS + 1))


def test_names_are_whitespace_normalised():
    record, _ = fk.generate("  opencode   on   the  laptop ")
    assert record.name == "opencode on the laptop"


def test_scopes_are_sorted_deduplicated_and_lowercased():
    """Two keys written with the same scopes in a different order are the same policy on disk."""
    record, _ = fk.generate("x", scopes=["Models", "chat", "chat"])
    assert record.scopes == ("chat", "models")


@pytest.mark.parametrize("scopes", ["chat", b"chat", 7, ["has space"], ["UPPER!"], [""]])
def test_a_malformed_scope_is_refused(scopes):
    with pytest.raises(fk.KeyStoreError):
        fk.generate("x", scopes=scopes)


def test_an_empty_scope_tuple_means_unrestricted_and_the_rule_lives_in_one_place():
    unrestricted, _ = fk.generate("x")
    limited, _ = fk.generate("y", scopes=["chat"])
    assert unrestricted.allows("chat") and unrestricted.allows("admin")
    assert limited.allows("chat")
    assert not limited.allows("admin")
    assert limited.allows("CHAT"), "scope comparison normalises case at the boundary"


# =============================================================================================
# The plaintext is returned once and is not recoverable
# =============================================================================================
def test_the_plaintext_is_a_separate_return_value_and_reaches_nothing_else(tmp_path):
    """The single most important test in this file.

    The key must not be in the record, the persisted file, the ``--json`` shape, the repr, or the
    ``str()``. Each is checked against the *actual value*, so a partial leak (a stored prefix, a
    truncated teaser) fails too."""
    store = _store(tmp_path)
    record, plaintext = store.create("opencode", scopes=["chat"])
    token = plaintext[len(fk.KEY_PREFIX):]

    on_disk = store.path.read_text(encoding="utf-8")
    assert plaintext not in on_disk
    assert token not in on_disk

    for blob in (json.dumps(record.to_dict()), json.dumps(record.public_dict()),
                 repr(record), str(record), repr(store.get(record.id))):
        assert plaintext not in blob
        assert token not in blob

    assert not any(plaintext in str(value) for value in dataclasses.asdict(record).values())


def test_the_digest_is_stored_but_never_shown(tmp_path):
    """The hash is not replayable, so this is defence in depth — but a repr is where things leak."""
    store = _store(tmp_path)
    record, _plaintext = store.create("opencode")
    assert record.key_hash and len(record.key_hash) == 64
    assert record.key_hash in store.path.read_text(encoding="utf-8")
    assert record.key_hash not in repr(record)
    assert "key_hash" not in record.public_dict()
    assert "hash_alg" not in record.public_dict()
    assert record.key_hash not in json.dumps(record.public_dict())


def test_there_is_no_api_that_returns_a_stored_plaintext():
    """A structural check on the module's surface: nothing public advertises recovery.

    ``generate`` and ``create`` return the plaintext as the second element of a tuple, and those two
    are the only places it exists. If a future ``reveal``/``export`` ever appears, this fails and
    somebody has to argue for it in a review."""
    forbidden = {"reveal", "plaintext", "export_key", "recover", "decrypt", "unhash"}
    exported = {name.lower() for name in fk.__all__}
    assert not (exported & forbidden)
    assert not any(f.name == "plaintext" for f in dataclasses.fields(fk.ApiKey))


# =============================================================================================
# The record cannot carry the plaintext — structurally
# =============================================================================================
def test_the_record_has_no_instance_dict_so_nothing_can_be_attached_to_it():
    """``slots=True`` is the mechanism; this asserts the consequence.

    The exception TYPE is deliberately not asserted: on the CPython versions where
    ``frozen=True, slots=True`` generates a ``__setattr__`` closing over the pre-slots class, the
    fallthrough raises ``TypeError`` rather than ``AttributeError``. Both block the write. The
    property that matters is that the attribute does not come into existence."""
    record, plaintext = fk.generate("laptop")
    assert hasattr(fk.ApiKey, "__slots__")
    assert not hasattr(record, "__dict__")

    for attr in ("plaintext", "secret", "raw_key", "_plaintext"):
        with pytest.raises(BaseException):
            setattr(record, attr, plaintext)
        assert not hasattr(record, attr)


def test_declared_fields_cannot_be_reassigned_either():
    record, _ = fk.generate("laptop")
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.name = "something else"
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.revoked_at = None


def test_the_usage_record_is_frozen_and_slotted_too():
    usage = fk.KeyUsage(requests=1)
    assert hasattr(fk.KeyUsage, "__slots__")
    assert not hasattr(usage, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        usage.requests = 99


def test_a_plaintext_smuggled_into_the_json_file_cannot_reach_the_record(tmp_path):
    """Decoding reads a fixed field list. A hand-edited (or attacker-edited) file cannot inject.

    And the value is gone from disk after the next write, because ``to_dict`` is written out by
    hand rather than derived from whatever attributes happen to exist."""
    store = _store(tmp_path)
    record, plaintext = store.create("opencode", rng=_fixed_rng("AAAAbbbbCCCCddddEEEE"))

    raw = _raw(store)
    raw["keys"][record.id]["plaintext"] = plaintext
    raw["keys"][record.id]["future_field"] = {"anything": True}
    store.path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = store.get(record.id)
    assert loaded is not None
    assert not hasattr(loaded, "plaintext")
    assert loaded.key_hash == record.key_hash, "the record still loads despite the unknown fields"

    store.touch(record.id, now=5.0)
    rewritten = store.path.read_text(encoding="utf-8")
    assert plaintext not in rewritten
    assert "future_field" not in rewritten


# =============================================================================================
# verify: correctness
# =============================================================================================
def test_verify_accepts_the_key_it_issued(tmp_path):
    store = _store(tmp_path)
    record, plaintext = store.create("opencode", scopes=["chat"])
    found = store.verify(plaintext)
    assert found is not None
    assert found.id == record.id
    assert found.scopes == ("chat",)


@pytest.mark.parametrize("presented", [
    "fl-wrong", "", "   ", "not-a-key", "fl-", None, 12345, b"fl-bytes",
])
def test_verify_rejects_everything_that_is_not_the_key(tmp_path, presented):
    """Including non-strings: whatever arrived over HTTP has to be hashable without a type check
    in front that could return early."""
    store = _store(tmp_path)
    store.create("opencode")
    assert store.verify(presented) is None


def test_verify_rejects_a_key_that_is_one_character_off(tmp_path):
    store = _store(tmp_path)
    _record, plaintext = store.create("opencode")
    assert store.verify(plaintext[:-1] + ("A" if plaintext[-1] != "A" else "B")) is None
    assert store.verify(plaintext + "x") is None
    assert store.verify(plaintext[:-1]) is None


def test_verify_rejects_a_revoked_key_immediately(tmp_path):
    """No restart, no reload: revocation lands on the next call because verify re-reads the file.

    This is the property that justifies putting a ForgeLoop gateway in front of llama-server, which
    reads its ``--api-key-file`` once at startup."""
    store = _store(tmp_path)
    record, plaintext = store.create("opencode")
    assert store.verify(plaintext) is not None
    store.revoke(record.id, now=100.0)
    assert store.verify(plaintext) is None


def test_verify_rejects_an_expired_key_at_the_boundary(tmp_path):
    """``now >= expires_at`` is expired: a one-minute key is dead at exactly one minute."""
    store = _store(tmp_path)
    _record, plaintext = store.create("temp", expires_in_s=60, now=1_000.0)
    assert store.verify(plaintext, now=1_059.0) is not None
    assert store.verify(plaintext, now=1_060.0) is None
    assert store.verify(plaintext, now=9_999.0) is None


def test_an_unreadable_expiry_denies_access_rather_than_granting_it_forever(tmp_path):
    """Fail closed. A corrupted timestamp must not silently become 'no expiry'."""
    store = _store(tmp_path)
    record, plaintext = store.create("temp", expires_in_s=60, now=1_000.0)
    raw = _raw(store)
    raw["keys"][record.id]["expires_at"] = "whenever"
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify(plaintext, now=1_000.0) is None
    assert store.get(record.id).is_expired(now=1_000.0) is True


def test_verify_has_no_side_effects(tmp_path):
    """It must not stamp, count or write — otherwise every unauthenticated probe becomes a write."""
    store = _store(tmp_path)
    record, plaintext = store.create("opencode")
    before = store.path.read_bytes()

    for _ in range(5):
        store.verify(plaintext)
        store.verify("fl-nope")

    assert store.path.read_bytes() == before
    assert store.get(record.id).last_used_at is None
    assert store.get(record.id).usage.requests == 0


def test_verify_finds_the_right_key_among_many(tmp_path):
    store = _store(tmp_path)
    issued = [store.create(f"client {i}") for i in range(8)]
    for record, plaintext in issued:
        found = store.verify(plaintext)
        assert found is not None and found.id == record.id


# =============================================================================================
# verify: the uniformity guarantee, asserted structurally
# =============================================================================================
def _verify_tree() -> ast.FunctionDef:
    source = textwrap.dedent(inspect.getsource(fk.KeyStore.verify))
    module = ast.parse(source)
    assert isinstance(module.body[0], ast.FunctionDef)
    return module.body[0]


def test_verify_has_exactly_one_comparison_loop_with_no_early_exit():
    """No ``break``, no ``continue``, no ``return`` inside the loop over stored records.

    An early exit is exactly what turns a comparison loop into an existence oracle: it makes the
    number of comparisons depend on *which* key was presented. This is asserted against the parsed
    syntax tree because that is checkable and deterministic, unlike a stopwatch."""
    function = _verify_tree()
    loops = [n for n in ast.walk(function) if isinstance(n, (ast.For, ast.While, ast.AsyncFor))]
    assert len(loops) == 1, "verify should have one comparison loop"
    for node in ast.walk(loops[0]):
        assert not isinstance(node, (ast.Break, ast.Continue, ast.Return)), \
            f"early exit ({type(node).__name__}) inside the comparison loop leaks key existence"


def _verify_loop_body() -> list:
    """The statements inside verify's comparison loop, excluding the iterable expression."""
    loop = [n for n in ast.walk(_verify_tree()) if isinstance(n, ast.For)][0]
    return list(loop.body)


def test_the_loop_body_is_exactly_one_compare_digest_call():
    """Every branch performs the compare, because there is only one branchless path through it."""
    calls = [ast.unparse(n.func)
             for statement in _verify_loop_body()
             for n in ast.walk(statement) if isinstance(n, ast.Call)]
    assert calls == ["hmac.compare_digest"], calls


def test_verify_never_compares_a_digest_with_equals():
    """``==`` on secrets is the bug this module exists to not have. Not one ``Eq`` in the function."""
    function = _verify_tree()
    for node in ast.walk(function):
        if isinstance(node, ast.Compare):
            assert not any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops), \
                ast.unparse(node)


def test_the_first_hit_is_selected_without_short_circuiting():
    """``hit & (matched is None)``, not ``hit and ...``: ``and`` would skip work after a match."""
    nodes = [n for statement in _verify_loop_body() for n in ast.walk(statement)]
    assert any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitAnd) for n in nodes)
    assert not any(isinstance(n, ast.BoolOp) for n in nodes)


def test_the_digest_is_computed_before_anything_is_compared():
    """No prefix check, no length check, no ``startswith('fl-')`` in front of the hash.

    Such a check would answer 'is this even one of ours?' measurably faster than a real comparison,
    which is a free oracle for anybody probing the endpoint."""
    function = _verify_tree()
    body = [n for n in function.body if not (isinstance(n, ast.Expr)
                                             and isinstance(n.value, ast.Constant))]
    first = body[0]
    assert isinstance(first, ast.Assign)
    assert ast.unparse(first.value).startswith("key_digest("), ast.unparse(first)
    assert "startswith" not in ast.unparse(function)


@pytest.mark.parametrize("presented", [
    "GOOD", "fl-completely-unknown-key", "", None, "fl-", "REVOKED", "EXPIRED", b"bytes",
])
def test_verify_performs_one_comparison_per_record_whatever_is_presented(tmp_path, monkeypatch,
                                                                        presented):
    """The runtime half of the structural claim: the compare count never depends on the input.

    **Why this is not a timing test.** A wall-clock assertion here would be flaky in both
    directions. The effect being measured is sub-microsecond; a GC pause, CPU frequency scaling, a
    noisy CI runner or the JSON read landing in page cache versus not will each move a measurement
    by more than that, so the test would fail at random on correct code — and, worse, it would
    *pass* on code with a genuine early return whenever the noise happened to swamp it. Counting the
    comparisons measures the thing the mitigation actually consists of, exactly, every run."""
    store = _store(tmp_path)
    good_record, good = store.create("good")
    revoked_record, revoked = store.create("revoked")
    _expired_record, expired = store.create("expired", expires_in_s=10, now=1_000.0)
    store.create("other one")
    store.create("other two")
    store.revoke(revoked_record.id, now=1_000.0)

    total = len(store.list())
    assert total == 5

    calls: list = []
    real = fk.hmac.compare_digest

    def counting(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(fk.hmac, "compare_digest", counting)

    lookup = {"GOOD": good, "REVOKED": revoked, "EXPIRED": expired}
    value = lookup.get(presented, presented)
    store.verify(value, now=2_000.0)

    assert len(calls) == total, (
        f"{len(calls)} comparisons for {presented!r} but {total} records exist — "
        f"the comparison count must not depend on what was presented")
    assert all(len(b) == 64 for _a, b in calls), "the presented value is hashed before comparison"
    assert good_record.key_hash in {a for a, _b in calls}


def test_the_decoy_record_is_never_returned(tmp_path):
    """When nothing matches, the expiry check runs against a stand-in so both paths do the same
    work. That stand-in must not be able to escape as a successful authentication."""
    store = _store(tmp_path)
    store.create("opencode")
    assert store.verify("fl-nothing-matches-this") is None
    assert fk._DECOY_KEY.is_usable(now=0.0) is True, \
        "the decoy is deliberately 'usable' so the parse happens; the guard is `matched is not None`"
    assert fk._DECOY_KEY.key_hash == "0" * 64
    assert fk.key_digest("") != fk._DECOY_KEY.key_hash


def test_verify_on_an_empty_store_still_hashes_and_returns_none(tmp_path):
    store = _store(tmp_path)
    assert store.verify("fl-anything") is None
    assert store.list() == []


# =============================================================================================
# Hashing and identity
# =============================================================================================
def test_the_digest_is_sha256_of_the_utf8_plaintext():
    import hashlib
    assert fk.key_digest("fl-abc") == hashlib.sha256(b"fl-abc").hexdigest()
    assert fk.HASH_ALGORITHM == "sha256"


@pytest.mark.parametrize("value", [None, "", 0, b"", "\udcff", "unicode é中"])
def test_key_digest_is_total(value):
    """Any input at all produces a digest — no validation in front that could return early."""
    digest = fk.key_digest(value)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_the_public_id_is_not_a_slice_of_the_stored_digest():
    """A hash of the hash, so 'the public id is part of the secret material' is never a question."""
    record, plaintext = fk.generate("laptop")
    digest = fk.key_digest(plaintext)
    assert record.id == fk.key_id_for(digest)
    assert len(record.id) == fk.KEY_ID_CHARS
    assert not digest.startswith(record.id)
    assert record.id not in digest


def test_verification_does_not_honour_the_algorithm_named_in_the_file(tmp_path):
    """Trusting a file-supplied ``alg`` is the JWT confusion bug. Verify pins :data:`HASH_ALGORITHM`.

    A record claiming a different algorithm must fail closed — it stops verifying, which is the
    signal that a migration is due — rather than letting whoever can write the file choose the
    primitive."""
    import hashlib

    store = _store(tmp_path)
    record, plaintext = store.create("alpha")
    raw = _raw(store)
    # sha512 rather than md5: it is available on FIPS-restricted builds, where md5 raises.
    raw["keys"][record.id]["hash_alg"] = "sha512"
    raw["keys"][record.id]["key_hash"] = hashlib.sha512(plaintext.encode()).hexdigest()
    store.path.write_text(json.dumps(raw), encoding="utf-8")

    assert store.get(record.id).hash_alg == "sha512", "the claim is loaded"
    assert store.verify(plaintext) is None, "but it is not honoured"


def test_the_public_id_is_stable_for_the_same_key():
    assert fk.key_id_for("a" * 64) == fk.key_id_for("a" * 64)
    assert fk.key_id_for("a" * 64) != fk.key_id_for("b" * 64)


def test_the_scanner_pattern_matches_a_real_key_and_leaves_prose_alone():
    """The ``fl-`` prefix exists so a leaked key is findable. Check it actually is."""
    _record, plaintext = fk.generate("laptop")
    assert fk.looks_like_api_key(f"export FOO={plaintext}")
    assert fk.BARE_KEY_RE.search(plaintext).group(0) == plaintext
    for innocent in ("fl-dev", "fl-my-feature-branch", "influenza", "a flag", "fl-"):
        assert not fk.looks_like_api_key(innocent), innocent


def test_the_environment_route_for_a_key_is_already_closed_by_security_py():
    """No second credential list here — ``security.is_credential_like`` already covers it.

    llama.cpp reads ``LLAMA_API_KEY`` from the environment, and the launcher's environment is built
    by :func:`forgeloop.fleet.security.sandbox_env`. This asserts the existing denylist recognises
    the names a key could travel under, which is why ``keys.py`` does not define its own."""
    for name in ("LLAMA_API_KEY", "FORGELOOP_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        assert fs.is_credential_like(name), name
    assert "LLAMA_API_KEY" not in fs.sandbox_env({"LLAMA_API_KEY": "fl-secret", "PATH": "/bin"})


# =============================================================================================
# KeyStore: lifecycle
# =============================================================================================
def test_create_list_get_and_revoke(tmp_path):
    store = _store(tmp_path)
    first, _ = store.create("alpha", now=1_000.0, rng=_fixed_rng("AAAAAAAAAAAAAAAA"))
    second, _ = store.create("beta", now=2_000.0, rng=_fixed_rng("BBBBBBBBBBBBBBBB"))

    assert [r.id for r in store.list()] == [first.id, second.id], "oldest first, deterministically"
    assert store.get(first.id).name == "alpha"
    assert store.get("nope") is None

    revoked = store.revoke(second.id, now=3_000.0)
    assert revoked.revoked_at == "1970-01-01T00:50:00Z"
    assert revoked.is_revoked()
    assert [r.id for r in store.list(include_revoked=False)] == [first.id]
    assert len(store.list()) == 2, "revoked keys stay visible by default"


def test_revoking_an_unknown_key_returns_none_rather_than_raising(tmp_path):
    assert _store(tmp_path).revoke("deadbeefcafe") is None


def test_revocation_is_idempotent_and_keeps_the_first_timestamp(tmp_path):
    """Overwriting the revocation time would rewrite the audit trail."""
    store = _store(tmp_path)
    record, _ = store.create("alpha")
    first = store.revoke(record.id, now=1_000.0)
    again = store.revoke(record.id, now=9_000.0)
    assert again.revoked_at == first.revoked_at == "1970-01-01T00:16:40Z"


def test_a_duplicate_key_is_refused_rather_than_silently_overwriting(tmp_path):
    """Unreachable with a real rng; the first thing an injected constant rng hits.

    The property being defended is that a working key is never replaced without a trace."""
    store = _store(tmp_path)
    rng = _fixed_rng("SAMETOKENSAMETOKEN")
    first, plaintext = store.create("alpha", rng=rng)
    with pytest.raises(fk.KeyStoreError, match="already exists"):
        store.create("beta", rng=rng)
    assert len(store.list()) == 1
    assert store.verify(plaintext).name == "alpha", "the original key still works"


def test_prune_removes_expired_and_long_revoked_records(tmp_path):
    """Retention is measured from ``revoked_at``, using the documented default of 30 days."""
    retention = fk.DEFAULT_REVOKED_RETENTION_S
    assert retention == 30 * 24 * 3600
    later = retention + 1.0

    store = _store(tmp_path)
    live, live_plain = store.create("live", now=0.0, rng=_fixed_rng("LIVELIVELIVELIVE"))
    expired, _ = store.create("expired", expires_in_s=10, now=0.0,
                              rng=_fixed_rng("EXPIREDEXPIRED11"))
    old, _ = store.create("old revoked", now=0.0, rng=_fixed_rng("OLDREVOKEDOLDREV"))
    fresh, _ = store.create("fresh revoked", now=0.0, rng=_fixed_rng("FRESHREVOKEDFRSH"))
    store.revoke(old.id, now=0.0)
    store.revoke(fresh.id, now=later - 60.0)

    removed = store.prune(now=later)
    removed_ids = {r.id for r in removed}
    assert expired.id in removed_ids
    assert old.id in removed_ids
    assert fresh.id not in removed_ids, "recently revoked records are kept for the audit trail"
    assert {r.id for r in store.list()} == {live.id, fresh.id}
    assert store.verify(live_plain, now=later) is not None


def test_prune_keeps_a_revoked_record_whose_timestamp_is_unreadable(tmp_path):
    """When in doubt about an audit record, keep it."""
    store = _store(tmp_path)
    record, _ = store.create("alpha", now=0.0)
    store.revoke(record.id, now=0.0)
    raw = _raw(store)
    raw["keys"][record.id]["revoked_at"] = "not a date"
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.prune(now=1_000_000_000.0) == []
    assert len(store.list()) == 1


def test_prune_on_an_empty_store_writes_nothing(tmp_path):
    store = _store(tmp_path)
    assert store.prune() == []
    assert not store.path.exists()


def test_clear_removes_the_file_and_is_safe_on_a_missing_one(tmp_path):
    store = _store(tmp_path)
    _record, plaintext = store.create("alpha")
    store.clear()
    assert not store.path.exists()
    assert store.verify(plaintext) is None
    store.clear()


def test_the_default_path_is_keys_json_under_the_fleet_cache_root(tmp_path):
    """Honors ``FORGELOOP_HOME`` like everything else in the fleet, and is computed, not created."""
    store = fk.KeyStore(env={"FORGELOOP_HOME": str(tmp_path / "home")})
    assert store.path == tmp_path / "home" / "fleet" / fk.KEYS_FILENAME
    assert not store.path.parent.exists(), "constructing a store must not create anything"
    assert fk.KeyStore(root=tmp_path).path == tmp_path / "keys.json"


# =============================================================================================
# KeyStore: persistence, atomicity, corruption
# =============================================================================================
def test_the_file_carries_a_schema_version_at_both_levels(tmp_path):
    store = _store(tmp_path)
    record, _ = store.create("alpha")
    raw = _raw(store)
    assert raw["schema_version"] == fk.KEYS_SCHEMA_VERSION
    assert raw["keys"][record.id]["schema_version"] == fk.KEYS_SCHEMA_VERSION


def test_writes_are_atomic_and_leave_no_temporary_files(tmp_path):
    store = _store(tmp_path)
    for i in range(5):
        store.create(f"client {i}")
    assert list(tmp_path.glob("*.tmp-*")) == []
    assert json.loads(store.path.read_text(encoding="utf-8"))["keys"]


def test_a_failed_replace_leaves_the_previous_store_intact(tmp_path, monkeypatch):
    """The point of the sibling-temp + ``os.replace`` dance: a crash mid-write costs nothing."""
    store = _store(tmp_path)
    _record, plaintext = store.create("alpha")
    before = store.path.read_bytes()

    def boom(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.create("beta")
    monkeypatch.undo()

    assert store.path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp-*")) == [], "the temp file is cleaned up on failure"
    assert store.verify(plaintext) is not None


def test_a_corrupt_store_is_quarantined_and_every_key_stops_working(tmp_path, caplog):
    """**Fail closed.** An authentication store that fails open on a parse error is a back door."""
    store = _store(tmp_path)
    _record, plaintext = store.create("alpha")
    store.path.write_text("{ this is not json", encoding="utf-8")

    assert store.verify(plaintext) is None
    assert store.list() == []

    quarantined = list(tmp_path.glob("keys.json.corrupt-*"))
    assert len(quarantined) == 1
    assert "not json" in quarantined[0].read_text(encoding="utf-8")
    assert not store.path.exists()


def test_quarantine_names_are_deterministic_so_broken_files_do_not_breed(tmp_path):
    """Same convention as ``cache.ConfigStore`` — the suffix hashes the content, not the clock."""
    store = _store(tmp_path)
    for _ in range(3):
        store.path.write_text("{ broken", encoding="utf-8")
        assert store.list() == []
    assert len(list(tmp_path.glob("keys.json.corrupt-*"))) == 1


@pytest.mark.parametrize("payload", ['[]', '"a string"', '{"keys": []}', '{"nokeys": {}}', 'null'])
def test_a_wrongly_shaped_store_is_quarantined(tmp_path, payload):
    store = _store(tmp_path)
    store.path.write_text(payload, encoding="utf-8")
    assert store.list() == []
    assert list(tmp_path.glob("keys.json.corrupt-*"))


def test_one_bad_record_costs_one_key_and_not_the_others(tmp_path):
    """One unparseable row must not lock the user out of every key they hold."""
    store = _store(tmp_path)
    good, plaintext = store.create("good", rng=_fixed_rng("GOODGOODGOODGOOD"))
    raw = _raw(store)
    raw["keys"]["broken"] = {"id": "broken", "name": "x"}                 # no key_hash
    raw["keys"]["alsobroken"] = {"id": "alsobroken", "key_hash": "nothex"}
    raw["keys"]["notanobject"] = ["a", "list"]
    store.path.write_text(json.dumps(raw), encoding="utf-8")

    assert [r.id for r in store.list()] == [good.id]
    assert store.verify(plaintext) is not None
    assert not list(tmp_path.glob("keys.json.corrupt-*")), "a bad row is not a corrupt file"


def test_a_non_ascii_digest_on_disk_cannot_make_verify_raise(tmp_path):
    """``hmac.compare_digest`` raises ``TypeError`` on a non-ASCII ``str``.

    Without the hex validation in ``ApiKey.from_dict`` that would turn one bad row into a 500 from
    the gateway instead of a clean 401. The row is dropped; the other keys keep working."""
    store = _store(tmp_path)
    good, plaintext = store.create("good", rng=_fixed_rng("GOODGOODGOODGOOD"))
    raw = _raw(store)
    raw["keys"]["weird"] = {"id": "weird", "key_hash": "é" * 64}
    store.path.write_text(json.dumps(raw), encoding="utf-8")

    assert store.verify(plaintext) is not None
    assert store.verify("fl-nope") is None
    assert [r.id for r in store.list()] == [good.id]


def test_an_unreadable_store_is_reported_empty_and_not_quarantined(tmp_path):
    """We could not read it, so we cannot claim it is corrupt — and must not destroy it."""
    store = fk.KeyStore(path=tmp_path / "keys.json")
    store.path.mkdir()  # a directory where the file should be
    assert store.list() == []
    assert store.verify("fl-anything") is None
    assert store.path.is_dir(), "the thing we could not read is still there"


def test_a_record_written_by_a_newer_forgeloop_still_loads(tmp_path):
    """Version skew survives: unknown fields are ignored, not fatal."""
    store = _store(tmp_path)
    record, plaintext = store.create("alpha")
    raw = _raw(store)
    raw["keys"][record.id]["rate_limit_rpm"] = 60
    raw["schema_version"] = 99
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify(plaintext) is not None


def test_two_stores_over_the_same_file_see_each_others_writes(tmp_path):
    """Every method re-reads, which is what makes revocation from another terminal take effect."""
    serving = fk.KeyStore(path=tmp_path / "keys.json")
    issuing = fk.KeyStore(path=tmp_path / "keys.json")
    record, plaintext = issuing.create("alpha")
    assert serving.verify(plaintext) is not None
    issuing.revoke(record.id)
    assert serving.verify(plaintext) is None


# =============================================================================================
# Usage accounting
# =============================================================================================
def test_usage_accumulates_through_one_method(tmp_path):
    store = _store(tmp_path)
    record, _ = store.create("alpha", now=0.0)
    store.record_usage(record.id, prompt_tokens=10, completion_tokens=5, now=100.0)
    updated = store.record_usage(record.id, prompt_tokens=1, completion_tokens=2, now=200.0)

    assert updated.usage.requests == 2
    assert updated.usage.prompt_tokens == 11
    assert updated.usage.completion_tokens == 7
    assert updated.usage.total_tokens == 18
    assert updated.last_used_at == "1970-01-01T00:03:20Z"
    assert store.get(record.id).usage.total_tokens == 18, "and it is persisted"


def test_the_usage_record_can_only_hold_numbers():
    """The guarantee 'no prompt or completion text is ever recorded' as a property of the type."""
    hints = {f.name: f.type for f in dataclasses.fields(fk.KeyUsage)}
    assert set(hints) == {"requests", "prompt_tokens", "completion_tokens"}
    assert all(t == "int" for t in hints.values()), hints
    assert all(isinstance(v, int) for v in fk.KeyUsage(1, 2, 3).to_dict().values())


def test_record_usage_has_no_parameter_that_could_carry_text():
    """Signature-level: apart from the key id and the injectable clock, everything is an ``int``.

    This is what makes the rule survive code nobody has written yet — a future
    ``record_usage(..., model="qwen", last_prompt=...)`` fails here."""
    signature = inspect.signature(fk.KeyStore.record_usage)
    parameters = dict(signature.parameters)
    parameters.pop("self")
    assert parameters.pop("key_id").annotation == "str"
    assert parameters.pop("now").annotation == "Optional[float]"
    assert set(parameters) == {"requests", "prompt_tokens", "completion_tokens"}
    assert all(p.annotation == "int" for p in parameters.values())


@pytest.mark.parametrize("value", ["hello world", "12", None, 1.5, [1], {"a": 1}, True])
def test_recording_anything_that_is_not_an_integer_raises(tmp_path, value):
    """It raises rather than coercing. ``str(value)`` in a counter is how text gets into a store."""
    store = _store(tmp_path)
    record, _ = store.create("alpha")
    with pytest.raises(fk.KeyStoreError, match="must be an integer"):
        store.record_usage(record.id, prompt_tokens=value)
    assert store.get(record.id).usage.prompt_tokens == 0


def test_negative_counts_clamp_to_zero_and_cannot_erase_history(tmp_path):
    store = _store(tmp_path)
    record, _ = store.create("alpha")
    store.record_usage(record.id, prompt_tokens=100)
    store.record_usage(record.id, requests=-50, prompt_tokens=-1000)
    usage = store.get(record.id).usage
    assert usage.requests == 1
    assert usage.prompt_tokens == 100


def test_no_prompt_text_can_end_up_in_the_store_file(tmp_path):
    """End-to-end version of the same claim, against the bytes on disk."""
    store = _store(tmp_path)
    record, _ = store.create("alpha")
    secret_prompt = "the user's private question about their medical results"
    with pytest.raises(fk.KeyStoreError):
        store.record_usage(record.id, prompt_tokens=secret_prompt)
    store.record_usage(record.id, prompt_tokens=len(secret_prompt))
    on_disk = store.path.read_text(encoding="utf-8")
    assert secret_prompt not in on_disk
    assert str(len(secret_prompt)) in on_disk


def test_a_garbled_counter_on_disk_costs_a_counter_not_a_key(tmp_path):
    """Decoding is lenient where writing is strict: an advisory number must not lock anyone out."""
    store = _store(tmp_path)
    record, plaintext = store.create("alpha")
    raw = _raw(store)
    raw["keys"][record.id]["usage"] = {"requests": "lots", "prompt_tokens": None}
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify(plaintext) is not None
    assert store.get(record.id).usage.requests == 0


def test_touch_updates_only_the_last_used_stamp(tmp_path):
    store = _store(tmp_path)
    record, _ = store.create("alpha", now=0.0)
    touched = store.touch(record.id, now=500.0)
    assert touched.last_used_at == "1970-01-01T00:08:20Z"
    assert touched.usage.requests == 0
    assert store.touch("unknown") is None


def test_recording_usage_for_a_pruned_key_returns_none_instead_of_raising(tmp_path):
    """A request authenticated against a key that was pruned mid-flight is a race, not an error."""
    store = _store(tmp_path)
    assert store.record_usage("deadbeefcafe", prompt_tokens=5) is None


# =============================================================================================
# llama.cpp --api-key-file
# =============================================================================================
def test_the_api_key_file_is_one_key_per_line_with_hash_comments(tmp_path):
    """The format llama.cpp b10588 actually parses: skip empty lines and lines starting with '#'."""
    target = tmp_path / "api-keys.txt"
    _a, first = fk.generate("a")
    _b, second = fk.generate("b")
    fk.write_api_key_file([first, second], target)

    lines = target.read_text(encoding="utf-8").split("\n")
    assert [line for line in lines if line and not line.startswith("#")] == [first, second]
    assert fk.read_api_key_file(target) == [first, second]


def test_every_header_line_starts_with_a_hash_at_column_zero(tmp_path):
    """llama.cpp checks ``key[0] != '#'`` and does **not** trim, so an indented comment would be
    registered as a valid API key spelled ``"  # ..."``."""
    for line in fk.API_KEY_FILE_HEADER:
        assert line.startswith("#"), line
        assert not line[1:].startswith("\n")

    target = tmp_path / "api-keys.txt"
    _r, plaintext = fk.generate("a")
    fk.write_api_key_file([plaintext], target)
    assert fk.read_api_key_file(target) == [plaintext], \
        "no header line survives as a key"


def test_the_file_uses_lf_endings_even_on_windows(tmp_path):
    """``std::getline`` splits on ``\\n`` and keeps a trailing ``\\r``. A CRLF file written here and
    read by a Linux llama-server would register every key with an invisible carriage return."""
    target = tmp_path / "api-keys.txt"
    _r, plaintext = fk.generate("a")
    fk.write_api_key_file([plaintext], target)
    raw = target.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")


def test_duplicate_keys_are_collapsed_and_order_is_preserved(tmp_path):
    target = tmp_path / "api-keys.txt"
    _a, first = fk.generate("a")
    _b, second = fk.generate("b")
    fk.write_api_key_file([second, first, second, first], target)
    assert fk.read_api_key_file(target) == [second, first]


def test_writing_an_empty_key_file_is_refused(tmp_path):
    """An empty file leaves ``params.api_keys`` empty, and llama-server then accepts everything.

    Silently disabling authentication is the worst possible outcome of a no-op."""
    with pytest.raises(fk.KeyStoreError, match="accepts every request unauthenticated"):
        fk.write_api_key_file([], tmp_path / "api-keys.txt")
    assert not (tmp_path / "api-keys.txt").exists()


def test_passing_a_record_instead_of_a_plaintext_explains_why_that_cannot_work(tmp_path):
    """The store holds a hash. There is no path from a record back to a usable key, by design."""
    record, _plaintext = fk.generate("a")
    with pytest.raises(fk.KeyStoreError, match="holds only a hash"):
        fk.write_api_key_file([record], tmp_path / "api-keys.txt")


@pytest.mark.parametrize("bad", ["", "   ", "sk-not-ours", "fl-has space", "fl-two\nlines",
                                 "fl-comma,split", "#fl-comment"])
def test_a_key_that_would_break_the_line_format_is_refused(tmp_path, bad):
    with pytest.raises(fk.KeyStoreError):
        fk.write_api_key_file([bad], tmp_path / "api-keys.txt")


def test_a_non_string_key_is_refused_with_its_position(tmp_path):
    _r, plaintext = fk.generate("a")
    with pytest.raises(fk.KeyStoreError, match="key #1 is a int"):
        fk.write_api_key_file([plaintext, 7], tmp_path / "api-keys.txt")


def test_the_api_key_file_is_written_atomically(tmp_path):
    target = tmp_path / "api-keys.txt"
    _a, first = fk.generate("a")
    _b, second = fk.generate("b")
    fk.write_api_key_file([first], target)
    fk.write_api_key_file([second], target)
    assert fk.read_api_key_file(target) == [second]
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_a_crlf_key_file_is_shown_to_be_broken_rather_than_repaired(tmp_path):
    """The reader reproduces llama.cpp's behaviour faithfully, so the CRLF hazard is visible.

    This is why :func:`forgeloop.fleet.keys._atomic_write_text` pins ``newline="\\n"``."""
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"# comment\r\nfl-abc\r\n")
    assert fk.read_api_key_file(target) == ["fl-abc\r"], \
        "std::getline would keep the carriage return, and so does this reader"


# =============================================================================================
# Permissions — best effort, and honest about Windows
# =============================================================================================
def test_creating_a_key_never_raises_over_permissions(tmp_path, monkeypatch):
    """A chmod that fails is a warning, not a failed command. This is the Windows path in practice,
    and it is also every locked-down or exotic filesystem on POSIX."""
    def boom(*_args, **_kwargs):
        raise OSError("not supported")

    monkeypatch.setattr(fk.os, "chmod", boom)
    store = _store(tmp_path)
    record, plaintext = store.create("alpha")
    assert store.verify(plaintext) is not None
    fk.write_api_key_file([plaintext], tmp_path / "api-keys.txt")
    assert store.get(record.id) is not None


def test_the_permission_helpers_swallow_failures(tmp_path):
    fk._restrict_file(tmp_path / "does-not-exist")           # must not raise
    fk._secure_dir(tmp_path / "nested" / "deeper")
    assert (tmp_path / "nested" / "deeper").is_dir()


@POSIX_ONLY
def test_the_store_and_key_file_are_owner_only_on_posix(tmp_path):
    store = fk.KeyStore(path=tmp_path / "sub" / "keys.json")
    _record, plaintext = store.create("alpha")
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700

    target = tmp_path / "sub" / "api-keys.txt"
    fk.write_api_key_file([plaintext], target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL behaviour")
def test_on_windows_the_store_is_still_written_and_readable(tmp_path):
    """``os.chmod`` on Windows only toggles the read-only bit; it does not make a file owner-only.

    The module says so at length in ``_restrict_file``. What must hold regardless is that the store
    works and stays writable — a 0600 that silently made the file read-only would break the next
    write."""
    store = fk.KeyStore(path=tmp_path / "sub" / "keys.json")
    record, plaintext = store.create("alpha")
    assert store.verify(plaintext) is not None
    store.revoke(record.id)
    assert store.verify(plaintext) is None


# =============================================================================================
# Contract
# =============================================================================================
def test_the_module_errors_subclass_fleeterror():
    assert issubclass(fk.KeyStoreError, FleetError)
    with pytest.raises(FleetError):
        fk.generate("")


def test_everything_exported_exists():
    for name in fk.__all__:
        assert hasattr(fk, name), name


def test_the_public_dict_is_json_serialisable_and_carries_no_secret(tmp_path):
    """The shape ``--json`` output uses. Piped, pasted and committed by users."""
    store = _store(tmp_path)
    record, plaintext = store.create("alpha", scopes=["chat"], expires_in_s=60, now=0.0)
    store.record_usage(record.id, prompt_tokens=3, now=1.0)
    blob = json.dumps(store.get(record.id).public_dict(), sort_keys=True)
    assert plaintext not in blob
    assert record.key_hash not in blob
    assert json.loads(blob)["scopes"] == ["chat"]
    assert json.loads(blob)["revoked"] is False
