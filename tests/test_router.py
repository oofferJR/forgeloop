"""Pure-logic tests for the model router. No providers, no network, no config files needed."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeloop.router import DEFAULT_POLICY, Router  # noqa: E402


class _Agents:
    coder = "coder"


class _Task:
    agents = _Agents()
    allowed_paths: list = []
    forbidden_paths: list = []


def test_attempt0_uses_coder():
    r = Router(available_keys={"coder", "boss"})
    assert r.decide(_Task(), attempt_index=0) == "coder"
    print("PASS test_attempt0_uses_coder")


def test_escalates_to_boss_after_repeated_failures():
    r = Router(available_keys={"coder", "boss"})
    # default escalate_after = 2
    assert r.decide(_Task(), attempt_index=2, last_failure_type="test_failure") == "boss"
    # via history of failed verdicts
    assert r.decide(_Task(), attempt_index=0,
                    history=["failed", "failed"]) == "boss"
    print("PASS test_escalates_to_boss_after_repeated_failures")


def test_specialist_for_rust_compile_error():
    r = Router(available_keys={"coder", "boss", "rust_worker"})
    assert r.decide(_Task(), attempt_index=1, last_failure_type="rust_compile_error") == "rust_worker"
    print("PASS test_specialist_for_rust_compile_error")


def test_specialist_absent_falls_back_to_coder():
    r = Router(available_keys={"coder", "boss"})  # no rust_worker defined
    assert r.decide(_Task(), attempt_index=1, last_failure_type="rust_compile_error") == "coder"
    print("PASS test_specialist_absent_falls_back_to_coder")


def test_security_signal_routes_to_reviewer():
    r = Router(available_keys={"coder", "reviewer"})
    assert r.decide(_Task(), attempt_index=1, last_failure_type="path_violation") == "reviewer"
    print("PASS test_security_signal_routes_to_reviewer")


def test_never_returns_a_phantom_key():
    r = Router(available_keys={"coder"})  # no boss, no reviewer, no specialists
    assert r.decide(_Task(), attempt_index=5, last_failure_type="rust_compile_error") == "coder"
    assert r.decide(_Task(), attempt_index=9, last_failure_type="path_violation") == "coder"
    print("PASS test_never_returns_a_phantom_key")


def test_default_policy_is_not_mutated():
    before = dict(DEFAULT_POLICY)
    Router(policy={"escalate_after": 1}).decide(_Task(), 1, "test_failure")
    assert DEFAULT_POLICY == before, "DEFAULT_POLICY must not be mutated by a Router instance"
    print("PASS test_default_policy_is_not_mutated")


def main() -> int:
    test_attempt0_uses_coder()
    test_escalates_to_boss_after_repeated_failures()
    test_specialist_for_rust_compile_error()
    test_specialist_absent_falls_back_to_coder()
    test_security_signal_routes_to_reviewer()
    test_never_returns_a_phantom_key()
    test_default_policy_is_not_mutated()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
