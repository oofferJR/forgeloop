"""Model router (Phase 8): use the expensive model only when it actually matters.

`decide()` returns a model *key* (a key in models.yaml) given the task and the run so far. The
default policy: start on the task's coder; route a known failure type to a language specialist
when one is defined; escalate to a 'boss' key after repeated failures; route a
forbidden-path/security signal to a 'reviewer'. It NEVER returns a key that isn't present in the
provided config (when `available_keys` is given) — it falls back to the coder key.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

# Built-in default policy (used when configs/router.yaml is absent or partial).
DEFAULT_POLICY: dict = {
    "coder_key": "coder",
    "boss_key": "boss",
    "reviewer_key": "reviewer",
    "escalate_after": 2,  # escalate to boss once this many attempts have failed
    "specialists": {  # failure_type -> specialist model key (used only if the key exists)
        "rust_compile_error": "rust_worker",
        "rust_borrow_checker": "rust_worker",
        "rust_lifetime": "rust_worker",
        "type_check_error": "python_worker",
        "type_error": "python_worker",
    },
    "security_failure_types": ["path_violation"],
}


class Router:
    def __init__(self, policy: Optional[dict] = None, available_keys: Optional[set] = None):
        self.policy = {**DEFAULT_POLICY, **(policy or {})}
        # If provided, restrict choices to keys that exist so we never return a phantom key.
        self.available = set(available_keys) if available_keys is not None else None

    def _exists(self, key: Optional[str]) -> bool:
        if not key:
            return False
        return True if self.available is None else key in self.available

    def _coalesce(self, *candidates: Optional[str]) -> str:
        for c in candidates:
            if self._exists(c):
                return c
        # last resort: the configured coder key (the caller guarantees it resolves)
        return self.policy["coder_key"]

    def decide(self, task, attempt_index: int = 0,
               last_failure_type: Optional[str] = None,
               history: Optional[list] = None) -> str:
        p = self.policy
        coder = getattr(getattr(task, "agents", None), "coder", None) or p["coder_key"]

        # security-sensitive signal -> reviewer (any human gate happens elsewhere)
        if last_failure_type and last_failure_type in p.get("security_failure_types", []):
            return self._coalesce(p.get("reviewer_key"), coder)

        # repeated failure -> escalate to the boss model
        failures = attempt_index  # attempt_index == count of prior (failed) attempts
        if history is not None:
            failures = sum(1 for v in history if v == "failed")
        if failures >= p.get("escalate_after", 2):
            return self._coalesce(p.get("boss_key"), coder)

        # known failure type with a defined, existing specialist -> specialist
        if last_failure_type:
            spec = p.get("specialists", {}).get(last_failure_type)
            if spec and self._exists(spec):
                return spec

        # default: the task's coder
        return self._coalesce(coder)


def load_policy(path: str | Path | None) -> dict:
    """Load a router policy from YAML (the `router:` block), merged over the default."""
    if path is None:
        return dict(DEFAULT_POLICY)
    import yaml

    p = Path(path)
    if not p.exists():
        return dict(DEFAULT_POLICY)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    policy = data.get("router", data)
    return {**DEFAULT_POLICY, **(policy or {})}
