"""Synthetic task generation via bug injection (SWE-smith style).

Take a PASSING repo, inject a single-site bug with a mutation operator, confirm the
verifier now FAILS, and emit a Task plus the ground-truth fix. See `generator.py`.
"""
from __future__ import annotations

from forgeloop.generators.generator import generate_tasks
from forgeloop.generators.mutations import Mutation, mutate_text, OPERATORS

__all__ = ["generate_tasks", "Mutation", "mutate_text", "OPERATORS"]
