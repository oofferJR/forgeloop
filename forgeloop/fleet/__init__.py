"""ForgeLoop's local fleet provisioner — from "I have a GPU" to a working local endpoint.

The fleet profiles the real machine, resolves a model reference to concrete files, computes what
physically fits, ranks candidate configurations, benchmarks the survivors, autotunes the winner,
launches it, and hands ForgeLoop a ``provider: fleet`` endpoint the agents can use. It is a native
ForgeLoop capability (``forgeloop fleet <subcommand>``), not a separate tool.

This package root re-exports the shared contract from :mod:`forgeloop.fleet.types` only. Importing
it is cheap and side-effect free — no detection runs, no process spawns, no network — so it is safe
on a machine with no GPU, no drivers and no runtime installed. The stages that DO touch the world
live in sibling modules and are imported explicitly by the caller that needs them.
"""
from __future__ import annotations

from forgeloop.fleet.types import (
    BenchmarkResult,
    Candidate,
    CpuInfo,
    ExecutionMode,
    Feasibility,
    FleetError,
    GpuInfo,
    HardwareProfile,
    InferenceConfig,
    InterconnectInfo,
    MemoryEstimate,
    MemoryInfo,
    ModelFile,
    ModelProfile,
    PerfPrediction,
    Profile,
    QuantProfile,
    Recommendation,
    RuntimeProfile,
    StorageInfo,
    UserPreference,
)

__all__ = [
    "FleetError",
    "ExecutionMode", "Profile",
    "CpuInfo", "MemoryInfo", "GpuInfo", "StorageInfo", "InterconnectInfo", "HardwareProfile",
    "QuantProfile", "ModelFile", "ModelProfile",
    "MemoryEstimate", "RuntimeProfile", "InferenceConfig", "PerfPrediction", "BenchmarkResult",
    "Feasibility", "Candidate", "UserPreference", "Recommendation",
]
