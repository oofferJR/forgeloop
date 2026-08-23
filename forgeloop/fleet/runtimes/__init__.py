"""Fleet runtime adapters — one small interface, one real implementation, four honest stubs.

``forgeloop.fleet.runtimes`` is the boundary between the fleet's planner (which reasons in
abstract :class:`~forgeloop.fleet.types.InferenceConfig` records) and the concrete inference servers
that can actually serve tokens. See :mod:`forgeloop.fleet.runtimes.base` for the interface and the
reasoning behind it, and :mod:`forgeloop.fleet.runtimes.llamacpp` for the adapter ForgeLoop
actually drives.

Importing this package pulls in the llama.cpp adapter so it self-registers in
:data:`~forgeloop.fleet.runtimes.base.REGISTRY`. That import is side-effect free beyond
registration: nothing here probes the machine, spawns a process, opens a socket or reads a model.
The first thing that touches the world is an explicit ``detect()`` / ``launch()`` call.

Typical use::

    from forgeloop.fleet.runtimes import get_adapter

    adapter = get_adapter("llama.cpp")
    profile = adapter.detect()            # honest verdict, never raises for "not installed"
    if profile.available:
        handle = adapter.launch(config)   # raises LaunchError with a log tail on failure
        try:
            ...                           # handle.openai_base_url is a working endpoint
        finally:
            adapter.stop(handle)          # idempotent, never raises
"""
from __future__ import annotations

from forgeloop.fleet.runtimes.base import (
    ALL_KINDS,
    KIND_BINARY_MISSING,
    KIND_CRASHED,
    KIND_LOAD_FAILED,
    KIND_MODEL_MISSING,
    KIND_NOT_IMPLEMENTED,
    KIND_OOM,
    KIND_PORT_IN_USE,
    KIND_TIMEOUT,
    KIND_UNKNOWN,
    KIND_UNKNOWN_ARCH,
    KIND_UNSUPPORTED_QUANT,
    REGISTRY,
    ExllamaAdapter,
    LaunchError,
    MlxAdapter,
    OllamaAdapter,
    RuntimeAdapter,
    RuntimeHandle,
    VllmAdapter,
    available_adapters,
    canonical_name,
    detect_all,
    fleet_cache_dir,
    fleet_home,
    get_adapter,
    register_adapter,
)
from forgeloop.fleet.runtimes.llamacpp import (  # noqa: F401  (import registers the adapter)
    BuildResult,
    HelpCapabilities,
    LlamaCppAdapter,
    build_argv,
    classify_failure,
    parse_help,
    parse_version,
    pick_port,
)

__all__ = [
    "ALL_KINDS", "REGISTRY",
    "KIND_BINARY_MISSING", "KIND_CRASHED", "KIND_LOAD_FAILED", "KIND_MODEL_MISSING",
    "KIND_NOT_IMPLEMENTED", "KIND_OOM", "KIND_PORT_IN_USE", "KIND_TIMEOUT", "KIND_UNKNOWN",
    "KIND_UNKNOWN_ARCH", "KIND_UNSUPPORTED_QUANT",
    "LaunchError", "RuntimeAdapter", "RuntimeHandle",
    "ExllamaAdapter", "LlamaCppAdapter", "MlxAdapter", "OllamaAdapter", "VllmAdapter",
    "BuildResult", "HelpCapabilities",
    "available_adapters", "build_argv", "canonical_name", "classify_failure", "detect_all",
    "fleet_cache_dir", "fleet_home", "get_adapter", "parse_help", "parse_version", "pick_port",
    "register_adapter",
]
