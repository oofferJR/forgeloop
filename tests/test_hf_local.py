"""Test the HF-local provider by loading the smoke-trained LoRA adapter back as a worker and
generating. SKIPS cleanly (exit 0) when torch/transformers/peft or the smoke adapter are absent,
so it's a no-op in the standard (global-python) suite and a real check in the training venv."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_hf_local_loads_adapter_and_generates():
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("SKIP test_hf_local_loads_adapter_and_generates (torch/transformers/peft absent)")
        return

    adapter = ROOT / "models" / "forgeloop-sft-lora-smoke"
    if not adapter.exists():
        print("SKIP test_hf_local_loads_adapter_and_generates (no smoke adapter; run `forgeloop train --smoke`)")
        return

    from forgeloop.providers.hf_local import HFLocalProvider

    prov = HFLocalProvider(
        model="hf-internal-testing/tiny-random-LlamaForCausalLM",
        adapter=str(adapter),
        max_new_tokens=8,
    )
    resp = prov.complete("You are a coder.", "Return a json patch.")
    assert isinstance(resp.text, str), type(resp.text)
    assert resp.model == str(adapter)
    print(f"PASS test_hf_local_loads_adapter_and_generates (generated {len(resp.text)} chars)")


def main() -> int:
    test_hf_local_loads_adapter_and_generates()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
