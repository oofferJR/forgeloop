"""HFLocalProvider — serve a locally-trained model (base + optional LoRA adapter) as a worker.

This is what CLOSES the ForgeLoop loop: a specialist trained on harvested trajectories is loaded
back in and used as the coder/worker that solves the next batch of tasks. Heavy deps
(torch/transformers/peft) are imported lazily, so the package stays importable without them and
`build_providers` only pulls them in when a task actually routes to an `hf` model key.
"""
from __future__ import annotations

from typing import Optional

from forgeloop.providers.base import LLMProvider, LLMResponse


class HFLocalProvider(LLMProvider):
    name = "hf_local"

    def __init__(self, model: str, adapter: Optional[str] = None, max_new_tokens: int = 512,
                 temperature: float = 0.0, device: Optional[str] = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - only when deps absent
            raise RuntimeError(
                "HFLocalProvider needs: pip install torch transformers peft. Missing: " + str(exc)
            ) from exc

        self.model = adapter or model
        self.base_model = model
        self.adapter = adapter
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._torch = torch

        # Load the tokenizer from the BASE model: a LoRA adapter doesn't change it, and loading
        # it from the adapter dir before the base model segfaults on this transformers/torch
        # build. We do NOT mutate pad_token here (also a crash trigger on that build) — complete()
        # falls back to eos_token_id at generate time.
        self._tok = AutoTokenizer.from_pretrained(model)

        base = AutoModelForCausalLM.from_pretrained(model)
        if adapter:
            from peft import PeftModel

            # peft 0.19 reads torch.distributed.tensor.DTensor as an attribute; on torch 2.5 a bare
            # `import torch` doesn't bind that submodule. Bind it before PeftModel.from_pretrained.
            from forgeloop.training.train_lora import _bind_dtensor

            _bind_dtensor()
            base = PeftModel.from_pretrained(base, adapter)
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Move to the device only when it's not CPU: the model already loads on CPU, and calling
        # .to("cpu") on some Windows torch builds (with CUDA present) segfaults (0xC0000005).
        self._model = (base.to(self._device) if self._device != "cpu" else base).eval()

    def complete(self, system: str, user: str) -> LLMResponse:
        tok = self._tok
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"

        inputs = tok(prompt, return_tensors="pt")
        if self._device != "cpu":
            inputs = inputs.to(self._device)

        # Only pass sampling args when actually sampling. Passing temperature with
        # do_sample=False segfaults some Windows torch builds (0xC0000005); greedy is robust.
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        }
        if self.temperature and self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["do_sample"] = False

        with self._torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        return LLMResponse(text=text, model=self.model)
