"""CoderAgent — proposes a patch (and repairs it on retry using verifier feedback).

In the MVP the coder also plays debugger: when prior failed attempts are passed in, the prompt
folds in the tool output so the next proposal is a repair. Splitting coder/debugger/planner into
distinct agents is batch 3."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from forgeloop.agents.prompts import CODER_SYSTEM, build_coder_user
from forgeloop.providers.base import LLMProvider, LLMResponse


class PatchParseError(Exception):
    pass


@dataclass
class CoderOutput:
    response: LLMResponse
    files: dict[str, str]
    notes: str
    prompt: str


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _balanced_objects(text: str) -> list[str]:
    """Yield top-level {...} substrings by brace matching (handles strings/escapes)."""
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : i + 1])
    return out


def parse_files_response(text: str) -> tuple[dict[str, str], str]:
    candidates = _FENCE.findall(text) + _balanced_objects(text)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "files" in obj and isinstance(obj["files"], dict):
            files = {str(k): str(v) for k, v in obj["files"].items()}
            return files, str(obj.get("notes", ""))
    raise PatchParseError("no valid {\"files\": {...}} object found in model response")


class CoderAgent:
    role = "coder"

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def produce(self, task, context, prior_attempts, debug_note: str = "") -> CoderOutput:
        prompt = build_coder_user(task, context, prior_attempts, debug_note=debug_note)
        resp = self.provider.complete(CODER_SYSTEM, prompt)
        files, notes = parse_files_response(resp.text)
        return CoderOutput(response=resp, files=files, notes=notes, prompt=prompt)
