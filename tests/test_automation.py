"""Tests for the automation layer: model registry, A/B eval gate, continuous loop.
All torch-free — the eval gate scores via the real run_task path using mock providers."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeloop.continuous import continuous_loop  # noqa: E402
from forgeloop.training.eval_gate import ab_gate, evaluate  # noqa: E402
from forgeloop.training.model_registry import ModelRegistry  # noqa: E402

_WRONG = "def parse(text):\n    return None\n"
_RIGHT = ("def parse(text):\n    if not text:\n        return None\n"
          "    return int(text.split(\",\")[0])\n")

_PASSING_PARSER = (
    "def parse(text):\n    if not text:\n        return None\n"
    "    return int(text.split(\",\")[0])\n")
_TEST_HARNESS = (
    "import sys\nfrom parser import parse\n\n"
    "def check(name, cond):\n"
    "    print(f'PASS {name}') if cond else (print(f'FAIL {name}', file=sys.stderr), sys.exit(1))\n\n"
    "check('basic', parse('42,foo') == 42)\n"
    "check('empty', parse('') is None)\n"
    "print('ALL PASS')\n"
)


def _dump(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_registry_roundtrip_and_promote():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "registry.json"
        reg = ModelRegistry()
        reg.register("coder", "base", {"provider": "hf", "model": "Qwen"}, {"pass_rate": 0.3})
        reg.register("coder", "v1", {"adapter": "models/x"}, {"pass_rate": 0.5})
        reg.promote("coder", "v1")
        reg.save(p)

        reg2 = ModelRegistry.load(p)
        cur = reg2.current("coder")
        assert cur is not None and cur.version == "v1", cur
        assert len(reg2.list_versions("coder")) == 2
        assert reg2.get("coder", "base").promoted is False  # promoting v1 unpromoted base
        try:
            reg2.promote("coder", "ghost")
        except ValueError:
            pass
        else:
            raise AssertionError("promoting an unknown version must raise")
    print("PASS test_registry_roundtrip_and_promote")


def test_eval_gate_prefers_better_model():
    seed = ROOT / "examples" / "sample_repo_python"
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _dump(d / "task.yaml", {
            "task_id": "eval-task", "repo_url": str(seed), "base_commit": "HEAD",
            "language": "python", "task_type": "bug_fix", "issue_text": "fix empty input",
            "allowed_paths": ["parser.py"], "forbidden_paths": ["test_parser.py"],
            "verifier": {"checks": ["python test_parser.py"]},
            "agents": {"planner": "c", "coder": "c", "debugger": "c", "reviewer": "c"},
            "limits": {"max_attempts": 3, "timeout_seconds": 120, "max_cost_usd": 0.0},
            "sandbox": "local",
        })
        _dump(d / "good.yaml", {"models": {"c": {"provider": "mock", "model": "c-good",
              "responses": [{"files": {"parser.py": _WRONG}}, {"files": {"parser.py": _RIGHT}}]}}})
        _dump(d / "bad.yaml", {"models": {"c": {"provider": "mock", "model": "c-bad",
              "responses": [{"files": {"parser.py": _WRONG}}]}}})  # never solves

        good = evaluate([d / "task.yaml"], models_cfg=d / "good.yaml",
                        run_dir=d / "rg", log=lambda m: None)
        bad = evaluate([d / "task.yaml"], models_cfg=d / "bad.yaml",
                       run_dir=d / "rb", log=lambda m: None)
        assert good.pass_rate == 1.0, good.as_dict()
        assert bad.pass_rate == 0.0, bad.as_dict()
        assert ab_gate(good, bad)["promote"] is True
        assert ab_gate(bad, good)["promote"] is False
    print("PASS test_eval_gate_prefers_better_model")


def test_continuous_loop_generates_and_solves():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        repo = root / "passing"
        repo.mkdir()
        (repo / "parser.py").write_text(_PASSING_PARSER, encoding="utf-8")
        (repo / "test_parser.py").write_text(_TEST_HARNESS, encoding="utf-8")

        summary = continuous_loop(
            repo_path=str(repo), language="python", checks=["python test_parser.py"],
            out_dir=root / "out", iterations=1, tasks_per_iter=3, train_every=0,
            log=lambda m: None,
        )
        assert summary["generated"] >= 1, summary
        assert summary["solved"] >= 1, summary
        assert summary["trained"] == 0 and summary["promotions"] == 0, summary
    print("PASS test_continuous_loop_generates_and_solves")


def main() -> int:
    test_registry_roundtrip_and_promote()
    test_eval_gate_prefers_better_model()
    test_continuous_loop_generates_and_solves()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
