"""Model registry — track model/adapter versions, their eval metrics, and which is promoted.

A tiny JSON-backed registry so a freshly-trained LoRA only becomes "current" after it passes the
A/B gate. Pure stdlib + pydantic; no torch."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from forgeloop.config import PROJECT_ROOT

_DEFAULT_PATH = PROJECT_ROOT / "models" / "registry.json"


class ModelVersion(BaseModel):
    name: str  # logical role, e.g. "coder"
    version: str  # e.g. "base", "v1"
    provider_spec: dict = Field(default_factory=dict)  # models.yaml-style spec to instantiate it
    metrics: dict = Field(default_factory=dict)  # pass_rate, avg_cost, ...
    created_at: str = ""
    promoted: bool = False


class ModelRegistry(BaseModel):
    versions: list[ModelVersion] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ModelRegistry":
        path = Path(path or _DEFAULT_PATH)
        if not path.exists():
            return cls()
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Optional[Path] = None) -> Path:
        path = Path(path or _DEFAULT_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(), indent=2), encoding="utf-8")
        return path

    def register(self, name: str, version: str, provider_spec: Optional[dict] = None,
                 metrics: Optional[dict] = None, created_at: str = "") -> ModelVersion:
        """Add (or replace) a (name, version). Does NOT promote it — that's the gate's job."""
        self.versions = [v for v in self.versions
                         if not (v.name == name and v.version == version)]
        mv = ModelVersion(name=name, version=version, provider_spec=provider_spec or {},
                          metrics=metrics or {}, created_at=created_at)
        self.versions.append(mv)
        return mv

    def list_versions(self, name: Optional[str] = None) -> "list[ModelVersion]":
        return [v for v in self.versions if name is None or v.name == name]

    def get(self, name: str, version: str) -> Optional[ModelVersion]:
        for v in self.versions:
            if v.name == name and v.version == version:
                return v
        return None

    def current(self, name: str) -> Optional[ModelVersion]:
        for v in self.versions:
            if v.name == name and v.promoted:
                return v
        return None

    def promote(self, name: str, version: str) -> ModelVersion:
        target = self.get(name, version)
        if target is None:
            raise ValueError(f"cannot promote unknown version {name}:{version}")
        for v in self.versions:
            if v.name == name:
                v.promoted = v.version == version
        return target
