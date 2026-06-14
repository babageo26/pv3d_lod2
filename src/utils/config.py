from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    values: dict[str, Any]


def load_config(path: Path) -> PipelineConfig:
    with path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return PipelineConfig(project_root=path.parent.parent.resolve(), values=values)


def resolve_project_path(config: PipelineConfig, relative_path: str) -> Path:
    return (config.project_root / Path(relative_path)).resolve()


def get_required_mapping(values: dict[str, Any], key: str) -> dict[str, Any]:
    item = values.get(key)
    if not isinstance(item, dict):
        raise KeyError(f"Missing mapping: {key}")
    return item

