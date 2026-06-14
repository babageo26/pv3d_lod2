from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .io_utils import ensure_directory


def configure_stage_logger(stage_name: str, log_dir: Path) -> logging.Logger:
    ensure_directory(log_dir)
    logger = logging.getLogger(stage_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        file_handler = logging.FileHandler(log_dir / f"{stage_name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(stream)
        logger.addHandler(file_handler)
    return logger


def write_stage_metadata(
    metadata_dir: Path,
    stage_name: str,
    inputs: list[str],
    outputs: list[str],
    parameters: dict[str, Any],
    notes: list[str],
) -> Path:
    ensure_directory(metadata_dir)
    path = metadata_dir / f"{stage_name}.json"
    payload = {
        "stage": stage_name,
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters,
        "notes": notes,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path

