from __future__ import annotations

from typing import Any


def require_ultralytics() -> Any:
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as error:  # pragma: no cover - import guard
        raise RuntimeError("ultralytics is required. Install it in the project environment first.") from error
    return YOLO
