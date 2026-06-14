from __future__ import annotations

from typing import Any

import numpy as np


def classify_ground_points(x_values: np.ndarray, y_values: np.ndarray, z_values: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Return a boolean mask of likely ground points."""
    if z_values.size == 0:
        raise ValueError("No points available for ground classification.")
    if x_values.shape != z_values.shape or y_values.shape != z_values.shape:
        raise ValueError("X, Y, and Z arrays must have matching shapes for ground classification.")
    try:
        from CSF import CSF, VecInt  # type: ignore
    except Exception as error:
        if str(settings.get("ground_filter", "csf")).lower() == "csf":
            raise RuntimeError("cloth-simulation-filter is required for CSF ground filtering.") from error
        threshold = float(np.percentile(z_values, 20))
        return z_values <= threshold
    csf = CSF()
    csf.params.cloth_resolution = float(settings["csf_cloth_resolution_m"])
    csf.params.class_threshold = 0.5
    csf.params.rigidness = 2
    csf.setPointCloud(np.column_stack([x_values, y_values, z_values]))
    ground_indexes = VecInt()
    off_ground_indexes = VecInt()
    csf.do_filtering(ground_indexes, off_ground_indexes)
    return np.isin(np.arange(z_values.shape[0]), np.asarray(ground_indexes, dtype=int))
