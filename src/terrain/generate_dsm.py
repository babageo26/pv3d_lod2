from __future__ import annotations

import numpy as np


def update_dsm_cell(grid: np.ndarray, row: int, col: int, z: float) -> None:
    current = grid[row, col]
    if np.isnan(current) or z > current:
        grid[row, col] = z

