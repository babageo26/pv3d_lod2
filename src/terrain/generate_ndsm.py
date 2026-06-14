from __future__ import annotations

import numpy as np


def build_ndsm(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    if dsm.shape != dtm.shape:
        raise ValueError("DSM and DTM must have the same shape.")
    ndsm = dsm - dtm
    ndsm[np.isnan(dsm) | np.isnan(dtm)] = np.nan
    return ndsm

