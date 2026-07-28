from __future__ import annotations

import numpy as np


def pearsonr(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    if pred.size < 2 or np.std(pred) < 1e-9 or np.std(target) < 1e-9:
        return 0.0
    return float(np.corrcoef(pred, target)[0, 1])
