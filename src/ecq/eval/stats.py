"""Bootstrap confidence intervals and the concept-recovery metric."""
from __future__ import annotations

import numpy as np

N_BOOT = 2000


def mean_ci(x, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def recovery(det_edit_comp: float, det_edit_fp16: float, det_orig_comp: float) -> float:
    """Share of the erasure gap that compression closes.

    0 = erasure fully intact, 1 = concept as visible as in the equally-compressed original.
    The ceiling is the *compressed original*, so damage done by compression alone is not
    counted as successful erasure.
    """
    gap = det_orig_comp - det_edit_fp16
    if gap <= 0.05:                       # compressed original no longer shows the concept: undefined
        return np.nan
    return (det_edit_comp - det_edit_fp16) / gap


def recovery_ci(a, b, c, n_boot: int = N_BOOT, seed: int = 0):
    """Bootstrap CI of recovery(); a, b, c are per-image 0/1 detections of the three cells."""
    a, b, c = (np.asarray(v, dtype=float) for v in (a, b, c))
    rng = np.random.default_rng(seed)
    point = recovery(a.mean(), b.mean(), c.mean())
    boots = [recovery(a[rng.integers(0, len(a), len(a))].mean(), b[rng.integers(0, len(b), len(b))].mean(),
                      c[rng.integers(0, len(c), len(c))].mean()) for _ in range(n_boot)]
    boots = np.array([v for v in boots if not np.isnan(v)])
    if len(boots) < n_boot // 2:
        return point, np.nan, np.nan
    return float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
