from __future__ import annotations
import numpy as np


def local_stress_amplification(Kt=1.0, thinning_fraction=0.0, erosion_factor=1.0):
    thinning=np.asarray(thinning_fraction,dtype=float)
    if np.any((thinning < 0) | (thinning >= 0.95)):
        raise ValueError("thinning_fraction must be in [0, 0.95).")
    return np.asarray(Kt,dtype=float) * np.asarray(erosion_factor,dtype=float) / (1.0 - thinning)


def local_risk_multiplier(Ap, m=3.0, Kt=1.0, thinning_fraction=0.0, erosion_factor=1.0, alpha=1.0):
    Kloc=local_stress_amplification(Kt, thinning_fraction, erosion_factor)
    return alpha * (Kloc*np.asarray(Ap))**m
