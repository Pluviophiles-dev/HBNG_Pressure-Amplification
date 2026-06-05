from __future__ import annotations
import numpy as np
from .rainflow_damage import rainflow_cycles


def delta_k_mpa_sqrt_m(delta_sigma_pa, crack_depth_m, Y=1.12):
    return Y * np.asarray(delta_sigma_pa, dtype=float) * np.sqrt(np.pi * crack_depth_m) / 1e6


def kmax_mpa_sqrt_m(sigma_pa, crack_depth_m, Y=1.12):
    return Y * np.asarray(sigma_pa, dtype=float) * np.sqrt(np.pi * crack_depth_m) / 1e6


def paris_increment(deltaK, m=3.0, threshold=4.0, walker_R=None, walker_lambda=0.5):
    dk = np.asarray(deltaK, dtype=float)
    if walker_R is not None:
        R = np.clip(np.asarray(walker_R, dtype=float), -5.0, 0.99)
        dk = dk / np.maximum(1.0 - R, 1e-6) ** walker_lambda
    return np.maximum(dk**m - threshold**m, 0.0)


def paris_damage_from_stress(
    stress_pa,
    crack_depth_m,
    Y=1.12,
    m=3.0,
    threshold=4.0,
    walker=False,
    walker_lambda=0.5,
):
    cycles = rainflow_cycles(stress_pa)
    if cycles.size == 0:
        return 0.0, cycles, np.array([])
    ranges = cycles[:, 0]
    counts = cycles[:, 2]
    R = cycles[:, 5] if walker else None
    dk = delta_k_mpa_sqrt_m(ranges, crack_depth_m, Y)
    inc = paris_increment(dk, m=m, threshold=threshold, walker_R=R, walker_lambda=walker_lambda)
    return float(np.sum(counts * inc)), cycles, dk


def fracture_margin(stress_pa, crack_depth_m, K_IC_mpa_sqrt_m=80.0, Y=1.12):
    kmax = float(np.max(kmax_mpa_sqrt_m(stress_pa, crack_depth_m, Y)))
    return {
        "max_K_mpa_sqrt_m": kmax,
        "K_IC_mpa_sqrt_m": float(K_IC_mpa_sqrt_m),
        "safety_margin": float(K_IC_mpa_sqrt_m / (kmax + 1e-12)),
    }
