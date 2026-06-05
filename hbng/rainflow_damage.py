from __future__ import annotations
import numpy as np


def reversals(series):
    x = np.asarray(series, dtype=float)
    if len(x) < 3:
        return x
    pts = [x[0]]
    for i in range(1, len(x) - 1):
        left = x[i] - x[i - 1]
        right = x[i + 1] - x[i]
        if left == 0 and right == 0:
            continue
        if left * right <= 0:
            pts.append(x[i])
    pts.append(x[-1])
    return np.asarray(pts, dtype=float)


def _cycle_row(s_min: float, s_max: float, count: float):
    s_min = float(s_min)
    s_max = float(s_max)
    if s_max < s_min:
        s_min, s_max = s_max, s_min
    rng = s_max - s_min
    mean = 0.5 * (s_max + s_min)
    R = s_min / max(s_max, 1e-12)
    return (rng, mean, float(count), s_max, s_min, R)


def rainflow_cycles(series):
    """Small four-point rainflow counter returning enriched cycle rows.

    Columns are:
    stress_range_pa, mean_stress_pa, count, s_max_pa, s_min_pa, R

    This is a compact screening implementation intended for reproducible
    manuscript figures. It is not a replacement for certified fatigue software.
    """
    rev = list(reversals(series))
    stack = []
    cycles = []
    for x in rev:
        stack.append(float(x))
        while len(stack) >= 3:
            r0 = abs(stack[-2] - stack[-3])
            r1 = abs(stack[-1] - stack[-2])
            if r1 < r0:
                break
            count = 1.0 if len(stack) > 3 else 0.5
            cycles.append(_cycle_row(stack[-3], stack[-2], count))
            stack.pop(-2)
    for i in range(len(stack) - 1):
        cycles.append(_cycle_row(stack[i], stack[i + 1], 0.5))
    return np.array(cycles, dtype=float) if cycles else np.empty((0, 6), dtype=float)


def rainflow_ranges(series):
    """Backward-compatible alias returning enriched cycle rows."""
    return rainflow_cycles(series)


def basquin_damage_from_stress(stress, b=5.0):
    cycles = rainflow_cycles(stress)
    if cycles.size == 0:
        return 0.0, cycles
    ranges = cycles[:, 0]
    counts = cycles[:, 2]
    return float(np.sum(counts * np.maximum(ranges, 0.0) ** b)), cycles


def hoop_stress_from_pressure(p_pa, diameter_m, wall_thickness_m):
    return np.asarray(p_pa, dtype=float) * diameter_m / (2 * wall_thickness_m)


def hydrogen_penalty(
    pi_h,
    model="power",
    k_linear=0.15,
    k_saturation=0.5,
    k_power=0.15,
    p_ref_pa=1e6,
    p0_pa=3e6,
    exponent_n=0.5,
):
    pi = np.asarray(pi_h, dtype=float)
    if model == "linear":
        return 1.0 + k_linear * pi / p_ref_pa
    if model == "saturation":
        return 1.0 + k_saturation * (1 - np.exp(-pi / p0_pa))
    if model == "power":
        return 1.0 + k_power * (pi / p_ref_pa) ** exponent_n
    raise ValueError("unknown hydrogen penalty model")
