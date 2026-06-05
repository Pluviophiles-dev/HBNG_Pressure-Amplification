from __future__ import annotations
import numpy as np


def gamma_eff_frequency(gamma_steady, omega, D, c, k_b=0.25):
    """Brunone-type screening option as frequency-dependent added damping.

    This is not a full Zielke/Brunone unsteady-friction solver. It is a
    transparent sensitivity-screening model for high-frequency damping.
    """
    omega = np.asarray(omega, dtype=float)
    scale = np.sqrt(np.abs(omega) * max(D, 1e-12) / max(c, 1e-12))
    return gamma_steady * (1.0 + k_b * scale)
