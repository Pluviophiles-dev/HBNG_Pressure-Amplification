from __future__ import annotations
import numpy as np


def effective_wave_speed_fsi(c_fluid, rho, D, wall_thickness, E_steel, nu=0.30, constraint_factor=1.0):
    """Low-dimensional pipe-wall compliance correction for wave speed.

    This is an effective wave-speed correction, not a full FSI PDE solver.
    constraint_factor is a transparent multiplier for axial/restraint effects.
    """
    c = np.asarray(c_fluid, dtype=float)
    rho = np.asarray(rho, dtype=float)
    psi = float(constraint_factor) * max(0.0, 1.0 - float(nu)**2)
    denom = 1.0 + rho * c**2 * D / (E_steel * wall_thickness) * psi
    return c / np.sqrt(denom)


def fsi_summary(c_fluid, rho, D, wall_thickness, E_steel, nu=0.30, constraint_factor=1.0):
    c_fsi = effective_wave_speed_fsi(c_fluid, rho, D, wall_thickness, E_steel, nu, constraint_factor)
    return {"c_fluid": c_fluid, "c_fsi": c_fsi, "c_fsi_over_c_fluid": c_fsi / c_fluid}
