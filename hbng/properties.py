from __future__ import annotations
import numpy as np
from dataclasses import dataclass

R_UNIVERSAL = 8.31446261815324  # J/mol/K
M_H2 = 2.01588e-3              # kg/mol
M_CH4 = 16.04246e-3            # kg/mol, methane proxy for natural gas
LHV_H2 = 120.0e6               # J/kg
LHV_CH4 = 50.0e6               # J/kg
MU_H2 = 8.76e-6                # Pa s, approx near 293 K
MU_CH4 = 1.10e-5               # Pa s, approx near 293 K
CP_H2 = 14300.0                # J/kg/K, approximate
CP_CH4 = 2220.0                # J/kg/K, approximate

@dataclass(frozen=True)
class GasState:
    y_h2: np.ndarray
    molar_mass: np.ndarray
    r_specific: np.ndarray
    lhv_mass: np.ndarray
    z: np.ndarray
    density: np.ndarray
    c_isothermal: np.ndarray
    viscosity: np.ndarray
    gamma: np.ndarray


def as_array(y_h2):
    arr = np.asarray(y_h2, dtype=float)
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("Hydrogen mole fraction must be in [0, 1].")
    return arr


def molar_mass(y_h2):
    y = as_array(y_h2)
    return y * M_H2 + (1.0 - y) * M_CH4


def r_specific(y_h2):
    return R_UNIVERSAL / molar_mass(y_h2)


def mass_fractions(y_h2):
    y = as_array(y_h2)
    m = molar_mass(y)
    return y * M_H2 / m, (1.0 - y) * M_CH4 / m


def lhv_mass(y_h2):
    w_h2, w_ch4 = mass_fractions(y_h2)
    return w_h2 * LHV_H2 + w_ch4 * LHV_CH4


def wilke_like_viscosity(y_h2):
    y = as_array(y_h2)
    # Auditable screening blend. Replace by Wilke/GERG/REFPROP for property-grade work.
    return y * MU_H2 + (1.0 - y) * MU_CH4


def cp_mass(y_h2):
    w_h2, w_ch4 = mass_fractions(y_h2)
    return w_h2 * CP_H2 + w_ch4 * CP_CH4


def gamma_mix(y_h2):
    cp = cp_mass(y_h2)
    r = r_specific(y_h2)
    cv = cp - r
    return cp / cv


def density(p_pa, t_k, y_h2, z=1.0):
    return p_pa / (np.asarray(z) * r_specific(y_h2) * t_k)


def c_isothermal(p_pa, t_k, y_h2, z=1.0, dzdp=0.0):
    r = r_specific(y_h2)
    denom = 1.0 - (p_pa / np.asarray(z)) * np.asarray(dzdp)
    if np.any(denom <= 0):
        raise ValueError("Invalid real-gas denominator in c_T; check Z derivative/table.")
    return np.sqrt(np.asarray(z) * r * t_k / denom)


def linepack_mass(p_pa, t_k, y_h2, area_m2, length_m, z=1.0):
    return density(p_pa, t_k, y_h2, z) * area_m2 * length_m


def linepack_compliance(t_k, y_h2, area_m2, length_m, z=1.0):
    return area_m2 * length_m / (np.asarray(z) * r_specific(y_h2) * t_k)


def gas_state(y_h2, p_pa=8e6, t_k=293.15, z=1.0, dzdp=0.0):
    y = as_array(y_h2)
    z_arr = np.asarray(z, dtype=float) + np.zeros_like(y)
    dz_arr = np.asarray(dzdp, dtype=float) + np.zeros_like(y)
    return GasState(
        y_h2=y,
        molar_mass=molar_mass(y),
        r_specific=r_specific(y),
        lhv_mass=lhv_mass(y),
        z=z_arr,
        density=density(p_pa, t_k, y, z_arr),
        c_isothermal=c_isothermal(p_pa, t_k, y, z_arr, dz_arr),
        viscosity=wilke_like_viscosity(y),
        gamma=gamma_mix(y),
    )
