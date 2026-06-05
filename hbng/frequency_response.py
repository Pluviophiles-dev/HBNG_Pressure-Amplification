from __future__ import annotations
import numpy as np
from .properties import lhv_mass, gas_state
from .real_gas import real_gas_state
from .fsi import effective_wave_speed_fsi
from .brunone_friction import gamma_eff_frequency


def damping_gamma(darcy_f, diameter_m, base_velocity_m_s):
    return darcy_f * abs(base_velocity_m_s) / diameter_m


def outlet_mass_flux_hat_from_energy(energy_hat_w, y_h2, area_m2):
    return energy_hat_w / lhv_mass(y_h2) / area_m2


def pressure_response_hat(x_m, length_m, omega, c, gamma, mflux_hat):
    omega = np.asarray(omega, dtype=float)
    gamma = np.asarray(gamma, dtype=float) + np.zeros_like(omega)
    out = np.zeros_like(omega, dtype=complex)
    mask = np.abs(omega) > 1e-30
    if np.any(mask):
        om = omega[mask]
        gam = gamma[mask]
        k = np.sqrt((om**2 - 1j * gam * om) / c**2 + 0j)
        cos_kL = np.cos(k * length_m)
        cos_kL = np.where(np.abs(cos_kL) < 1e-12, cos_kL + 1e-12, cos_kL)
        C = -mflux_hat * (gam + 1j * om) / (k * cos_kL)
        out[mask] = C * np.sin(k * x_m)
    return out


def _gas_for_response(y, cfg, z_model=None):
    p0 = cfg["pressure_pa"]; T = cfg["temperature_k"]
    z_model = z_model or cfg.get("z_model", "ideal")
    rg = real_gas_state(y, p0, T, z_model=z_model, table_path=cfg.get("table_path"),
                        z0=cfg.get("z0", 0.92), z_y_slope=cfg.get("z_y_slope", 0.18),
                        z_p_slope_per_mpa=cfg.get("z_p_slope_per_mpa", 0.006), p_ref_pa=cfg.get("pressure_pa", 8e6))
    st = gas_state(y, p0, T, z=rg.Z, dzdp=rg.dZdp)
    return st, rg


def pressure_gain(y_h2, omega, cfg, energy_hat_w=1.0, z_model=None, use_fsi=False, friction_model=None):
    y = np.asarray(y_h2, dtype=float)
    D = cfg["diameter_m"]; A = np.pi * D**2 / 4.0
    L = cfg["length_m"]; xm = cfg.get("monitor_fraction", 0.75) * L
    st, rg = _gas_for_response(y, cfg, z_model=z_model)
    c_arr = np.array(st.c_isothermal, dtype=float)
    if use_fsi:
        c_arr = effective_wave_speed_fsi(c_arr, st.density, D, cfg["wall_thickness_m"], cfg.get("young_pa", 207e9), cfg.get("poisson_ratio",0.30), cfg.get("constraint_factor",1.0))
    mdot0 = cfg.get("energy_flow_w", 1e9) / st.lhv_mass
    u0 = mdot0 / (st.density * A)
    gam = damping_gamma(cfg["darcy_f"], D, u0)
    mhat = outlet_mass_flux_hat_from_energy(energy_hat_w, y, A)
    friction_model = friction_model or cfg.get("friction_model", "steady")
    out=[]
    for c_i, g_i, mh_i in zip(np.ravel(c_arr), np.ravel(gam), np.ravel(mhat)):
        if friction_model == "steady":
            g_omega = g_i + np.zeros_like(np.asarray(omega, dtype=float))
        elif friction_model == "brunone_screening":
            g_omega = gamma_eff_frequency(g_i, omega, D, c_i, cfg.get("brunone_k", 0.25))
        else:
            raise ValueError("friction_model must be steady or brunone_screening")
        ph = pressure_response_hat(xm, L, omega, c_i, g_omega, mh_i)
        out.append(np.abs(ph) / abs(energy_hat_w))
    return np.asarray(out)


def amplification_map(y_grid, omega_grid, cfg, energy_hat_w=1.0, **kwargs):
    gains = pressure_gain(y_grid, omega_grid, cfg, energy_hat_w=energy_hat_w, **kwargs)
    base = gains[0]
    return gains / np.maximum(base[None, :], 1e-30)
