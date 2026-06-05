from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from .properties import gas_state, lhv_mass
from .real_gas import real_gas_state
from .frequency_response import damping_gamma, pressure_response_hat
from .fsi import effective_wave_speed_fsi


def _wave_params(y_h2, cfg, z_model=None, use_fsi=False):
    p0 = cfg['pressure_pa']; T = cfg['temperature_k']; D = cfg['diameter_m']; A = np.pi*D**2/4
    z_model = z_model or cfg.get('z_model', 'ideal')
    rg = real_gas_state(np.array([y_h2]), p0, T, z_model=z_model, table_path=cfg.get('table_path'),
                        z0=cfg.get('z0',0.92), z_y_slope=cfg.get('z_y_slope',0.18),
                        z_p_slope_per_mpa=cfg.get('z_p_slope_per_mpa',0.006), p_ref_pa=p0)
    st = gas_state(np.array([y_h2]), p0, T, z=rg.Z, dzdp=rg.dZdp)
    c = float(st.c_isothermal[0]); rho = float(st.density[0]); lhv = float(st.lhv_mass[0])
    if use_fsi:
        c = float(effective_wave_speed_fsi(c, rho, D, cfg['wall_thickness_m'], cfg.get('young_pa',207e9), cfg.get('poisson_ratio',0.30), cfg.get('constraint_factor',1.0)))
    mdot0 = cfg.get('energy_flow_w',1e9)/lhv
    u0 = mdot0/(rho*A)
    gamma = float(damping_gamma(cfg['darcy_f'], D, u0))
    return c, gamma, rho, lhv


def solve_linear_mol_sine(y_h2, cfg, frequency_hz, duration_s=None, nx=61, n_eval=1200, energy_hat_w=None, z_model=None, use_fsi=False):
    """Independent Method-of-Lines verifier for the linearized damped-wave model.

    Equations solved for perturbations p'(x,t), m'(x,t):
      (1/c^2) dp/dt + dm/dx = 0
      dm/dt + dp/dx = -gamma m

    Boundary conditions are the same screening pair as the transfer-function model:
      fixed inlet pressure perturbation p'(0,t)=0
      imposed outlet mass-flux perturbation m'(L,t)=mhat sin(omega t)

    This is a validation helper, not a nonlinear gas-transient design solver.
    """
    L = cfg['length_m']; D = cfg['diameter_m']; A = np.pi*D**2/4
    c, gamma, rho, lhv = _wave_params(y_h2, cfg, z_model=z_model, use_fsi=use_fsi)
    omega = 2*np.pi*frequency_hz
    duration_s = float(duration_s or max(6.0/frequency_hz, cfg.get('duration_s',21600.0)))
    energy_hat_w = float(energy_hat_w or cfg.get('energy_flow_w',1e9)*cfg.get('perturbation_fraction',0.1))
    mhat = energy_hat_w / lhv / A
    x = np.linspace(0.0, L, int(nx))
    dx = x[1] - x[0]
    # unknowns: p at nodes 1..N-1 (inlet p0 fixed), m at nodes 0..N-2 (outlet m fixed)
    n = len(x); np_unknown = n-1; nm_unknown = n-1
    def unpack(y):
        p = np.zeros(n)
        m = np.zeros(n)
        p[1:] = y[:np_unknown]
        m[:-1] = y[np_unknown:]
        return p, m
    def rhs(t, y):
        p, m = unpack(y)
        m[-1] = mhat*np.sin(omega*t)
        dpdt = np.zeros(n)
        dmdt = np.zeros(n)
        # continuity at nodes 1..N-1, backward difference for dm/dx
        dpdt[1:] = -c**2 * (m[1:] - m[:-1]) / dx
        # momentum at nodes 0..N-2, forward difference for dp/dx
        dmdt[:-1] = -(p[1:] - p[:-1]) / dx - gamma*m[:-1]
        return np.concatenate([dpdt[1:], dmdt[:-1]])
    t_eval = np.linspace(0, duration_s, int(n_eval), endpoint=False)
    y0 = np.zeros(np_unknown + nm_unknown)
    sol = solve_ivp(rhs, (0, duration_s), y0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-3)
    if not sol.success:
        raise RuntimeError(sol.message)
    p_hist = np.zeros((n, len(t_eval)))
    m_hist = np.zeros((n, len(t_eval)))
    for j in range(len(t_eval)):
        p, m = unpack(sol.y[:,j])
        m[-1] = mhat*np.sin(omega*t_eval[j])
        p_hist[:,j] = p; m_hist[:,j] = m
    monitor_idx = int(round(cfg.get('monitor_fraction',0.75)*(n-1)))
    return {'t': t_eval, 'x': x, 'p_pert': p_hist, 'm_pert': m_hist, 'p_monitor_pert': p_hist[monitor_idx], 'monitor_idx': monitor_idx, 'c': c, 'gamma': gamma, 'mhat': mhat, 'frequency_hz': frequency_hz}


def steady_amplitude_from_tail(t, y, frequency_hz, tail_fraction=0.5):
    t = np.asarray(t); y = np.asarray(y)
    start = int((1-tail_fraction)*len(t))
    tt = t[start:]; yy = y[start:] - np.mean(y[start:])
    w = 2*np.pi*frequency_hz
    s = np.sin(w*tt); c = np.cos(w*tt)
    A = np.column_stack([s, c])
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    return float(np.sqrt(coef[0]**2 + coef[1]**2))


def transfer_function_amplitude(y_h2, cfg, frequency_hz, energy_hat_w=None, z_model=None, use_fsi=False):
    L=cfg['length_m']; xm=cfg.get('monitor_fraction',0.75)*L; D=cfg['diameter_m']; A=np.pi*D**2/4
    c, gamma, rho, lhv = _wave_params(y_h2, cfg, z_model=z_model, use_fsi=use_fsi)
    energy_hat_w = float(energy_hat_w or cfg.get('energy_flow_w',1e9)*cfg.get('perturbation_fraction',0.1))
    mhat = energy_hat_w/lhv/A
    ph = pressure_response_hat(xm, L, np.array([2*np.pi*frequency_hz]), c, np.array([gamma]), mhat)[0]
    return float(abs(ph))
