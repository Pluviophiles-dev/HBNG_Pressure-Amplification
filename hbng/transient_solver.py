from __future__ import annotations
import numpy as np
from .properties import gas_state, lhv_mass
from .frequency_response import damping_gamma, pressure_response_hat
from .real_gas import real_gas_state
from .fsi import effective_wave_speed_fsi
from .boundary_conditions import load_profile
from .brunone_friction import gamma_eff_frequency


def simulate_linear_pipe(y_h2, cfg, scenario="sine", duration_s=None, n_eval=None, z_model=None, use_fsi=False, friction_model="steady", closure_shape="sigmoid"):
    """FFT-based linearized pipe response at a monitoring point.

    Screening solver: fixed-inlet perturbation, outlet load forcing, damped-wave
    transfer function. Not a design-grade nonlinear transient solver.
    """
    L=cfg["length_m"]; D=cfg["diameter_m"]; A=np.pi*D**2/4
    p0=cfg["pressure_pa"]; T=cfg["temperature_k"]; f=cfg["darcy_f"]
    Nx=max(int(cfg.get("nx",41)), 11)
    x=np.linspace(0,L,Nx); xm=cfg.get("monitor_fraction",0.75)*L
    monitor_idx=int(round(cfg.get("monitor_fraction",0.75)*(Nx-1)))
    z_model = z_model or cfg.get("z_model", "ideal")
    rg=real_gas_state(np.array([y_h2]), p0, T, z_model=z_model, table_path=cfg.get("table_path"), z0=cfg.get("z0",0.92), z_y_slope=cfg.get("z_y_slope",0.18), z_p_slope_per_mpa=cfg.get("z_p_slope_per_mpa",0.006), p_ref_pa=p0)
    st=gas_state(np.array([y_h2]), p0, T, z=rg.Z, dzdp=rg.dZdp)
    c=float(st.c_isothermal[0]); rho=float(st.density[0]); lhv=float(st.lhv_mass[0])
    if use_fsi:
        c=float(effective_wave_speed_fsi(c, rho, D, cfg["wall_thickness_m"], cfg.get("young_pa",207e9), cfg.get("poisson_ratio",0.30), cfg.get("constraint_factor",1.0)))
    base_w=cfg.get("energy_flow_w",1e9); eps=cfg.get("perturbation_fraction",0.1)
    mdot0=base_w/lhv; u0=mdot0/(rho*A); gamma=float(damping_gamma(f,D,u0))
    duration_s=float(duration_s or cfg.get("duration_s",21600.0)); n_eval=int(n_eval or cfg.get("n_eval",600))
    t=np.linspace(0,duration_s,n_eval,endpoint=False)
    e=load_profile(t, base_w, eps=eps, scenario=scenario, period_s=cfg.get("period_s",21600.0), ramp_time_s=cfg.get("ramp_time_s",1800.0), closure_time_s=cfg.get("closure_time_s",120.0), t0=0.35*duration_s, shape=closure_shape)
    mdot_out=e/lhv
    mflux=mdot_out/A-mdot0/A
    mflux=mflux-np.mean(mflux)
    M=np.fft.rfft(mflux); freq=np.fft.rfftfreq(n_eval,d=duration_s/n_eval); omega=2*np.pi*freq
    if friction_model == "steady":
        g_omega = gamma + np.zeros_like(omega)
    elif friction_model == "brunone_screening":
        g_omega = gamma_eff_frequency(gamma, omega, D, c, cfg.get("brunone_k",0.25))
    else:
        raise ValueError("friction_model must be steady or brunone_screening")
    H=pressure_response_hat(xm,L,omega,c,g_omega,1.0); H[0]=0.0
    p_pert=np.fft.irfft(H*M,n=n_eval).real
    p_monitor=p0+p_pert
    p_hist=np.full((Nx,n_eval),p0); p_hist[monitor_idx,:]=p_monitor
    # linear-screening diagnostics: outlet mass perturbation enters, inlet pressure fixed.
    dt=duration_s/n_eval
    net_mass_pert=np.cumsum((mdot_out-np.mean(mdot_out))*dt)
    storage_equiv=(p_monitor-p0)*A*L/(max(c,1e-9)**2)
    linear_storage_residual=storage_equiv - (net_mass_pert - np.mean(net_mass_pert))
    return {"t":t,"x":x,"p":p_hist,"p_monitor":p_monitor,"monitor_idx":monitor_idx,
            "c":c,"rho":rho,"lhv":lhv,"gamma":gamma,"y_h2":y_h2,"scenario":scenario,
            "energy_load_w":e,"outlet_mass_flow":mdot_out,"outlet_mass_flux":mdot_out/A,
            "linear_storage_residual":linear_storage_residual,"friction_model":friction_model,"z_model":z_model,"use_fsi":use_fsi}


def peak_to_peak_pressure(result):
    p=result["p_monitor"]
    return float(np.max(p)-np.min(p))


def rms_pressure_perturbation(result):
    p=result["p_monitor"]
    return float(np.sqrt(np.mean((p-np.mean(p))**2)))
