from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from .io import package_root
from .properties import c_isothermal

@dataclass(frozen=True)
class RealGasResult:
    z_model: str
    Z: np.ndarray
    dZdp: np.ndarray
    c_T: np.ndarray


def toy_z_factor(p_pa, t_k, y_h2, z0=0.92, z_y_slope=0.18, z_p_slope_per_mpa=0.006, p_ref_pa=8e6):
    y = np.asarray(y_h2, dtype=float)
    p_mpa = (np.asarray(p_pa, dtype=float) - p_ref_pa) / 1e6
    z = z0 + z_y_slope * y + z_p_slope_per_mpa * p_mpa
    return np.maximum(z, 0.2)


def dZdp_toy(z_p_slope_per_mpa=0.006, y_h2=None):
    base = z_p_slope_per_mpa / 1e6
    if y_h2 is None:
        return base
    return base * np.ones_like(np.asarray(y_h2, dtype=float))


def _resolve_table_path(path):
    p = Path(path)
    if not p.is_absolute():
        p = package_root() / p
    return p


def table_z_factor(p_pa, t_k, y_h2, table_path):
    """Bilinear-ish nearest-plane interpolation for tabulated Z and dZdp.

    Expected columns: pressure_pa, temperature_k, y_h2, Z, dZdp.
    This is an interface for external GERG/AGA8/REFPROP tables; this module does
    not claim to implement those equations of state.
    """
    df = pd.read_csv(_resolve_table_path(table_path))
    required = {"pressure_pa", "temperature_k", "y_h2", "Z", "dZdp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Real-gas table missing columns: {sorted(missing)}")
    p_arr = np.asarray(p_pa, dtype=float) + np.zeros_like(np.asarray(y_h2, dtype=float))
    y_arr = np.asarray(y_h2, dtype=float)
    out_z = np.empty_like(y_arr, dtype=float)
    out_d = np.empty_like(y_arr, dtype=float)
    # Interpolate along y at nearest pressure level, then along pressure by np.interp for each y.
    pressures = np.sort(df["pressure_pa"].unique())
    for idx, (p, y) in enumerate(zip(np.ravel(p_arr), np.ravel(y_arr))):
        vals_z=[]; vals_d=[]
        for pp in pressures:
            sub=df[df["pressure_pa"]==pp].sort_values("y_h2")
            vals_z.append(np.interp(y, sub["y_h2"], sub["Z"]))
            vals_d.append(np.interp(y, sub["y_h2"], sub["dZdp"]))
        out_z.flat[idx]=np.interp(p, pressures, vals_z)
        out_d.flat[idx]=np.interp(p, pressures, vals_d)
    return out_z, out_d


def real_gas_state(y_h2, p_pa, t_k, z_model="ideal", table_path=None, **toy_kwargs):
    y = np.asarray(y_h2, dtype=float)
    if z_model == "ideal":
        Z = np.ones_like(y)
        dZdp = np.zeros_like(y)
    elif z_model == "toy":
        Z = toy_z_factor(p_pa, t_k, y, **{k:v for k,v in toy_kwargs.items() if k in {"z0","z_y_slope","z_p_slope_per_mpa","p_ref_pa"}})
        dZdp = dZdp_toy(toy_kwargs.get("z_p_slope_per_mpa", 0.006), y)
    elif z_model == "table":
        if table_path is None:
            raise ValueError("table_path is required for z_model='table'.")
        Z, dZdp = table_z_factor(p_pa, t_k, y, table_path)
    else:
        raise ValueError("z_model must be one of: ideal, toy, table")
    cT = c_isothermal(p_pa, t_k, y, Z, dZdp)
    return RealGasResult(z_model=z_model, Z=Z, dZdp=dZdp, c_T=cT)
