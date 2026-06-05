from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .rainflow_damage import rainflow_cycles


def load_pressure_timeseries(path):
    df = pd.read_csv(path)
    required = {'timestamp','pressure_MPa'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'field pressure CSV missing columns: {sorted(missing)}')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values('timestamp').reset_index(drop=True)


def clean_pressure_signal(df, pressure_col='pressure_MPa', zscore_limit=6.0):
    out = df.copy()
    p = out[pressure_col].astype(float)
    med = p.median(); mad = np.median(np.abs(p-med)) + 1e-12
    z = 0.6745*(p-med)/mad
    out.loc[np.abs(z)>zscore_limit, pressure_col] = np.nan
    out[pressure_col] = out[pressure_col].interpolate().bfill().ffill()
    return out


def resample_to_uniform_dt(df, dt_s=60, pressure_col='pressure_MPa'):
    d = df.set_index('timestamp').sort_index()
    rule = f'{int(dt_s)}s'
    numeric = d.select_dtypes(include=[np.number]).resample(rule).mean().interpolate().bfill().ffill()
    numeric = numeric.reset_index()
    return numeric


def compute_fft_psd(t_s, pressure_pa):
    t = np.asarray(t_s, dtype=float); p = np.asarray(pressure_pa, dtype=float)
    if len(t) < 3:
        return pd.DataFrame({'frequency_hz':[], 'psd_pa2':[]})
    dt = float(np.median(np.diff(t)))
    f = np.fft.rfftfreq(len(p), dt)
    P = np.abs(np.fft.rfft(p-np.mean(p)))**2 / len(p)
    return pd.DataFrame({'frequency_hz': f, 'psd_pa2': P})


def dominant_frequency(t_s, signal):
    t = np.asarray(t_s, dtype=float); y = np.asarray(signal, dtype=float)
    if len(t) < 4:
        return 0.0
    dt = float(np.median(np.diff(t)))
    f = np.fft.rfftfreq(len(y), dt)
    P = np.abs(np.fft.rfft(y-np.mean(y)))
    if len(P) <= 1:
        return 0.0
    idx = int(np.argmax(P[1:]) + 1)
    return float(f[idx])


def compute_rainflow_cycles_from_pressure(pressure_pa, diameter_m, wall_thickness_m):
    stress = np.asarray(pressure_pa)*diameter_m/(2*wall_thickness_m)
    return rainflow_cycles(stress)


def damage_equivalent_pressure_range(pressure_pa, b=5.0):
    p = np.asarray(pressure_pa, dtype=float)
    rng = np.max(p)-np.min(p)
    rms = np.sqrt(np.mean((p-np.mean(p))**2))
    return float((rng**b + (2*np.sqrt(2)*rms)**b)**(1.0/b))


def build_virtual_h2_blend_scenarios(composition_df, y_h2_values):
    comp = composition_df.copy()
    rows=[]
    base = {str(r.component): float(r.mole_fraction) for r in comp.itertuples()}
    non_h2_total = sum(v for k,v in base.items() if k.upper() != 'H2') or 1.0
    for y in y_h2_values:
        for k,v in base.items():
            if k.upper() == 'H2':
                mf = float(y)
            else:
                mf = (1-float(y))*v/non_h2_total
            rows.append({'y_h2_scenario':float(y), 'component':k, 'mole_fraction':mf})
    return pd.DataFrame(rows)
