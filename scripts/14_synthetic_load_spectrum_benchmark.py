from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe, peak_to_peak_pressure, rms_pressure_perturbation
from hbng.rainflow_damage import hoop_stress_from_pressure, basquin_damage_from_stress
from hbng.paris_damage import paris_damage_from_stress
from hbng.boundary_conditions import load_profile


def dominant_frequency(t, x):
    dt = float(t[1] - t[0])
    f = np.fft.rfftfreq(len(t), dt)
    P = np.abs(np.fft.rfft(np.asarray(x) - np.mean(x)))
    if len(P) <= 1 or np.all(P[1:] == 0):
        return 0.0
    return float(f[np.argmax(P[1:]) + 1])

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
case_defs=[
    ('Case A','sine','harmonic load','Single-frequency sinusoidal outlet energy demand.'),
    ('Case B','ramp_down','ramp-down demand','Smooth power-plant ramp-down load.'),
    ('Case C','valve_closure','valve closure','Smooth valve-closure screening load.'),
    ('Case D','daily_peak','daily double-peak city-gas load','Synthetic morning/evening city-gas demand peaks.'),
    ('Case E','multi_frequency','multi-frequency dispatch load','Superposition of several periodic dispatch components.'),
    ('Case F','stochastic_colored','colored stochastic load','Reproducible colored-noise perturbation for robustness screening.'),
]
yvals=[0.0,0.1,0.2,0.3]
rows=[]
fig,axes=plt.subplots(3,2,figsize=(9,7),sharex=False)
axes=axes.ravel()
for ax,(case_id,scenario,name,desc) in zip(axes,case_defs):
  for y in yvals:
    dur=86400 if scenario in ['daily_peak','multi_frequency','stochastic_colored'] else cfg['duration_s']
    res=simulate_linear_pipe(y,cfg,scenario=scenario,duration_s=dur,n_eval=900,z_model='ideal')
    stress=hoop_stress_from_pressure(res['p_monitor'],cfg['diameter_m'],cfg['wall_thickness_m'])
    Db,cyc=basquin_damage_from_stress(stress,5)
    Dp,_,_=paris_damage_from_stress(stress,0.001,Y=1.12,m=3,threshold=4,walker=True)
    load_f=dominant_frequency(res['t'],res['energy_load_w'])
    p_f=dominant_frequency(res['t'],res['p_monitor'])
    rows.append({'case_id':case_id,'scenario':scenario,'description':desc,'y_h2':y,
      'peak_to_peak_dp_pa':peak_to_peak_pressure(res),'rms_dp_pa':rms_pressure_perturbation(res),
      'dominant_load_frequency_hz':load_f,'dominant_pressure_frequency_hz':p_f,
      'rainflow_cycle_count':float(np.sum(cyc[:,2])) if cyc.size else 0.0,
      'rainflow_damage_b5':Db,'paris_damage':Dp,
      'Ap_time_domain':np.nan,'Rf_basquin_median':np.nan,'Rf_paris_median':np.nan})
    if y in [0.0,0.3]:
      ax.plot(res['t']/3600,(res['p_monitor']-np.mean(res['p_monitor']))/1e3,label=f'y={y:.1f}')
  ax.set_title(f'{case_id}: {name}',fontsize=9); ax.set_ylabel('Δp (kPa)'); ax.grid(True,alpha=.3)
  ax.legend(fontsize=7)
for ax in axes[-2:]: ax.set_xlabel('time (h)')
plt.tight_layout(); plt.savefig(figdir/'fig32_synthetic_case_pressure_grid.png',dpi=180,bbox_inches='tight'); plt.close()
df=pd.DataFrame(rows)
for case in df.case_id.unique():
    idx=df.case_id==case; base=df[idx & np.isclose(df.y_h2,0.0)].iloc[0]
    df.loc[idx,'Ap_time_domain']=df.loc[idx,'peak_to_peak_dp_pa']/base.peak_to_peak_dp_pa
    df.loc[idx,'Rf_basquin_median']=df.loc[idx,'rainflow_damage_b5']/(base.rainflow_damage_b5+1e-30)
    df.loc[idx,'Rf_paris_median']=df.loc[idx,'paris_damage']/(base.paris_damage+1e-30)
df.to_csv(outdir/'synthetic_benchmark_summary.csv',index=False)
df.to_csv(outdir/'synthetic_load_spectrum_benchmark.csv',index=False)
plt.figure()
for case in df.case_id.unique():
    sub=df[df.case_id==case]
    plt.plot(sub.y_h2,sub.Rf_basquin_median,marker='o',label=case)
plt.xlabel('H2 mole fraction'); plt.ylabel('relative Basquin damage, b=5'); plt.legend(fontsize=8); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig33_synthetic_case_risk_comparison.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote synthetic benchmark summary')
