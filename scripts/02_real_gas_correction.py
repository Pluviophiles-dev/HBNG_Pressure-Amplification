from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.real_gas import real_gas_state
from hbng.properties import lhv_mass

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
y=np.linspace(0,0.30,61); pressures=np.array([4e6,8e6,12e6,15e6])
rows=[]
for p in pressures:
    for yi in y:
        rg=real_gas_state(np.array([yi]),p,cfg['temperature_k'],z_model='toy',z0=cfg.get('z0',0.92),z_y_slope=cfg.get('z_y_slope',0.18),z_p_slope_per_mpa=cfg.get('z_p_slope_per_mpa',0.006),p_ref_pa=cfg['pressure_pa'])
        Ap=(rg.c_T[0]**2/real_gas_state(np.array([0.0]),p,cfg['temperature_k'],z_model='toy',z0=cfg.get('z0',0.92),z_y_slope=cfg.get('z_y_slope',0.18),z_p_slope_per_mpa=cfg.get('z_p_slope_per_mpa',0.006),p_ref_pa=cfg['pressure_pa']).c_T[0]**2)*(lhv_mass(0.0)/lhv_mass(yi))
        rows.append({'pressure_pa':p,'y_h2':yi,'Z':rg.Z[0],'dZdp':rg.dZdp[0],'c_T_m_s':rg.c_T[0],'Ap_thermal':Ap})
df=pd.DataFrame(rows); df.to_csv(outdir/'real_gas_sensitivity.csv',index=False)
plt.figure()
for p in pressures:
    sub=df[df.pressure_pa==p]
    plt.plot(sub.y_h2,sub.c_T_m_s,label=f'{p/1e6:.0f} MPa')
plt.xlabel('H2 mole fraction'); plt.ylabel('toy real-gas c_T (m/s)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig02_cT_real_gas.png',dpi=180,bbox_inches='tight'); plt.close()
# heatmap
pivot=df.pivot(index='pressure_pa',columns='y_h2',values='Ap_thermal')
plt.figure(); plt.imshow(pivot.values,aspect='auto',origin='lower',extent=[y.min(),y.max(),pressures.min()/1e6,pressures.max()/1e6]); plt.colorbar(label='A_p thermal'); plt.xlabel('H2 mole fraction'); plt.ylabel('pressure (MPa)'); plt.savefig(figdir/'fig04_real_gas_Ap_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure()
for p in pressures:
    sub=df[df.pressure_pa==p]
    plt.plot(sub.y_h2,sub.Ap_thermal,label=f'{p/1e6:.0f} MPa')
plt.xlabel('H2 mole fraction'); plt.ylabel('A_p thermal'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig05_real_gas_Ap_curves.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote real_gas_sensitivity.csv')
