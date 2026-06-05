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

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); y=np.linspace(0,0.30,61); models=['ideal','toy','table']; rows=[]
for model in models:
    rg=real_gas_state(y,cfg['pressure_pa'],cfg['temperature_k'],z_model=model,table_path=cfg.get('table_path'),z0=cfg.get('z0',0.92),z_y_slope=cfg.get('z_y_slope',0.18),z_p_slope_per_mpa=cfg.get('z_p_slope_per_mpa',0.006),p_ref_pa=cfg['pressure_pa'])
    rg0=real_gas_state(np.array([0.0]),cfg['pressure_pa'],cfg['temperature_k'],z_model=model,table_path=cfg.get('table_path'),z0=cfg.get('z0',0.92),z_y_slope=cfg.get('z_y_slope',0.18),z_p_slope_per_mpa=cfg.get('z_p_slope_per_mpa',0.006),p_ref_pa=cfg['pressure_pa'])
    for yi,Z,dZ,c in zip(y,rg.Z,rg.dZdp,rg.c_T):
        Ap=(c**2/rg0.c_T[0]**2)*(lhv_mass(0.0)/lhv_mass(yi))
        rows.append({'z_model':model,'y_h2':yi,'Z':Z,'dZdp':dZ,'c_T_m_s':c,'Ap_thermal':Ap})
df=pd.DataFrame(rows); df.to_csv(outdir/'real_gas_model_comparison.csv',index=False)
plt.figure()
for model in models:
    sub=df[df.z_model==model]; plt.plot(sub.y_h2,sub.c_T_m_s,label=model)
plt.xlabel('H2 mole fraction'); plt.ylabel('c_T (m/s)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig17_cT_ideal_vs_toy_vs_table.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure()
for model in models:
    sub=df[df.z_model==model]; plt.plot(sub.y_h2,sub.Ap_thermal,label=model)
plt.xlabel('H2 mole fraction'); plt.ylabel('A_p thermal scale'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig18_Ap_ideal_vs_toy_vs_table.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote real_gas_model_comparison.csv')
