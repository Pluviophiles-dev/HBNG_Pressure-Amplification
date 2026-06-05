from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe
from hbng.rainflow_damage import hoop_stress_from_pressure
from hbng.paris_damage import paris_damage_from_stress, fracture_margin

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); stp=mat['steel']
ygrid=np.linspace(0,0.30,13); depths=stp['crack_depth_m_values']; mvals=stp['paris_m_values']; ths=stp['delta_k_threshold_mpa_sqrt_m_values']
stress_by_y={}
for y in ygrid:
    res=simulate_linear_pipe(y,cfg,scenario='multi_frequency',duration_s=86400,n_eval=600,z_model='ideal')
    stress_by_y[float(y)]=hoop_stress_from_pressure(res['p_monitor'],cfg['diameter_m'],cfg['wall_thickness_m'])
base_stress=stress_by_y[0.0]
rows=[]
for a in depths:
  for m in mvals:
    for th in ths:
      D0,_,_=paris_damage_from_stress(base_stress,a,Y=stp['geometry_factor_Y'],m=m,threshold=th,walker=False,walker_lambda=stp['walker_lambda'])
      for walker in [False,True]:
        for y,stress in stress_by_y.items():
          D,_,_=paris_damage_from_stress(stress,a,Y=stp['geometry_factor_Y'],m=m,threshold=th,walker=walker,walker_lambda=stp['walker_lambda'])
          fm=fracture_margin(stress,a,K_IC_mpa_sqrt_m=stp['K_IC_mpa_sqrt_m'],Y=stp['geometry_factor_Y'])
          rows.append({'y_h2':y,'crack_depth_m':a,'paris_m':m,'deltaK_threshold_mpa_sqrt_m':th,'walker':walker,'relative_damage':D/(D0+1e-30),'raw_damage':D,**fm})
df=pd.DataFrame(rows); df.to_csv(outdir/'paris_relative_damage.csv',index=False)
sub=df[(np.isclose(df.crack_depth_m,0.001))&(np.isclose(df.paris_m,3.0))&(df.walker==False)]
plt.figure()
for th in ths:
    s=sub[np.isclose(sub.deltaK_threshold_mpa_sqrt_m,th)]
    plt.plot(s.y_h2,s.relative_damage,label=f'th={th}')
plt.xlabel('H2 mole fraction'); plt.ylabel('Paris relative damage'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig14_paris_damage_curves.png',dpi=180,bbox_inches='tight'); plt.close()
s2=df[(np.isclose(df.y_h2,0.3))&(np.isclose(df.deltaK_threshold_mpa_sqrt_m,4.0))&(df.walker==False)]
piv=s2.pivot_table(index='crack_depth_m',columns='paris_m',values='relative_damage')
plt.figure(); plt.imshow(piv.values,aspect='auto',origin='lower',extent=[min(mvals),max(mvals),min(depths)*1e3,max(depths)*1e3]); plt.colorbar(label='relative damage'); plt.xlabel('Paris m'); plt.ylabel('crack depth (mm)'); plt.savefig(figdir/'fig13_paris_damage_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure()
for th in ths:
    s=sub[np.isclose(sub.deltaK_threshold_mpa_sqrt_m,th)]
    plt.plot(s.y_h2,s.raw_damage,label=f'th={th}')
plt.xlabel('H2 mole fraction'); plt.ylabel('thresholded Paris screening damage'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig28_paris_threshold_sensitivity.png',dpi=180,bbox_inches='tight'); plt.close()
s3=df[(np.isclose(df.paris_m,3.0))&(np.isclose(df.deltaK_threshold_mpa_sqrt_m,4.0))&(df.walker==False)]
piv=s3.pivot_table(index='crack_depth_m',columns='y_h2',values='relative_damage')
plt.figure(); plt.imshow(piv.values,aspect='auto',origin='lower',extent=[ygrid.min(),ygrid.max(),min(depths)*1e3,max(depths)*1e3]); plt.colorbar(label='relative damage'); plt.xlabel('H2 mole fraction'); plt.ylabel('crack depth (mm)'); plt.savefig(figdir/'fig29_paris_crack_depth_risk_surface.png',dpi=180,bbox_inches='tight'); plt.close()
df.to_csv(outdir/'paris_threshold_sensitivity.csv',index=False)
print('wrote Paris damage outputs')
