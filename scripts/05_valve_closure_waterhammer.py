from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe
from hbng.properties import gas_state, lhv_mass

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
ygrid=np.linspace(0,0.30,13); closure_times=np.array([20,40,80,120,240,480,900,1800],dtype=float); shapes=['linear','cosine','sigmoid','exponential']
rows=[]
for shape in shapes:
  for y in ygrid:
    for tc in closure_times:
      c2=dict(cfg); c2['closure_time_s']=float(tc); c2['duration_s']=max(cfg['duration_s'],tc*20)
      res=simulate_linear_pipe(y,c2,scenario='valve_closure',closure_shape=shape,z_model='ideal')
      peak=np.max(np.abs(res['p_monitor']-cfg['pressure_pa']))
      st=gas_state(np.array([y]),cfg['pressure_pa'],cfg['temperature_k'])
      A=np.pi*cfg['diameter_m']**2/4; delta_mdot=cfg['energy_flow_w']*cfg['perturbation_fraction']/lhv_mass(y); delta_u=float(delta_mdot/(st.density[0]*A))
      dp_j=float(st.density[0]*st.c_isothermal[0]*delta_u)
      theta=tc/(cfg['length_m']/res['c'])
      rows.append({'shape':shape,'y_h2':y,'closure_time_s':tc,'Theta_c':theta,'peak_dp_simulated_pa':peak,'peak_dp_joukowsky_scale_pa':dp_j,'ratio_sim_to_joukowsky':peak/(dp_j+1e-12)})
df=pd.DataFrame(rows); df.to_csv(outdir/'valve_closure_peaks.csv',index=False)
# heatmap sigmoid
sub=df[df['shape']=='sigmoid']; piv=sub.pivot(index='y_h2',columns='closure_time_s',values='peak_dp_simulated_pa')
plt.figure(); plt.imshow(piv.values/1e3,aspect='auto',origin='lower',extent=[closure_times.min(),closure_times.max(),ygrid.min(),ygrid.max()]); plt.colorbar(label='peak |Δp| (kPa)'); plt.xlabel('closure time (s)'); plt.ylabel('H2 mole fraction'); plt.savefig(figdir/'fig09_valve_closure_peak_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure()
for y in [0,0.1,0.2,0.3]:
    s=sub[np.isclose(sub.y_h2,y)]
    plt.loglog(s.Theta_c,s.peak_dp_simulated_pa/1e3,label=f'y={y:.1f}')
plt.xlabel('Theta_c'); plt.ylabel('peak |Δp| (kPa)'); plt.legend(); plt.grid(True,which='both',alpha=.3); plt.savefig(figdir/'fig10_valve_closure_theta.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.imshow(piv.values/1e3,aspect='auto',origin='lower',extent=[sub.Theta_c.min(),sub.Theta_c.max(),ygrid.min(),ygrid.max()]); plt.colorbar(label='max |Δp| (kPa)'); plt.xlabel('Theta_c range'); plt.ylabel('H2 mole fraction'); plt.savefig(figdir/'fig26_closure_time_ratio_regime_map.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote valve_closure_peaks.csv')
