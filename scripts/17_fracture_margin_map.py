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
from hbng.paris_damage import fracture_margin

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); Y=mat['steel']['geometry_factor_Y']
ygrid=np.linspace(0,0.30,16); depths=np.array([0.0005,0.001,0.002,0.004,0.006,0.008]); KICs=[50.0,80.0,120.0]
rows=[]
for y in ygrid:
    res=simulate_linear_pipe(y,cfg,scenario='valve_closure',z_model='ideal')
    stress=hoop_stress_from_pressure(res['p_monitor'],cfg['diameter_m'],cfg['wall_thickness_m'])
    for a in depths:
        for KIC in KICs:
            fm=fracture_margin(stress,a,K_IC_mpa_sqrt_m=KIC,Y=Y)
            rows.append({'y_h2':y,'crack_depth_m':a,'K_IC_mpa_sqrt_m':KIC,**fm,
                         'flag_margin_below_2':fm['safety_margin']<2.0,
                         'flag_margin_below_1':fm['safety_margin']<1.0})
df=pd.DataFrame(rows); df.to_csv(outdir/'fracture_margin_map.csv',index=False)
sub=df[np.isclose(df.K_IC_mpa_sqrt_m,80.0)].pivot_table(index='crack_depth_m',columns='y_h2',values='safety_margin')
plt.figure(); plt.imshow(sub.values,aspect='auto',origin='lower',extent=[ygrid.min(),ygrid.max(),depths.min()*1e3,depths.max()*1e3]); plt.colorbar(label='K_IC / max K'); plt.xlabel('H2 mole fraction'); plt.ylabel('crack depth (mm)'); plt.savefig(figdir/'fig31_fracture_margin_map.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote fracture_margin_map.csv')
