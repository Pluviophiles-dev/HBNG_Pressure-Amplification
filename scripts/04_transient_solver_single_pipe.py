from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
for scenario in ['sine','ramp_down','valve_closure']:
    rows=[]
    plt.figure()
    for y in [0.0,0.1,0.2,0.3]:
        res=simulate_linear_pipe(y,cfg,scenario=scenario,z_model='ideal')
        t=res['t']/3600; dp=res['p_monitor']-np.mean(res['p_monitor'])
        plt.plot(t,dp/1e3,label=f'y={y:.1f}')
        for ti,pi,e,md,mb in zip(res['t'],res['p_monitor'],res['energy_load_w'],res['outlet_mass_flux'],res['linear_storage_residual']):
            rows.append({'scenario':scenario,'y_h2':y,'time_s':ti,'monitor_pressure_pa':pi,'pressure_perturbation_pa':pi-cfg['pressure_pa'],'energy_load_w':e,'outlet_mass_flux':md,'linear_storage_residual':mb})
    pd.DataFrame(rows).to_csv(outdir/f'transient_{scenario}.csv',index=False)
    plt.xlabel('time (h)'); plt.ylabel('monitor Δp (kPa)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/f'fig08_transient_{scenario}.png',dpi=180,bbox_inches='tight'); plt.close()
# mass balance diagnostic for sine y=.2
res=simulate_linear_pipe(0.2,cfg,scenario='sine',z_model='ideal')
plt.figure(); plt.plot(res['t']/3600,res['linear_storage_residual']); plt.xlabel('time (h)'); plt.ylabel('linear-screening storage-consistency residual (kg/m2-equiv)'); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig21_linear_storage_residual.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote transient csvs and storage-consistency diagnostic')
