from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.frequency_response import amplification_map
from hbng.transient_solver import simulate_linear_pipe, peak_to_peak_pressure

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); y=np.linspace(0,0.30,31); freq=np.logspace(-5,-2,150); omega=2*np.pi*freq
Ap_s=amplification_map(y,omega,cfg,z_model='ideal',friction_model='steady')
Ap_u=amplification_map(y,omega,cfg,z_model='ideal',friction_model='brunone_screening')
rows=[]
for i,yi in enumerate(y):
  for j,f in enumerate(freq): rows.append({'y_h2':yi,'frequency_hz':f,'Ap_steady':Ap_s[i,j],'Ap_brunone_screening':Ap_u[i,j],'difference':Ap_u[i,j]-Ap_s[i,j]})
# peak compare
for model in ['steady','brunone_screening']:
  for yi in [0,0.1,0.2,0.3]:
    res=simulate_linear_pipe(yi,cfg,scenario='valve_closure',friction_model=model,z_model='ideal')
    rows.append({'y_h2':yi,'frequency_hz':np.nan,'friction_model':model,'peak_dp_pa':peak_to_peak_pressure(res)})
df=pd.DataFrame(rows); df.to_csv(outdir/'unsteady_friction_sensitivity.csv',index=False)
plt.figure(); plt.imshow(Ap_u-Ap_s,aspect='auto',origin='lower',extent=[freq.min(),freq.max(),y.min(),y.max()]); plt.xscale('log'); plt.colorbar(label='A_p brunone-screening - steady'); plt.xlabel('frequency (Hz)'); plt.ylabel('H2 mole fraction'); plt.savefig(figdir/'fig24_steady_vs_unsteady_friction_Ap.png',dpi=180,bbox_inches='tight'); plt.close()
sub=df[df.frequency_hz.isna()]
plt.figure()
for model in ['steady','brunone_screening']:
    s=sub[sub.friction_model==model]; plt.plot(s.y_h2,s.peak_dp_pa/1e3,marker='o',label=model)
plt.xlabel('H2 mole fraction'); plt.ylabel('valve closure peak-to-peak Δp (kPa)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig25_unsteady_friction_peak_dp.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote unsteady_friction_sensitivity.csv')
