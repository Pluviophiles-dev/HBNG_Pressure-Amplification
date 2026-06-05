from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.fugacity import abel_noble_phi_h2, h2_fugacity_screening
from hbng.rainflow_damage import hydrogen_penalty

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); hp=dict(mat['hydrogen_penalty']); hp.pop('model', None)
pressures=np.linspace(4e6,15e6,80); y=np.linspace(0,0.30,61); rows=[]
for p in pressures:
  phi=abel_noble_phi_h2(p,cfg['temperature_k'])
  for yi in y:
    pi_p=yi*p; pi_f=h2_fugacity_screening(yi,p,cfg['temperature_k'],True)
    rows.append({'pressure_pa':p,'y_h2':yi,'phi_h2':phi,'Pi_partial_pa':pi_p,'Pi_fugacity_pa':pi_f,'alpha_partial':float(hydrogen_penalty(pi_p,model='power',**hp)),'alpha_fugacity':float(hydrogen_penalty(pi_f,model='power',**hp))})
df=pd.DataFrame(rows); df.to_csv(outdir/'fugacity_alpha_shift.csv',index=False)
plt.figure(); plt.plot(pressures/1e6,abel_noble_phi_h2(pressures,cfg['temperature_k'])); plt.xlabel('pressure (MPa)'); plt.ylabel('screening phi_H2'); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig15_phi_h2.png',dpi=180,bbox_inches='tight'); plt.close()
sub=df[np.isclose(df.y_h2,0.2)]
plt.figure(); plt.plot(sub.pressure_pa/1e6,sub.alpha_partial,label='partial pressure'); plt.plot(sub.pressure_pa/1e6,sub.alpha_fugacity,label='fugacity screening'); plt.xlabel('pressure (MPa)'); plt.ylabel('alpha_HE at y=0.2'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig16_fugacity_alpha_shift.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote fugacity_alpha_shift.csv')
