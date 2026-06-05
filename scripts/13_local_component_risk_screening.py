from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.local_components import local_risk_multiplier
from hbng.frequency_response import amplification_map

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
freq=np.logspace(-5,-2,180); omega=2*np.pi*freq; ygrid=np.linspace(0,0.30,31)
Ap_map=amplification_map(ygrid,omega,cfg,z_model='ideal')
Ap_band_max=Ap_map.max(axis=1); Ap_band_p95=np.percentile(Ap_map,95,axis=1)
Kts=[1.0,1.5,2.0,3.0]; thins=[0.0,0.1,0.2,0.3]
rows=[]
for i,yi in enumerate(ygrid):
  for Kt in Kts:
    for th in thins:
      risk=local_risk_multiplier(Ap=Ap_band_p95[i],m=3.0,Kt=Kt,thinning_fraction=th,erosion_factor=1.0,alpha=1.0)
      rows.append({'Kt':Kt,'wall_thinning_fraction':th,'y_h2':yi,'Ap_frequency_p95':Ap_band_p95[i],'Ap_frequency_max':Ap_band_max[i],'Ap_source':'frequency_response_p95','local_risk_multiplier_m3':risk})
df=pd.DataFrame(rows); df.to_csv(outdir/'local_component_risk.csv',index=False)
sub=df[np.isclose(df.y_h2,0.3)].pivot(index='wall_thinning_fraction',columns='Kt',values='local_risk_multiplier_m3')
plt.figure(); plt.imshow(sub.values,aspect='auto',origin='lower',extent=[min(Kts),max(Kts),min(thins),max(thins)]); plt.colorbar(label='local risk multiplier (m=3)'); plt.xlabel('Kt'); plt.ylabel('wall thinning fraction'); plt.savefig(figdir/'fig30_local_component_risk_multiplier.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote local_component_risk.csv')
