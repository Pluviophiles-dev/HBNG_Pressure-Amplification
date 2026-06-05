from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.frequency_response import pressure_gain, amplification_map

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
y=np.linspace(0,0.30,31); freq=np.logspace(-5,-2,180); omega=2*np.pi*freq
Ap=amplification_map(y,omega,cfg,z_model='ideal')
gains=pressure_gain(np.array([0.0,0.1,0.2,0.3]),omega,cfg,z_model='ideal')
rows=[]
for i,yi in enumerate(y):
    for j,f in enumerate(freq): rows.append({'y_h2':yi,'frequency_hz':f,'omega_rad_s':omega[j],'Ap':Ap[i,j]})
pd.DataFrame(rows).to_csv(outdir/'frequency_response_Ap.csv',index=False)
plt.figure(); plt.imshow(Ap,aspect='auto',origin='lower',extent=[freq.min(),freq.max(),y.min(),y.max()]); plt.xscale('log'); plt.colorbar(label='A_p'); plt.xlabel('frequency (Hz)'); plt.ylabel('H2 mole fraction'); plt.savefig(figdir/'fig06_frequency_Ap_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure()
for idx,yi in enumerate([0,0.1,0.2,0.3]): plt.loglog(freq,gains[idx],label=f'y={yi:.1f}')
plt.xlabel('frequency (Hz)'); plt.ylabel('|p_hat/E_hat|'); plt.legend(); plt.grid(True,which='both',alpha=.3); plt.savefig(figdir/'fig07_frequency_gain_curves.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote frequency_response_Ap.csv')
