from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.properties import gas_state
from hbng.fsi import effective_wave_speed_fsi
from hbng.frequency_response import amplification_map

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); y=np.linspace(0,0.30,31); freq=np.logspace(-5,-2,140); omega=2*np.pi*freq
st=gas_state(y,cfg['pressure_pa'],cfg['temperature_k']); cfsi=effective_wave_speed_fsi(st.c_isothermal,st.density,cfg['diameter_m'],cfg['wall_thickness_m'],cfg.get('young_pa',207e9),cfg.get('poisson_ratio',0.3),cfg.get('constraint_factor',1.0))
Ap_rigid=amplification_map(y,omega,cfg,z_model='ideal',use_fsi=False); Ap_fsi=amplification_map(y,omega,cfg,z_model='ideal',use_fsi=True)
rows=[]
for i,yi in enumerate(y):
  for j,f in enumerate(freq): rows.append({'y_h2':yi,'frequency_hz':f,'Ap_rigid':Ap_rigid[i,j],'Ap_fsi':Ap_fsi[i,j],'Ap_shift_fsi_minus_rigid':Ap_fsi[i,j]-Ap_rigid[i,j],'c_fluid_m_s':st.c_isothermal[i],'c_fsi_m_s':cfsi[i],'c_fsi_over_c_fluid':cfsi[i]/st.c_isothermal[i]})
pd.DataFrame(rows).to_csv(outdir/'fsi_frequency_response.csv',index=False)
plt.figure(); plt.plot(y,cfsi/st.c_isothermal); plt.xlabel('H2 mole fraction'); plt.ylabel('c_FSI / c_fluid'); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig19_fsi_wave_speed_ratio.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.imshow(Ap_fsi-Ap_rigid,aspect='auto',origin='lower',extent=[freq.min(),freq.max(),y.min(),y.max()]); plt.xscale('log'); plt.colorbar(label='A_p(FSI)-A_p(rigid)'); plt.xlabel('frequency (Hz)'); plt.ylabel('H2 mole fraction'); plt.savefig(figdir/'fig20_fsi_Ap_shift_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote fsi_frequency_response.csv')
