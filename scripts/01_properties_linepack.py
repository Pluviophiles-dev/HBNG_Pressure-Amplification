from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.properties import gas_state, linepack_mass, linepack_compliance

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
y=np.linspace(0,0.30,61); D=cfg['diameter_m']; A=np.pi*D**2/4; L=cfg['length_m']
st=gas_state(y,cfg['pressure_pa'],cfg['temperature_k'])
M=linepack_mass(cfg['pressure_pa'],cfg['temperature_k'],y,A,L); C=linepack_compliance(cfg['temperature_k'],y,A,L)
df=pd.DataFrame({'y_h2':y,'molar_mass_kg_mol':st.molar_mass,'r_specific_J_kgK':st.r_specific,'density_kg_m3':st.density,'c_T_m_s':st.c_isothermal,'lhv_J_kg':st.lhv_mass,'linepack_mass_kg':M,'linepack_compliance_kg_Pa':C,'linepack_ratio_to_ng':M/M[0],'compliance_ratio_to_ng':C/C[0]})
df.to_csv(outdir/'properties_linepack.csv',index=False)
plt.figure(); plt.plot(y,st.density,label='density'); plt.xlabel('H2 mole fraction'); plt.ylabel('kg/m3'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig01_density.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.plot(y,st.c_isothermal,label='c_T'); plt.xlabel('H2 mole fraction'); plt.ylabel('m/s'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig02_cT_ideal.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.plot(y,C/C[0],label='linepack compliance ratio'); plt.plot(y,M/M[0],label='mass linepack ratio'); plt.xlabel('H2 mole fraction'); plt.ylabel('relative to NG'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig03_linepack_compliance.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote properties_linepack.csv')
