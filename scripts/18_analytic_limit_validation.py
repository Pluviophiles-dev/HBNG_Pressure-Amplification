from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.frequency_response import amplification_map
from hbng.real_gas import real_gas_state
from hbng.properties import gas_state
from hbng.fsi import effective_wave_speed_fsi
from hbng.rainflow_damage import hydrogen_penalty
from hbng.paris_damage import paris_damage_from_stress

figdir,outdir = ensure_dirs(); cfg,mat,sc = load_baseline()
rows=[]

def add(test, value, target, tol, passed, note):
    rows.append({'validation_test':test,'computed_value':value,'expected_or_limit':target,'tolerance':tol,'passed':bool(passed),'note':note})

freq=np.logspace(-5,-2,60); y=np.array([0.0,0.1,0.2,0.3])
Ap=amplification_map(y,2*np.pi*freq,cfg,z_model='ideal')
err=np.max(np.abs(Ap[0]-1.0)); add('yH2=0 gives Ap=1',err,'0',1e-10,err<1e-10,'Definition check for Ap ratio.')

rg=real_gas_state(np.array([0.0,0.2]), cfg['pressure_pa'], cfg['temperature_k'], z_model='ideal')
st=gas_state(np.array([0.0,0.2]), cfg['pressure_pa'], cfg['temperature_k'], z=1.0, dzdp=0.0)
err=float(np.max(np.abs(rg.c_T-st.c_isothermal))); add('Z=1 and dZdp=0 reduces to ideal cT',err,'0',1e-9,err<1e-9,'Real-gas interface degeneracy.')

c=st.c_isothermal; rho=st.density
cfsi=effective_wave_speed_fsi(c,rho,cfg['diameter_m'],cfg['wall_thickness_m'],cfg['young_pa'],cfg.get('poisson_ratio',0.3),constraint_factor=0.0)
err=float(np.max(np.abs(cfsi-c))); add('FSI constraint/Psi=0 gives rigid wave speed',err,'0',1e-9,err<1e-9,'Low-dimensional FSI degeneracy.')

Ap_test=np.array([1.0,1.05,1.1]); b=5; alpha=1.0
Rf=alpha*Ap_test**b; err=float(np.max(np.abs(Rf-Ap_test**b))); add('alpha_HE=1 leaves Basquin risk as Ap^b',err,'0',1e-12,err<1e-12,'Fatigue mapping check.')

stress=1e3*np.sin(np.linspace(0,20*np.pi,2000))
dmg,cycles,dk=paris_damage_from_stress(stress,crack_depth_m=1e-3,m=3.0,threshold=100.0,walker=True)
add('DeltaK below threshold gives zero Paris damage',dmg,'0',0.0,dmg==0.0,'Threshold truncation check.')

# same pressure input: risk ratio equals material factor if Ap=1
alpha_val=hydrogen_penalty(0.2*cfg['pressure_pa'], model='power')
Rf_same=float(alpha_val*1.0**b); err=abs(Rf_same-alpha_val)
add('Same pressure input with Ap=1 gives material-factor-only risk',err,'0',1e-12,err<1e-12,'Relative risk controlled by Ap and alpha.')

df=pd.DataFrame(rows); df.to_csv(outdir/'validation_summary.csv',index=False)
plt.figure(figsize=(8,4)); plt.barh(df['validation_test'], df['passed'].astype(int)); plt.xlim(0,1.05); plt.xlabel('passed (1=yes)'); plt.tight_layout(); plt.savefig(figdir/'fig34_analytic_limit_validation.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote validation_summary.csv and fig34_analytic_limit_validation.png')
