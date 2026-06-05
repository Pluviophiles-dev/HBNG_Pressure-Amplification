from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.method_of_lines_solver import solve_linear_mol_sine, steady_amplitude_from_tail, transfer_function_amplitude

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
# Use a mid-band validation frequency to keep the independent MOL integration lightweight.
freq=3.0e-4
ygrid=[0.0,0.15,0.30]
rows=[]
plt.figure(figsize=(7,4))
for y in ygrid:
    res=solve_linear_mol_sine(y,cfg,freq,duration_s=4/freq,nx=21,n_eval=700,z_model='ideal')
    amp_mol=steady_amplitude_from_tail(res['t'], res['p_monitor_pert'], freq, tail_fraction=0.5)
    amp_fft=transfer_function_amplitude(y,cfg,freq,z_model='ideal')
    rel=abs(amp_mol/amp_fft-1) if amp_fft>0 else np.nan
    rows.append({'y_h2':y,'frequency_hz':freq,'mol_amp_pa':amp_mol,'fft_amp_pa':amp_fft,'relative_error':rel,'pass_10pct':bool(rel<0.10),'note':'linear MOL validation at mid-band frequency; independent screening cross-check'})
    plt.plot(res['t']/3600,res['p_monitor_pert']/1e3,label=f'MOL y={y:.2f}')
plt.xlabel('time (h)'); plt.ylabel('MOL pressure perturbation (kPa)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig36_mol_vs_fft_validation.png',dpi=180,bbox_inches='tight'); plt.close()
pd.DataFrame(rows).to_csv(outdir/'mol_vs_fft_validation.csv',index=False)
print('wrote mol_vs_fft_validation.csv')
