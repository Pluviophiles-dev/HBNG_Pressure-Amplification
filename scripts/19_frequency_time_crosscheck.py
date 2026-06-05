from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe
from hbng.method_of_lines_solver import transfer_function_amplitude, steady_amplitude_from_tail

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
frequency_hz=1.0/float(cfg.get('period_s',21600.0))
ygrid=[0.0,0.1,0.2,0.3]
rows=[]
plt.figure(figsize=(7,4))
for y in ygrid:
    duration=6/frequency_hz
    res=simulate_linear_pipe(y,cfg,scenario='sine',duration_s=duration,n_eval=2400,z_model='ideal')
    amp_time=steady_amplitude_from_tail(res['t'], res['p_monitor']-np.mean(res['p_monitor']), frequency_hz, tail_fraction=0.5)
    amp_freq=transfer_function_amplitude(y,cfg,frequency_hz,z_model='ideal')
    rel=abs(amp_time/amp_freq-1.0) if amp_freq>0 else np.nan
    rows.append({'y_h2':y,'frequency_hz':frequency_hz,'time_domain_amp_pa':amp_time,'frequency_response_amp_pa':amp_freq,'relative_error':rel,'pass_5pct':bool(rel<0.05),'pass_10pct':bool(rel<0.10)})
    plt.plot(res['t']/3600,(res['p_monitor']-np.mean(res['p_monitor']))/1e3,label=f'y={y:.1f}')
plt.xlabel('time (h)'); plt.ylabel('pressure perturbation (kPa)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig35_frequency_time_crosscheck.png',dpi=180,bbox_inches='tight'); plt.close()
pd.DataFrame(rows).to_csv(outdir/'frequency_time_crosscheck.csv',index=False)
print('wrote frequency_time_crosscheck.csv')
