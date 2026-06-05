from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe, peak_to_peak_pressure, rms_pressure_perturbation
from hbng.rainflow_damage import hoop_stress_from_pressure, basquin_damage_from_stress
from hbng.frequency_response import amplification_map

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); rows=[]
time_rows=[]
for n in [300,600,1200,2400]:
    res=simulate_linear_pipe(0.2,cfg,scenario='multi_frequency',duration_s=86400,n_eval=n,z_model='ideal')
    peak=peak_to_peak_pressure(res); rms=rms_pressure_perturbation(res)
    stress=hoop_stress_from_pressure(res['p_monitor'],cfg['diameter_m'],cfg['wall_thickness_m'])
    dmg,_=basquin_damage_from_stress(stress,5)
    time_rows.append({'test_type':'time_n_eval','metric_class':'pressure_and_damage','n_eval':n,'frequency_grid_n':np.nan,'peak_to_peak_dp_pa':peak,'rms_dp_pa':rms,'basquin_damage_b5':dmg})
finest_peak=time_rows[-1]['peak_to_peak_dp_pa']; finest_rms=time_rows[-1]['rms_dp_pa']; finest_dmg=time_rows[-1]['basquin_damage_b5']
for r in time_rows:
    r['relative_change_to_finest_peak']=abs(r['peak_to_peak_dp_pa']/finest_peak-1)
    r['relative_change_to_finest_rms']=abs(r['rms_dp_pa']/finest_rms-1)
    r['relative_change_to_finest_damage']=abs(r['basquin_damage_b5']/(finest_dmg+1e-30)-1)
    r['pass_pressure_convergence']=bool((r['relative_change_to_finest_peak']<0.05) and (r['relative_change_to_finest_rms']<0.05))
    r['damage_metric_sampling_sensitivity_flag']=bool(r['relative_change_to_finest_damage']>=0.05)
    r['interpretation']='pressure-amplitude convergence' if r['pass_pressure_convergence'] else 'pressure-amplitude not converged at this sampling'
rows.extend(time_rows)
freq_rows=[]
for gn in [100,200,400,800]:
    y=np.linspace(0,0.30,21); freq=np.logspace(-5,-2,gn); Ap=amplification_map(y,2*np.pi*freq,cfg,z_model='ideal')
    freq_rows.append({'test_type':'frequency_grid','metric_class':'frequency_response','n_eval':np.nan,'frequency_grid_n':gn,'peak_to_peak_dp_pa':np.nan,'rms_dp_pa':np.nan,'basquin_damage_b5':np.nan,'max_Ap':np.max(Ap),'mean_Ap':np.mean(Ap)})
finest_max=freq_rows[-1]['max_Ap']
for r in freq_rows:
    r['relative_change_to_finest_peak']=abs(r['max_Ap']/finest_max-1)
    r['relative_change_to_finest_rms']=np.nan
    r['relative_change_to_finest_damage']=np.nan
    r['pass_pressure_convergence']=bool(r['relative_change_to_finest_peak']<0.05)
    r['damage_metric_sampling_sensitivity_flag']=False
    r['interpretation']='frequency-grid Ap convergence'
rows.extend(freq_rows)
df=pd.DataFrame(rows); df.to_csv(outdir/'convergence_summary.csv',index=False)
sub=df[df.test_type=='time_n_eval']
plt.figure(); plt.plot(sub.n_eval,sub.peak_to_peak_dp_pa/1e3,marker='o',label='peak-to-peak'); plt.plot(sub.n_eval,sub.rms_dp_pa/1e3,marker='s',label='RMS'); plt.xlabel('n_eval'); plt.ylabel('pressure metric (kPa)'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig22_convergence_peak_dp.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.plot(sub.n_eval,sub.basquin_damage_b5/sub.basquin_damage_b5.iloc[-1],marker='o'); plt.xlabel('n_eval'); plt.ylabel('damage metric ratio to finest'); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig23_convergence_damage_ratio.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote convergence_summary.csv')
