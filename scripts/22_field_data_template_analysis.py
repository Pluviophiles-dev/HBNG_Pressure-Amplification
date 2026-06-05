from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.field_data import load_pressure_timeseries, clean_pressure_signal, resample_to_uniform_dt, compute_fft_psd, dominant_frequency, compute_rainflow_cycles_from_pressure, damage_equivalent_pressure_range, build_virtual_h2_blend_scenarios

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
# Extend the tiny template into a synthetic field-like day for interface testing.
t=np.arange(0,24*3600,60)
pressure_mpa=8.0 + 0.025*np.sin(2*np.pi*t/(24*3600)) + 0.012*np.sin(2*np.pi*t/(6*3600)+0.4) + 0.002*np.sin(2*np.pi*t/1800)
df=pd.DataFrame({'timestamp':pd.Timestamp('2026-01-01')+pd.to_timedelta(t,unit='s'),'pressure_MPa':pressure_mpa,'temperature_C':20.0,'flow_rate_Nm3h':100000*(1+0.05*np.sin(2*np.pi*t/(24*3600))),'station_state':'synthetic_template'})
tmp=outdir/'synthetic_field_like_pressure.csv'; df.to_csv(tmp,index=False)
loaded=load_pressure_timeseries(tmp); clean=clean_pressure_signal(loaded); uni=resample_to_uniform_dt(clean,60)
t_s=(uni.timestamp-uni.timestamp.iloc[0]).dt.total_seconds().to_numpy(); p_pa=uni.pressure_MPa.to_numpy()*1e6
psd=compute_fft_psd(t_s,p_pa); psd.to_csv(outdir/'field_data_template_psd.csv',index=False)
cycles=compute_rainflow_cycles_from_pressure(p_pa,cfg['diameter_m'],cfg['wall_thickness_m'])
comp=pd.read_csv(ROOT/'data'/'gas_composition_template.csv')
virtual=build_virtual_h2_blend_scenarios(comp,[0.0,0.1,0.2,0.3]); virtual.to_csv(outdir/'field_data_virtual_h2_compositions.csv',index=False)
summary=pd.DataFrame([{'source':'synthetic_field_like_template','n_samples':len(uni),'dt_s':60,'peak_to_peak_pressure_pa':float(np.max(p_pa)-np.min(p_pa)),'rms_pressure_pa':float(np.sqrt(np.mean((p_pa-np.mean(p_pa))**2))),'dominant_pressure_frequency_hz':dominant_frequency(t_s,p_pa),'rainflow_cycle_rows':len(cycles),'damage_equivalent_pressure_range_pa_b5':damage_equivalent_pressure_range(p_pa,b=5.0),'notes':'Template only; not real station data.'}])
summary.to_csv(outdir/'field_data_template_summary.csv',index=False)
plt.figure(figsize=(7,3.5)); plt.plot(uni.timestamp,uni.pressure_MPa); plt.ylabel('pressure (MPa)'); plt.xlabel('time'); plt.xticks(rotation=20); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig40_field_data_template_pressure.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(figsize=(7,3.5)); mask=psd.frequency_hz>0; plt.loglog(psd.frequency_hz[mask],psd.psd_pa2[mask]); plt.xlabel('frequency (Hz)'); plt.ylabel('PSD (Pa^2)'); plt.grid(True,which='both',alpha=.3); plt.savefig(figdir/'fig41_field_data_template_pressure_psd.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote field_data_template_summary.csv')
