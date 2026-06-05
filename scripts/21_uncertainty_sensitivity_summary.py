from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.frequency_response import amplification_map
from hbng.rainflow_damage import hydrogen_penalty

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline()
# Compact, auditable envelope scan: enough for screening without making run_all slow.
y=np.linspace(0,0.30,16); freq=np.logspace(-5,-2,80); omega=2*np.pi*freq
rows=[]
for f_mult in [0.75,1.0,1.25]:
  for z_model in ['ideal','toy','table']:
    for use_fsi in [False, True]:
      c=dict(cfg); c['darcy_f']=cfg['darcy_f']*f_mult
      Ap=amplification_map(y,omega,c,z_model=z_model,use_fsi=use_fsi)
      Ap95=np.percentile(Ap,95,axis=1)
      alpha=hydrogen_penalty(y*cfg['pressure_pa'], model='power', k_power=0.15, p_ref_pa=1e6, exponent_n=0.5)
      for b in [3,5,8]:
        Rf=alpha*Ap95**b
        for yi,api,rfi in zip(y,Ap95,Rf):
          rows.append({'y_h2':yi,'b':b,'friction_multiplier':f_mult,'z_model':z_model,'use_fsi':use_fsi,'Ap_p95':api,'Rf_basquin':rfi})
df=pd.DataFrame(rows); df.to_csv(outdir/'uncertainty_summary.csv',index=False)
summ=df.groupby('y_h2')['Rf_basquin'].quantile([0.05,0.5,0.95]).unstack()
plt.figure(figsize=(7,4)); plt.fill_between(summ.index, summ[0.05], summ[0.95], alpha=.25, label='5-95% envelope'); plt.plot(summ.index,summ[0.5],label='median'); plt.xlabel('H2 mole fraction'); plt.ylabel('screening Basquin Rf'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig37_Rf_uncertainty_band.png',dpi=180,bbox_inches='tight'); plt.close()
sub=df[np.isclose(df.y_h2,0.30)]; base_range=sub.Rf_basquin.max()-sub.Rf_basquin.min(); tor=[]
for par in ['b','friction_multiplier','z_model','use_fsi']:
    vals=[g.Rf_basquin.median() for _,g in sub.groupby(par)]
    tor.append({'parameter':par,'median_range_at_y03':max(vals)-min(vals),'fraction_of_total_range':(max(vals)-min(vals))/(base_range+1e-30)})
tor=pd.DataFrame(tor).sort_values('median_range_at_y03')
plt.figure(figsize=(6,3.5)); plt.barh(tor.parameter, tor.median_range_at_y03); plt.xlabel('median Rf range at yH2=0.30'); plt.grid(True,axis='x',alpha=.3); plt.savefig(figdir/'fig38_sensitivity_tornado.png',dpi=180,bbox_inches='tight'); plt.close()
pivot=df.groupby(['b','y_h2'])['Rf_basquin'].median().reset_index().pivot(index='b',columns='y_h2',values='Rf_basquin')
plt.figure(figsize=(7,3.8)); im=plt.imshow(pivot.values,aspect='auto',origin='lower',extent=[y.min(),y.max(),pivot.index.min(),pivot.index.max()]); plt.colorbar(im,label='median Rf'); plt.xlabel('H2 mole fraction'); plt.ylabel('Basquin b'); plt.savefig(figdir/'fig39_parameter_envelope_heatmap.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote uncertainty_summary.csv')
