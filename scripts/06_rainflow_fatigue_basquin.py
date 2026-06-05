from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from hbng.io import load_baseline, ensure_dirs
from hbng.transient_solver import simulate_linear_pipe
from hbng.rainflow_damage import hoop_stress_from_pressure, basquin_damage_from_stress, hydrogen_penalty
from hbng.fugacity import h2_fugacity_screening

figdir,outdir=ensure_dirs(); cfg,mat,sc=load_baseline(); matp=mat['steel']; hp=dict(mat['hydrogen_penalty']); hp.pop('model', None)
ygrid=np.linspace(0,0.30,16); bvals=matp['basquin_b_values']; models=['linear','saturation','power']
stress_by_y={}
for y in ygrid:
    res=simulate_linear_pipe(y,cfg,scenario='multi_frequency',duration_s=86400,n_eval=600,z_model='ideal')
    stress_by_y[float(y)]=hoop_stress_from_pressure(res['p_monitor'],cfg['diameter_m'],cfg['wall_thickness_m'])
base_stress=stress_by_y[0.0]
rows=[]
for b in bvals:
    D0,_=basquin_damage_from_stress(base_stress,b)
    for model in models:
        for y,stress in stress_by_y.items():
            D,cycles=basquin_damage_from_stress(stress,b)
            pi=h2_fugacity_screening(y,cfg['pressure_pa'],cfg['temperature_k'],use_fugacity=False)
            alpha=float(hydrogen_penalty(pi,model=model,**hp))
            rows.append({'y_h2':y,'b':b,'alpha_model':model,'alpha_HE':alpha,'relative_damage':alpha*D/(D0+1e-30),'raw_damage':D})
df=pd.DataFrame(rows); df.to_csv(outdir/'basquin_relative_damage.csv',index=False)
D,cycles=basquin_damage_from_stress(stress_by_y[0.3],5)
pd.DataFrame(cycles,columns=['stress_range_pa','mean_stress_pa','count','s_max_pa','s_min_pa','R']).to_csv(outdir/'rainflow_cycles_y03.csv',index=False)
plt.figure()
for b in bvals:
    sub=df[(df.b==b)&(df.alpha_model=='power')]
    plt.plot(sub.y_h2,sub.relative_damage,label=f'b={b}')
plt.xlabel('H2 mole fraction'); plt.ylabel('Basquin relative damage'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig11_basquin_relative_damage.png',dpi=180,bbox_inches='tight'); plt.close()
plt.figure(); plt.hist(cycles[:,0]/1e6,bins=20,weights=cycles[:,2]); plt.xlabel('stress range (MPa)'); plt.ylabel('rainflow count'); plt.savefig(figdir/'fig12_rainflow_hist_y03.png',dpi=180,bbox_inches='tight'); plt.close()
band=df.groupby('y_h2')['relative_damage'].agg(['min','median','max']).reset_index()
band.to_csv(outdir/'basquin_uncertainty_summary.csv',index=False)
plt.figure(); plt.fill_between(band.y_h2,band['min'],band['max'],alpha=.25,label='parameter envelope'); plt.plot(band.y_h2,band['median'],label='median'); plt.xlabel('H2 mole fraction'); plt.ylabel('relative damage envelope'); plt.legend(); plt.grid(True,alpha=.3); plt.savefig(figdir/'fig27_basquin_uncertainty_band.png',dpi=180,bbox_inches='tight'); plt.close()
print('wrote basquin damage outputs')
