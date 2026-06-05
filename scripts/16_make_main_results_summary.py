from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from hbng.io import package_root, ensure_dirs

figdir,outdir=ensure_dirs(); root=package_root()
rows=[]
# Synthetic benchmark is the cleanest scenario-indexed source.
syn_path=outdir/'synthetic_benchmark_summary.csv'
if not syn_path.exists():
    syn_path=outdir/'synthetic_load_spectrum_benchmark.csv'
if syn_path.exists():
    syn=pd.read_csv(syn_path)
    paris=pd.read_csv(outdir/'paris_relative_damage.csv') if (outdir/'paris_relative_damage.csv').exists() else pd.DataFrame()
    basq=pd.read_csv(outdir/'basquin_relative_damage.csv') if (outdir/'basquin_relative_damage.csv').exists() else pd.DataFrame()
    for _,r in syn.iterrows():
        y=float(r['y_h2'])
        bsub=basq[np.isclose(basq.y_h2,y)] if not basq.empty else pd.DataFrame()
        psub=paris[np.isclose(paris.y_h2,y)] if not paris.empty else pd.DataFrame()
        rows.append({
            'case':r.get('case_id',r.get('case','')),
            'scenario':r['scenario'],
            'z_model':'ideal',
            'use_fsi':False,
            'friction_model':'steady',
            'y_h2':y,
            'peak_to_peak_dp_pa':r['peak_to_peak_dp_pa'],
            'rms_dp_pa':r['rms_dp_pa'],
            'Ap_time_domain':r.get('Ap_time_domain',np.nan),
            'Rf_basquin_min':bsub.relative_damage.min() if not bsub.empty else np.nan,
            'Rf_basquin_median':bsub.relative_damage.median() if not bsub.empty else r.get('Rf_basquin_median',np.nan),
            'Rf_basquin_max':bsub.relative_damage.max() if not bsub.empty else np.nan,
            'Rf_paris_min':psub.relative_damage.min() if not psub.empty else np.nan,
            'Rf_paris_median':psub.relative_damage.median() if not psub.empty else r.get('Rf_paris_median',np.nan),
            'Rf_paris_max':psub.relative_damage.max() if not psub.empty else np.nan,
            'max_K_mpa_sqrt_m':psub.max_K_mpa_sqrt_m.max() if (not psub.empty and 'max_K_mpa_sqrt_m' in psub.columns) else np.nan,
            'fracture_margin':psub.safety_margin.min() if (not psub.empty and 'safety_margin' in psub.columns) else np.nan,
            'notes':'screening-level synthetic benchmark; no field validation data'
        })
pd.DataFrame(rows).to_csv(outdir/'main_results_summary.csv',index=False)
print('wrote main_results_summary.csv')
