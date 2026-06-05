import numpy as np
from hbng.io import load_baseline
from hbng.transient_solver import simulate_linear_pipe

def test_transient_no_nan_inf():
    cfg,_,_=load_baseline(); res=simulate_linear_pipe(0.2,cfg,scenario='sine',n_eval=120,z_model='ideal')
    assert np.all(np.isfinite(res['p_monitor']))
    assert np.all(np.isfinite(res['linear_storage_residual']))
