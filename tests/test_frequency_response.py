import numpy as np
from hbng.io import load_baseline
from hbng.frequency_response import amplification_map

def test_Ap_y0_is_one():
    cfg,_,_=load_baseline(); y=np.array([0.0,0.1]); omega=2*np.pi*np.logspace(-5,-3,10)
    Ap=amplification_map(y,omega,cfg,z_model='ideal')
    assert np.allclose(Ap[0],1.0)
