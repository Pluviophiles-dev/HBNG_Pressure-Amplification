import numpy as np
from hbng.fsi import effective_wave_speed_fsi

def test_fsi_not_faster_than_fluid():
    c=np.array([400.0,500.0]); rho=np.array([50.0,40.0])
    cf=effective_wave_speed_fsi(c,rho,0.8,0.012,207e9)
    assert np.all(cf <= c)
    assert np.all(cf > 0)
