import numpy as np
from hbng.io import load_baseline
from hbng.frequency_response import amplification_map


def test_frequency_response_Ap_definition_consistency():
    cfg, _, _ = load_baseline()
    ygrid = np.array([0.0, 0.05, 0.2, 0.3])
    omega = 2*np.pi*np.logspace(-5, -2, 40)
    Ap = amplification_map(ygrid, omega, cfg, z_model='ideal')
    assert np.allclose(Ap[0, :], 1.0)
    assert np.all(np.isfinite(Ap))
    assert np.all(Ap > 0)
