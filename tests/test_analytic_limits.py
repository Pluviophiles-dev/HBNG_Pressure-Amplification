import numpy as np
from hbng.io import load_baseline
from hbng.frequency_response import amplification_map
from hbng.real_gas import real_gas_state
from hbng.properties import gas_state
from hbng.fsi import effective_wave_speed_fsi
from hbng.paris_damage import paris_damage_from_stress


def test_basic_analytic_limits():
    cfg, mat, sc = load_baseline()
    freq = np.logspace(-5, -3, 20)
    Ap = amplification_map(np.array([0.0, 0.2]), 2*np.pi*freq, cfg, z_model='ideal')
    assert np.allclose(Ap[0], 1.0)
    rg = real_gas_state(np.array([0.0, 0.2]), cfg['pressure_pa'], cfg['temperature_k'], z_model='ideal')
    st = gas_state(np.array([0.0, 0.2]), cfg['pressure_pa'], cfg['temperature_k'], z=1.0, dzdp=0.0)
    assert np.allclose(rg.c_T, st.c_isothermal)
    cfsi = effective_wave_speed_fsi(st.c_isothermal, st.density, cfg['diameter_m'], cfg['wall_thickness_m'], cfg['young_pa'], constraint_factor=0.0)
    assert np.allclose(cfsi, st.c_isothermal)


def test_paris_threshold_limit():
    stress = 1e3*np.sin(np.linspace(0, 20*np.pi, 2000))
    damage, cycles, dk = paris_damage_from_stress(stress, crack_depth_m=1e-3, m=3.0, threshold=100.0, walker=True)
    assert damage == 0.0
