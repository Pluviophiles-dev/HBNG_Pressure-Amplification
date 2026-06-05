import numpy as np
from hbng.paris_damage import paris_damage_from_stress


def test_paris_damage_zero_below_threshold():
    stress = 1e3 * np.sin(np.linspace(0, 20*np.pi, 2000))
    damage, cycles, dk = paris_damage_from_stress(
        stress,
        crack_depth_m=1e-3,
        m=3.0,
        threshold=100.0,
        walker=False,
    )
    assert damage == 0.0
