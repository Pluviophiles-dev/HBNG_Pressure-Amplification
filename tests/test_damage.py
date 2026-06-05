import numpy as np
from hbng.rainflow_damage import rainflow_ranges, basquin_damage_from_stress


def test_rainflow_nonempty_for_sine():
    t = np.linspace(0, 10*np.pi, 1000)
    x = np.sin(t)
    cycles = rainflow_ranges(x)
    assert cycles.shape[1] >= 6
    assert cycles[:, 0].max() > 0.9


def test_basquin_damage_positive():
    t = np.linspace(0, 10*np.pi, 1000)
    stress = 1e6 * np.sin(t)
    d, _ = basquin_damage_from_stress(stress, b=3)
    assert d > 0
