import numpy as np
from hbng.rainflow_damage import rainflow_ranges


def test_rainflow_enriched_columns():
    stress = 2e6 + 1e6*np.sin(np.linspace(0, 8*np.pi, 1000))
    cycles = rainflow_ranges(stress)
    assert cycles.shape[1] >= 6
    assert np.all(cycles[:, 5] <= 1.0)
    assert np.all(cycles[:, 2] > 0)
