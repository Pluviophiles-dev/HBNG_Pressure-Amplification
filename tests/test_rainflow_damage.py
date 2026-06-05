import numpy as np
from hbng.rainflow_damage import rainflow_ranges, basquin_damage_from_stress

def test_sine_has_cycles():
    t=np.linspace(0,4*np.pi,400); x=np.sin(t)
    cycles=rainflow_ranges(x)
    dmg,_=basquin_damage_from_stress(x,3)
    assert len(cycles)>0
    assert dmg>0
