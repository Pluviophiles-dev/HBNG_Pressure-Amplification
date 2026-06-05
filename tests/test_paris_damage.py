import numpy as np
from hbng.paris_damage import paris_damage_from_stress

def test_paris_below_threshold_zero():
    stress=1e3*np.sin(np.linspace(0,2*np.pi,400))
    dmg,_,_=paris_damage_from_stress(stress,1e-3,m=3,threshold=100.0)
    assert dmg == 0.0
