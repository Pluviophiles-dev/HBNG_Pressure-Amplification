import numpy as np
from hbng.properties import gas_state, lhv_mass

def test_properties_positive():
    y=np.linspace(0,0.3,7); st=gas_state(y,8e6,293.15)
    assert np.all(st.density>0)
    assert np.all(st.c_isothermal>0)
    assert np.all(st.lhv_mass>0)

def test_lhv_increases_with_h2_mass_basis_screening():
    assert lhv_mass(0.3) > lhv_mass(0.0)
