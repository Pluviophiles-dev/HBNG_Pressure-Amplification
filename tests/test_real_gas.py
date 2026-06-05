import numpy as np
from hbng.real_gas import real_gas_state

def test_real_gas_modes_positive_wave_speed():
    y=np.array([0.0,0.1,0.3])
    for mode in ['ideal','toy','table']:
        rg=real_gas_state(y,8e6,293.15,z_model=mode,table_path='config/sample_real_gas_table.csv')
        assert np.all(rg.Z>0)
        assert np.all(rg.c_T>0)
