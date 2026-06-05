from __future__ import annotations
import numpy as np
from .properties import R_UNIVERSAL


def abel_noble_phi_h2(p_pa, t_k=293.15, b_an=15.84e-6):
    return np.exp(b_an*np.asarray(p_pa)/(R_UNIVERSAL*t_k))


def h2_fugacity_screening(y_h2, p_pa, t_k=293.15, use_fugacity=True):
    ph2=np.asarray(y_h2)*np.asarray(p_pa)
    if not use_fugacity:
        return ph2
    return ph2*abel_noble_phi_h2(p_pa,t_k)
