from hbng.io import load_baseline
from hbng.method_of_lines_solver import solve_linear_mol_sine, steady_amplitude_from_tail, transfer_function_amplitude


def test_mol_solver_runs_and_matches_transfer_screening():
    cfg, mat, sc = load_baseline()
    f = 1.0/float(cfg.get('period_s',21600.0))
    res = solve_linear_mol_sine(0.1, cfg, f, duration_s=4/f, nx=41, n_eval=800, z_model='ideal')
    amp_mol = steady_amplitude_from_tail(res['t'], res['p_monitor_pert'], f, tail_fraction=0.5)
    amp_fft = transfer_function_amplitude(0.1, cfg, f, z_model='ideal')
    assert amp_mol > 0
    assert abs(amp_mol/amp_fft - 1.0) < 0.15
