from hbng.io import load_baseline
from hbng.transient_solver import simulate_linear_pipe
from hbng.method_of_lines_solver import steady_amplitude_from_tail, transfer_function_amplitude


def test_frequency_time_crosscheck_reasonable():
    cfg, mat, sc = load_baseline()
    f = 1.0/float(cfg.get('period_s',21600.0))
    res = simulate_linear_pipe(0.1, cfg, scenario='sine', duration_s=6/f, n_eval=1800, z_model='ideal')
    amp_t = steady_amplitude_from_tail(res['t'], res['p_monitor']-res['p_monitor'].mean(), f, tail_fraction=0.5)
    amp_f = transfer_function_amplitude(0.1, cfg, f, z_model='ideal')
    assert abs(amp_t/amp_f - 1.0) < 0.05
