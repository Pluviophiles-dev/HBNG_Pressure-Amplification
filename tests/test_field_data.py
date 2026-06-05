from pathlib import Path
import pandas as pd
from hbng.io import package_root, load_baseline
from hbng.field_data import load_pressure_timeseries, clean_pressure_signal, resample_to_uniform_dt, compute_fft_psd, build_virtual_h2_blend_scenarios


def test_field_data_template_pipeline():
    root = package_root()
    df = load_pressure_timeseries(root/'data'/'field_pressure_template.csv')
    clean = clean_pressure_signal(df)
    uni = resample_to_uniform_dt(clean, 60)
    t = (uni.timestamp - uni.timestamp.iloc[0]).dt.total_seconds().to_numpy()
    psd = compute_fft_psd(t, uni.pressure_MPa.to_numpy()*1e6)
    assert len(uni) >= 3
    assert 'frequency_hz' in psd.columns
    comp = pd.read_csv(root/'data'/'gas_composition_template.csv')
    virt = build_virtual_h2_blend_scenarios(comp, [0.0,0.2])
    assert set(virt['y_h2_scenario']) == {0.0,0.2}
