from pathlib import Path
from hbng.io import package_root

def test_expected_scripts_and_configs_exist():
    root=package_root()
    for rel in ['config/baseline_pipeline.yaml','config/material_params.yaml','config/scenarios.yaml','requirements.txt','README.md','run_all.py']:
        assert (root/rel).exists()

def test_traceability_script_exists():
    assert (package_root()/'scripts'/'99_make_traceability_table.py').exists()
