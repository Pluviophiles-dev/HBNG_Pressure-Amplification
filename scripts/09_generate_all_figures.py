from pathlib import Path
import shlex
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
[
"01_properties_linepack.py","02_real_gas_correction.py","03_frequency_response_map.py","04_transient_solver_single_pipe.py","05_valve_closure_waterhammer.py","06_rainflow_fatigue_basquin.py","07_paris_crack_growth_risk.py","08_fugacity_material_penalty.py","10_real_gas_model_comparison.py","11_fsi_frequency_response.py"],
[
"12_numerical_convergence.py","13_local_component_risk_screening.py","14_synthetic_load_spectrum_benchmark.py","15_unsteady_friction_sensitivity.py","16_make_main_results_summary.py","17_fracture_margin_map.py"],
[
"18_analytic_limit_validation.py","19_frequency_time_crosscheck.py","20_mol_vs_fft_validation.py","21_uncertainty_sensitivity_summary.py","22_field_data_template_analysis.py","99_make_traceability_table.py"],
]
for gi, scripts in enumerate(GROUPS, start=1):
    parts=[]
    for s in scripts:
        parts.append(f"echo '\n=== running {s} ==='")
        parts.append(f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT/'scripts'/s))}")
    cmd="set -e; cd " + shlex.quote(str(ROOT)) + "; " + "; ".join(parts)
    print(f"\n--- script group {gi}/{len(GROUPS)} ---", flush=True)
    subprocess.check_call(['bash','-lc',cmd], cwd=ROOT)
print("\nAll figures, CSV outputs, and traceability table generated.")
