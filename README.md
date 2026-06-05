# HBNG transient-pressure and fatigue-risk screening toolkit (IJHE v4 validation package)

## 1. Purpose

This package accompanies a theoretical/numerical manuscript on hydrogen-blended natural gas (HBNG) transmission pipelines. It provides a transparent, auditable, screening-level Python implementation for transient pressure amplification, relative fatigue-risk mapping, validation checks, and field-data ingestion templates.

The package is designed to make the numerical evidence chain reproducible before field pressure data are available.

## 2. What this package can reproduce

Running the package generates:

- mixture-property and linepack-compliance trends,
- ideal/toy/table real-gas correction comparisons,
- frequency-response pressure amplification maps,
- FFT-based linear time-domain screening responses,
- low-dimensional FSI effective wave-speed comparisons,
- Brunone-type frequency-dependent damping sensitivity,
- valve-closure pressure-scale maps with linear/cosine/sigmoid/exponential closure options and a Joukowsky-scale reference,
- synthetic load-spectrum benchmarks,
- enriched rainflow/Basquin relative-risk outputs,
- thresholded Paris crack-growth screening with per-cycle Walker R correction,
- transient fracture-margin screening maps,
- fugacity versus partial-pressure material-penalty sensitivity,
- local-component risk multipliers derived from upstream frequency-response Ap values,
- analytic-limit validation checks,
- frequency-domain versus time-domain single-frequency cross-checks,
- a Method-of-Lines linear PDE verifier against the FFT transfer function,
- parameter-uncertainty envelopes and a sensitivity tornado chart,
- field-data template ingestion, PSD and virtual blend composition outputs,
- `outputs/paper_traceability_table.csv`,
- `outputs/main_results_summary.csv`,
- `outputs/reproducibility_report.md`.

## 3. What this package does not claim

This package does **not** predict absolute remaining life.

This package is **not** a design-grade nonlinear gas-transient solver.

This package does **not** implement GERG-2008, AGA8, or REFPROP internally.

This package does **not** perform CFD or code-level fitness-for-service assessment.

This package does **not** implement a complete Zielke convolution model or a calibrated Brunone source-term solver.

This package does **not** replace pipeline integrity assessment, material testing, station-specific transient modelling, or regulatory design checks.

## 4. Installation

```bash
pip install -r requirements.txt
```

Required Python packages are listed in `requirements.txt`.

## 5. Reproduction commands

The standard checks are:

```bash
pytest -q
python scripts/09_generate_all_figures.py
python scripts/00_reproducibility_report.py
```

A convenience wrapper is also provided:

```bash
python run_all.py
```


Full reproduction may take several minutes because it regenerates all figures, CSV outputs, traceability tables, the reproducibility report, and the test report.

For a faster verification of the core validation chain, run:

```bash
pytest -q
python scripts/18_analytic_limit_validation.py
python scripts/19_frequency_time_crosscheck.py
python scripts/20_mol_vs_fft_validation.py
```

These quick checks cover analytic limiting cases, frequency-domain/time-domain consistency, and the Method-of-Lines cross-validation of the screening transfer-function model.

The expected outputs are written to `figures/` and `outputs/`. If a constrained notebook/container environment leaves plotting or pytest cleanup hooks alive, run the three standard commands separately.

## 6. Model hierarchy

The implemented hierarchy is intentionally explicit:

1. `hbng.properties`: binary CH4-H2 screening properties, LHV and linepack compliance.
2. `hbng.real_gas`: ideal, toy and tabulated Z/dZdp real-gas correction interface.
3. `hbng.frequency_response`: single-pipe fixed-inlet outlet-load transfer function and Ap maps.
4. `hbng.transient_solver`: FFT-based linear screening response for synthetic outlet load histories.
5. `hbng.method_of_lines_solver`: independent linearized PDE Method-of-Lines verifier.
6. `hbng.fsi`: low-dimensional effective wave-speed correction for wall compliance.
7. `hbng.brunone_friction`: Brunone-type frequency-dependent damping option for sensitivity screening.
8. `hbng.boundary_conditions`: harmonic, ramp, valve-closure, daily-peak, multi-frequency and colored-noise load profiles.
9. `hbng.rainflow_damage`: enriched rainflow cycle extraction and Basquin screening damage.
10. `hbng.paris_damage`: thresholded Paris damage with per-cycle Walker R correction and fracture-margin screening.
11. `hbng.fugacity`: partial-pressure versus Abel-Noble fugacity screening.
12. `hbng.local_components`: parameterized local stress/risk multipliers for Kt, thinning and erosion factors.
13. `hbng.field_data`: template ingestion, cleaning, resampling, PSD and virtual H2 blend utilities.

## 7. Configuration files

The main configuration files are:

```text
config/baseline_pipeline.yaml
config/material_params.yaml
config/scenarios.yaml
config/sample_real_gas_table.csv
config/field_data_schema.yaml
```

`baseline_pipeline.yaml` contains baseline geometry, pressure, temperature, load, simulation, real-gas and friction settings.

`material_params.yaml` contains Basquin, Paris, fracture-margin and hydrogen-penalty sensitivity parameters.

`scenarios.yaml` contains frequency grids, hydrogen grids, closure-time grids and synthetic benchmark cases.

## 8. Real-gas table interface

`hbng.real_gas` supports:

```python
z_model = "ideal"
z_model = "toy"
z_model = "table"
```

The tabulated real-gas mode reads `Z` and `dZ/dp` from CSV. The expected columns are:

```text
pressure_pa,temperature_k,y_h2,Z,dZdp
```

The included `config/sample_real_gas_table.csv` is illustrative only. It is **not** a GERG-2008, AGA8, or REFPROP calculation. For property-grade studies, users should replace it with externally generated tabulated data from a suitable equation of state or property package.

## 9. Field-data template interface

The `data/` directory contains templates only:

```text
data/field_pressure_template.csv
data/gas_composition_template.csv
data/README_field_data_format.md
```

The template analysis produces:

```text
outputs/field_data_template_summary.csv
outputs/field_data_template_psd.csv
outputs/field_data_virtual_h2_compositions.csv
```

These files are for pipeline integration testing only and are not measured station validation data.

## 10. Output files

Important output files include:

```text
outputs/paper_traceability_table.csv
outputs/main_results_summary.csv
outputs/reproducibility_report.md
outputs/validation_summary.csv
outputs/frequency_time_crosscheck.csv
outputs/mol_vs_fft_validation.csv
outputs/uncertainty_summary.csv
outputs/field_data_template_summary.csv
outputs/synthetic_benchmark_summary.csv
outputs/frequency_response_Ap.csv
outputs/basquin_relative_damage.csv
outputs/paris_relative_damage.csv
outputs/fracture_margin_map.csv
```

## 11. Traceability table

`outputs/paper_traceability_table.csv` maps manuscript equations/claims to:

- implementation status,
- Python module,
- generating script,
- output CSV,
- output figure,
- model limitation.

Implementation status values include:

```text
implemented
screening_interface
table_interface
template_interface
placeholder_removed
not_implemented
```

## 12. Limitations

The package is best interpreted as a reproducible screening framework. Its value is in exposing assumptions, generating auditable sensitivity results, validating analytic limits, cross-checking model definitions, and preventing unsupported claims. It should be upgraded with real station pressure histories, externally generated real-gas property tables, and material-specific fatigue crack-growth data before any site-specific integrity conclusion is made.
