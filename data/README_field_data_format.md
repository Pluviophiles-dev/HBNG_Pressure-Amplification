# Field-data template

This directory contains template CSV files only. They are not real station data.

## Pressure time series
Required columns:

```csv
timestamp,pressure_MPa,temperature_C,flow_rate_Nm3h,station_state
2026-01-01 00:00:00,8.000,20.0,100000,normal
```

## Gas composition
Required columns:

```csv
component,mole_fraction
CH4,0.95
C2H6,0.02
C3H8,0.005
N2,0.015
CO2,0.010
H2,0.000
```

The code package uses synthetic benchmark spectra by default. Real field pressure histories can be inserted through `hbng.field_data` without changing the downstream rainflow/fatigue-risk mapping pipeline.
