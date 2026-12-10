# Tolerated deviations from the M0 baseline

Intentional output changes introduced by the polars migration, with the milestone
that introduced them. Re-capture the baseline (`scripts/capture_golden.py --force`)
once a milestone is accepted so later milestones diff against the new truth.

## M1 — all-null columns get their schema-declared dtype
Columns that are entirely null are stored as arrow `null` type in parquet (demo:
`patient.birth_date`, `patient.death_dttm`, `position.recorded_dttm`,
`hospitalization.zipcode_five_digit`, …). The former DuckDB loader coerced those to
`INTEGER`; polars reads them as `Null`. The loader now casts such columns to the
schema-declared dtype (`modules/utils/table_loader._type_null_columns`), so:

- `*_dqa.json` → `table_stats[].dtype` reports the declared type (VARCHAR/FLOAT/DATE/…)
  instead of the DuckDB artifact `INTEGER`.
- `patient_dqa.json` → `conformance.datetime_format`: the all-null `birth_date` no longer
  raises "should be DATETIME but is Int32"; it is an info ("datetime format valid") like
  `death_dttm`. The consolidated CSV loses that one warning row accordingly.
- Cross-table checks involving `patient` (`hospitalization.completeness.patient_id`,
  `patient.completeness.discharge_category_death_dttm`) are present again — with a
  `Null`-typed `death_dttm`, clifpy's `extract_cross_table_cache` raised and the runner
  skipped the patient cache (clifpy bug, reported upstream).

## M2 — bespoke analyzer summaries in polars
- `medication_admin_*_summary.json` → `data_info.first_admin_year` / `duration_years`: the old
  DuckDB query ran in the *machine's* local timezone, so a 2014-01-01 01:00 UTC timestamp was
  reported as 2013. Years are now computed in the site timezone (demo: 2014, duration 2).
- `medication_admin_*_summary.json` → `distributions.dose_statistics`: was `str(pandas.DataFrame)`
  (unusable); now a list of row dicts. (Ignored by the comparer.)
- `hospital_diagnosis_summary.json` → `top_diagnosis_codes`: ties are ordered by code instead of
  first-seen order (comparer is tie-order-insensitive).
- `medication_group_hospitalizations.csv` / `medication_intermittent_group_hospitalizations.csv`:
  written with polars (`null` cells are empty strings, as before).
