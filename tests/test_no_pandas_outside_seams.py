"""Guard rail for the polars migration: pandas may only be used in allowlisted
files. The allowlist is the *current* state and must only shrink — the test also
fails if an allowlisted file no longer uses pandas, forcing the entry to be
removed so the list never goes stale.

Final target: modules/tableone/seams.py + third-party plot adapters only.

Run: uv run pytest tests/test_no_pandas_outside_seams.py
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PANDAS_USE = re.compile(r"(\.to_pandas\(|^\s*import pandas\b|^\s*from pandas\b)", re.M)

SCAN_ROOTS = ["modules", "server", "run_project.py", "run_tableone_ward.py",
              "run_analysis.py", "run_ecdf.py", "run_tableone.py", "run_sofa.py"]

# Files currently using pandas. Remove an entry as soon as its file is ported.
ALLOWLIST = {
    # --- validation pipeline (M1/M2) ---
    "modules/tables/adt_analysis.py",
    "modules/tables/base_table_analyzer.py",
    "modules/tables/code_status_analysis.py",
    "modules/tables/crrt_therapy_analysis.py",
    "modules/tables/hospital_diagnosis_analysis.py",
    "modules/tables/hospitalization_analysis.py",
    "modules/tables/labs_analysis.py",
    "modules/tables/medication_admin_continuous_analysis.py",
    "modules/tables/medication_admin_intermittent_analysis.py",
    "modules/tables/patient_analysis.py",
    "modules/tables/position_analysis.py",
    "modules/tables/respiratory_support_analysis.py",
    "modules/tables/vitals_analysis.py",
    "modules/utils/clif_loader.py",
    "modules/utils/distributions.py",
    "modules/utils/missingness.py",
    "modules/utils/outlier_handling.py",
    "modules/utils/categorical_numeric_viz.py",
    "server/routes/summary_routes.py",
    # --- tableone generator (M3+) ---
    "modules/sofa/calculator.py",
    "modules/strata.py",
    "modules/tableone/_helpers.py",
    "modules/tableone/adt_coverage.py",
    "modules/tableone/cohort_builder.py",
    "modules/tableone/comorbidities_stats.py",
    "modules/tableone/extubation_calculator.py",
    "modules/tableone/extubation_plots.py",
    "modules/tableone/generator.py",
    "modules/tableone/medications_stats.py",
    "modules/tableone/nidfd_calculator.py",
    "modules/tableone/nih_report.py",
    "modules/tableone/outcomes_stats.py",
    "modules/tableone/pf_sf_calculator.py",
    "modules/tableone/sofa_stats.py",
    "modules/tableone/suppression.py",
    "modules/tableone/time_to_icu_calculator.py",
    "modules/tableone/ventilation_duckdb.py",
    "modules/tableone/ventilation_stats.py",
    "modules/tableone/ventilator_table.py",
    "modules/tableone/vfd_calculator.py",
    "run_project.py",
    "run_sofa.py",
    # --- ECDF / server readers (last) ---
    "modules/ecdf/generator.py",
    "modules/ecdf/statistics.py",
    "modules/ecdf/utils.py",
    "modules/ecdf/visualizer.py",
    "modules/mcide/viewer.py",          # streamlit legacy
    "server/routes/mcide_routes.py",
    "server/routes/tableone_routes.py",
}


def _files():
    for root in SCAN_ROOTS:
        p = REPO / root
        if p.is_file():
            yield p
        elif p.is_dir():
            yield from (f for f in p.rglob("*.py") if "__pycache__" not in f.parts)


def test_pandas_only_in_allowlisted_files():
    using = {str(f.relative_to(REPO)) for f in _files() if PANDAS_USE.search(f.read_text(encoding="utf-8"))}
    new_offenders = sorted(using - ALLOWLIST)
    stale_entries = sorted(ALLOWLIST - using)
    msg = []
    if new_offenders:
        msg.append("pandas used outside the allowlist (port to polars or move into seams.py):\n  "
                   + "\n  ".join(new_offenders))
    if stale_entries:
        msg.append("allowlist entries that no longer use pandas — remove them from ALLOWLIST:\n  "
                   + "\n  ".join(stale_entries))
    assert not msg, "\n\n".join(msg)
