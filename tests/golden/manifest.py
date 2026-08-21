"""What each phase captures, and how each file kind is compared.

Paths are relative to the output root (``$CLIF_OUTPUT_ROOT``), i.e. they start
with ``final/`` or ``intermediate/``. ``kind`` selects the comparer:
``json`` (recursive, DQA-aware), ``csv`` (keyed rows), ``parquet`` (per column),
``exists`` (presence + non-zero size only).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    glob: str
    kind: str
    # CSV row key columns; None = sort by every column.
    key: tuple[str, ...] | None = None


PHASES: dict[str, list[Spec]] = {
    "validation": [
        Spec("final/validation/json_reports/*_dqa.json", "json"),
        Spec("final/validation/consolidated/*_summary.json", "json"),
        Spec("final/validation/consolidated/consolidated_validation.csv", "csv",
             ("table_name", "category", "rule_code", "column_field", "message")),
        Spec("final/validation/consolidated/*_summary.csv", "csv"),
        Spec("final/validation/consolidated/*_demographics_summary.csv", "csv"),
        Spec("final/validation/monthly_trends/*.csv", "csv"),
        Spec("final/validation/pdf_reports/*.pdf", "exists"),
    ],
    "tableone": [
        Spec("final/overall/tableone/table_one_overall.csv", "csv", ("Variable",)),
        Spec("final/overall/tableone/table_one_by_year.csv", "csv", ("Variable",)),
        Spec("final/overall/tableone/strobe_counts.csv", "csv"),
        Spec("final/overall/tableone/mortality_rates.csv", "csv"),
        Spec("final/overall/tableone/*.csv", "csv"),
        Spec("final/strata/*/tableone/*.csv", "csv"),
        Spec("intermediate/tableone/**/*.csv", "csv"),
        Spec("intermediate/final_tableone_df.parquet", "parquet"),
        Spec("intermediate/respiratory_support_waterfall.parquet", "parquet"),
        Spec("final/overall/figures/*.png", "exists"),
    ],
}

# Keys dropped everywhere before comparing (volatile / environment-specific).
VOLATILE_KEYS = {
    "backend", "timestamp", "generated_at", "run_date", "captured_at",
    "memory_usage", "memory_usage_mb", "execution_time", "elapsed", "elapsed_sec",
    "duration", "duration_seconds", "peak_mb", "output_path", "plot_path",
    "dose_statistics",  # shape intentionally changed in M2 (was str(DataFrame))
}
