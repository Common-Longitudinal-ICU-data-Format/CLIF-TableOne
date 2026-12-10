"""Base class for CLIF table analyzers.

A table is opened lazily as a polars ``LazyFrame`` (``modules.utils.table_loader``)
and handed to clifpy's DQA; summary statistics are polars aggregations from
``modules.utils.polars_stats``. Thin analyzers only declare which columns
matter via the class attributes below; bespoke analyzers override
``get_data_info`` / ``analyze_distributions``.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Mapping, Optional, Sequence

import polars as pl

from modules.utils import polars_stats as ps
from modules.utils.table_loader import LoadedTable, choose_dqa_frame, load_table_lazy

logger = logging.getLogger(__name__)


class BaseTableAnalyzer:
    """Validation + summary statistics for one CLIF table."""

    # Declarative summary configuration (see polars_stats.data_info / categorical_distribution)
    ID_COLS: Sequence[str] = ('hospitalization_id',)
    DTTM_COL: Optional[str] = None
    DTTM_YEAR_KEYS: Optional[tuple[str, str]] = None
    NUNIQUE_COLS: Mapping[str, str] = {}
    CATEGORICAL_COLS: Sequence[str] = ()
    INCLUDE_COLUMNS: bool = False

    def __init__(self, data_dir: str, filetype: str = 'parquet', timezone: str = 'UTC',
                 output_dir: str = None, clif_version: str = '3.0', **kwargs):
        self.data_dir = data_dir
        self.filetype = filetype
        self.timezone = timezone
        self.output_dir = output_dir or 'output'
        self.clif_version = clif_version

        from modules.utils.output_paths import (
            ensure_output_tree, validation_json_reports_dir, validation_consolidated_dir,
            validation_feedback_dir, validation_monthly_trends_dir, PDF_REPORTS,
        )
        ensure_output_tree()
        for d in (validation_json_reports_dir(), validation_consolidated_dir(),
                  validation_feedback_dir(), validation_monthly_trends_dir(), PDF_REPORTS):
            d.mkdir(parents=True, exist_ok=True)

        self.table: Optional[LoadedTable] = None
        try:
            self.table = load_table_lazy(self.get_table_name(), data_dir, filetype, timezone, clif_version)
        except Exception as e:
            logger.warning("Could not open %s: %s", self.get_table_name(), e)
        if self.table is None:
            print(f"⚠️  No {self.get_table_name()} file found in {data_dir}")

    # ------------------------------------------------------------------ data access
    @property
    def lf(self) -> Optional[pl.LazyFrame]:
        return self.table.data if self.table is not None else None

    def get_table_name(self) -> str:
        return self.__class__.__name__.replace('Analyzer', '').lower()

    # ------------------------------------------------------------------ validation
    def validate(self, tables=None, hosp_years=None) -> Dict[str, Any]:
        """Full DQA (conformance, completeness, plausibility [, relational]) via clifpy."""
        from clifpy.utils.validator import run_full_dqa

        frame = choose_dqa_frame(self.table)
        try:
            return run_full_dqa(
                df=frame, schema=self.table.schema, table_name=self.table.table_name,
                tables=tables, error_threshold=10.0, warning_threshold=1.0, hosp_years=hosp_years,
            )
        finally:
            del frame

    def extract_cross_table_cache(self) -> Dict[str, Any]:
        """Lightweight ids/temporal cache for cross-table checks (clifpy reads ``.data``)."""
        from clifpy.utils.validator import extract_cross_table_cache
        return extract_cross_table_cache(self.table)

    # ------------------------------------------------------------------ summary statistics
    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        return ps.data_info(
            self.lf, id_cols=self.ID_COLS, dttm_col=self.DTTM_COL, dttm_year_keys=self.DTTM_YEAR_KEYS,
            nunique_cols=self.NUNIQUE_COLS, include_columns=self.INCLUDE_COLUMNS,
        )

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {}
        cols = self.lf.collect_schema().names()
        n = self.table.row_count()
        return {c: ps.categorical_distribution(self.lf, c, n) for c in self.CATEGORICAL_COLS if c in cols}

    def get_categorical_distribution(self, column: str) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        return ps.categorical_distribution(self.lf, column, self.table.row_count())

    def calculate_missingness(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'total_rows': 0}
        return ps.missingness(self.lf)

    def get_summary_statistics(self) -> Dict[str, Any]:
        return {
            'data_info': self.get_data_info(),
            'missingness': self.calculate_missingness(),
            'distributions': self.analyze_distributions(),
        }

    # ------------------------------------------------------------------ outputs
    def save_summary_data(self, summary: Dict[str, Any], suffix: str = ''):
        from modules.utils.output_paths import validation_consolidated_dir
        out_dir = validation_consolidated_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{self.get_table_name()}_summary{suffix}.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)

    def save_validation_results(self, dqa_result: Dict[str, Any]):
        from modules.utils.output_paths import validation_json_reports_dir
        table_name = self.get_table_name()
        out_dir = validation_json_reports_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        serializable = {
            'table_name': dqa_result.get('table_name', table_name),
            'backend': dqa_result.get('backend', ''),
        }
        for key in ('conformance', 'completeness', 'relational', 'plausibility'):
            checks = dqa_result.get(key, {})
            serializable[key] = dict(checks) if checks else {}
        for key in ('table_stats', 'total_rows'):
            if key in dqa_result:
                serializable[key] = dqa_result[key]
        with open(out_dir / f"{table_name}_dqa.json", 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, default=str)

    def save_monthly_trend_csvs(self, dqa_result: Dict[str, Any]) -> Optional[str]:
        """P.6 monthly trends: per-month detail to /intermediate (raw), all-time per-category
        aggregate to /final (no time dimension, so no small-cell risk)."""
        from modules.utils.output_paths import validation_monthly_trends_dir, validation_monthly_trends_raw_dir
        p6 = dqa_result.get('plausibility', {}).get('category_temporal_consistency', {})
        monthly_trends = p6.get('metrics', {}).get('monthly_trends', {})
        if not monthly_trends:
            return None
        table_name = self.get_table_name()
        raw_dir, final_dir = validation_monthly_trends_raw_dir(), validation_monthly_trends_dir()
        raw_dir.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir(parents=True, exist_ok=True)
        for cat_col, records in monthly_trends.items():
            if not records:
                continue
            df = pl.DataFrame(records)
            df.write_csv(raw_dir / f"{table_name}_{cat_col}_monthly.csv")
            if 'n' in df.columns:
                group_cols = [c for c in df.columns if c not in ('month_year', 'n', 'avg')]
                if group_cols:
                    (df.group_by(group_cols, maintain_order=True).agg(pl.col('n').sum())
                       .write_csv(final_dir / f"{table_name}_{cat_col}_overall.csv"))
        return str(final_dir)
