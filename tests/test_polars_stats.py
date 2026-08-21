"""Unit tests for modules.utils.polars_stats against hand-computed values."""
from datetime import datetime, timezone

import polars as pl

from modules.utils import polars_stats as ps

LF = pl.DataFrame({
    "hospitalization_id": ["1", "1", "2", None, "3"],
    "vital_category": ["hr", "hr", "spo2", None, "hr"],
    "vital_value": [60.0, None, 98.0, 97.0, 70.0],
    "recorded_dttm": [datetime(2019, 1, 1, tzinfo=timezone.utc), datetime(2020, 6, 1, tzinfo=timezone.utc),
                      None, datetime(2021, 3, 3, tzinfo=timezone.utc), datetime(2018, 12, 31, tzinfo=timezone.utc)],
}).lazy()


def test_data_info_matches_pandas_semantics():
    info = ps.data_info(LF, dttm_col="recorded_dttm", dttm_year_keys=("first_year", "last_year"),
                        nunique_cols={"vital_category": "unique_vital_types"})
    assert info == {"row_count": 5, "column_count": 4, "unique_hospitalizations": 3,  # nulls excluded
                    "unique_vital_types": 2, "first_year": 2018, "last_year": 2021}


def test_data_info_all_null_dttm_omits_year_keys():
    lf = pl.DataFrame({"hospitalization_id": ["1"], "d": [None]}, schema={"hospitalization_id": pl.Utf8, "d": pl.Datetime}).lazy()
    info = ps.data_info(lf, dttm_col="d")
    assert "first_year" not in info and info["row_count"] == 1


def test_categorical_distribution_shape():
    d = ps.categorical_distribution(LF, "vital_category")
    assert d == {"values": ["hr", "spo2"], "counts": [3, 1], "percentages": [60.0, 20.0],
                 "missing_count": 1, "missing_percentage": 20.0, "unique_values": 2, "total_rows": 5}
    assert ps.categorical_distribution(LF, "nope") == {"error": "Column nope not found"}


def test_categorical_distribution_tie_order_is_deterministic():
    lf = pl.DataFrame({"c": ["b", "a", "b", "a"]}).lazy()
    assert ps.categorical_distribution(lf, "c")["values"] == ["a", "b"]


def test_missingness_shape():
    m = ps.missingness(LF)
    assert m["total_rows"] == 5 and m["total_columns"] == 4 and m["total_cells"] == 20
    assert m["missing_cells"] == 4 and m["complete_cells"] == 16
    assert m["overall_missing_percentage"] == 20.0
    assert m["complete_rows"] == 2 and m["partial_rows"] == 3 and m["empty_rows"] == 0
    assert m["complete_rows_percentage"] == 40.0
    assert m["complete_columns"] == [] and m["columns_with_missing_count"] == 4
    top = m["columns_with_missing"][0]
    assert set(top) == {"column", "missing_count", "missing_percent", "complete_count", "complete_percent"}
    assert all(isinstance(x["missing_percent"], float) for x in m["columns_with_missing"])


def test_table_stats_reports_actual_dtype_and_ranges():
    schema = {"columns": [
        {"name": "hospitalization_id", "data_type": "VARCHAR"},
        {"name": "vital_value", "data_type": "DOUBLE"},
        {"name": "recorded_dttm", "data_type": "DATETIME"},
        {"name": "not_loaded", "data_type": "VARCHAR"},
    ]}
    stats = {s["column"]: s for s in ps.table_stats(LF, schema)}
    assert list(stats) == ["hospitalization_id", "vital_value", "recorded_dttm"]
    assert stats["hospitalization_id"] == {"column": "hospitalization_id", "dtype": "VARCHAR", "null_count": 1,
                                           "null_pct": 20.0, "unique": 3, "min": None, "max": None}
    assert stats["vital_value"]["dtype"] == "FLOAT" and stats["vital_value"]["min"] == "60.0"
    assert stats["recorded_dttm"]["dtype"] == "DATETIME"
    assert stats["recorded_dttm"]["min"] == "2018-12-31 00:00" and stats["recorded_dttm"]["max"] == "2021-03-03 00:00"


def test_normalize_polars_dtype():
    assert ps.normalize_polars_dtype(pl.Int32) == "INTEGER"
    assert ps.normalize_polars_dtype(pl.Float64) == "FLOAT"
    assert ps.normalize_polars_dtype(pl.Utf8) == "VARCHAR"
    assert ps.normalize_polars_dtype(pl.Datetime("us", "UTC")) == "DATETIME"
    assert ps.normalize_polars_dtype(pl.Date) == "DATE"
    assert ps.normalize_polars_dtype(pl.Boolean) == "BOOLEAN"


def test_never_returns_pandas():
    import pandas as pd
    for out in (ps.data_info(LF), ps.categorical_distribution(LF, "vital_category"), ps.missingness(LF),
                ps.table_stats(LF, {"columns": [{"name": "vital_value", "data_type": "DOUBLE"}]})):
        assert not isinstance(out, pd.DataFrame)
