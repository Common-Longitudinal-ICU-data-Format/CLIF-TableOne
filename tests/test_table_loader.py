"""Loader contract tests on a synthetic parquet (int64 ids, naive + aware datetimes)."""
from datetime import datetime, timezone

import polars as pl
import pytest

from modules.utils.table_loader import LoadedTable, choose_dqa_frame, load_table_lazy, resolve_table_path


@pytest.fixture
def data_dir(tmp_path):
    pl.DataFrame({
        "hospitalization_id": [1, 2, 2, 3],
        "patient_id": [10, 20, 20, 30],
        "vital_category": ["hr", "hr", "spo2", "hr"],
        "vital_value": [60.0, 70.0, 98.0, None],
        "recorded_dttm": [datetime(2020, 1, 1, 12, tzinfo=timezone.utc)] * 4,
    }).write_parquet(tmp_path / "clif_vitals.parquet")
    pl.DataFrame({"hospitalization_id": [1], "start_dttm": [datetime(2020, 1, 1, 12)]}) \
        .write_parquet(tmp_path / "code_status.parquet")  # bare name, naive datetime
    return str(tmp_path)


def test_clif_prefixed_table_via_load_data(data_dir):
    t = load_table_lazy("vitals", data_dir, "parquet", timezone="America/Chicago")
    assert isinstance(t, LoadedTable) and isinstance(t.data, pl.LazyFrame)
    sch = t.data.collect_schema()
    assert sch["hospitalization_id"] == pl.Utf8 and sch["patient_id"] == pl.Utf8   # int64 -> Utf8
    assert sch["recorded_dttm"] == pl.Datetime("us", "America/Chicago")
    assert t.row_count() == 4 and t.columns[0] == "hospitalization_id"
    assert t.schema["table_name"] == "vitals"
    assert t.data.collect()["recorded_dttm"][0].hour == 6  # instant preserved (UTC 12:00 -> CST 06:00)


def test_bare_name_fallback_localizes_naive_datetimes(data_dir):
    t = load_table_lazy("code_status", data_dir, "parquet", timezone="America/Chicago")
    sch = t.data.collect_schema()
    assert sch["hospitalization_id"] == pl.Utf8
    assert sch["start_dttm"] == pl.Datetime("us", "America/Chicago")
    assert t.data.collect()["start_dttm"][0].hour == 12  # wall clock preserved for naive input


def test_missing_table_returns_none(data_dir):
    assert load_table_lazy("labs", data_dir) is None
    assert resolve_table_path("labs", data_dir, "parquet") is None


def test_unknown_table_raises(data_dir):
    (pytest.importorskip("pathlib").Path(data_dir) / "clif_nonsense.parquet").write_bytes(b"")
    with pytest.raises(ValueError):
        load_table_lazy("nonsense", data_dir)


def test_df_attribute_is_gone(data_dir):
    t = load_table_lazy("vitals", data_dir)
    with pytest.raises(AttributeError):
        _ = t.df
    assert not hasattr(t, "df")


def test_choose_dqa_frame_modes(data_dir, monkeypatch):
    t = load_table_lazy("vitals", data_dir)
    assert isinstance(choose_dqa_frame(t, "never"), pl.LazyFrame)
    assert isinstance(choose_dqa_frame(t, "always"), pl.DataFrame)
    monkeypatch.setenv("CLIF_DQA_MATERIALIZE", "never")
    assert isinstance(choose_dqa_frame(t), pl.LazyFrame)
    monkeypatch.delenv("CLIF_DQA_MATERIALIZE")
    assert isinstance(choose_dqa_frame(t), pl.DataFrame)  # tiny table -> auto materializes
