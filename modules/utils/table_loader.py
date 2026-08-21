"""Lazy polars loader for CLIF tables (validation pipeline).

Tables are opened as ``pl.LazyFrame`` via clifpy's ``load_data(return_format=
'polars_lazy')``: a native parquet/CSV scan with ``*_id`` columns cast to Utf8
and datetime columns placed in the site timezone. Nothing is read until a
consumer collects, and clifpy's DQA checks only ever collect aggregations, so
a table is never materialized as a whole unless ``choose_dqa_frame`` decides
it is small enough to be worth it.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import polars as pl
from clifpy.schemas import load_schema
from clifpy.utils.io import load_data

logger = logging.getLogger(__name__)

# Fraction of available RAM an eagerly materialized table may occupy (auto mode).
_MATERIALIZE_RAM_FRACTION = 0.25
# Rough polars in-memory overhead over the parquet's uncompressed byte size.
_MEMORY_OVERHEAD = 1.5


@dataclass
class LoadedTable:
    table_name: str
    schema: dict                      # clifpy YAML schema dict
    data: pl.LazyFrame                # Utf8 ids, Datetime('us', site tz)
    path: Path
    filetype: str
    _row_count: Optional[int] = field(default=None, repr=False)

    def row_count(self) -> int:
        if self._row_count is None:
            if self.filetype == 'parquet':
                import pyarrow.parquet as pq
                self._row_count = pq.ParquetFile(self.path).metadata.num_rows
            else:
                self._row_count = self.data.select(pl.len()).collect().item()
        return self._row_count

    def estimated_bytes(self) -> int:
        """Uncompressed size estimate without reading the data."""
        if self.filetype == 'parquet':
            import pyarrow.parquet as pq
            md = pq.ParquetFile(self.path).metadata
            return sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
        return self.path.stat().st_size * 3

    @property
    def columns(self) -> list[str]:
        return self.data.collect_schema().names()

    @property
    def df(self):
        raise AttributeError("LoadedTable has no pandas .df; use .data (pl.LazyFrame)")


def resolve_table_path(table_name: str, data_dir: str, filetype: str) -> Optional[Path]:
    """``clif_<name>.<ext>`` (CLIF convention) or bare ``<name>.<ext>``; None if absent."""
    for stem in (f"clif_{table_name}", table_name):
        p = Path(data_dir) / f"{stem}.{filetype}"
        if p.exists():
            return p
    return None


def load_table_lazy(table_name: str, data_dir: str, filetype: str = 'parquet',
                    timezone: str = 'UTC', clif_version: str = '3.0',
                    columns: Optional[list[str]] = None) -> Optional[LoadedTable]:
    """Open a CLIF table lazily. Returns None when the file does not exist."""
    path = resolve_table_path(table_name, data_dir, filetype)
    if path is None:
        return None
    schema = load_schema(table_name, clif_version)
    if schema is None:
        raise ValueError(f"No CLIF {clif_version} schema for table '{table_name}'")

    if path.name.startswith('clif_'):
        lf = load_data(table_name, data_dir, filetype, columns=columns, site_tz=timezone,
                       return_format='polars_lazy', time_unit='us')
    else:
        # Bare file name: clifpy only resolves clif_<name>; mirror its scan pipeline.
        from clifpy.utils.io import _cast_id_cols_to_utf8, _convert_dttm_cols_polars
        lf = pl.scan_csv(path, try_parse_dates=True) if filetype == 'csv' else pl.scan_parquet(path)
        if columns:
            lf = lf.select(columns)
        lf = _convert_dttm_cols_polars(_cast_id_cols_to_utf8(lf), timezone, time_unit='us', verbose=False)

    lf = _type_null_columns(lf, schema, timezone)
    table = LoadedTable(table_name, schema, lf, path, filetype)
    logger.info("Opened %s lazily (%s rows, %d cols)", table_name, table.row_count(), len(table.columns))
    return table


_DECLARED_TO_POLARS = {
    'VARCHAR': pl.Utf8, 'INTEGER': pl.Int64, 'INT': pl.Int64, 'BIGINT': pl.Int64,
    'DOUBLE': pl.Float64, 'FLOAT': pl.Float64, 'NUMERIC': pl.Float64,
    'BOOLEAN': pl.Boolean, 'DATE': pl.Date,
}


def _type_null_columns(lf: pl.LazyFrame, schema: dict, timezone: str) -> pl.LazyFrame:
    """Give all-null columns (arrow ``null`` type in the file) their schema-declared dtype.

    An entirely empty column carries no type in parquet; without this the DQA
    would report e.g. an empty ``birth_date`` as "should be DATETIME but is Null".
    """
    pl_schema = lf.collect_schema()
    casts = []
    for col in schema.get('columns', []):
        name, declared = col['name'], str(col.get('data_type', '')).upper()
        if pl_schema.get(name) != pl.Null:
            continue
        target = pl.Datetime('us', timezone) if declared == 'DATETIME' else _DECLARED_TO_POLARS.get(declared)
        if target is not None:
            casts.append(pl.col(name).cast(target))
    return lf.with_columns(casts) if casts else lf


def choose_dqa_frame(table: LoadedTable, mode: Optional[str] = None):
    """Frame to hand to ``run_full_dqa``.

    clifpy's checks collect ~30-40 small aggregations, each re-scanning the file
    when given a LazyFrame. For tables that comfortably fit in memory a single
    eager collect is faster; for large ones the LazyFrame keeps peak memory flat.

    CLIF_DQA_MATERIALIZE = auto (default) | always | never
    """
    mode = (mode or os.environ.get('CLIF_DQA_MATERIALIZE', 'auto')).lower()
    if mode == 'never':
        return table.data
    if mode == 'always':
        return table.data.collect(engine='streaming')
    import psutil
    budget = _MATERIALIZE_RAM_FRACTION * psutil.virtual_memory().available
    est = table.estimated_bytes() * _MEMORY_OVERHEAD
    if est < budget:
        logger.info("%s: materializing for DQA (~%.0f MiB)", table.table_name, est / 2**20)
        return table.data.collect(engine='streaming')
    logger.info("%s: validating lazily (~%.0f MiB estimated exceeds budget)", table.table_name, est / 2**20)
    return table.data
