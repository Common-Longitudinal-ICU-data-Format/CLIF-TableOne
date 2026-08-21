"""Polars aggregations behind the analyzers' summary statistics.

Every function takes a ``pl.LazyFrame``, runs exactly one ``collect()`` and
returns plain Python (dicts/lists) in the shapes the dashboard and JSON
reports already consume. pandas semantics are reproduced where they differ
from polars: ``n_unique``/value counts exclude nulls, percentages are over
all rows including nulls.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

import polars as pl

_CLIF_DTYPE = [
    (pl.Datetime, 'DATETIME'), (pl.Date, 'DATE'), (pl.Boolean, 'BOOLEAN'),
    (pl.Time, 'TIME'), (pl.Duration, 'INTERVAL'),
]


def collect(lf: pl.LazyFrame) -> pl.DataFrame:
    """Single collect point; CLIF_POLARS_STREAMING=0 disables the streaming engine."""
    if os.environ.get('CLIF_POLARS_STREAMING', '1') == '0':
        return lf.collect()
    return lf.collect(engine='streaming')


def normalize_polars_dtype(dtype: pl.DataType) -> str:
    """polars dtype -> CLIF spec type name (VARCHAR / INTEGER / FLOAT / DATETIME / ...)."""
    if dtype.is_integer():
        return 'INTEGER'
    if dtype.is_float() or dtype.is_decimal():
        return 'FLOAT'
    if dtype in (pl.Utf8, pl.Categorical, pl.Enum, pl.Null):
        return 'VARCHAR'
    for base, name in _CLIF_DTYPE:
        if dtype == base or isinstance(dtype, base):
            return name
    return str(dtype).upper()


def _year(col: str) -> pl.Expr:
    return pl.col(col).dt.year()


def data_info(lf: pl.LazyFrame, *, id_cols: Sequence[str] = ('hospitalization_id',),
              dttm_col: str | None = None, dttm_year_keys: tuple[str, str] | None = None,
              nunique_cols: Mapping[str, str] | None = None, include_columns: bool = False,
              extra: Mapping[str, pl.Expr] | None = None) -> dict[str, Any]:
    """``{'row_count', 'column_count', 'unique_<x>'..., '<first/last>_year'...}`` in one pass.

    ``id_cols`` map to the historical key names (patient_id -> unique_patients,
    hospitalization_id -> unique_hospitalizations, device_id -> unique_devices);
    ``nunique_cols`` is an explicit ``{column: output_key}`` mapping.
    """
    cols = lf.collect_schema().names()
    key_for = {'patient_id': 'unique_patients', 'hospitalization_id': 'unique_hospitalizations',
               'device_id': 'unique_devices'}
    exprs = [pl.len().alias('row_count')]
    for c in id_cols:
        if c in cols:
            exprs.append(pl.col(c).drop_nulls().n_unique().alias(key_for.get(c, f'unique_{c}')))
    for c, key in (nunique_cols or {}).items():
        if c in cols:
            exprs.append(pl.col(c).drop_nulls().n_unique().alias(key))
    has_dttm = dttm_col is not None and dttm_col in cols
    if has_dttm:
        first_key, last_key = dttm_year_keys or ('first_year', 'last_year')
        exprs += [_year(dttm_col).min().alias(first_key), _year(dttm_col).max().alias(last_key)]
    for key, e in (extra or {}).items():
        exprs.append(e.alias(key))
    row = collect(lf.select(exprs)).row(0, named=True)
    info: dict[str, Any] = {'row_count': row.pop('row_count'), 'column_count': len(cols)}
    if include_columns:
        info['columns'] = cols
    if has_dttm and row.get(first_key) is None:   # all-null datetime column
        row.pop(first_key, None); row.pop(last_key, None)
    info.update(row)
    return info


def categorical_distribution(lf: pl.LazyFrame, column: str, total_rows: int | None = None) -> dict[str, Any]:
    """Value counts (nulls excluded, sorted count desc then value) with percentages over all rows."""
    if column not in lf.collect_schema().names():
        return {'error': f'Column {column} not found'}
    if total_rows is None:
        total_rows = collect(lf.select(pl.len())).item()
    counts = collect(
        lf.select(pl.col(column).drop_nulls().value_counts(sort=True, name='count')).unnest(column)
    ).sort(['count', column], descending=[True, False])
    missing = total_rows - int(counts['count'].sum())
    pct = lambda n: round(n / total_rows * 100, 2) if total_rows else 0.0
    return {
        'values': counts[column].to_list(),
        'counts': counts['count'].to_list(),
        'percentages': [pct(n) for n in counts['count'].to_list()],
        'missing_count': missing,
        'missing_percentage': pct(missing),
        'unique_values': counts.height,
        'total_rows': total_rows,
    }


def missingness(lf: pl.LazyFrame) -> dict[str, Any]:
    """Same shape as the former ``modules.utils.missingness.calculate_missingness``."""
    cols = lf.collect_schema().names()
    n_cols = len(cols)
    if not cols:
        return {'error': 'No data available', 'total_rows': 0, 'total_columns': 0}
    row_nulls = pl.sum_horizontal([pl.col(c).is_null().cast(pl.UInt32) for c in cols])
    out = collect(lf.select(
        pl.len().alias('__n'),
        (row_nulls == 0).sum().alias('__complete'),
        (row_nulls == n_cols).sum().alias('__empty'),
        *[pl.col(c).null_count().alias(c) for c in cols],
    )).row(0, named=True)
    total_rows = out.pop('__n'); complete_rows = out.pop('__complete'); empty_rows = out.pop('__empty')
    if total_rows == 0:
        return {'error': 'No data available', 'total_rows': 0, 'total_columns': 0}
    pct = lambda n, d: round(n / d * 100, 2) if d else 0.0
    with_missing = [
        {'column': c, 'missing_count': int(out[c]), 'missing_percent': float(pct(out[c], total_rows)),
         'complete_count': int(total_rows - out[c]), 'complete_percent': float(100 - pct(out[c], total_rows))}
        for c in cols if out[c] > 0
    ]
    with_missing.sort(key=lambda x: x['missing_percent'], reverse=True)
    complete_columns = [c for c in cols if out[c] == 0]
    total_cells = total_rows * n_cols
    missing_cells = int(sum(out[c] for c in cols))
    return {
        'total_rows': total_rows,
        'total_columns': n_cols,
        'total_cells': total_cells,
        'columns_with_missing': with_missing,
        'complete_columns': complete_columns,
        'complete_columns_count': len(complete_columns),
        'columns_with_missing_count': len(with_missing),
        'missing_cells': missing_cells,
        'complete_cells': total_cells - missing_cells,
        'overall_missing_percentage': pct(missing_cells, total_cells),
        'overall_complete_percentage': pct(total_cells - missing_cells, total_cells),
        'complete_rows': int(complete_rows),
        'partial_rows': int(total_rows - complete_rows - empty_rows),
        'empty_rows': int(empty_rows),
        'complete_rows_percentage': pct(complete_rows, total_rows),
    }


def table_stats(lf: pl.LazyFrame, schema: dict, total_rows: int | None = None) -> list[dict[str, Any]]:
    """Per schema column: column, dtype (actual, CLIF name), null_count, null_pct, unique, min, max.

    Replaces ``clifpy.utils.report_generator.compute_table_stats`` (pandas-only) and
    reports the *loaded* dtype so type drift vs the schema is visible in the report.
    """
    pl_schema = lf.collect_schema()
    names = [c['name'] for c in schema.get('columns', []) if c['name'] in pl_schema]
    if not names:
        return []
    declared = {c['name']: str(c.get('data_type', '')).upper() for c in schema.get('columns', [])}
    range_types = {'DATETIME', 'DATE', 'INT', 'INTEGER', 'DOUBLE', 'FLOAT', 'NUMERIC'}
    exprs = [pl.len().alias('__n')]
    for c in names:
        exprs += [pl.col(c).null_count().alias(f'{c}__nulls'), pl.col(c).drop_nulls().n_unique().alias(f'{c}__unique')]
        if declared[c] in range_types:
            exprs += [pl.col(c).min().alias(f'{c}__min'), pl.col(c).max().alias(f'{c}__max')]
    row = collect(lf.select(exprs)).row(0, named=True)
    n_rows = total_rows if total_rows is not None else row['__n']
    if n_rows == 0:
        return []

    def fmt(c: str, v: Any) -> Any:
        if v is None:
            return None
        if declared[c] == 'DATETIME':
            return v.strftime('%Y-%m-%d %H:%M') if hasattr(v, 'strftime') else str(v)
        if declared[c] == 'DATE':
            return v.strftime('%Y-%m-%d') if hasattr(v, 'strftime') else str(v)
        return str(v)

    return [{
        'column': c,
        'dtype': normalize_polars_dtype(pl_schema[c]),
        'null_count': int(row[f'{c}__nulls']),
        'null_pct': round(row[f'{c}__nulls'] / n_rows * 100, 1),
        'unique': int(row[f'{c}__unique']),
        'min': fmt(c, row.get(f'{c}__min')),
        'max': fmt(c, row.get(f'{c}__max')),
    } for c in names]
