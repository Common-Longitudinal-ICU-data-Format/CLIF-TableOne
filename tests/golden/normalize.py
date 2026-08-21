"""Normalization rules for golden comparisons.

Everything here is a pure function of (value, mode). ``mode`` is ``strict`` or
``tolerant``:

* strict   – exact values; only volatile keys/paths/timestamps are masked.
* tolerant – additionally maps dtype names to a canonical family, masks numbers
             inside message strings, rounds floats (abs 1e-6), and treats
             ''/NaN/None/'nan'/'NA' as the same null.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .manifest import VOLATILE_KEYS

NULLS = {"", "nan", "NaN", "None", "NA", "<NA>", "null", "NULL"}

_PATH_RE = re.compile(r"(/Users/[^\s'\"]+|/home/[^\s'\"]+|/private/tmp/[^\s'\"]+|[A-Za-z]:\\[^\s'\"]+)")
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:?\d{2}|Z)?")
_NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*%?")

# dtype spellings seen across pandas / arrow / duckdb / polars → family
_DTYPE_FAMILIES = [
    (re.compile(r"\b(VARCHAR|String|Utf8|LargeUtf8|large_string|string\[pyarrow\]|str|object|TEXT|Categorical|Enum)\b"), "STR"),
    (re.compile(r"\b(DATETIME|Datetime\([^)]*\)|datetime64\[[^\]]*\]|TIMESTAMP(?: WITH TIME ZONE)?|timestamp\[[^\]]*\])\b"), "DATETIME"),
    (re.compile(r"\b(DOUBLE|FLOAT|Float32|Float64|float32|float64|f32|f64|double\[pyarrow\]|REAL|DECIMAL)\b"), "FLOAT"),
    (re.compile(r"\b(INTEGER|INT|BIGINT|SMALLINT|TINYINT|Int8|Int16|Int32|Int64|UInt8|UInt16|UInt32|UInt64|int8|int16|int32|int64|i8|i16|i32|i64|u8|u16|u32|u64|int64\[pyarrow\])\b"), "INT"),
    (re.compile(r"\b(BOOLEAN|Boolean|bool|BOOL)\b"), "BOOL"),
    (re.compile(r"\b(DATE|Date|date32\[day\])\b"), "DATE"),
]


_UNITS_ENUM_RE = re.compile(r"(\| Units: )(.+)$")


def _sort_units_enum(m: re.Match) -> str:
    # clifpy lists tied units in Counter order, which is not stable across runs
    items = [x.strip() for x in m.group(2).split(", ")]
    return m.group(1) + ", ".join(sorted(items))


def mask_text(s: str, mode: str) -> str:
    s = _PATH_RE.sub("<PATH>", s)
    s = _TS_RE.sub("<TS>", s)
    s = _UNITS_ENUM_RE.sub(_sort_units_enum, s)
    if mode == "tolerant":
        for rx, fam in _DTYPE_FAMILIES:
            s = rx.sub(fam, s)
        s = _NUM_RE.sub("<N>", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_scalar(v: Any, mode: str) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return round(v, 6) if mode == "tolerant" else v
    if isinstance(v, str):
        if v.strip() in NULLS:
            return None
        stripped = v.strip()
        # numeric strings from CSVs
        try:
            f = float(stripped.replace(",", ""))
            if mode == "tolerant":
                return round(f, 6)
            return f if "." in stripped or "e" in stripped.lower() else int(f) if f.is_integer() else f
        except ValueError:
            return mask_text(stripped, mode)
    return v


def _is_categorical_dist(d: dict) -> bool:
    return "counts" in d and ("values" in d or "codes" in d)


def norm_json(obj: Any, mode: str, key: str | None = None) -> Any:
    """Recursively normalize a JSON-like object."""
    if isinstance(obj, dict):
        if _is_categorical_dist(obj):
            vals = obj.get("values", obj.get("codes", []))
            trip = list(zip(vals, obj.get("counts", []), obj.get("percentages", [None] * len(vals)),
                            obj.get("total_records", [None] * len(vals))))
            trip.sort(key=lambda t: (-(t[1] or 0), str(t[0])))
            rest = {k: v for k, v in obj.items() if k not in ("values", "codes", "counts", "percentages", "total_records")}
            out = {"_triples": [tuple(norm_scalar(x, mode) for x in t) for t in trip]}
            out.update(norm_json(rest, mode))
            return out
        out = {}
        for k, v in obj.items():
            if k in VOLATILE_KEYS:
                continue
            out[k] = norm_json(v, mode, key=k)
        # DQA check: order-insensitive issue lists
        for lst in ("errors", "warnings", "info"):
            if isinstance(out.get(lst), list):
                out[lst] = sorted(out[lst], key=lambda x: repr(x))
        if key == "columns_with_missing" or (isinstance(out.get("columns_with_missing"), list)):
            cwm = out.get("columns_with_missing")
            if isinstance(cwm, list):
                out["columns_with_missing"] = sorted(cwm, key=lambda d: (-(d.get("missing_percent") or 0), str(d.get("column"))))
        return out
    if isinstance(obj, list):
        items = [norm_json(x, mode) for x in obj]
        if all(isinstance(x, dict) for x in items):
            # lists of records (issues, top_invalid_units, ...) are order-insensitive;
            # clifpy emits ties in Counter order, which is not stable across runs
            return sorted(items, key=repr)
        return items  # scalar lists keep order (column order is meaningful)
    if key == "dtype" and isinstance(obj, str) and mode == "tolerant":
        return mask_text(obj, mode)
    return norm_scalar(obj, mode)


def norm_csv(path: Path, mode: str, key: tuple[str, ...] | None) -> tuple[list[str], list[tuple]]:
    """Return (columns, rows) with rows normalized and sorted by ``key``."""
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = [tuple(norm_scalar(c, mode) for c in r) for r in reader]
    cols = [h.strip() for h in header]
    if key and all(k in cols for k in key):
        idx = [cols.index(k) for k in key]
        rows.sort(key=lambda r: tuple(repr(r[i]) for i in idx))
    else:
        rows.sort(key=lambda r: tuple(repr(c) for c in r))
    if mode == "tolerant":
        # column-order-insensitive: realign rows to sorted column order
        order = sorted(range(len(cols)), key=lambda i: cols[i])
        cols = [cols[i] for i in order]
        rows = [tuple(r[i] if i < len(r) else None for i in order) for r in rows]
    return cols, rows


def norm_parquet(path: Path, mode: str) -> dict[str, Any]:
    """Return {'schema': {col: family}, 'n': rows, 'cols': {col: [values...]}} canonically sorted."""
    import polars as pl
    df = pl.read_parquet(path)
    sort_cols = [c for c in ("hospitalization_id", "encounter_block", "patient_id", "recorded_dttm") if c in df.columns]
    if sort_cols:
        df = df.sort(sort_cols)
    exprs = []
    for c, dt in df.schema.items():
        if dt == pl.Datetime or isinstance(dt, pl.Datetime):
            e = pl.col(c)
            if dt.time_zone is not None:
                e = e.dt.convert_time_zone("UTC")
            exprs.append(e.dt.truncate("1s").cast(pl.Utf8).alias(c))
        elif dt in (pl.Utf8, pl.String, pl.Categorical) or dt == pl.LargeUtf8 if hasattr(pl, "LargeUtf8") else dt in (pl.Utf8, pl.String, pl.Categorical):
            exprs.append(pl.col(c).cast(pl.Utf8).alias(c))
        else:
            exprs.append(pl.col(c))
    df = df.select(exprs)
    schema = {c: mask_text(str(dt), "tolerant") for c, dt in df.schema.items()}
    cols = {c: [norm_scalar(v, mode) for v in df[c].to_list()] for c in sorted(df.columns)}
    return {"schema": schema, "n": df.height, "cols": cols}
