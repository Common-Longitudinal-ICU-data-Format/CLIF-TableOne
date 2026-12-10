"""Pool per-site ``tableone_long.csv`` files into consortium counts.

Usage:
    uv run python scripts/aggregate_tableone.py SITE_DIR [SITE_DIR ...] -o pooled.csv

Each SITE_DIR is searched recursively for ``tableone_long.csv``. Counts (stat
``n``) and ventilator hours (``sum``) are summed across sites; ``pct`` is
recomputed from pooled n / pooled denominator. Medians and IQRs cannot be
pooled and are left out (use the per-site long files). Suppressed cells are
excluded from sums and tallied in ``n_suppressed_sites`` so a pooled count
that is missing sites is visible.
"""
import argparse
from pathlib import Path

import polars as pl

KEY = ['cohort', 'stratum', 'table', 'group', 'variable', 'level']


def load(site_dirs):
    files = [f for d in site_dirs for f in Path(d).rglob('tableone_long.csv')]
    if not files:
        raise SystemExit('no tableone_long.csv found')
    return pl.concat([pl.read_csv(f, infer_schema_length=0) for f in files]).with_columns(
        pl.col('value').cast(pl.Float64),
        pl.col('denominator').cast(pl.Float64),
        (pl.col('suppressed') == 'true').alias('suppressed'),
    )


def pool(df: pl.DataFrame) -> pl.DataFrame:
    counts = df.filter(pl.col('stat').is_in(['n', 'sum'])).group_by(KEY + ['stat'], maintain_order=True).agg(
        pl.col('site').n_unique().alias('n_sites'),
        pl.col('suppressed').sum().alias('n_suppressed_sites'),
        pl.when(pl.col('suppressed').all()).then(None).otherwise(pl.col('value').sum()).alias('value'),
        pl.col('denominator').filter(~pl.col('suppressed')).sum().alias('denominator'),
    )
    pct = counts.filter(pl.col('stat') == 'n', pl.col('denominator') > 0).with_columns(
        pl.lit('pct').alias('stat'),
        (100 * pl.col('value') / pl.col('denominator')).alias('value'),
        pl.lit(None, dtype=pl.Float64).alias('denominator'),
    )
    return pl.concat([counts, pct])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('site_dirs', nargs='+')
    ap.add_argument('-o', '--out', default='tableone_pooled.csv')
    a = ap.parse_args()
    out = pool(load(a.site_dirs))
    out.write_csv(a.out)
    print(f'{len(out)} pooled rows → {a.out}')
