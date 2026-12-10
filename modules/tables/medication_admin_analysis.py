"""Shared analyzer for medication_admin_continuous / medication_admin_intermittent."""
import os
from typing import Any, Dict, Optional

import polars as pl

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer

_HOSP = pl.col('hospitalization_id').drop_nulls().n_unique()


class MedicationAdminAnalyzer(BaseTableAnalyzer):
    TABLE_NAME: str = None
    FILE_PREFIX: str = 'medication'   # output file prefix under validation/consolidated/

    def get_table_name(self) -> str:
        return self.TABLE_NAME

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        info = ps.data_info(self.lf, include_columns=True,
                            nunique_cols={'med_category': 'unique_med_categories', 'med_group': 'unique_groups'})
        cols = info['columns']
        if 'admin_dttm' in cols:
            yr = ps.year_range(self.lf, 'admin_dttm')
            if yr['first_year'] is not None:
                info.update({'first_admin_year': yr['first_year'], 'last_admin_year': yr['last_year'],
                             'duration_years': yr['duration_years']})
        if 'med_group' in cols:
            groups = ps.collect(self.lf.filter(pl.col('med_group').is_not_null()).group_by('med_group')
                                .agg(_HOSP.alias('n'))).sort(['n', 'med_group'], descending=[True, False])
            if groups.height:
                info['med_group_distribution'] = dict(zip(groups['med_group'].to_list(), map(int, groups['n'].to_list())))
        return info

    def analyze_medication_by_group(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        total = ps.collect(self.lf.select(_HOSP)).item()
        by_group = ps.collect(self.lf.filter(pl.col('med_group').is_not_null()).group_by('med_group')
                              .agg(_HOSP.alias('h'), pl.len().alias('a'))).sort(['h', 'med_group'], descending=[True, False])
        within = ps.collect(self.lf.filter(pl.col('med_group').is_not_null() & pl.col('med_category').is_not_null())
                            .group_by('med_group', 'med_category').agg(_HOSP.alias('h'), pl.len().alias('a'))
                            ).sort(['med_group', 'h', 'med_category'], descending=[False, True, False])
        groups = {r['med_group']: {
            'hospitalization_count': int(r['h']), 'administration_count': int(r['a']),
            'percentage_of_hospitalizations': round(r['h'] * 100.0 / total, 2) if total else 0.0,
            'medications': {},
        } for r in by_group.iter_rows(named=True)}
        for r in within.iter_rows(named=True):
            groups[r['med_group']]['medications'][r['med_category']] = {
                'hospitalization_count': int(r['h']), 'administration_count': int(r['a'])}
        return {'total_hospitalizations': int(total), 'groups': groups}

    def get_dose_statistics_table(self) -> pl.DataFrame:
        """Per (medication, unit) dose statistics for combinations with >= 5 doses."""
        if self.lf is None:
            return pl.DataFrame()
        d = pl.col('med_dose')
        return ps.collect(
            self.lf.filter(d.is_not_null() & pl.col('med_dose_unit').is_not_null())
            .group_by('med_category', 'med_dose_unit')
            .agg(pl.len().alias('Count'), d.min().round(2).alias('Min'), d.max().round(2).alias('Max'),
                 d.mean().round(2).alias('Mean'), d.median().round(2).alias('Median'),
                 d.quantile(0.25, 'linear').round(2).alias('Q1'), d.quantile(0.75, 'linear').round(2).alias('Q3'),
                 d.std().round(2).alias('StdDev'))
            .filter(pl.col('Count') >= 5)
            .rename({'med_category': 'Medication', 'med_dose_unit': 'Unit'})
        ).sort(['Medication', 'Unit'])

    def save_hospitalization_metrics(self) -> Optional[str]:
        """CSV of exposure per med_group (+ TOTAL_HOSPITALIZATIONS row)."""
        if self.lf is None:
            return None
        total = ps.collect(self.lf.select(_HOSP)).item()
        exposure = (self.lf.filter(pl.col('med_group').is_not_null())
                    .group_by('hospitalization_id', 'med_group').agg(pl.len().alias('administrations')))
        a = pl.col('administrations')
        metrics = ps.collect(exposure.group_by('med_group').agg(
            _HOSP.alias('exposed_hosps'), a.mean().round(0).cast(pl.Int64).alias('avg_administrations'),
            a.median().round(0).cast(pl.Int64).alias('median_administrations'),
            a.min().alias('min_administrations'), a.max().alias('max_administrations'))
        ).with_columns((pl.col('exposed_hosps') * 100.0 / total).round(2).alias('percentage')
        ).select('med_group', 'exposed_hosps', 'percentage', 'avg_administrations', 'median_administrations',
                 'min_administrations', 'max_administrations'
        ).sort(['exposed_hosps', 'med_group'], descending=[True, False])
        if metrics.is_empty():
            print("No hospitalization metrics found")
            return None
        total_row = pl.DataFrame({'med_group': ['TOTAL_HOSPITALIZATIONS'], 'exposed_hosps': [total], 'percentage': [100.0],
                                  'avg_administrations': [None], 'median_administrations': [None],
                                  'min_administrations': [None], 'max_administrations': [None]})
        metrics = pl.concat([metrics, total_row.cast(metrics.schema)])
        from modules.utils.output_paths import validation_consolidated_dir
        out = validation_consolidated_dir() / f'{self.FILE_PREFIX}_group_hospitalizations.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_csv(out)
        print(f"Saved hospitalization metrics to {out}")
        return str(out)

    def generate_distribution_plots(self, max_meds: int = 20) -> Optional[str]:
        """Histogram grid (IQR-trimmed) of the most administered (medication, unit) pairs."""
        if self.lf is None:
            return None
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns
        valid = self.lf.filter(pl.col('med_dose').is_not_null() & pl.col('med_dose_unit').is_not_null())
        top = ps.collect(valid.group_by('med_category', 'med_dose_unit').agg(pl.len().alias('count'))
                         ).sort(['count', 'med_category', 'med_dose_unit'], descending=[True, False, False]).head(max_meds)
        if top.is_empty():
            return None
        n_plots = top.height
        n_cols = min(4, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
        axes = np.atleast_1d(axes).flatten()
        for ax, (med, unit, _) in zip(axes, top.iter_rows()):
            doses = ps.collect(valid.filter((pl.col('med_category') == med) & (pl.col('med_dose_unit') == unit))
                               .select('med_dose'))['med_dose'].to_numpy()
            q1, q3 = np.percentile(doses, [25, 75])
            lo, hi = max(0, q1 - 1.5 * (q3 - q1)), q3 + 1.5 * (q3 - q1)
            clean = doses[(doses >= lo) & (doses <= hi)]
            sns.histplot(clean, kde=True, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_title(f"{med[:20] + '...' if len(med) > 20 else med}\n({unit})", fontsize=10)
            ax.set_xlabel(f"Dose ({unit})", fontsize=9)
            ax.set_ylabel("Count", fontsize=9)
            ax.text(0.98, 0.98, f"n={len(clean)}", transform=ax.transAxes, ha='right', va='top', fontsize=8)
        for ax in axes[n_plots:]:
            fig.delaxes(ax)
        plt.tight_layout()
        from modules.utils.output_paths import validation_consolidated_dir
        out = validation_consolidated_dir() / f'{self.FILE_PREFIX}_dose_distributions.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"Saved distribution plots to {out}")
        return str(out)

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {}
        dists: Dict[str, Any] = {}
        groups = self.analyze_medication_by_group()
        if 'error' not in groups:
            dists['medication_groups'] = groups
        dose_stats = self.get_dose_statistics_table()
        if not dose_stats.is_empty():
            dists['dose_statistics'] = dose_stats.to_dicts()
        self.save_hospitalization_metrics()
        plot_path = self.generate_distribution_plots()
        if plot_path:
            dists['plot_path'] = plot_path
        return dists
