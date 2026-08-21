"""ADT table analyzer."""
from typing import Any, Dict

import polars as pl

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer

_EMPTY_CATEGORIES = {'icu_hospitalizations': 0, 'icu_only_hospitalizations': 0, 'ed_only_hospitalizations': 0,
                     'ward_only_hospitalizations': 0, 'total_hospitalizations': 0}


class ADTAnalyzer(BaseTableAnalyzer):
    CATEGORICAL_COLS = ('location_category', 'location_type', 'hospital_type')

    def get_table_name(self) -> str:
        return 'adt'

    def analyze_encounter_categories(self) -> Dict[str, Any]:
        """Hospitalizations by the set of location categories visited (nulls ignored)."""
        if self.lf is None or not {'hospitalization_id', 'location_category'} <= set(self.lf.collect_schema().names()):
            return dict(_EMPTY_CATEGORIES)
        loc = pl.col('location_category')
        per_hosp = (self.lf.filter(loc.is_not_null()).group_by('hospitalization_id').agg(
            (loc == 'icu').any().alias('icu'), (loc == 'ed').any().alias('ed'),
            (loc == 'ward').any().alias('ward'), (~loc.is_in(['icu', 'ed', 'ward'])).any().alias('other')))
        only = lambda c: (pl.col(c) & ~pl.any_horizontal([pl.col(o) for o in ('icu', 'ed', 'ward', 'other') if o != c]))
        row = ps.collect(per_hosp.select(
            pl.col('icu').sum(), only('icu').sum().alias('icu_only'), only('ed').sum().alias('ed_only'),
            only('ward').sum().alias('ward_only'), pl.len().alias('total'))).row(0)
        return {'icu_hospitalizations': int(row[0]), 'icu_only_hospitalizations': int(row[1]),
                'ed_only_hospitalizations': int(row[2]), 'ward_only_hospitalizations': int(row[3]),
                'total_hospitalizations': int(row[4])}

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'row_count': 0, 'unique_hospitalizations': 0, 'unique_locations': 0,
                    'columns': [], 'first_event_year': None, 'last_event_year': None, **{k: 0 for k in _EMPTY_CATEGORIES if k != 'total_hospitalizations'}}
        info = ps.data_info(self.lf, include_columns=True, dttm_col='in_dttm',
                            dttm_year_keys=('first_event_year', 'last_event_year'),
                            nunique_cols={'location_category': 'unique_locations'})
        info.setdefault('unique_hospitalizations', 0); info.setdefault('unique_locations', 0)
        info.setdefault('first_event_year', None); info.setdefault('last_event_year', None)
        cats = self.analyze_encounter_categories()
        info.update({k: cats[k] for k in cats if k != 'total_hospitalizations'})
        return info

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        return {c: d for c, d in super().analyze_distributions().items() if d.get('values')}
