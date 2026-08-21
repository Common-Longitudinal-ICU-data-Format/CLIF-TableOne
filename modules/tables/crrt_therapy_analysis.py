"""CRRT therapy table analyzer."""
from typing import Any, Dict

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer

NUMERIC_COLS = ('blood_flow_rate', 'pre_filter_replacement_fluid_rate', 'post_filter_replacement_fluid_rate',
                'dialysate_flow_rate', 'ultrafiltration_out')


class CRRTTherapyAnalyzer(BaseTableAnalyzer):
    ID_COLS = ('hospitalization_id', 'device_id')
    NUNIQUE_COLS = {'crrt_mode_category': 'unique_crrt_modes'}
    CATEGORICAL_COLS = ('crrt_mode_category',)

    def get_table_name(self) -> str:
        return 'crrt_therapy'

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'row_count': 0, 'unique_hospitalizations': 0, 'columns': [], 'unique_crrt_modes': 0}
        info = ps.data_info(self.lf, id_cols=self.ID_COLS, nunique_cols=self.NUNIQUE_COLS, include_columns=True)
        for key in ('unique_hospitalizations', 'unique_devices', 'unique_crrt_modes'):
            info.setdefault(key, 0)
        if 'recorded_dttm' in info['columns']:
            info.update(ps.year_range(self.lf, 'recorded_dttm'))
        return info

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        dists = super().analyze_distributions()
        cols = self.lf.collect_schema().names()
        n = self.table.row_count()
        for col in NUMERIC_COLS:
            if col in cols:
                dists[col] = ps.numeric_distribution(self.lf, col, n)
        if 'recorded_dttm' in cols:
            dists['year_distribution'] = ps.year_distribution(self.lf, 'recorded_dttm')
        return dists

    def get_numeric_distribution(self, column: str) -> Dict[str, Any]:
        return ps.numeric_distribution(self.lf, column, self.table.row_count()) if self.lf is not None else {'error': 'No data available'}
