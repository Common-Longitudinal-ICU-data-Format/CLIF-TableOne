"""Code status table analyzer."""
from typing import Any, Dict

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer


class CodeStatusAnalyzer(BaseTableAnalyzer):
    ID_COLS = ('patient_id',)
    NUNIQUE_COLS = {'code_status_category': 'unique_code_statuses'}
    CATEGORICAL_COLS = ('code_status_category',)

    def get_table_name(self) -> str:
        return 'code_status'

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'row_count': 0, 'unique_patients': 0, 'columns': [], 'unique_code_statuses': 0}
        info = ps.data_info(self.lf, id_cols=self.ID_COLS, nunique_cols=self.NUNIQUE_COLS, include_columns=True)
        info.setdefault('unique_patients', 0); info.setdefault('unique_code_statuses', 0)
        if 'start_dttm' in info['columns']:
            info.update(ps.year_range(self.lf, 'start_dttm'))
        return info

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        dists = super().analyze_distributions()
        if 'start_dttm' in self.lf.collect_schema().names():
            dists['year_distribution'] = ps.year_distribution(self.lf, 'start_dttm')
        return dists
