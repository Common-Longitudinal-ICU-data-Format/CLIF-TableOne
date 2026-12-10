"""Vitals table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class VitalsAnalyzer(BaseTableAnalyzer):
    DTTM_COL = 'recorded_dttm'
    DTTM_YEAR_KEYS = ('first_recording_year', 'last_recording_year')
    NUNIQUE_COLS = {'vital_category': 'unique_vital_types'}
    CATEGORICAL_COLS = ('vital_category',)

    def get_table_name(self) -> str:
        return 'vitals'
