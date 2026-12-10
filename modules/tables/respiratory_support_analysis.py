"""Respiratory support table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class RespiratorySupportAnalyzer(BaseTableAnalyzer):
    DTTM_COL = 'recorded_dttm'
    DTTM_YEAR_KEYS = ('first_recording_year', 'last_recording_year')
    NUNIQUE_COLS = {'device_category': 'unique_device_types',
                    'mode_category': 'unique_ventilation_modes'}
    CATEGORICAL_COLS = ('device_category', 'mode_category', 'tracheostomy')

    def get_table_name(self) -> str:
        return 'respiratory_support'
