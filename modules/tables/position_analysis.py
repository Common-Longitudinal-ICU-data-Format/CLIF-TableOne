"""Position table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class PositionAnalyzer(BaseTableAnalyzer):
    DTTM_COL = 'recorded_dttm'
    DTTM_YEAR_KEYS = ('first_recording_year', 'last_recording_year')
    NUNIQUE_COLS = {'position_category': 'unique_position_types'}
    CATEGORICAL_COLS = ('position_category',)
