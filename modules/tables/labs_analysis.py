"""Labs table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class LabsAnalyzer(BaseTableAnalyzer):
    DTTM_COL = 'lab_order_dttm'
    DTTM_YEAR_KEYS = ('first_lab_year', 'last_lab_year')
    NUNIQUE_COLS = {'lab_category': 'unique_lab_categories',
                    'lab_order_category': 'unique_lab_order_categories'}
    CATEGORICAL_COLS = ('lab_order_category', 'lab_category', 'lab_specimen_category')
