"""MCS (mechanical circulatory support) table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class MCSAnalyzer(BaseTableAnalyzer):
    NUNIQUE_COLS = {'support_category': 'unique_support_categories'}

    def get_table_name(self) -> str:
        return 'mcs'
