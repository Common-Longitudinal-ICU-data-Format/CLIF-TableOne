"""Microbiology culture table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class MicrobiologyCultureAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'microbiology_culture'
