"""Microbiology susceptibility table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class MicrobiologySusceptibilityAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'microbiology_susceptibility'
