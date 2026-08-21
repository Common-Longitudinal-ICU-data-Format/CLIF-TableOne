"""Microbiology non-culture table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class MicrobiologyNoncultureAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'microbiology_nonculture'
