"""Schema-driven analyzer for CLIF tables without bespoke analytics.

Validation flows through clifpy's ``run_full_dqa`` against the versioned
schema; summary statistics are the base-class defaults.
"""
from .base_table_analyzer import BaseTableAnalyzer


class GenericTableAnalyzer(BaseTableAnalyzer):
    TABLE_NAME: str = None

    def get_table_name(self) -> str:
        if not self.TABLE_NAME:
            raise ValueError("GenericTableAnalyzer requires a TABLE_NAME")
        return self.TABLE_NAME


def make_generic_analyzer(table_name: str) -> type:
    """Build a GenericTableAnalyzer subclass bound to ``table_name``."""
    class_name = ''.join(part.capitalize() for part in table_name.split('_')) + 'Analyzer'
    return type(class_name, (GenericTableAnalyzer,), {'TABLE_NAME': table_name})
