"""Patient procedures table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class PatientProceduresAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'patient_procedures'
