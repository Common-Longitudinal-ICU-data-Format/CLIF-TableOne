"""Patient assessments table analyzer."""
from .base_table_analyzer import BaseTableAnalyzer


class PatientAssessmentsAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'patient_assessments'
