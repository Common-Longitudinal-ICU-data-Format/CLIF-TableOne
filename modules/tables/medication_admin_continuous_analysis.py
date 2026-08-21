"""Medication admin continuous table analyzer."""
from .medication_admin_analysis import MedicationAdminAnalyzer


class MedicationAdminContinuousAnalyzer(MedicationAdminAnalyzer):
    TABLE_NAME = 'medication_admin_continuous'
    FILE_PREFIX = 'medication'
