"""Medication admin intermittent table analyzer."""
from .medication_admin_analysis import MedicationAdminAnalyzer


class MedicationAdminIntermittentAnalyzer(MedicationAdminAnalyzer):
    TABLE_NAME = 'medication_admin_intermittent'
    FILE_PREFIX = 'medication_intermittent'
