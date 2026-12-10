"""Table-specific analysis modules for CLIF 3.0"""

from .base_table_analyzer import BaseTableAnalyzer
from .patient_analysis import PatientAnalyzer
from .hospitalization_analysis import HospitalizationAnalyzer
from .adt_analysis import ADTAnalyzer
from .code_status_analysis import CodeStatusAnalyzer
from .mcs_analysis import MCSAnalyzer
from .hospital_diagnosis_analysis import HospitalDiagnosisAnalyzer
from .labs_analysis import LabsAnalyzer
from .medication_admin_continuous_analysis import MedicationAdminContinuousAnalyzer
from .medication_admin_intermittent_analysis import MedicationAdminIntermittentAnalyzer
from .microbiology_culture_analysis import MicrobiologyCultureAnalyzer
from .microbiology_nonculture_analysis import MicrobiologyNoncultureAnalyzer
from .microbiology_susceptibility_analysis import MicrobiologySusceptibilityAnalyzer
from .patient_assessments_analysis import PatientAssessmentsAnalyzer
from .patient_procedures_analysis import PatientProceduresAnalyzer
from .position_analysis import PositionAnalyzer
from .respiratory_support_analysis import RespiratorySupportAnalyzer
from .vitals_analysis import VitalsAnalyzer
from .generic_analysis import GenericTableAnalyzer, make_generic_analyzer
from clifpy.clif_orchestrator import TABLE_CLASSES

# Single registry: clifpy table name -> analyzer class. Tables with bespoke
# analytics are listed explicitly; every other table clifpy registers gets
# schema-driven validation via GenericTableAnalyzer, so new 3.0 tables (e.g.
# renal_replacement_therapy) are validated as soon as clifpy ships them.
# _NOT_IN_CLIF_30 are tables clifpy still registers for 2.1 compatibility but
# which no longer exist in the CLIF 3.0 dictionary; they are excluded so absent
# 2.1-only tables don't show up as findings on a 3.0 site:
#   ecmo_mcs     — renamed to 'mcs' in 3.0.
#   crrt_therapy — 3.0 merged continuous and intermittent renal replacement into
#                  'renal_replacement_therapy' (intermittent modes are
#                  mode_category values ihd/iuf). clifpy keeps the class for 2.1
#                  and for SOFA2 kidney scoring, and aliases it to the RRT schema
#                  at 3.0, so the sweep would otherwise validate the same schema
#                  twice under two names. See clifpy b185498.
_NOT_IN_CLIF_30 = ('ecmo_mcs', 'crrt_therapy')
TABLE_ANALYZERS = {
    'patient': PatientAnalyzer,
    'hospitalization': HospitalizationAnalyzer,
    'adt': ADTAnalyzer,
    'code_status': CodeStatusAnalyzer,
    'mcs': MCSAnalyzer,
    'hospital_diagnosis': HospitalDiagnosisAnalyzer,
    'labs': LabsAnalyzer,
    'medication_admin_continuous': MedicationAdminContinuousAnalyzer,
    'medication_admin_intermittent': MedicationAdminIntermittentAnalyzer,
    'microbiology_culture': MicrobiologyCultureAnalyzer,
    'microbiology_nonculture': MicrobiologyNoncultureAnalyzer,
    'microbiology_susceptibility': MicrobiologySusceptibilityAnalyzer,
    'patient_assessments': PatientAssessmentsAnalyzer,
    'patient_procedures': PatientProceduresAnalyzer,
    'position': PositionAnalyzer,
    'respiratory_support': RespiratorySupportAnalyzer,
    'vitals': VitalsAnalyzer,
}
TABLE_ANALYZERS.update({
    name: make_generic_analyzer(name)
    for name in sorted(TABLE_CLASSES)
    if name not in TABLE_ANALYZERS and name not in _NOT_IN_CLIF_30
})

__all__ = [
    'BaseTableAnalyzer',
    'PatientAnalyzer',
    'HospitalizationAnalyzer',
    'ADTAnalyzer',
    'CodeStatusAnalyzer',
    'MCSAnalyzer',
    'HospitalDiagnosisAnalyzer',
    'LabsAnalyzer',
    'MedicationAdminContinuousAnalyzer',
    'MedicationAdminIntermittentAnalyzer',
    'MicrobiologyCultureAnalyzer',
    'MicrobiologyNoncultureAnalyzer',
    'MicrobiologySusceptibilityAnalyzer',
    'PatientAssessmentsAnalyzer',
    'PatientProceduresAnalyzer',
    'PositionAnalyzer',
    'RespiratorySupportAnalyzer',
    'VitalsAnalyzer',
    'GenericTableAnalyzer',
    'make_generic_analyzer',
    'TABLE_ANALYZERS',
]