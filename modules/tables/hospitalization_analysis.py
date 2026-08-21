"""Hospitalization table analyzer."""
from typing import Any, Dict

import polars as pl

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer


class HospitalizationAnalyzer(BaseTableAnalyzer):
    ID_COLS = ('hospitalization_id', 'patient_id')
    CATEGORICAL_COLS = ('discharge_category', 'admission_type_category')

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'row_count': 0, 'unique_hospitalizations': 0,
                    'unique_patients': 0, 'columns': [], 'first_admission_year': None, 'last_admission_year': None}
        info = ps.data_info(self.lf, id_cols=self.ID_COLS, include_columns=True, dttm_col='admission_dttm',
                            dttm_year_keys=('first_admission_year', 'last_admission_year'))
        for key in ('unique_hospitalizations', 'unique_patients'):
            info.setdefault(key, 0)
        for key in ('first_admission_year', 'last_admission_year'):
            info.setdefault(key, None)
        return info

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        return {c: d for c, d in super().analyze_distributions().items() if d.get('values')}

    def analyze_length_of_stay(self) -> Dict[str, Any]:
        return ps.length_of_stay(self.lf) if self.lf is not None else {'error': 'No data available'}

    def analyze_age_distribution(self) -> Dict[str, Any]:
        return ps.age_distribution(self.lf) if self.lf is not None else {'error': 'No data available'}

    def generate_hospitalization_summary(self) -> pl.DataFrame:
        """Metric/Value table written to validation/consolidated/hospitalization_summary.csv."""
        if self.lf is None:
            return pl.DataFrame({'Metric': ['No data available'], 'Value': [None]}, schema={'Metric': pl.Utf8, 'Value': pl.Utf8})
        cols = self.lf.collect_schema().names()
        n = self.table.row_count()
        info = self.get_data_info()
        rows = [
            ('Total Hospitalizations', f"{info['unique_hospitalizations']:,}" if 'hospitalization_id' in cols else 'N/A'),
            ('Unique Patients', f"{info['unique_patients']:,}" if 'patient_id' in cols else 'N/A'),
        ]
        age = self.analyze_age_distribution()
        if 'error' not in age:
            rows.append(('Age (mean ± SD)', f"{age['mean']:.1f} ± {age['std']:.1f}"))
            rows.append(('Adult (≥18 years)', f"{age['adult_count']:,} ({age['adult_count'] / age['count'] * 100:.1f}%)"))
        los = self.analyze_length_of_stay()
        if 'error' not in los:
            rows.append(('Hospital LOS (median [IQR])', f"{los['median']:.1f} [{los['q1']:.1f}-{los['q3']:.1f}] days"))
        for label, col, top in (('Discharge', 'discharge_category', 5), ('Admission Type', 'admission_type_category', 3)):
            if col in cols:
                d = ps.categorical_distribution(self.lf, col, n)
                for value, count in list(zip(d['values'], d['counts']))[:top]:
                    rows.append((f'{label} - {value}', f"{count:,} ({count / n * 100:.1f}%)"))
        return pl.DataFrame(rows, schema=['Metric', 'Value'], orient='row')
