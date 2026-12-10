"""Patient table analyzer."""
from typing import Any, Dict

import polars as pl

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer


class PatientAnalyzer(BaseTableAnalyzer):
    ID_COLS = ('patient_id',)
    CATEGORICAL_COLS = ('sex_category', 'race_category', 'ethnicity_category', 'language_category')

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available', 'row_count': 0, 'unique_patients': 0, 'columns': [],
                    'has_death_records': 0}
        cols = self.lf.collect_schema().names()
        info = ps.data_info(
            self.lf, id_cols=self.ID_COLS, include_columns=True,
            extra={'has_death_records': pl.col('death_dttm').is_not_null().sum()} if 'death_dttm' in cols else None,
        )
        info.setdefault('unique_patients', 0)
        info.setdefault('has_death_records', 0)
        return info

    def generate_patient_summary(self) -> pl.DataFrame:
        """Metric/Value table written to validation/consolidated/patient_demographics_summary.csv."""
        if self.lf is None:
            return pl.DataFrame({'Metric': ['No data available'], 'Value': [None]}, schema={'Metric': pl.Utf8, 'Value': pl.Utf8})
        cols = self.lf.collect_schema().names()
        n = self.table.row_count()
        rows = []
        info = self.get_data_info()
        rows.append(('Total Patients', f"{info['unique_patients']:,}" if 'patient_id' in cols else 'N/A'))
        for label, col, top in (('Sex', 'sex_category', None), ('Race', 'race_category', 3), ('Ethnicity', 'ethnicity_category', None)):
            if col in cols:
                d = ps.categorical_distribution(self.lf, col, n)
                for value, count in list(zip(d['values'], d['counts']))[:top]:
                    rows.append((f'{label} - {value}', f"{count:,} ({count / n * 100:.1f}%)"))
        if 'death_dttm' in cols:
            deaths = info['has_death_records']
            rows.append(('Deaths', f"{deaths:,} ({deaths / n * 100:.1f}%)"))
        return pl.DataFrame(rows, schema=['Metric', 'Value'], orient='row')
