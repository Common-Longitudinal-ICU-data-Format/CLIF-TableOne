"""Hospital diagnosis table analyzer."""
from typing import Any, Dict

import polars as pl

from modules.utils import polars_stats as ps
from .base_table_analyzer import BaseTableAnalyzer


class HospitalDiagnosisAnalyzer(BaseTableAnalyzer):
    def get_table_name(self) -> str:
        return 'hospital_diagnosis'

    def get_data_info(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        cols = self.lf.collect_schema().names()
        info = ps.data_info(self.lf, include_columns=True,
                            nunique_cols={'diagnosis_code': 'unique_diagnosis_codes'} if 'diagnosis_code' in cols else None)
        if 'hospitalization_id' in cols:
            per_hosp = self.lf.group_by('hospitalization_id').len()
            mean, median, mx = ps.collect(per_hosp.select(pl.col('len').mean().alias('m'), pl.col('len').median().alias('md'), pl.col('len').max().alias('mx'))).row(0)
            info.update({'avg_diagnoses_per_hosp': float(mean), 'median_diagnoses_per_hosp': float(median),
                         'max_diagnoses_per_hosp': int(mx)})
        if 'diagnosis_code_format' in cols:
            fmt = ps.categorical_distribution(self.lf, 'diagnosis_code_format', info['row_count'])
            counts = dict(zip(fmt['values'], fmt['counts']))
            n = info['row_count']
            info.update({
                'diagnosis_formats': counts,
                'icd10cm_count': counts.get('ICD10CM', 0), 'icd9cm_count': counts.get('ICD9CM', 0),
                'icd10cm_percentage': (counts.get('ICD10CM', 0) / n * 100) if n else 0,
                'icd9cm_percentage': (counts.get('ICD9CM', 0) / n * 100) if n else 0,
            })
        return info

    def get_diagnosis_format_distribution(self) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        cols = self.lf.collect_schema().names()
        if 'diagnosis_code_format' not in cols:
            return {'error': 'diagnosis_code_format column not found'}
        has_hosp = 'hospitalization_id' in cols
        total_dx = self.table.row_count()
        total_hosp = ps.collect(self.lf.select(pl.col('hospitalization_id').drop_nulls().n_unique())).item() if has_hosp else 0
        fmt = self.lf.filter(pl.col('diagnosis_code_format').is_not_null()).group_by('diagnosis_code_format').agg(
            pl.len().alias('n'), (pl.col('hospitalization_id').drop_nulls().n_unique() if has_hosp else pl.lit(0)).alias('h'))
        fmt = ps.collect(fmt).sort(['n', 'diagnosis_code_format'], descending=[True, False])
        return {
            'formats': [{
                'format': r['diagnosis_code_format'],
                'diagnosis_count': int(r['n']), 'diagnosis_percentage': float(r['n'] / total_dx * 100),
                'hospitalization_count': int(r['h']),
                'hospitalization_percentage': float(r['h'] / total_hosp * 100) if total_hosp else 0,
            } for r in fmt.iter_rows(named=True)],
            'total_diagnoses': total_dx, 'total_hospitalizations': total_hosp,
        }

    def get_top_diagnosis_codes(self, n: int = 20) -> Dict[str, Any]:
        if self.lf is None:
            return {'error': 'No data available'}
        cols = self.lf.collect_schema().names()
        if 'diagnosis_code' not in cols:
            return {'error': 'diagnosis_code column not found'}
        has_hosp = 'hospitalization_id' in cols
        total_hosp = (ps.collect(self.lf.select(pl.col('hospitalization_id').drop_nulls().n_unique())).item()
                      if has_hosp else self.table.row_count())
        top = self.lf.filter(pl.col('diagnosis_code').is_not_null()).group_by('diagnosis_code').agg(
            pl.len().alias('records'),
            (pl.col('hospitalization_id').drop_nulls().n_unique() if has_hosp else pl.len()).alias('hosps'))
        top = ps.collect(top).sort(['records', 'diagnosis_code'], descending=[True, False]).head(n)
        return {
            'codes': top['diagnosis_code'].to_list(),
            'counts': top['hosps'].to_list(),
            'percentages': [h / total_hosp * 100 for h in top['hosps'].to_list()],
            'total_records': top['records'].to_list(),
            'total_hospitalizations': total_hosp,
        }

    def analyze_distributions(self) -> Dict[str, Any]:
        if self.lf is None:
            return {}
        dists = {'diagnosis_format': self.get_diagnosis_format_distribution()}
        if 'diagnosis_code' in self.lf.collect_schema().names():
            dists['top_diagnosis_codes'] = self.get_top_diagnosis_codes(n=20)
        return dists
