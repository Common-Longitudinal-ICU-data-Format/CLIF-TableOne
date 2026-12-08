"""Long-format (tidy) view of the Table One CSVs.

The wide ``table_one_*.csv`` files are built for people: hierarchy is carried
by leading spaces, rows only exist when a count is non-zero, and every cell is
a formatted string ("1,234 (45.6%)"). That is painful to aggregate across
sites. This module converts a *final* (already merged + suppressed) wide CSV
into one row per statistic with stable variable IDs and numeric values::

    site, cohort, stratum, table, group, variable, level, stat, value,
    denominator, suppressed, label

Deriving the long file from the final wide CSV (rather than re-computing it)
means there is exactly one suppression/merge implementation and the long file
always equals what the wide file shows.

Variable IDs never depend on indentation. They come from the explicit tables
below; anything unrecognised is emitted as ``unregistered.<slug>`` so it is
visible rather than silently mis-keyed (``tests/test_long_format.py`` asserts
there are none for the known label set).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import polars as pl

from .suppression import parse_cell, TABLEONE_CSV_GLOB

LONG_FILENAME = 'tableone_long'  # no ``table_one_`` prefix: must not match TABLEONE_CSV_GLOB
LONG_COLUMNS = [
    'site', 'cohort', 'stratum', 'table', 'group', 'variable', 'level',
    'stat', 'value', 'denominator', 'suppressed', 'label',
]

# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

#: "Prefix: value" rows -> (variable id, denominator ref)
PREFIX_VARIABLES = {
    'Race': ('race', 'patients'),
    'Ethnicity': ('ethnicity', 'patients'),
    'Sex': ('sex', 'patients'),
    'First admission location': ('first_admission_location', 'encounters'),
    'Admission type': ('admission_type', 'encounters'),
    'First location at IMV start': ('imv_first_location', 'imv'),
    'Initial ventilator mode': ('imv_initial_mode', 'imv'),
    'Extubation outcome': ('imv_extubation_outcome', 'imv'),
}

#: "N: ..." operational rows -> variable id
N_VARIABLES = {
    'Encounter blocks': 'n_encounter_blocks',
    'Unique patients': 'n_unique_patients',
    'Hospitals': 'n_hospitals',
}

#: Base label (indent and stat suffix stripped) -> (variable id, denominator ref)
SINGLETONS = {
    'Age at admission': ('age_at_admission', None),
    'ICU encounters': ('enc_type_icu', 'encounters'),
    'Advanced respiratory support': ('enc_type_advanced_resp', 'encounters'),
    'Vasoactive support': ('enc_type_vaso', 'encounters'),
    'Other critically ill': ('enc_type_other_critically_ill', 'encounters'),
    'Ward only (survived, no critical care)': ('enc_type_ward_only', 'encounters'),
    'ICU episodes': ('icu_episodes_total', None),
    'Encounters with >=1 ICU episode': ('enc_with_icu_episode', 'encounters'),
    'Hospital mortality': ('hospital_mortality', 'encounters'),
    'Discharged to hospice': ('discharged_hospice', 'encounters'),
    'Expired': ('expired', 'encounters'),
    'ICU length of stay (days)': ('icu_los_days', None),
    'Hospital length of stay (days)': ('hospital_los_days', None),
    'Charlson Comorbidity Index': ('cci', None),
    'Total SOFA score': ('sofa_total', None),
    'Respiratory': ('sofa_resp', None),
    'Coagulation': ('sofa_coag', None),
    'Liver': ('sofa_liver', None),
    'Cardiovascular': ('sofa_cv', None),
    'CNS': ('sofa_cns', None),
    'Renal': ('sofa_renal', None),
    'P/F ratio': ('pf_ratio', None),
    'P/F ratio (imputed)': ('pf_ratio_imputed', None),
    'CRRT': ('crrt', 'encounters'),
    'Sepsis events (CDC ASE)': ('sepsis_events_total', None),
    'Encounters with >=1 sepsis event': ('enc_with_sepsis', 'encounters'),
    'Invasive mechanical ventilation': ('imv', 'encounters'),
    'Ventilator hours': ('ventilator_hours', None),
    'FiO2 (%)': ('imv_fio2_set', None),
    'PEEP (cmH2O)': ('imv_peep_set', None),
    'Respiratory rate (breaths/min)': ('imv_resp_rate_set', None),
    'Tidal volume (mL)': ('imv_tidal_volume_set', None),
    'Time to extubation (hrs)': ('time_to_extubation_hrs', None),
    'Pre-admit IMV (excluded from time-to-extubation)': ('pre_admit_imv', 'encounters'),
    'Intubated ≤24hr of admission': ('intubated_within_24h', 'encounters'),
    'Reintubation (≥2 IMV episodes)': ('reintubation', 'encounters'),
    'Time to reintubation (hrs)': ('time_to_reintubation_hrs', None),
    'Extubation failure ≤48hr': ('extubation_failure_48h', None),  # denominator = extubated
    '28-day VFD (IMV encounters)': ('vfd28_encounters', 'encounters'),
    'VFD': ('vfd28', None),
    '28-day NIDFD (NIPPV/HFNC encounters)': ('nidfd28_encounters', 'encounters'),
    'NIDFD': ('nidfd28', None),
    'Vasopressor encounters': ('vasopressor_any', 'encounters'),
    'Resp. device onset': ('resp_device_onset', 'encounters'),
    'Pre-device LOS (days)': ('pre_device_los_days', None),
    'Post-device LOS (days)': ('post_device_los_days', None),
    'Peak NEE (mcg/kg/min)': ('nee_peak', None),
    'Median NEE (mcg/kg/min)': ('nee_median', None),
    'Time to ICU after first ED pressor (hr)': ('time_to_icu_after_pressor_hrs', None),
}
#: Same labels inside the "Medications during IMV" block
IMV_MEDS_SINGLETONS = {
    'Vasopressors': ('imv_vasopressor_any', 'imv'),
}

VASOPRESSORS = {'Norepinephrine', 'Epinephrine', 'Phenylephrine', 'Vasopressin', 'Dopamine'}
SEDATIVES = {'Propofol', 'Midazolam', 'Lorazepam', 'Dexmedetomidine', 'Fentanyl'}
NMBAS = {'Cisatracurium', 'Rocuronium'}

#: Header rows (blank cells) that introduce unlabeled child rows
COMORBIDITY_HEADER = 'Comorbidities'

# --------------------------------------------------------------------------
# Row parsing
# --------------------------------------------------------------------------

_SUFFIXES = [  # (regex, row kind)
    (re.compile(r',\s*median \[Q1, Q3\]$'), 'median'),
    (re.compile(r',\s*n \(% of extubated\)$'), 'n_pct_extubated'),
    (re.compile(r',\s*n \(%\)$'), 'n_pct'),
    (re.compile(r',\s*total n$'), 'n'),
    (re.compile(r',\s*n$'), 'n'),
]
_MEDIAN = re.compile(r'^\s*(-?[\d,]*\.?\d+)\s*\[\s*(-?[\d,]*\.?\d+)\s*,\s*(-?[\d,]*\.?\d+)\s*\]\s*$')
_NUMBER = re.compile(r'^\s*(-?[\d,]*\.?\d+)\s*$')
_IMV_HEADER = re.compile(r'^Medications during IMV \(N=([\d,]+)\)$')


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')


def _num(text: str) -> float | int:
    f = float(text.replace(',', ''))
    return int(f) if f.is_integer() and '.' not in text else f


def _split_suffix(label: str) -> tuple[str, Optional[str]]:
    for rx, kind in _SUFFIXES:
        if rx.search(label):
            return rx.sub('', label), kind
    return label, None


def _classify(label: str, kind: Optional[str], in_imv: bool, in_comorb: bool):
    """Return ``(variable, level, denominator_ref, scale)`` for a stripped row."""
    base = label
    if base.endswith(' (millions)'):
        return 'ventilator_hours', None, None, 1_000_000
    pre = 'imv_' if in_imv else ''
    den = 'imv' if in_imv else 'encounters'
    if in_imv and base in IMV_MEDS_SINGLETONS:
        v, d = IMV_MEDS_SINGLETONS[base]
        return v, None, d, 1
    if base in VASOPRESSORS:
        return f'{pre}vasopressor', base.lower(), den, 1
    if base.endswith(' dose (mcg/kg/min)') and base[:-len(' dose (mcg/kg/min)')] in VASOPRESSORS:
        return f'{pre}vasopressor_dose', base.split(' ')[0].lower(), None, 1
    if base in SEDATIVES:
        return f'{pre}sedative_analgesic', base.lower(), den, 1
    if base in NMBAS:
        return f'{pre}nmba', base.lower(), den, 1
    if base in SINGLETONS:
        v, d = SINGLETONS[base]
        return v, None, d, 1
    if in_comorb and kind is None:
        return 'comorbidity', _slug(base), 'encounters', 1
    return f'unregistered.{_slug(base)}', None, 'encounters', 1


def wide_to_long(
    df: pl.DataFrame, *, site: str, cohort: str, stratum: str, table: str,
) -> pl.DataFrame:
    """Convert one wide Table One frame into long rows (see module docstring).

    ``df``: first column = row label, remaining columns = groups
    (``Overall`` / years / sub-stratum names). Cells are strings (null = blank).
    """
    # The strata block re-appends VFD/NIDFD rows that make_table_one_optimized
    # already wrote (identical content) — keep one copy so facts aren't doubled.
    df = df.unique(maintain_order=True)
    var_col = df.columns[0]
    groups = list(df.columns[1:])
    records: list[dict] = []
    imv_headers = 0
    in_imv = False
    in_comorb = False

    for row in df.iter_rows(named=True):
        raw_label = str(row[var_col])
        label = raw_label.strip()
        cells = {g: ('' if row[g] is None else str(row[g]).strip()) for g in groups}

        m = _IMV_HEADER.match(label)
        if m:  # N lives in the label; the cells are blank
            in_imv, in_comorb = True, False
            if 'Overall' in groups:
                target = 'Overall'
            elif imv_headers < len(groups):
                target = groups[imv_headers]
            else:
                target = None
            imv_headers += 1
            if target is not None:
                records.append(dict(group=target, variable='imv_meds_n', level=None, stat='n',
                                    value=int(m.group(1).replace(',', '')), den_ref=None,
                                    suppressed=False, label=label))
            continue

        base, kind = _split_suffix(label)
        base = base.strip()
        prefix, sep, value = label.partition(': ')

        # Header rows: no values at all
        if not any(cells.values()):
            in_comorb = base == COMORBIDITY_HEADER
            continue

        if sep and prefix == 'N' and value in N_VARIABLES:
            variable, level, den_ref, scale, kind = N_VARIABLES[value], None, None, 1, 'n'
        elif sep and prefix in PREFIX_VARIABLES:
            variable, den_ref = PREFIX_VARIABLES[prefix]
            level, scale, kind = value.strip(), 1, 'n_pct'
            in_comorb = False
        else:
            if kind is not None:  # a stat-suffixed row ends the comorbidity list
                in_comorb = False
            variable, level, den_ref, scale = _classify(base, kind, in_imv, in_comorb)
            if kind is None:
                counted = variable == 'comorbidity' or variable.endswith(('sedative_analgesic', 'nmba'))
                kind = 'n_pct' if counted else 'n'

        for g in groups:
            cell = cells[g]
            if not cell:
                continue
            common = dict(group=g, variable=variable, level=level, label=label)
            if kind == 'median':
                mm = _MEDIAN.match(cell)
                for stat, val in zip(('median', 'q1', 'q3'), mm.groups() if mm else (None,) * 3):
                    records.append(dict(common, stat=stat, value=_num(val) * scale if val else None,
                                        den_ref=None, suppressed=mm is None))
            elif kind in ('n_pct', 'n_pct_extubated'):
                c = parse_cell(cell)
                ref = None if kind == 'n_pct_extubated' else den_ref
                suppressed = not c.is_count
                records.append(dict(common, stat='n', value=c.n, den_ref=ref, suppressed=suppressed))
                if c.is_count and c.pct is None:
                    continue
                records.append(dict(common, stat='pct', value=c.pct, den_ref=None, suppressed=suppressed))
            else:  # plain number
                nm = _NUMBER.match(cell)
                records.append(dict(common, stat='n' if variable != 'ventilator_hours' else 'sum',
                                    value=_num(cell) * scale if nm else None,
                                    den_ref=None, suppressed=nm is None))

    # Denominators: counts of the reference rows, per group
    def _ref_n(variable: str) -> dict:
        return {r['group']: r['value'] for r in records
                if r['variable'] == variable and r['stat'] == 'n'}
    refs = {'encounters': _ref_n('n_encounter_blocks'),
            'patients': _ref_n('n_unique_patients'),
            'imv': _ref_n('imv')}
    for r in records:  # denominators only apply to the count stat
        r['denominator'] = refs[r['den_ref']].get(r['group']) if r['stat'] == 'n' and r['den_ref'] in refs else None
        r.update(site=site, cohort=cohort, stratum=stratum, table=table, level=r['level'])
    schema = {'site': pl.Utf8, 'cohort': pl.Utf8, 'stratum': pl.Utf8, 'table': pl.Utf8, 'group': pl.Utf8,
              'variable': pl.Utf8, 'level': pl.Utf8, 'stat': pl.Utf8, 'value': pl.Float64,
              'denominator': pl.Float64, 'suppressed': pl.Boolean, 'label': pl.Utf8}
    return pl.DataFrame(
        [{k: r.get(k) for k in LONG_COLUMNS} for r in records], schema=schema, infer_schema_length=None)


# --------------------------------------------------------------------------
# Tree walk
# --------------------------------------------------------------------------

_VS = re.compile(r'_vs_')


def write_long_for_tree(final_root: Path, site: str) -> list[Path]:
    """Write ``tableone_long.csv`` next to the wide CSVs in every directory
    under ``final_root`` that holds ``table_one_*.csv`` files.

    ``table_one_overall.csv`` is skipped when ``table_one_by_year.csv`` sits
    beside it (its Overall column is identical) so facts are never doubled.
    Sub-stratum side-by-side files (``*_vs_*``) are unpacked into
    ``stratum = <parent>/<column>`` with ``group = Overall``.
    """
    final_root = final_root.resolve()
    by_dir: dict[Path, list[Path]] = {}
    for p in final_root.rglob(TABLEONE_CSV_GLOB):
        if p.is_file():
            by_dir.setdefault(p.parent, []).append(p)

    written: list[Path] = []
    for d, files in sorted(by_dir.items()):
        names = {f.name for f in files}
        stratum, cohort = _stratum_and_cohort(d)
        frames = []
        for f in sorted(files):
            if f.name == 'table_one_overall.csv' and 'table_one_by_year.csv' in names:
                continue
            try:
                df = pl.read_csv(f, infer_schema_length=0)
            except Exception:
                continue
            if df.is_empty() or len(df.columns) < 2:
                continue
            long = wide_to_long(df, site=site, cohort=cohort, stratum=stratum, table=f.stem)
            if _VS.search(f.stem):  # columns are sub-strata: unpack to stratum=<parent>/<col>
                long = long.with_columns(
                    (pl.lit(stratum + '/') + pl.col('group')).alias('stratum'),
                    pl.lit('Overall').alias('group'),
                )
            frames.append(long)
        if frames:
            path = d / f'{LONG_FILENAME}.csv'
            pl.concat(frames).write_csv(path)
            written.append(path)
    return written


def _stratum_and_cohort(directory: Path) -> tuple[str, str]:
    """``output/final/overall/tableone`` -> ('overall','ci');
    ``.../overall_ward/tableone/strata/icu`` -> ('icu','ward')."""
    parts = directory.parts
    cohort = 'ward' if 'overall_ward' in parts else 'ci'
    if 'strata' in parts:
        return parts[parts.index('strata') + 1], cohort
    return 'overall', cohort
