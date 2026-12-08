"""Long-format Table One: stable IDs, numeric values, suppression parity."""
import polars as pl

from modules.tableone.long_format import wide_to_long, write_long_for_tree, LONG_COLUMNS
from modules.tableone.suppression import TABLEONE_CSV_GLOB
import fnmatch

KEY = ['stratum', 'table', 'group', 'variable', 'level', 'stat']


def _wide():
    rows = [
        ('N: Encounter blocks', '1,000', '400'),
        ('N: Unique patients', '900', '380'),
        ('Age at admission, median [Q1, Q3]', '62 [48, 72]', '60 [40, 70]'),
        ('  Race: white', '600 (66.7%)', '<10'),
        ('  Race: other', '<10', '5 (1.3%)'),
        ('Invasive mechanical ventilation, n (%)', '200 (20.0%)', '80 (20.0%)'),
        ('Comorbidities, n (%)', '', ''),
        ('  Renal Disease', '300 (30.0%)', '100 (25.0%)'),
        ('Vasopressor encounters, n (%)', '100 (10.0%)', '40 (10.0%)'),
        ('  Norepinephrine, n (%)', '90 (9.0%)', '30 (7.5%)'),
        ('    Norepinephrine dose (mcg/kg/min), median [Q1, Q3]', '0.08 [0.04, 0.12]', ''),
        ('Sedatives and analgesics, n (%)', '', ''),
        ('  Propofol', '150 (15.0%)', '50 (12.5%)'),
        ('Medications during IMV (N=200)', '', ''),
        ('  Vasopressors, n (%)', '120 (60.0%)', '40 (50.0%)'),
        ('    Norepinephrine, n (%)', '100 (50.0%)', '30 (37.5%)'),
        ('  Sedatives and analgesics, n (%)', '', ''),
        ('    Propofol', '180 (90.0%)', '60 (75.0%)'),
        ('Ventilator hours (millions)', '1.50', ''),
    ]
    return pl.DataFrame(rows, schema=['Variable', 'Overall', '2020'], orient='row').with_columns(
        pl.when(pl.col(c) == '').then(None).otherwise(pl.col(c)).alias(c) for c in ('Overall', '2020'))


def _long():
    return wide_to_long(_wide(), site='S', cohort='ci', stratum='overall', table='t')


def _val(L, group='Overall', **kw):
    q = L.filter(pl.col('group') == group)
    for k, v in kw.items():
        q = q.filter(pl.col(k) == v if v is not None else pl.col(k).is_null())
    return q


def test_columns_and_unique_keys():
    L = _long()
    assert L.columns == LONG_COLUMNS
    assert not L.select(KEY).is_duplicated().any()
    assert not L['variable'].str.starts_with('unregistered').any()


def test_same_label_in_different_sections_gets_different_ids():
    L = _long()
    got = lambda **kw: _val(L, stat='n', **kw)['value'].item()
    assert got(variable='sedative_analgesic') == 150
    assert got(variable='imv_sedative_analgesic') == 180
    assert got(variable='vasopressor') == 90
    assert got(variable='imv_vasopressor') == 100


def test_values_numeric_and_denominators():
    L = _long()
    d = lambda **kw: _val(L, stat='n', **kw)['denominator'].item()
    assert d(variable='race', level='white') == 900                      # patients
    assert d(variable='imv_vasopressor', level='norepinephrine') == 200  # IMV N
    assert d(variable='comorbidity', level='renal_disease') == 1000
    assert _val(L, variable='ventilator_hours', stat='sum')['value'].item() == 1_500_000
    assert _val(L, variable='age_at_admission', stat='median')['value'].item() == 62
    assert L.schema['value'] == pl.Float64


def test_suppressed_cells_are_flagged_not_stringified():
    L = _long()
    s = _val(L, group='2020', variable='race', level='white')
    assert s['suppressed'].all() and s['value'].is_null().all()


def test_blank_cells_emit_nothing():
    assert _val(_long(), group='2020', variable='vasopressor_dose').is_empty()


def test_imv_n_from_header_label():
    assert _long().filter(pl.col('variable') == 'imv_meds_n')['value'].to_list() == [200]


def test_tree_writer_skips_duplicate_overall_and_unpacks_vs(tmp_path):
    d = tmp_path / 'overall' / 'tableone'
    d.mkdir(parents=True)
    w = _wide()
    w.select('Variable', 'Overall').write_csv(d / 'table_one_overall.csv')
    w.write_csv(d / 'table_one_by_year.csv')
    s = tmp_path / 'strata' / 'vaso' / 'tableone'
    s.mkdir(parents=True)
    w.rename({'Overall': 'icu', '2020': 'no_icu'}).write_csv(s / 'table_one_vaso_icu_vs_no_icu.csv')

    out = write_long_for_tree(tmp_path, 'S')
    assert len(out) == 2
    # the long file must not be picked up by the suppression glob
    assert not fnmatch.fnmatch(out[0].name, TABLEONE_CSV_GLOB)
    ov = pl.read_csv([p for p in out if 'overall' in str(p)][0])
    assert set(ov['table']) == {'table_one_by_year'}
    vs = pl.read_csv([p for p in out if 'strata' in str(p)][0])
    assert set(vs['stratum']) == {'vaso/icu', 'vaso/no_icu'} and set(vs['group']) == {'Overall'}
    assert set(vs['cohort']) == {'ci'}
