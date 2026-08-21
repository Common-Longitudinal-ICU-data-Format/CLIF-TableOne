"""Diff the TableOne phase outputs against the golden baseline."""
import pytest

from .compare import compare_file, format_report
from .manifest import PHASES
from .test_golden_validation import _golden_files

pytestmark = pytest.mark.golden

# Files that must match even in tolerant mode (cohort counts are the contract).
STRICT_ALWAYS = {
    "final/overall/tableone/strobe_counts.csv",
    "final/overall/tableone/mortality_rates.csv",
}


def test_tableone_matches_golden(golden_dir, candidate_root, golden_mode):
    root = candidate_root("tableone")
    results = {}
    for rel, spec in _golden_files(golden_dir, "tableone"):
        mode = "strict" if str(rel) in STRICT_ALWAYS else golden_mode
        results[str(rel)] = compare_file(spec.kind, golden_dir / rel, root / rel, mode, spec.key)
    if not results:
        pytest.skip("golden baseline has no tableone files yet (captured at M3.0)")
    bad = {k: v for k, v in results.items() if v}
    assert not bad, f"{len(bad)}/{len(results)} files differ ({golden_mode} mode)\n" + format_report(bad)
