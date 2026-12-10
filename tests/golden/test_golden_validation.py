"""Diff the validation phase outputs against the golden baseline."""
import pytest

from .compare import compare_file, format_report
from .manifest import PHASES

pytestmark = pytest.mark.golden


def _golden_files(golden_dir, phase):
    seen = set()
    for spec in PHASES[phase]:
        pattern = spec.glob + ".exists" if spec.kind == "exists" else spec.glob
        for f in sorted(golden_dir.glob(pattern)):
            rel = f.relative_to(golden_dir)
            if spec.kind == "exists":
                rel = rel.with_name(rel.name[: -len(".exists")])
            if rel in seen:
                continue
            seen.add(rel)
            yield rel, spec


def test_validation_matches_golden(golden_dir, candidate_root, golden_mode):
    root = candidate_root("validation")
    results = {}
    for rel, spec in _golden_files(golden_dir, "validation"):
        results[str(rel)] = compare_file(spec.kind, golden_dir / rel, root / rel, golden_mode, spec.key)
    assert results, "golden baseline has no validation files"
    bad = {k: v for k, v in results.items() if v}
    assert not bad, f"{len(bad)}/{len(results)} files differ ({golden_mode} mode)\n" + format_report(bad)
