"""pytest options + fixtures for the golden harness.

    uv run pytest tests/golden -m golden -k validation --golden-mode strict
    uv run pytest tests/golden -m golden -k tableone --golden-candidate /path/to/output_root

``--golden-candidate`` skips the pipeline run and diffs an existing output root.
Without it, each phase is run once per session into a temp root (slow).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from .run_pipeline import run_phase

REPO = Path(__file__).resolve().parents[2]
GOLDEN_ROOT = Path(__file__).resolve().parent


def pytest_addoption(parser):
    parser.addoption("--golden-dataset", default="demo", help="subdir of tests/golden holding the baseline")
    parser.addoption("--golden-mode", default="tolerant", choices=["strict", "tolerant"])
    parser.addoption("--golden-candidate", default=None, help="existing CLIF_OUTPUT_ROOT to diff instead of running")
    parser.addoption("--golden-keep", action="store_true", help="keep the temp output root after the run")


@pytest.fixture(scope="session")
def golden_mode(request) -> str:
    return request.config.getoption("--golden-mode")


@pytest.fixture(scope="session")
def golden_dir(request) -> Path:
    d = GOLDEN_ROOT / request.config.getoption("--golden-dataset")
    if not d.exists():
        pytest.skip(f"no golden baseline at {d}; run scripts/capture_golden.py first")
    return d


@pytest.fixture(scope="session")
def _candidate_roots(request):
    """Lazily run phases into one temp root; yields a dict phase -> root."""
    explicit = request.config.getoption("--golden-candidate")
    roots: dict[str, Path] = {}
    tmp = None
    if explicit:
        base = Path(explicit).resolve()
    else:
        if not (REPO / "config" / "config.json").exists():
            pytest.skip("config/config.json missing; cannot run the pipeline")
        tmp = Path(tempfile.mkdtemp(prefix="clif-golden-"))
        base = tmp

    def get(phase: str) -> Path:
        if phase in roots:
            return roots[phase]
        if explicit:
            roots[phase] = base
            return base
        root = base / phase
        rc = run_phase(phase, root)
        if rc != 0 and not (root / "final").exists():
            pytest.fail(f"{phase} run failed (exit {rc}); see {root / 'run.log'}")
        roots[phase] = root
        return root

    yield get
    if tmp and not request.config.getoption("--golden-keep"):
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def candidate_root(_candidate_roots):
    return _candidate_roots
