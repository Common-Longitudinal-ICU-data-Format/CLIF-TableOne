"""Run a pipeline phase into an isolated output root (shared by the golden
harness, scripts/capture_golden.py and scripts/bench.py)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

PHASE_ARGS = {
    "validation": ["--validate-only", "--no-launch-app"],
    "tableone": ["--tableone-only", "--no-ward", "--no-ecdf", "--no-summary",
                 "--no-launch-app", "--force-refresh"],
}


def phase_command(phase: str) -> list[str]:
    return [sys.executable, "run_project.py", *PHASE_ARGS[phase]]


def run_phase(phase: str, output_root: Path, log_path: Path | None = None,
              extra_env: dict | None = None) -> int:
    """Run ``run_project.py`` for ``phase`` with CLIF_OUTPUT_ROOT=output_root.

    Returns the process exit code. stdout/stderr are written to ``log_path``
    (default ``output_root/run.log``).
    """
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path) if log_path else output_root / "run.log"
    env = dict(os.environ, CLIF_OUTPUT_ROOT=str(output_root), PYTHONIOENCODING="utf-8")
    if extra_env:
        env.update(extra_env)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(phase_command(phase), cwd=REPO, env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode
