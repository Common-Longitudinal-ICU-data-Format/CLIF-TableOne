"""Benchmark a pipeline phase: peak RSS (process tree, sampled) + wall time.

    uv run python scripts/bench.py --label B0-validation --phase validation
    uv run python scripts/bench.py --label M2-validation --phase validation --runs 2
    uv run python scripts/bench.py --compare B0-validation M2-validation

Each run executes run_project.py into a fresh CLIF_OUTPUT_ROOT under the system
temp dir and appends one row to bench/results.csv (gitignored). ``--compare``
prints the ratio table and exits non-zero if the candidate exceeds the
acceptance thresholds (peak RSS <= --max-rss-ratio x baseline, wall time
<= --max-wall-ratio x baseline).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tests.golden.run_pipeline import phase_command  # noqa: E402

RESULTS = REPO / "bench" / "results.csv"
FIELDS = ["ts", "label", "phase", "git_sha", "git_dirty", "clifpy_sha", "polars", "duckdb", "pandas",
          "platform", "wall_s", "peak_rss_mb", "report_peak_mb", "exit_code", "output_root", "note"]


def _sha(cwd: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "?"


def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def _report_peak(root: Path) -> float | None:
    peaks = []
    for name in ("final/meta/tableone_execution_report.txt", "final/meta/workflow_execution_report.txt"):
        f = root / name
        if f.exists():
            for m in re.finditer(r"Peak(?: Memory)?:\s*([\d.]+)\s*MB", f.read_text(errors="ignore")):
                peaks.append(float(m.group(1)))
    return max(peaks) if peaks else None


def run_once(phase: str, keep: bool, interval: float) -> dict:
    root = Path(tempfile.mkdtemp(prefix=f"clif-bench-{phase}-"))
    env = dict(os.environ, CLIF_OUTPUT_ROOT=str(root), PYTHONIOENCODING="utf-8")
    log = open(root / "run.log", "w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(phase_command(phase), cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    ps = psutil.Process(proc.pid)
    peak = 0
    while proc.poll() is None:
        peak = max(peak, _tree_rss(ps))
        time.sleep(interval)
    wall = time.perf_counter() - t0
    log.close()
    row = {"wall_s": round(wall, 1), "peak_rss_mb": round(peak / 2**20), "report_peak_mb": _report_peak(root),
           "exit_code": proc.returncode, "output_root": str(root) if keep else ""}
    if not keep:
        shutil.rmtree(root, ignore_errors=True)
    return row


def append_row(row: dict) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load_rows(label: str) -> list[dict]:
    if not RESULTS.exists():
        return []
    with open(RESULTS, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["label"] == label]


def compare(base: str, cand: str, max_rss: float, max_wall: float) -> int:
    b, c = load_rows(base), load_rows(cand)
    if not b or not c:
        print(f"missing rows: {base}={len(b)} {cand}={len(c)}")
        return 2
    bp = max(float(r["peak_rss_mb"]) for r in b); cp = max(float(r["peak_rss_mb"]) for r in c)
    bw = min(float(r["wall_s"]) for r in b); cw = min(float(r["wall_s"]) for r in c)
    print(f"{'metric':<14}{base:>16}{cand:>16}{'ratio':>10}{'limit':>10}")
    print(f"{'peak_rss_mb':<14}{bp:>16.0f}{cp:>16.0f}{cp / bp:>10.2f}{max_rss:>10.2f}")
    print(f"{'wall_s':<14}{bw:>16.1f}{cw:>16.1f}{cw / bw:>10.2f}{max_wall:>10.2f}")
    ok = cp <= max_rss * bp and cw <= max_wall * bw
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label")
    ap.add_argument("--phase", choices=["validation", "tableone"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "CAND"))
    ap.add_argument("--max-rss-ratio", type=float, default=1.0)
    ap.add_argument("--max-wall-ratio", type=float, default=1.1)
    a = ap.parse_args()

    if a.compare:
        return compare(*a.compare, a.max_rss_ratio, a.max_wall_ratio)
    if not (a.label and a.phase):
        ap.error("--label and --phase are required unless --compare is used")

    import clifpy, duckdb, pandas, platform, polars
    meta = {
        "label": a.label, "phase": a.phase, "git_sha": _sha(REPO),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                         capture_output=True, text=True).stdout.strip()),
        "clifpy_sha": _sha(Path(clifpy.__file__).parents[1]), "polars": polars.__version__,
        "duckdb": duckdb.__version__, "pandas": pandas.__version__, "platform": platform.system(), "note": a.note,
    }
    for i in range(a.runs):
        row = run_once(a.phase, a.keep, a.interval)
        row.update(meta, ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        append_row(row)
        print(f"run {i + 1}/{a.runs}: wall={row['wall_s']}s peak_rss={row['peak_rss_mb']} MiB "
              f"report_peak={row['report_peak_mb']} exit={row['exit_code']}")
    print(f"appended to {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
