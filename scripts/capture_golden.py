"""Capture a golden baseline of pipeline outputs for the demo (or a site) dataset.

    uv run python scripts/capture_golden.py --phase validation            # -> tests/golden/demo
    uv run python scripts/capture_golden.py --phase all --dataset mysite  # -> tests/golden/mysite (gitignored)
    uv run python scripts/capture_golden.py --phase tableone --from-root /path/to/output_root

Runs run_project.py into a temporary CLIF_OUTPUT_ROOT (unless --from-root is
given), then copies the files listed in tests/golden/manifest.py into the
golden directory and writes MANIFEST.json with provenance (repo sha, clifpy sha,
config hash, library versions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tests.golden.manifest import PHASES  # noqa: E402
from tests.golden.run_pipeline import phase_command, run_phase  # noqa: E402


def _sha(cmd: list[str], cwd: Path) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _provenance(phases: list[str], extra: dict) -> dict:
    import clifpy, duckdb, pandas, polars
    cfg = REPO / "config" / "config.json"
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phases": phases,
        "commands": {p: " ".join(phase_command(p)[1:]) for p in phases},
        "clif_tableone_sha": _sha(["git", "rev-parse", "HEAD"], REPO),
        "clif_tableone_dirty": bool(_sha(["git", "status", "--porcelain", "--untracked-files=no"], REPO)),
        "clifpy_path": str(Path(clifpy.__file__).parent),
        "clifpy_sha": _sha(["git", "rev-parse", "HEAD"], Path(clifpy.__file__).parents[1]),
        "clifpy_version": getattr(clifpy, "__version__", "?"),
        "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.exists() else None,
        "versions": {"polars": polars.__version__, "duckdb": duckdb.__version__, "pandas": pandas.__version__,
                     "python": sys.version.split()[0]},
        **extra,
    }


def copy_phase(root: Path, phase: str, dest: Path) -> int:
    n = 0
    for spec in PHASES[phase]:
        for f in sorted(root.glob(spec.glob)):
            rel = f.relative_to(root)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if spec.kind == "exists":
                # existence-only artifacts (PDF/PNG): keep a zero-byte sentinel, not the binary
                target.with_name(target.name + ".exists").touch()
            else:
                shutil.copy2(f, target)
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["validation", "tableone", "all"], default="validation")
    ap.add_argument("--dataset", default="demo", help="subdir name under tests/golden/")
    ap.add_argument("--out", default=None, help="override destination directory")
    ap.add_argument("--from-root", default=None, help="existing CLIF_OUTPUT_ROOT to copy from instead of running")
    ap.add_argument("--force", action="store_true", help="overwrite an existing baseline")
    ap.add_argument("--keep-run-dir", action="store_true")
    ap.add_argument("--note", default="", help="free-text provenance note (e.g. 'M1a loader-only')")
    args = ap.parse_args()

    phases = ["validation", "tableone"] if args.phase == "all" else [args.phase]
    dest = Path(args.out) if args.out else REPO / "tests" / "golden" / args.dataset
    for p in phases:
        existing = [f for spec in PHASES[p] for f in dest.glob(spec.glob)]
        if existing and not args.force:
            print(f"refusing to overwrite {len(existing)} existing {p} files in {dest}; pass --force")
            return 2

    run_dir = Path(args.from_root) if args.from_root else Path(tempfile.mkdtemp(prefix="clif-golden-run-"))
    counts = {}
    try:
        for p in phases:
            root = run_dir if args.from_root else run_dir / p
            if not args.from_root:
                print(f"[{p}] running into {root} ...")
                rc = run_phase(p, root)
                print(f"[{p}] exit code {rc} (log: {root / 'run.log'})")
                if rc != 0 and not (root / "final").exists():
                    return rc
            counts[p] = copy_phase(root, p, dest)
            print(f"[{p}] copied {counts[p]} files -> {dest}")
    finally:
        if not args.from_root and not args.keep_run_dir:
            shutil.rmtree(run_dir, ignore_errors=True)

    manifest_path = dest / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(_provenance(phases, {"file_counts": {**manifest.get("file_counts", {}), **counts},
                                         "note": args.note or manifest.get("note", "")}))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
