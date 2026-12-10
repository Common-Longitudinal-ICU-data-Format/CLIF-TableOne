"""CLIF_OUTPUT_ROOT must redirect every output path helper, and no module may
hard-code ``output/final`` / ``output/intermediate`` outside output_paths.py.

Run: uv run pytest tests/test_output_root.py
"""
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Lines allowed to mention the literal paths (comments, report prose, log/print text).
_LITERAL_ALLOW = (
    re.compile(r"^\s*#"),
    re.compile(r"f\.write\("),
    re.compile(r"print\("),
    re.compile(r"log(ger)?\."),
)


def _reload_output_paths():
    import modules.utils.output_paths as op
    return importlib.reload(op)


def test_env_override_redirects_all_roots(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIF_OUTPUT_ROOT", str(tmp_path))
    op = _reload_output_paths()
    try:
        root = tmp_path.resolve()
        assert op.OUTPUT_ROOT == root
        assert op.FINAL == root / "final"
        assert op.INTERMEDIATE == root / "intermediate"
        assert str(op.tableone_dir()).startswith(str(root))
        assert str(op.validation_json_reports_dir()).startswith(str(root))
    finally:
        monkeypatch.delenv("CLIF_OUTPUT_ROOT")
        _reload_output_paths()


def test_default_root_is_repo_output(monkeypatch):
    monkeypatch.delenv("CLIF_OUTPUT_ROOT", raising=False)
    op = _reload_output_paths()
    assert op.OUTPUT_ROOT == (REPO / "output").resolve()


def test_subprocess_sees_override(tmp_path):
    env = dict(os.environ, CLIF_OUTPUT_ROOT=str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-c", "import modules.utils.output_paths as op; print(op.FINAL)"],
        cwd=REPO, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert out == str(tmp_path.resolve() / "final")


def test_no_hardcoded_output_literals():
    pattern = re.compile(r"""['"]output/(final|intermediate)""")
    offenders = []
    roots = [REPO / "modules", REPO / "server", *REPO.glob("run_*.py")]
    for root in roots:
        files = [root] if root.is_file() else root.rglob("*.py")
        for f in files:
            if f.name in ("output_paths.py", "viewer.py"):  # viewer.py = streamlit legacy
                continue
            in_doc = False
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if line.count('"""') % 2 == 1 or line.count("'''") % 2 == 1:
                    in_doc = not in_doc
                    continue
                if in_doc or not pattern.search(line):
                    continue
                if any(p.search(line) for p in _LITERAL_ALLOW):
                    continue
                offenders.append(f"{f.relative_to(REPO)}:{n}: {line.strip()}")
    assert not offenders, "hard-coded output paths (use modules.utils.output_paths):\n" + "\n".join(offenders)
