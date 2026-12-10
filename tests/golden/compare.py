"""Diff engine: compares normalized golden vs candidate objects and returns a
list of human-readable mismatch strings (empty = identical)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .normalize import norm_csv, norm_json, norm_parquet

ABS_TOL = 1e-6
REL_TOL_PCT = 1e-3


def _num_eq(a: float, b: float, mode: str) -> bool:
    if mode == "strict":
        return a == b
    return math.isclose(a, b, abs_tol=ABS_TOL) or math.isclose(a, b, rel_tol=REL_TOL_PCT)


def diff_values(a: Any, b: Any, mode: str, path: str = "", out: list[str] | None = None) -> list[str]:
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a:
                out.append(f"{p}: missing in golden (candidate has it)")
            elif k not in b:
                out.append(f"{p}: missing in candidate")
            else:
                diff_values(a[k], b[k], mode, p, out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff_values(x, y, mode, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not _num_eq(float(a), float(b), mode):
            out.append(f"{path}: {a!r} != {b!r}")
    else:
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    return out


def compare_json(golden: Path, cand: Path, mode: str) -> list[str]:
    a = norm_json(json.loads(golden.read_text(encoding="utf-8")), mode)
    b = norm_json(json.loads(cand.read_text(encoding="utf-8")), mode)
    return diff_values(a, b, mode)


def compare_csv(golden: Path, cand: Path, mode: str, key: tuple[str, ...] | None) -> list[str]:
    ca, ra = norm_csv(golden, mode, key)
    cb, rb = norm_csv(cand, mode, key)
    out: list[str] = []
    if ca != cb:
        out.append(f"columns differ: golden={ca} candidate={cb}")
        return out
    if len(ra) != len(rb):
        out.append(f"row count {len(ra)} != {len(rb)}")
    for i, (x, y) in enumerate(zip(ra, rb)):
        for j, (u, v) in enumerate(zip(x, y)):
            if isinstance(u, (int, float)) and isinstance(v, (int, float)):
                if not _num_eq(float(u), float(v), mode):
                    out.append(f"row {i} col {ca[j]}: {u!r} != {v!r}")
            elif u != v:
                out.append(f"row {i} col {ca[j]}: {u!r} != {v!r}")
    return out


def compare_parquet(golden: Path, cand: Path, mode: str) -> list[str]:
    a = norm_parquet(golden, mode)
    b = norm_parquet(cand, mode)
    out: list[str] = []
    if set(a["cols"]) != set(b["cols"]):
        out.append(f"columns differ: only-golden={sorted(set(a['cols']) - set(b['cols']))} only-candidate={sorted(set(b['cols']) - set(a['cols']))}")
    if a["n"] != b["n"]:
        out.append(f"row count {a['n']} != {b['n']}")
    if mode == "strict" and a["schema"] != b["schema"]:
        out.append(f"schema differs: {a['schema']} != {b['schema']}")
    for c in sorted(set(a["cols"]) & set(b["cols"])):
        diff_values(a["cols"][c], b["cols"][c], mode, f"col {c}", out)
    return out


def compare_exists(golden: Path, cand: Path, mode: str) -> list[str]:
    if not cand.exists():
        return ["missing in candidate"]
    if cand.stat().st_size == 0:
        return ["candidate file is empty"]
    return []


def compare_file(kind: str, golden: Path, cand: Path, mode: str, key=None) -> list[str]:
    if not cand.exists():
        return ["missing in candidate"]
    if kind == "json":
        return compare_json(golden, cand, mode)
    if kind == "csv":
        return compare_csv(golden, cand, mode, key)
    if kind == "parquet":
        return compare_parquet(golden, cand, mode)
    if kind == "exists":
        return compare_exists(golden, cand, mode)
    raise ValueError(kind)


def format_report(results: dict[str, list[str]], limit: int = 20) -> str:
    lines = []
    for rel, mism in results.items():
        if not mism:
            continue
        lines.append(f"== {rel}: {len(mism)} mismatch(es)")
        lines.extend(f"   {m}" for m in mism[:limit])
        if len(mism) > limit:
            lines.append(f"   ... {len(mism) - limit} more")
    return "\n".join(lines)
