"""Compare every file in results/ with the results committed at one or more git revisions.

Usage: python scripts/reproducibility_check.py REF[:LABEL] [REF[:LABEL] ...]

Writes results/reproducibility_check.csv with one row per file and reference:
  file, reference, max_abs_diff, pass (max_abs_diff <= 1e-10), note
* CSV: numeric cells compared as numbers (NaN must sit in the same cells), text cells must be equal; columns
  present on only one side are listed in the note and compared on the common columns.
* JSON: numeric leaves compared as numbers, other leaves must be equal.
* TeX: numbers in the text compared as numbers, the text around them must be equal.
* PDF and other binary files: byte comparison (0 if identical, otherwise no numeric difference).
* Logs carry timestamps and run times: listed, not compared.
A text or structural mismatch counts as an infinite difference.
"""
from __future__ import annotations

import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-10
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "reproducibility_check.csv"
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def git_files(ref: str) -> list[str]:
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "results"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    return [f[len("results/"):] for f in out.split()]


def git_bytes(ref: str, f: str) -> bytes:
    return subprocess.run(["git", "show", f"{ref}:results/{f}"], cwd=ROOT, check=True, capture_output=True).stdout


def cmp_csv(a: bytes, b: bytes) -> tuple[float, str]:
    x, y = (pd.read_csv(io.BytesIO(s), low_memory=False) for s in (a, b))
    note = []
    only_x, only_y = [c for c in x.columns if c not in y.columns], [c for c in y.columns if c not in x.columns]
    if only_x:
        note.append("only in rerun: " + " ".join(only_x))
    if only_y:
        note.append("only in reference: " + " ".join(only_y))
    if len(x) != len(y):
        return math.inf, "; ".join(note + [f"rows {len(x)} vs {len(y)}"])
    d, bad_cols, bad_rows = 0.0, [], np.zeros(len(x), bool)
    for c in [c for c in x.columns if c in y.columns]:
        u, v = x[c], y[c]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
            u, v = u.to_numpy(float), v.to_numpy(float)
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                return math.inf, "; ".join(note + [f"missing values differ in {c}"])
            e = np.where(np.isnan(u), 0.0, np.abs(u - v))
            d = max(d, float(e.max()) if len(e) else 0.0)
            if (e > TOL).any():
                bad_cols.append(c)
                bad_rows |= e > TOL
        elif not u.astype(str).equals(v.astype(str)):
            return math.inf, "; ".join(note + [f"text differs in {c}"])
    if bad_cols:
        key = x.iloc[:, 0].astype(str)
        rows = sorted(set(key[bad_rows]))
        note.append(f"differs in {len(bad_cols)} columns ({' '.join(bad_cols[:4])}{' ...' if len(bad_cols) > 4 else ''}), "
                    f"{int(bad_rows.sum())} rows: " + " | ".join(rows[:6]) + (" ..." if len(rows) > 6 else ""))
    return d, "; ".join(note)


def _leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{p}/{i}")
    else:
        yield p, o


def cmp_json(a: bytes, b: bytes) -> tuple[float, str]:
    x, y = dict(_leaves(json.loads(a))), dict(_leaves(json.loads(b)))
    if x.keys() != y.keys():
        return math.inf, "keys differ: " + " ".join(sorted(x.keys() ^ y.keys()))
    d = 0.0
    for k in x:
        u, v = x[k], y[k]
        if isinstance(u, (int, float)) and isinstance(v, (int, float)) and not isinstance(u, bool):
            if not (u == v or (math.isnan(u) and math.isnan(v))):
                d = max(d, abs(u - v))
        elif u != v:
            return math.inf, f"value differs at {k}"
    return d, ""


def cmp_tex(a: bytes, b: bytes) -> tuple[float, str]:
    x, y = a.decode(), b.decode()
    if NUM.sub("#", x) != NUM.sub("#", y):
        lx, ly = x.splitlines(), y.splitlines()
        n = sum(NUM.sub("#", p) != NUM.sub("#", q) for p, q in zip(lx, ly)) + abs(len(lx) - len(ly))
        return math.inf, f"text differs ({n} lines)"
    nx, ny = (np.array([float(s.replace(",", "")) for s in NUM.findall(t)]) for t in (x, y))
    return (float(np.max(np.abs(nx - ny))) if len(nx) else 0.0), "numbers as printed"


def compare(f: str, a: bytes, b: bytes) -> tuple[float, str]:
    if a == b:
        return 0.0, "byte-identical"
    ext = Path(f).suffix
    if ext == ".csv":
        return cmp_csv(a, b)
    if ext == ".json":
        return cmp_json(a, b)
    if ext == ".tex":
        return cmp_tex(a, b)
    return math.inf, "binary differs"


def main(refs: list[str]) -> pd.DataFrame:
    rows = []
    here = sorted(str(p.relative_to(RES)) for p in RES.rglob("*")
                  if p.is_file() and "cache" not in p.parts and p != OUT and p.name != ".DS_Store")
    for spec in refs:
        ref, _, label = spec.partition(":")
        sha = subprocess.run(["git", "rev-parse", "--short", ref], cwd=ROOT, check=True, capture_output=True,
                             text=True).stdout.strip()
        name = f"{label or 'committed'} ({sha})"
        theirs = [f for f in git_files(ref) if f != OUT.name]
        for f in sorted(set(here) | set(theirs)):
            if f.endswith(".log"):
                side = "" if f in here and f in theirs else (" (only in rerun)" if f in here else " (only in reference)")
                rows.append((f, name, np.nan, "not compared", "log: timestamps and run times" + side))
                continue
            if f not in theirs:
                rows.append((f, name, np.nan, "not compared", "not in reference"))
                continue
            if f not in here:
                rows.append((f, name, np.nan, "fail", "missing from rerun"))
                continue
            d, note = compare(f, (RES / f).read_bytes(), git_bytes(ref, f))
            rows.append((f, name, d, "pass" if d <= TOL else "fail", note))
    out = pd.DataFrame(rows, columns=["file", "reference", "max_abs_diff", "pass", "note"])
    out.to_csv(OUT, index=False, float_format="%.3g")
    return out


if __name__ == "__main__":
    r = main(sys.argv[1:] or ["HEAD"])
    print(r.groupby(["reference", "pass"]).size().to_string())
