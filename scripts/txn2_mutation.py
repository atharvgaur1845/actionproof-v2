"""Mutation testing for TXN v2 (docs/txn2/SPEC.md §10; mutants in actionproof/txn2/mutants.py).

Runs in a scratch copy of the repository (`--root`), never in a git checkout: each mutant is applied to its file,
`pytest tests/txn2 -x -q` is run in a fresh process, and the file is restored. A mutant is killed when the suite
fails. The unmutated suite must pass first.

    python scripts/txn2_mutation.py --root /scratch/pabitra/txn2/mutwork --out results/txn2/mutation_report.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_suite(root: Path, timeout: int) -> tuple[int, str, float]:
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "tests/txn2", "-x", "-q", "-p", "no:cacheprovider"],
                           cwd=root, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        code = p.returncode
    except subprocess.TimeoutExpired:
        code, out = -9, "timeout"
    first = next((ln for ln in out.splitlines() if ln.startswith(("FAILED", "ERROR"))), out.strip().splitlines()[-1:] or [""])
    return code, first if isinstance(first, str) else (first[0] if first else ""), round(time.time() - t0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if (root / ".git").exists():
        raise SystemExit("refusing to mutate a git checkout; use a scratch copy")
    sys.path.insert(0, str(root))
    from actionproof.txn2.mutants import EQUIVALENT, MUTANTS
    code, first, secs = run_suite(root, a.timeout)
    if code != 0:
        raise SystemExit(f"the unmutated suite fails: {first}")
    rows = []
    for m in MUTANTS:
        if a.only and m["id"] not in a.only:
            continue
        f = root / m["file"]
        src = f.read_text()
        n = src.count(m["old"])
        if n != 1:
            rows.append({**m, "status": "invalid", "detail": f"old text occurs {n} times"})
            continue
        f.write_text(src.replace(m["old"], m["new"]))
        try:
            code, first, secs = run_suite(root, a.timeout)
        finally:
            f.write_text(src)
        status = "killed" if code != 0 else "survived"
        rows.append({"id": m["id"], "file": m["file"], "what": m["what"], "status": status, "returncode": code,
                     "first_failure": first, "seconds": secs, "argued_equivalent": EQUIVALENT.get(m["id"])})
        print(json.dumps({"id": m["id"], "status": status, "first_failure": first}), flush=True)
    by_file: dict[str, dict[str, int]] = {}
    for r in rows:
        d = by_file.setdefault(r["file"], {})
        d[r["status"]] = d.get(r["status"], 0) + 1
    report = {"n": len(rows), "killed": sum(r["status"] == "killed" for r in rows),
              "survived": [r["id"] for r in rows if r["status"] == "survived"],
              "invalid": [r["id"] for r in rows if r["status"] == "invalid"], "by_file": by_file,
              "baseline_seconds": secs, "mutants": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("n", "killed", "survived", "invalid", "by_file")}))


if __name__ == "__main__":
    main()
