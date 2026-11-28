"""Write the TXN v2 splits and manifest (docs/txn2/SPEC.md §9.4), or check them.

    python scripts/txn2_make_splits.py           # writes data/bench/txn2/*.jsonl + manifest.json (refuses to overwrite)
    python scripts/txn2_make_splits.py --check   # regenerates every split from its seed; compares with files and manifest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actionproof.txn2 import tasks as T  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        problems = T.check_files()
        T.check_disjoint({s: T.load(s) for s in T.SPLITS})
        print("OK" if not problems else "\n".join(problems))
        raise SystemExit(1 if problems else 0)
    man = T.write_splits()
    print(json.dumps(man["files"], indent=1))


if __name__ == "__main__":
    main()
