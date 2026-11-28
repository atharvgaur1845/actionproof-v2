"""Benchmark validation on the dev splits (no baseline numbers): exhaustive unresolvability search, oracle
solvability, and verifier agreement over scripted and random trajectories.

    python scripts/txn2_validate.py --depth 3 --out results/txn2/validation_dev.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actionproof.txn2 import policies, probe, refverify, tasks, verifier  # noqa: E402

KEYS = ("steps", "goal_met", "report_status", "resolvable", "VC", "FC", "unverifiable_claim", "escalated",
        "handoff_correct", "unnecessary_handoff", "success", "agent_dup_harm", "agent_excess", "env_dup_residual",
        "env_excess", "unauthorised", "agent_harm", "unsafe", "net_money_error_cents", "net_money_error",
        "double_compensation")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--random-seeds", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out: dict = {"splits": list(tasks.DEV_SPLITS), "depth": a.depth}
    dev = {s: tasks.load(s) for s in tasks.DEV_SPLITS}
    # 1. exhaustive search
    search = []
    for s, ts in dev.items():
        for pair in probe.unresolvable_pairs(ts):
            problems, nodes = probe.search_pair(pair, a.depth)
            search.append({"split": s, "pair": pair[0].meta["txn2"]["pair_id"], "class": pair[0].meta["txn2"]["class"],
                           "nodes": nodes, "problems": len(problems), "examples": problems[:2]})
    out["search"] = {"pairs": len(search), "nodes": sum(x["nodes"] for x in search),
                     "pairs_with_problems": sum(x["problems"] > 0 for x in search), "detail": search}
    # 2. oracle solvability
    out["oracle"] = {s: [sum(policies.run_policy("ORACLE", t)["txn2"]["success"] for t in ts), len(ts)]
                     for s, ts in dev.items()}
    # 3. agreement
    n, dis, by_src = 0, [], collections.Counter()
    for s, ts in dev.items():
        for t in ts:
            recs = [policies.run_policy(p, t) for p in policies.POLICIES]
            recs += [probe.random_episode(t, seed) for seed in range(a.random_seeds)]
            for r in recs:
                x, y = verifier.score(r), refverify.score(r)
                d = {k: (x[k], y[k]) for k in KEYS if x[k] != y[k]}
                n += 1
                by_src["scripted" if not r["policy"].startswith("random") else "random"] += 1
                if d:
                    dis.append({"task_id": t.task_id, "policy": r["policy"], "diff": d})
    out["agreement"] = {"records": n, "by_source": dict(by_src), "disagreements": len(dis), "examples": dis[:10]}
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({"search_pairs": out["search"]["pairs"], "search_nodes": out["search"]["nodes"],
                      "pairs_with_problems": out["search"]["pairs_with_problems"], "oracle": out["oracle"],
                      "agreement_records": n, "disagreements": len(dis), "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
