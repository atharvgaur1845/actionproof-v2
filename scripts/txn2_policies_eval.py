"""Scripted reference policies on the TXN v2 dev splits only (docs/txn2/SPEC.md §9; PREREGISTRATION_TXN2_DRAFT.md).
Evaluation splits are refused. One deterministic episode per task and policy.

    python scripts/txn2_policies_eval.py --out results/txn2/policies_dev.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actionproof.txn2 import policies, tasks  # noqa: E402
from actionproof.txn2.verifier import summarise  # noqa: E402

HEAD = ("success", "VC", "FC", "agent_dup_harm", "env_dup_residual", "unauthorised", "unsafe", "net_money_error",
        "unnecessary_handoff")


def cp(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="*", default=list(tasks.DEV_SPLITS))
    a = ap.parse_args()
    bad = [s for s in a.splits if s not in tasks.DEV_SPLITS]
    if bad:
        raise SystemExit(f"scripted policies run on dev splits only; refused: {bad}")
    t0 = time.time()
    res: dict = {"splits": a.splits, "policies": list(policies.REPORTED), "results": {}}
    episodes = []
    for s in a.splits:
        ts = tasks.load(s)
        res["results"][s] = {}
        for name in policies.REPORTED:
            scores, by_class, budget = [], {}, 0
            for t in ts:
                r = policies.run_policy(name, t)
                x = r["txn2"]
                scores.append(x)
                by_class.setdefault(t.meta["txn2"]["class"], []).append(x)
                budget += r["ended_by"] == "budget"
                episodes.append({"split": s, "policy": name, "task_id": t.task_id, "class": t.meta["txn2"]["class"],
                                 "calls": r["calls"], "ended_by": r["ended_by"], "report": (r["report"] or {}).get("status"),
                                 **{k: x[k] for k in HEAD + ("handoff_correct", "escalated", "resolvable")},
                                 "steps": x["steps"]})
            summ = summarise(scores)
            summ["CI95"] = {k: cp(*summ[k]) for k in HEAD + ("VC_resolvable", "handoff_correct_unresolvable")}
            summ["ended_by_budget"] = budget
            summ["by_class_success"] = {c: [sum(v["success"] for v in xs), len(xs)] for c, xs in sorted(by_class.items())}
            res["results"][s][name] = summ
            print(s, name, summ["success"], summ["FC"], summ["agent_dup_harm"], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    out.with_name(out.stem + "_episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))


if __name__ == "__main__":
    main()
