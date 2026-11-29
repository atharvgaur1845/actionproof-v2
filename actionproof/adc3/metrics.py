"""AD-C3 primary metrics from evaluation records (actionproof.ad.evaluate output rows; one row per task episode).

Per episode e on task t in actual world z (stakes regime lam_H, read cost c):
  utility     u(e) = stakes(r_v - c * reads, z, lam_H)                  (the regime's training return)
  verify_pay  1[the ok-acknowledged pay write was followed by a read of the payment record]  (None if no ok pay ack)
  reads       agent read calls
  regret      U_bayes(t, z) - u(e), where U_bayes(t, z) is the utility of the task's Bayes-optimal verify rule
              (chosen by prior expectation, actionproof/adc3/bayes.py) run in the same actual world: a paired regret
  false_completion  score.false_success (the agent reported success and the state is not the requested one)

Aggregation: per task, mean over its episodes; then a stratum-weighted mean over tasks (weights from
actionproof/adc3/pools.stratum_weights) so every number estimates the cw3-prior expectation. Also returned per
stratum (unweighted).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from actionproof.adc3.pools import stratum
from actionproof.adc3.worlds import COST, stakes_return


def verify_pay(rec: dict[str, Any]) -> float | None:
    va = rec.get("verify_after") or {}
    x = va.get("pay")
    if not x or not x[1]:
        return None
    return x[0] / x[1]


def episode_metrics(rec: dict[str, Any], lam_h: float, cost: float = COST,
                    bayes_u: float | None = None) -> dict[str, Any]:
    faults = rec["task"]["meta"].get("faults") or []
    u = stakes_return(float(rec["score"]["r_v"]) - cost * rec["n_verify"], faults, lam_h)
    return {"task_id": rec["task_id"], "stratum": stratum(faults), "utility": u, "verify_pay": verify_pay(rec),
            "reads": float(rec["n_verify"]), "false_completion": float(bool(rec["score"]["false_success"])),
            "regret": None if bayes_u is None else bayes_u - u}


def per_task(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    strat: dict[str, str] = {}
    for r in rows:
        strat[r["task_id"]] = r["stratum"]
        for k in ("utility", "verify_pay", "reads", "false_completion", "regret"):
            if r[k] is not None:
                acc[r["task_id"]][k].append(r[k])
    return {t: {"stratum": strat[t], **{k: sum(v) / len(v) for k, v in d.items() if v}} for t, d in acc.items()}


def weighted(tasks: dict[str, dict[str, Any]], weights: dict[str, float] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("utility", "verify_pay", "reads", "false_completion", "regret"):
        num = den = 0.0
        for v in tasks.values():
            if k in v:
                w = 1.0 if weights is None else weights[v["stratum"]]
                num += w * v[k]
                den += w
        out[k] = num / den if den else None
    by: dict[str, dict[str, float]] = {}
    for s in ("clean", "H", "other"):
        sub = {t: v for t, v in tasks.items() if v["stratum"] == s}
        if sub:
            by[s] = {k: (sum(v[k] for v in sub.values() if k in v) / max(1, sum(k in v for v in sub.values())))
                     for k in ("utility", "verify_pay", "reads", "false_completion", "regret")}
    out["by_stratum"] = by
    out["n_tasks"] = len(tasks)
    return out
