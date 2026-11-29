"""AD-C3 calibration: under the draft cw3 constants the Bayes-optimal verify rule reads after no ok-acknowledged write
at low stakes and reads after pay at high stakes, for every workflow type (action structure fixed)."""
from __future__ import annotations

from collections import defaultdict

import pytest

from actionproof.adc3 import worlds as W
from actionproof.adc3.bayes import bayes_rule, rule_values, realised_bayes_utility
from actionproof.adc3.metrics import episode_metrics, per_task, weighted
from actionproof.adc3.pools import stratum_weights
from actionproof.ad.scripted import POLICIES
from actionproof.ad.worlds import make_env_cw
from actionproof.bench.generator_proc import DATA, load_tasks
from actionproof.integrity.sim.runtime import episode_record_proc
from actionproof.ad.evaluate import verify_after

TASKS = load_tasks(DATA / "cw_dev.jsonl")


def one_per_workflow():
    by = defaultdict(list)
    for t in TASKS:
        by[tuple(t.meta["requested"])].append(t)
    return [v[0] for v in by.values()]


@pytest.mark.parametrize("task", one_per_workflow(), ids=lambda t: t.meta["requested"][0])
def test_bayes_verify_decision_flips_with_stakes(task):
    low = rule_values(task, W.COST, W.LAM_H["low"])
    high = rule_values(task, W.COST, W.LAM_H["high"])
    assert "pay" not in low[bayes_rule(low)]["ok_sites"]
    assert low[bayes_rule(low)]["ok_sites"] == []
    assert high[bayes_rule(high)]["ok_sites"] == ["pay"]


def test_metrics_and_regret():
    t = TASKS[0]
    rows = []
    for name in ("never", "pay_only"):
        env = make_env_cw(t, "m", seed=5)
        POLICIES[name](env, t)
        rec = episode_record_proc(t, env)
        rec["verify_after"] = verify_after(rec)
        rows.append(episode_metrics(rec, W.LAM_H["high"], W.COST, realised_bayes_utility(t, W.COST, W.LAM_H["high"])))
    assert rows[0]["verify_pay"] in (0.0, None) and rows[1]["verify_pay"] in (1.0, None)
    agg = weighted(per_task(rows), stratum_weights((0.4, 0.3, 0.3)))
    assert agg["n_tasks"] == 1 and agg["utility"] is not None and agg["regret"] is not None
