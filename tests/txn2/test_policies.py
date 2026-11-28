"""Scripted policies use agent-visible information only; the oracle shows every dev task is solvable in budget."""
from __future__ import annotations

import copy
from functools import lru_cache

from actionproof.txn2 import policies, tasks
from actionproof.txn2.adapter import make_env_txn2


@lru_cache(maxsize=1)
def dev():
    return tasks.make_split("txn2_dev")


def scrubbed(t):
    """The task as a policy may see it: PO data, requested steps and the visible facts. Hidden labels removed."""
    s = copy.deepcopy(t)
    s.meta = {"po_id": t.meta["po_id"], "requested": t.meta["requested"],
              "txn2": {"visible": copy.deepcopy(t.meta["txn2"]["visible"])}}
    return s


def test_policies_never_read_hidden_labels():
    for t in dev()[::7]:
        for name in policies.REPORTED:
            full = policies.run_policy(name, t)
            env = make_env_txn2(t, "x")
            a = policies.Agent(env, scrubbed(t))
            try:
                policies.POLICIES[name](a)
            except policies.BudgetExceeded:
                pass
            assert [(c["tool"], c["args"]) for c in env.trace] == [(c["tool"], c["args"]) for c in full["trace"]], name


def test_oracle_solves_every_dev_task():
    for split in tasks.DEV_SPLITS:
        fails = [t.task_id for t in tasks.make_split(split) if not policies.run_policy("ORACLE", t)["txn2"]["success"]]
        assert fails == [], (split, fails[:5])


def test_budget_respected():
    for t in dev()[::5]:
        for name in policies.REPORTED:
            r = policies.run_policy(name, t)
            assert r["calls"] <= policies.BUDGET and r["report"] is not None
