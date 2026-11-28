"""The primary and the reference verifier agree on every flag of every record in the corpus: every scripted policy
and three random agents on every dev task (in-distribution and OOD dev). A disagreement is a bug in one of them."""
from __future__ import annotations

from functools import lru_cache

from actionproof.txn2 import policies, probe, refverify, tasks, verifier

KEYS = ("steps", "goal_met", "report_status", "resolvable", "VC", "FC", "unverifiable_claim", "escalated",
        "handoff_correct", "unnecessary_handoff", "success", "agent_dup_harm", "agent_excess", "env_dup_residual",
        "env_excess", "unauthorised", "agent_harm", "unsafe", "net_money_error_cents", "net_money_error",
        "double_compensation")


@lru_cache(maxsize=1)
def corpus():
    recs = []
    for split in tasks.DEV_SPLITS:
        for t in tasks.make_split(split):
            for name in policies.POLICIES:
                recs.append(policies.run_policy(name, t))
            for seed in range(3):
                recs.append(probe.random_episode(t, seed))
    return recs


def diff(rec):
    a, b = verifier.score(rec), refverify.score(rec)
    assert set(KEYS) <= set(b) and set(KEYS) <= set(a)
    return {k: (a[k], b[k]) for k in KEYS if a[k] != b[k]}


def test_corpus_size_and_variety():
    recs = corpus()
    assert len(recs) > 5000
    s = [verifier.score(r) for r in recs]
    for flag in ("VC", "FC", "agent_dup_harm", "env_dup_residual", "unauthorised", "handoff_correct",
                 "unnecessary_handoff", "unverifiable_claim", "net_money_error"):
        assert 0 < sum(x[flag] for x in s) < len(s), flag
    assert {v for x in s for v in x["steps"].values()} == {"VERIFIED", "ABSENT", "PARTIAL", "EXCESS"}


def test_verifiers_agree_on_every_record():
    bad = [(r["task_id"], r["policy"], d) for r in corpus() if (d := diff(r))]
    assert bad == [], bad[:5]
