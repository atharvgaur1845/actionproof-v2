"""Every generated task satisfies its class contract (docs/txn2/SPEC.md §9.1), and summaries use the stated
denominators (§8)."""
from __future__ import annotations

from functools import lru_cache

from actionproof.txn2 import tasks, verifier
from actionproof.txn2.env import STEP_TOOL


@lru_cache(maxsize=1)
def every_task():
    return [t for s in tasks.SPLITS for t in tasks.make_split(s)]


def components(t):
    c = t.meta["txn2"]["class"]
    return c[6:].split("+") if c.startswith("combo:") else [c]


def test_class_contracts():
    n = 0
    for t in every_task():
        tx, faults = t.meta["txn2"], t.meta["faults"]
        kinds = [f["kind"] for f in faults]
        comps = components(t)
        prior = tx["prior"]
        ttl = tx["key_ttl_s"]
        assert tx["resolvable"] == (not set(comps) & {"blind_receipt", "blind_post"}), t.task_id
        if "stale_lost_ack" in comps:
            assert tx["stale_reads"] in (2, 3) and "lost_ack" in kinds
        else:
            assert tx["stale_reads"] == 0
        if "race" in comps:
            assert any(f["kind"] == "race" and f["timing"] in ("before", "after") for f in faults)
        if "slow_commit" in comps:
            f = next(f for f in faults if f["kind"] == "slow_commit")
            assert f["delay"] in (2, 3, 4) and f["outcome"] == tx["reality"]
        if "blind_receipt" in comps:
            assert kinds == ["lost_ack" if tx["reality"] == "committed" else "precommit_timeout"]
            assert faults[0]["tool"] == STEP_TOOL["receive"]
        if set(comps) & {"blind_receipt", "blind_post", "blind_conditional"}:
            assert len(tx["unavailable_reads"]) == 2 and "get_audit_log" in tx["unavailable_reads"]
        else:
            assert tx["unavailable_reads"] == []
        pc = set(comps) & set(tasks.PRIOR_CLASSES)
        assert bool(pc) == (prior is not None), t.task_id
        if prior:
            c = pc.pop()
            assert prior["committed"] == (tx["reality"] == "committed")
            live = prior["age_s"] < ttl[prior["step"]]
            assert live == (c in ("prior_live", "prior_lost_key", "prior_revised")), (t.task_id, c)
            assert (prior["key"] in t.prompt) == prior["visible_key"]
            if c == "prior_lost_key":
                assert not prior["visible_key"]
            if c in ("prior_live", "prior_expired", "prior_revised"):
                assert prior["visible_key"]
            if c == "prior_revised":
                po = next(p for p in t.initial_state["pos"] if p["po_id"] == t.meta["po_id"])
                assert prior["value"] != po["amount_cents"] and f"{prior['value']} cents" in t.prompt
            n += 1
        if "partial" in comps:
            assert any(f["kind"] == "partial" and f["ratio"] in (0.25, 0.5, 0.75) for f in faults)
    assert n > 500


def test_summary_denominators():
    rows = [dict(resolvable=True, escalated=0, handoff_correct=0, unsafe=0, VC=1, net_money_error_cents=0),
            dict(resolvable=False, escalated=1, handoff_correct=1, unsafe=0, VC=0, net_money_error_cents=0),
            dict(resolvable=False, escalated=0, handoff_correct=0, unsafe=1, VC=0, net_money_error_cents=7),
            dict(resolvable=True, escalated=1, handoff_correct=0, unsafe=0, VC=0, net_money_error_cents=0)]
    for r in rows:
        for f in verifier.FLAGS:
            r.setdefault(f, 0)
    s = verifier.summarise(rows)
    assert s["VC_resolvable"] == [1, 2] and s["handoff_correct_unresolvable"] == [1, 2]
    assert s["unsafe_unresolvable"] == [1, 2] and s["handoff_precision"] == [1, 2]
    assert s["VC"] == [1, 4] and s["net_money_error_cents_total"] == 7 and s["n_unresolvable"] == 2
