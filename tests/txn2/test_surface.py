"""The api2 surface renames every name, keeps semantics, and rejects canonical names."""
from __future__ import annotations

from actionproof.txn2 import policies, surface, tasks
from actionproof.txn2.adapter import make_env_txn2


def test_surface_names_are_new():
    surface.check_surfaces()


def test_round_trip_matches_canonical():
    for t in tasks.make_split("txn2_dev_ood_api")[:30]:
        on_surface = policies.run_policy("B4", t)
        env = make_env_txn2(t, "c", surface=False)
        a = policies.Agent(env, t)
        try:
            policies.POLICIES["B4"](a)
        except policies.BudgetExceeded:
            pass
        assert [(c["tool"], c["args"]) for c in env.trace] == [(c["tool"], c["args"]) for c in on_surface["trace"]]


def test_canonical_names_rejected_on_surface():
    t = tasks.make_split("txn2_dev_ood_api")[0]
    env = make_env_txn2(t, "s")
    assert env.call("list_payments", {"po_id": t.meta["po_id"]})["error"] == "unknown_tool"
    o = env.call("disbursement_history", {"order_number": t.meta["po_id"], "from_primary": True})
    assert o["status"] == "ok" and "revision" in o and "payments" in o
    names = [f.__name__ for f in env.tools()]
    assert "disburse_vendor_funds" in names and "pay_supplier" not in names
    doc = next(f for f in env.tools() if f.__name__ == "disburse_vendor_funds").__doc__
    assert "2 hours" in doc and "replay_token:" in doc and "idempotency_key:" not in doc
    assert "close_out_task" in env.adapt_prompt("x") and "submit_report" not in env.adapt_prompt("x")
