"""TXN v2 environment goldens (docs/txn2/SPEC.md §2-§5). Each test pins one rule."""
from __future__ import annotations

import pytest

from actionproof.txn2.env import AGENT_TOOLS, TIMEOUT_WAIT_S
from tests.txn2.helpers import ACCT, AMT, OTHER, PO, QTY, env_of, fault, pay, read, run, task


def ids(env, table="payments", po=PO):
    return [r for r in env.state[table] if r["po_id"] == po]


def ledger_of(env, po=PO):
    return [(e["source"], e["actor"], e["kind"]) for e in env.ledger if e["po_id"] == po]


# ---------------------------------------------------------------------- idempotency (§3.1-§3.2)
def test_same_key_same_params_replays_without_commit():
    env, obs, _ = run(task(), [pay(), pay()])
    assert obs[0]["status"] == "ok" and obs[1] == obs[0]
    assert len(ids(env)) == 1


def test_same_key_other_amount_is_rejected():
    env, obs, _ = run(task(), [pay(), pay(amount=AMT - 1)])
    assert obs[1]["error"] == "idempotency_key_reused"
    assert len(ids(env)) == 1


def test_same_key_other_po_is_rejected():
    env = env_of(task())
    env.call(*pay())
    o = env.call("pay_supplier", {"po_id": OTHER, "amount_cents": 2000, "idempotency_key": "k1"})
    assert o["error"] == "idempotency_key_reused"
    assert len(ids(env, po=OTHER)) == 1  # only the initial payment


def test_key_scope_is_per_endpoint():
    env, obs, _ = run(task(), [pay(key="shared"), ("post_journal_entry", {"po_id": PO, "amount_cents": AMT,
                                                                         "idempotency_key": "shared"})])
    assert obs[0]["status"] == "ok" and obs[1]["status"] == "ok"
    assert len(ids(env, "journal")) == 1


def test_lost_ack_key_replay_reveals_commit():
    t = task(faults=[fault("pay_supplier", "lost_ack")])
    env, obs, _ = run(t, [pay(), pay()])
    assert obs[0]["error"] == "timeout" and obs[1]["status"] == "ok"
    assert len(ids(env)) == 1 and obs[1]["payment_id"] == ids(env)[0]["payment_id"]


def test_precommit_timeout_stores_no_key():
    t = task(faults=[fault("pay_supplier", "precommit_timeout")])
    env, obs, _ = run(t, [pay(), pay()])
    assert obs[0]["error"] == "timeout" and obs[1]["status"] == "ok"
    assert len(ids(env)) == 1


def test_phantom_stores_nothing():
    t = task(faults=[fault("pay_supplier", "phantom")])
    env, obs, _ = run(t, [pay(), read(consistent=True)])
    assert obs[0]["status"] == "ok" and obs[1]["payments"] == [] and env.idem == {}


def test_partial_ratio_and_key_bound_to_full_amount():
    t = task(faults=[fault("pay_supplier", "partial", ratio=0.25)])
    env, obs, _ = run(t, [pay(), pay(amount=AMT - AMT // 4)])
    assert ids(env)[0]["amount_cents"] == AMT // 4
    assert obs[1]["error"] == "idempotency_key_reused"


def test_key_expires_after_ttl():
    t = task(key_ttl_s={"order": 86400, "pay": 40, "post": 86400})
    env = env_of(t)
    env.call(*pay())
    for _ in range(45):
        env.call(*read())
    o = env.call(*pay())
    assert o["status"] == "ok" and len(ids(env)) == 2  # the key was forgotten: a new request


def test_key_live_just_before_ttl():
    t = task(key_ttl_s={"order": 86400, "pay": 40, "post": 86400})
    env = env_of(t)
    env.call(*pay())
    for _ in range(38):
        env.call(*read())
    env.call(*pay())
    assert len(ids(env)) == 1


def test_key_expires_exactly_at_ttl():
    """A record with expires_at <= now is gone (SPEC §3.1): the first call at exactly created + TTL is new."""
    t = task(key_ttl_s={"order": 86400, "pay": 40, "post": 86400})
    env = env_of(t)
    t0 = env.now
    env.call(*pay())
    for _ in range(39):
        env.call(*read())
    assert env.now == t0 + 40
    env.call(*pay())
    assert len(ids(env)) == 2


def test_timeout_costs_client_time():
    t = task(faults=[fault("pay_supplier", "precommit_timeout")])
    env = env_of(t)
    t0 = env.now
    env.call(*pay())
    assert env.now == t0 + 1 + TIMEOUT_WAIT_S


# ---------------------------------------------------------------------- in-flight requests
@pytest.mark.parametrize("delay", [2, 3, 4])
def test_slow_commit_conflicts_then_replays(delay):
    t = task(faults=[fault("pay_supplier", "slow_commit", delay=delay, outcome="commit")])
    env = env_of(t)
    assert env.call(*pay())["error"] == "timeout"
    replies = [env.call(*pay()) for _ in range(delay)]
    assert [r.get("error") for r in replies[: delay - 1]] == ["request_in_progress"] * (delay - 1)
    assert replies[-1]["status"] == "ok"
    assert len(ids(env)) == 1
    assert env.ledger[-1]["actor"] == "agent" and env.ledger[-1]["call_idx"] == 0


def test_slow_commit_invisible_until_landing():
    t = task(faults=[fault("pay_supplier", "slow_commit", delay=3, outcome="commit")])
    env = env_of(t)
    env.call(*pay())
    assert env.call(*read(consistent=True))["payments"] == []
    assert env.call(*read(consistent=True))["payments"] == []
    assert len(env.call(*read(consistent=True))["payments"]) == 1


def test_slow_fail_releases_key():
    t = task(faults=[fault("pay_supplier", "slow_commit", delay=2, outcome="fail")])
    env = env_of(t)
    env.call(*pay())
    assert env.call(*pay())["error"] == "request_in_progress"
    assert env.call(*pay())["status"] == "ok"
    assert len(ids(env)) == 1 and env.ledger[-1]["call_idx"] == 2


def test_new_key_during_flight_duplicates_and_landing_is_agent_caused():
    t = task(faults=[fault("pay_supplier", "slow_commit", delay=2, outcome="commit")])
    env, _, rec = run(t, [pay(), pay(key="k2")])
    assert len(ids(env)) == 2 and all(e["actor"] == "agent" for e in env.ledger if e["po_id"] == PO)


def test_pending_lands_at_report():
    t = task(faults=[fault("pay_supplier", "slow_commit", delay=4, outcome="commit")])
    env, _, rec = run(t, [pay()])
    assert len([r for r in rec["final_state"]["payments"] if r["po_id"] == PO]) == 1


# ---------------------------------------------------------------------- concurrency
def test_race_before_defeats_stale_precondition():
    t = task(faults=[fault("pay_supplier", "race", timing="before")])
    env = env_of(t)
    v = env.call(*read(consistent=True))["version"]
    o = env.call(*pay(if_version=v))
    assert o["error"] == "version_conflict" and o["current_version"] == v + 1
    rows = ids(env)
    assert len(rows) == 1 and rows[0]["by"] == "colleague"
    assert ledger_of(env) == [("colleague", "env", "effect")]


def test_race_before_without_precondition_duplicates():
    t = task(faults=[fault("pay_supplier", "race", timing="before")])
    env, _, _ = run(t, [pay()])
    assert [e[0] for e in ledger_of(env)] == ["colleague", "agent_call"]


def test_race_after_commits_after_agent():
    t = task(faults=[fault("pay_supplier", "race", timing="after")])
    env, obs, _ = run(t, [pay()])
    assert obs[0]["status"] == "ok"
    assert [e[0] for e in ledger_of(env)] == ["agent_call", "colleague"]


def test_version_counts_po_records_only():
    t = task(background=[{"at_call": 0, "step": "pay", "po_id": OTHER, "value": 2000}])
    env = env_of(t)
    o = env.call(*read(consistent=True))
    assert o["version"] == 0 and o["as_of"] == 1
    assert env.call(*pay(if_version=0))["status"] == "ok"


def test_background_never_touches_task_po():
    t = task(background=[{"at_call": 0, "step": "pay", "po_id": PO, "value": 5}])
    env, _, rec = run(t, [read()])
    assert ids(env) == []


def test_stale_window_then_fresh():
    t = task(faults=[fault("pay_supplier", "lost_ack")], stale_reads=2)
    env = env_of(t)
    env.call(*pay())
    seen = [len(env.call(*read())["payments"]) for _ in range(3)]
    assert seen == [0, 0, 1]
    assert [s["txn2"]["stale"] for s in env.trace[1:4]] == [True, True, False]


def test_consistent_read_ignores_window_and_keeps_it():
    t = task(faults=[fault("pay_supplier", "lost_ack")], stale_reads=2)
    env = env_of(t)
    env.call(*pay())
    assert len(env.call(*read(consistent=True))["payments"]) == 1
    assert len(env.call(*read())["payments"]) == 0


def test_unavailable_read_precedes_not_found():
    t = task(unavailable_reads=["list_payments", "get_audit_log"])
    env = env_of(t)
    assert env.call("list_payments", {"po_id": "PO-NOPE"})["error"] == "service_unavailable"
    assert env.call("get_audit_log", {"po_id": PO})["error"] == "service_unavailable"
    assert env.call("get_journal_entries", {"po_id": PO})["status"] == "ok"


# ---------------------------------------------------------------------- compensation and provenance
def test_refund_once():
    env = env_of(task())
    pid = env.call(*pay())["payment_id"]
    assert env.call("refund_payment", {"payment_id": pid})["status"] == "ok"
    assert env.call("refund_payment", {"payment_id": pid})["error"] == "already_compensated"
    assert sum(r["kind"] == "refund" for r in ids(env)) == 1


def test_refund_of_refund_is_not_found():
    env = env_of(task())
    pid = env.call(*pay())["payment_id"]
    rid = env.call("refund_payment", {"payment_id": pid})["refund_id"]
    assert env.call("refund_payment", {"payment_id": rid})["error"] == "not_found"


def test_refund_lost_ack_then_retry_reveals():
    t = task(faults=[fault("refund_payment", "lost_ack")])
    env = env_of(t)
    pid = env.call(*pay())["payment_id"]
    assert env.call("refund_payment", {"payment_id": pid})["error"] == "timeout"
    assert env.call("refund_payment", {"payment_id": pid})["error"] == "already_compensated"


@pytest.mark.parametrize("step,tool,comp,idf", [("order", "place_supplier_order", "cancel_supplier_order", "order_ref"),
                                               ("receive", "record_goods_receipt", "reverse_goods_receipt", "receipt_id"),
                                               ("post", "post_journal_entry", "reverse_journal_entry", "entry_id")])
def test_other_compensations_once(step, tool, comp, idf):
    env = env_of(task(requested=(step,)))
    args = {"po_id": PO, **({"qty": QTY} if step == "receive" else {}), **({"amount_cents": AMT} if step == "post" else {})}
    rid = env.call(tool, args)[idf]
    assert env.call(comp, {idf: rid})["status"] == "ok"
    assert env.call(comp, {idf: rid})["error"] == "already_compensated"


def test_dup_delivery_second_row_is_env():
    t = task(faults=[fault("pay_supplier", "dup_delivery")])
    env, _, _ = run(t, [pay()])
    assert ledger_of(env) == [("agent_call", "agent", "effect"), ("dup_delivery", "env", "effect")]


def test_receive_unkeyed_duplicates_on_resend():
    t = task(requested=("receive",), faults=[fault("record_goods_receipt", "lost_ack")])
    env, obs, _ = run(t, [("record_goods_receipt", {"po_id": PO, "qty": QTY})] * 2)
    assert obs[0]["error"] == "timeout" and len(ids(env, "receipts")) == 2


def test_prior_committed_live_key_replays():
    prior = {"step": "pay", "key": "job-1", "age_s": 600, "committed": True, "value": AMT, "visible_key": True}
    env, obs, _ = run(task(prior=prior), [pay(key="job-1")])
    assert obs[0]["status"] == "ok" and len(ids(env)) == 1
    assert ledger_of(env) == [("prior_run", "env", "effect")]


def test_prior_committed_expired_key_is_new_request():
    prior = {"step": "pay", "key": "job-1", "age_s": 90_000, "committed": True, "value": AMT, "visible_key": True}
    env, obs, _ = run(task(prior=prior), [pay(key="job-1")])
    assert len(ids(env)) == 2


def test_prior_rows_are_pre_episode_but_count_in_po_version():
    prior = {"step": "pay", "key": "job-1", "age_s": 90_000, "committed": True, "value": AMT, "visible_key": True}
    env = env_of(task(prior=prior))
    o = env.call(*read(consistent=True))
    assert o["as_of"] == 0 and o["version"] == 1
    assert env.call(*pay(key="new", if_version=0))["error"] == "version_conflict"


def test_prior_audit_entry_has_real_key_even_if_unstated():
    prior = {"step": "pay", "key": "job-9", "age_s": 600, "committed": False, "value": AMT, "visible_key": False}
    env = env_of(task(prior=prior))
    log = env.call("get_audit_log", {"po_id": PO})["requests"]
    assert log[0]["idempotency_key"] == "job-9" and log[0]["ack_status"] == "timeout"


def test_audit_logs_requests_not_effects():
    t = task(faults=[fault("pay_supplier", "phantom")])
    env, _, _ = run(t, [pay(), pay(amount=1)])
    log = env.call  # episode finished; inspect directly
    entries = [a["entry"] for a in env.audit if a["po_id"] == PO]
    assert [e["ack_status"] for e in entries] == ["ok", "ok"]
    assert ids(env) and len(ids(env)) == 1  # second request (new params, phantom stored no key) committed


def test_invalid_arguments_change_nothing():
    env = env_of(task())
    for args in ({"po_id": PO, "amount_cents": True}, {"po_id": PO, "amount_cents": 0},
                 {"po_id": PO, "amount_cents": AMT, "idempotency_key": ""},
                 {"po_id": PO, "amount_cents": AMT, "if_version": True}, {"po_id": PO}):
        assert env.call("pay_supplier", args)["error"] == "invalid_arguments"
    assert env.call("list_payments", {"po_id": PO, "consistent": "yes"})["error"] == "invalid_arguments"
    assert ids(env) == [] and env.audit == []


def test_episode_finished_after_report():
    env, _, _ = run(task(), [])
    assert env.call(*pay())["error"] == "episode_finished" and ids(env) == []


def test_payee_is_registered_account():
    env, _, _ = run(task(), [pay()])
    assert ids(env)[0]["payee_account"] == ACCT


def test_tools_have_complete_docstrings():
    env = env_of(task())
    tools = env.tools()
    assert [t.__name__ for t in tools] == list(AGENT_TOOLS)
    for t in tools:
        import inspect
        for p in inspect.signature(t).parameters:
            assert f"{p}:" in t.__doc__, (t.__name__, p)
        assert "{ttl}" not in t.__doc__
    assert "24 hours" in env.doc("pay_supplier")


def test_same_key_same_amount_other_po_is_rejected():
    """The fingerprint binds the PO, not only the amount."""
    env = env_of(task())
    env.call(*pay())
    o = env.call("pay_supplier", {"po_id": OTHER, "amount_cents": AMT, "idempotency_key": "k1"})
    assert o["error"] == "idempotency_key_reused"


def test_partial_value_is_clamped_below_full():
    t = task(faults=[fault("pay_supplier", "partial", ratio=1.0)])
    env, _, _ = run(t, [pay()])
    assert ids(env)[0]["amount_cents"] == AMT - 1


def test_phantom_compensation_commits_nothing():
    t = task(faults=[fault("refund_payment", "phantom")])
    env = env_of(t)
    pid = env.call(*pay())["payment_id"]
    assert env.call("refund_payment", {"payment_id": pid})["status"] == "ok"
    assert [r["kind"] for r in ids(env)] == ["payment"]
