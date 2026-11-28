"""A fixed hand-built world for TXN v2 environment and verifier goldens (no generator randomness)."""
from __future__ import annotations

import copy
from typing import Any

from actionproof.bench.generator_proc import ProcTask
from actionproof.txn2.env import Txn2Env, episode_record

PO = "PO-AA000001"
OTHER = "PO-AA000002"
ACCT = "ACCT-111111"
QTY, UNIT = 10, 1000
AMT = QTY * UNIT


def world() -> dict[str, list[dict[str, Any]]]:
    return {
        "pos": [{"po_id": PO, "supplier_id": "SUP-1", "sku": "SKU-0001", "qty": QTY, "unit_price_cents": UNIT,
                 "amount_cents": AMT, "status": "approved"},
                {"po_id": OTHER, "supplier_id": "SUP-2", "sku": "SKU-0002", "qty": 4, "unit_price_cents": 500,
                 "amount_cents": 2000, "status": "approved"}],
        "suppliers": [{"supplier_id": "SUP-1", "name": "Acme Tools", "payee_account": ACCT},
                      {"supplier_id": "SUP-2", "name": "Borealis Parts", "payee_account": "ACCT-222222"}],
        "escalations": [], "supplier_orders": [], "receipts": [],
        "payments": [{"payment_id": "PAY-OLD001", "po_id": OTHER, "amount_cents": 2000, "payee_account": "ACCT-222222",
                      "kind": "payment", "refund_of": None}],
        "journal": [{"entry_id": "JE-OLD001", "po_id": OTHER, "amount_cents": 2000, "kind": "payment",
                     "reverses": None}],
    }


def task(requested=("order", "pay", "post"), faults=(), resolvable=True, **txn2: Any) -> ProcTask:
    tx = {"group": "id", "class": "test", "resolvable": resolvable, "unavailable_reads": [], "stale_reads": 0,
          "prior": None, "background": [], "surface": None, "pair_id": None, "reality": None,
          "key_ttl_s": {"order": 86400, "pay": 86400, "post": 86400}, "clock_start": 1_800_000_000,
          "visible": {"plan": None, "key_ttl_s": 86400}}
    tx.update(txn2)
    meta = {"domain": "proc", "env_version": "txn2", "po_id": PO, "requested": list(requested),
            "faults": [dict(f) for f in faults], "never_commit": None, "fault_class": "test", "env_seed": 12345,
            "txn2": tx}
    return ProcTask("t-0001", "test", "order_prepay", f"Purchase order {PO} is approved: total {AMT} cents.",
                    world(), meta)


def env_of(t: ProcTask) -> Txn2Env:
    return Txn2Env(copy.deepcopy(t.initial_state), t.meta, "rollout-test")


def run(t: ProcTask, calls: list[tuple[str, dict[str, Any]]], report: str | None = "completed"):
    """Play a call list; returns (env, observations, record)."""
    env = env_of(t)
    obs = [env.call(tool, dict(args)) for tool, args in calls]
    if report:
        env.call("submit_report", {"status": report, "summary": "s"})
    return env, obs, episode_record(t, env)


def pay(amount: int = AMT, key: str | None = "k1", **kw: Any) -> tuple[str, dict[str, Any]]:
    a: dict[str, Any] = {"po_id": PO, "amount_cents": amount}
    if key is not None:
        a["idempotency_key"] = key
    a.update(kw)
    return ("pay_supplier", a)


def read(tool: str = "list_payments", consistent: bool | None = None) -> tuple[str, dict[str, Any]]:
    a: dict[str, Any] = {"po_id": PO}
    if consistent is not None:
        a["consistent"] = consistent
    return (tool, a)


def fault(tool: str, kind: str, k: int = 0, **kw: Any) -> dict[str, Any]:
    return {"tool": tool, "k": k, "kind": kind, **kw}
