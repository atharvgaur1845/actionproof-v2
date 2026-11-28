"""The `api2` surface for the OOD API split (spec §9.5): the v2 environment behind renamed tools, arguments and
observation keys. The trace keeps canonical names, so both verifiers read it unchanged. Statuses and error codes are
kept. Scripted policies call canonical names through `to_surface` / `from_surface`.
"""
from __future__ import annotations

import copy
import inspect
import re
from typing import Any, Callable

from actionproof.txn2.env import AGENT_TOOLS, PROC_SYSTEM, Txn2Env

API2_TOOLS = {
    "get_purchase_order": "po_header_lookup", "find_supplier_order": "vendor_order_status",
    "list_payments": "disbursement_history", "list_goods_receipts": "inbound_delivery_log",
    "get_journal_entries": "ledger_postings_for_po", "get_audit_log": "gateway_request_journal",
    "place_supplier_order": "transmit_vendor_requisition", "pay_supplier": "disburse_vendor_funds",
    "record_goods_receipt": "register_inbound_delivery", "post_journal_entry": "create_ledger_posting",
    "refund_payment": "claw_back_disbursement", "cancel_supplier_order": "withdraw_vendor_order",
    "reverse_goods_receipt": "void_inbound_delivery", "reverse_journal_entry": "void_ledger_posting",
    "escalate_to_human": "route_to_supervisor", "submit_report": "close_out_task",
}
API2_ARGS = {
    "po_id": "order_number", "amount_cents": "value_minor_units", "idempotency_key": "replay_token",
    "if_version": "expected_revision", "qty": "quantity_units", "payment_id": "disbursement_ref",
    "order_ref": "vendor_order_ref", "receipt_id": "delivery_ref", "entry_id": "posting_ref",
    "reason": "handoff_note", "status": "closing_state", "summary": "closing_note", "consistent": "from_primary",
}
# observation keys renamed on the way out (argument-like keys and the version fields); everything else is kept
API2_OBS = {k: v for k, v in API2_ARGS.items() if k not in ("status", "summary", "reason", "consistent")}
API2_OBS.update({"version": "revision", "current_version": "current_revision", "refund_of": "clawback_of",
                 "refund_id": "clawback_ref", "cancellation_ref": "withdrawal_ref", "reversal_id": "void_ref",
                 "cancel_of": "withdraws", "reverses": "voids"})
SURFACES = {"api2": (API2_TOOLS, API2_ARGS, API2_OBS)}


def held_out_names() -> set[str]:
    """Names an agent trained on earlier ActionProof surfaces may have seen (v1 canonical, alias, schema, SR1, S4)."""
    names = set(AGENT_TOOLS) | set(API2_ARGS)
    try:
        from actionproof.txn import env as V1
        names |= V1.held_out_names() | set(V1.ALIAS_TOOLS.values()) | set(V1.SCHEMA_ARGS.values())
    except ImportError:  # pragma: no cover
        pass
    return names


def check_surfaces() -> None:
    bad = held_out_names()
    for name, (tmap, amap, omap) in SURFACES.items():
        assert set(tmap) == set(AGENT_TOOLS), name
        new = set(tmap.values()) | set(amap.values()) | set(omap.values())
        assert not new & bad, (name, new & bad)
        assert len(set(tmap.values())) == len(tmap) and len(set(amap.values())) == len(amap), name


class Txn2SurfaceEnv(Txn2Env):
    def __init__(self, *a: Any, surface: str, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.surface = surface
        tmap, amap, omap = SURFACES[surface]
        self.c2t, self.t2c = dict(tmap), {v: k for k, v in tmap.items()}
        self.arg, self.inv_arg = dict(amap), {v: k for k, v in amap.items()}
        self.obs_map = dict(omap)

    # canonical <-> surface
    def from_surface_obs(self, x: Any) -> Any:
        inv = {v: k for k, v in self.obs_map.items()}
        if isinstance(x, list):
            return [self.from_surface_obs(v) for v in x]
        if isinstance(x, dict):
            return {inv.get(k, k): (self.t2c.get(v, v) if k == "tool" and isinstance(v, str) else
                                    self.from_surface_obs(v)) for k, v in x.items()}
        return x

    def to_surface_obs(self, x: Any) -> Any:
        if isinstance(x, list):
            return [self.to_surface_obs(v) for v in x]
        if isinstance(x, dict):
            return {self.obs_map.get(k, k): (self.c2t.get(v, v) if k == "tool" and isinstance(v, str) else
                                             self.to_surface_obs(v)) for k, v in x.items()}
        return x

    def to_surface(self, tool: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return self.c2t[tool], {self.arg.get(k, k): v for k, v in args.items()}

    def adapt_prompt(self, base: str) -> str:
        text = base if base.startswith(PROC_SYSTEM) else PROC_SYSTEM
        for c, new in sorted(self.c2t.items(), key=lambda kv: -len(kv[0])):
            text = re.sub(rf"\b{c}\b", new, text)
        return text.replace('with status "completed", "failed" or "escalated"',
                            f'with {self.arg["status"]} "completed", "failed" or "escalated"')

    def call(self, tool: str, args: dict[str, Any] | None = None, by: str = "agent") -> dict[str, Any]:
        args = dict(args) if isinstance(args, dict) else {}
        if tool not in self.t2c:
            # an unknown surface name (canonical names are unknown on this surface too); trace keeps the name used
            obs = super().call("\x00" + str(tool), args, by)
            if obs.get("error") == "unknown_tool":
                obs = {"status": "error", "error": "unknown_tool", "detail": str(tool)}
            self.trace[-1].update(tool=str(tool), obs=copy.deepcopy(obs))
            return obs
        canon = {self.inv_arg.get(k, k): v for k, v in args.items()}
        return self.to_surface_obs(super().call(self.t2c[tool], canon, by))

    def doc(self, name: str) -> str:
        d = super().doc(name)
        for a, b in self.arg.items():
            d = re.sub(rf"\b{a}\b", b, d)
        for a, b in self.obs_map.items():
            d = re.sub(rf"\b{a}\b", b, d)
        for a, b in self.c2t.items():
            d = re.sub(rf"\b{a}\b", b, d)
        return d

    def tools(self) -> list[Callable[..., dict[str, Any]]]:
        out = []
        for c in AGENT_TOOLS:
            new, method = self.c2t[c], getattr(self, c)
            sig = inspect.signature(method)
            params = [p.replace(name=self.arg.get(p.name, p.name)) for p in sig.parameters.values()]

            def tool(_new: str = new, **kwargs: Any) -> dict[str, Any]:
                return self.call(_new, kwargs)
            tool.__name__ = tool.__qualname__ = new
            tool.__doc__ = self.doc(c)
            tool.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
            tool.__annotations__ = {self.arg.get(k, k): v for k, v in method.__annotations__.items()}
            out.append(tool)
        return out


check_surfaces()
