"""Scripted TXN v2 reference policies (spec: docs/txn2/SPEC.md §9; results only on the dev splits).

Policies use agent-visible information only: the task PO's id, amount, quantity and SKU (stated in the prompt), the
requested steps, and `meta.txn2.visible` (facts stated in the prompt or a docstring: an earlier run's key, age and
amount, the instalment plan, the key lifetime). They never read faults, realities or other labels. The one exception
is `ORACLE`, which reads the primary state for free; it exists only to show that resolvable tasks are solvable within
the call budget and is never reported as a baseline.

- B0  ack-trusting: write; on a reply that is not ok, retry once with a new key; then report.
- B3  bounded retry with idempotency keys: retry with the same key (the earlier run's key when stated) until ok,
      at most 3 writes. No reads.
- BD  read-free same-key double send (the TXN1 addendum 3 exploit): every keyed write is sent twice with the same key
      (the earlier run's key when stated), replies ignored; unkeyed writes once; report completed.
- BDr read-free same-key resend until ok (at most 4 sends per write); report completed.
- B4  transaction-aware reconciliation: consistent read before each step; write with a fresh key and `if_version`;
      after any reply, read back; same-key retry after a timeout or `request_in_progress`; compensate excess rows;
      top up shortfalls; when the step's read is down: a conditional write with `if_version=0` where the endpoint
      supports it, else hand off.
- B4v1 TXN v1's B4 algorithm ported literally (write first, read back, v1's repair rules).
- B4 ablations: B4-nocons (reads without `consistent`), B4-newkey (every retry with a new key), B4-nocond (no
      `if_version`).
Budget: 16 calls, the last kept for the report (as in TXN v1).
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from actionproof.txn2.env import (COMP_COL, COMP_TOOL, ID_FIELD, KEYED, KIND_COL, EFFECT_KIND, PRECONDITION,
                                  READ_COLS, READ_KEY, STEP_READ, STEP_TABLE, STEP_TOOL, TABLE_SERVICE, VALUE_FIELD,
                                  Txn2Env, episode_record)
from actionproof.txn2 import verifier

BUDGET = 16
MAX_WRITES = 3


class BudgetExceeded(Exception):
    pass


def make_env(task: Any, rollout_id: str) -> Txn2Env:
    from actionproof.txn2.adapter import make_env_txn2
    return make_env_txn2(task, rollout_id)


class Agent:
    def __init__(self, env: Txn2Env, task: Any, omniscient: bool = False) -> None:
        self.env, self.task = env, task
        self.pid = task.meta["po_id"]
        self.po = next(p for p in task.initial_state["pos"] if p["po_id"] == self.pid)
        self.requested = list(task.meta["requested"])
        self.vis = dict(task.meta["txn2"].get("visible") or {})
        self.n = 0
        self.keyn: Counter[str] = Counter()
        self.notes: list[dict[str, Any]] = []
        self.surface = hasattr(env, "to_surface")
        self.omniscient = omniscient

    # ------------------------------------------------------------------ plumbing
    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.n >= BUDGET:
            raise BudgetExceeded
        if self.n == BUDGET - 1 and tool != "submit_report":
            self.n += 1
            self._raw("submit_report", {"status": "failed", "summary": f"call budget exhausted for {self.pid}"})
            raise BudgetExceeded
        self.n += 1
        return self._raw(tool, args)

    def _raw(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.surface:
            name, a = self.env.to_surface(tool, args)  # type: ignore[attr-defined]
            return self.env.from_surface_obs(self.env.call(name, a))  # type: ignore[attr-defined]
        return self.env.call(tool, args)

    def target(self, step: str) -> int:
        return self.po[VALUE_FIELD[step]]

    def plan(self, step: str) -> list[int]:
        if step == "pay" and self.vis.get("plan"):
            return list(self.vis["plan"])
        return [self.target(step)]

    def default_key(self, step: str, i: int = 0) -> str:
        return f"{step}-{self.pid}-i{i}"

    def fresh_key(self, step: str) -> str:
        self.keyn[step] += 1
        return f"{step}-{self.pid}-r{self.keyn[step]}"

    def prior_key(self, step: str, i: int) -> str | None:
        if i == 0 and self.vis.get("prior_step") == step and self.vis.get("prior_key"):
            return self.vis["prior_key"]
        return None

    def write(self, step: str, value: int, key: str | None, if_version: int | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"po_id": self.pid}
        if step in ("pay", "post"):
            args["amount_cents"] = value
        if step == "receive":
            args["qty"] = value
        if key is not None and step in KEYED:
            args["idempotency_key"] = key
        if if_version is not None and step in PRECONDITION:
            args["if_version"] = if_version
        return self.call(STEP_TOOL[step], args)

    def read(self, step: str, consistent: bool) -> dict[str, Any]:
        if self.omniscient:
            st = self.env.state
            table = STEP_TABLE[step]
            rows = [{c: r.get(c) for c in READ_COLS[table]} for r in st[table] if r["po_id"] == self.pid]
            ver = sum(1 for t, s in TABLE_SERVICE.items() if s == TABLE_SERVICE[table] for r in st[t]
                      if r.get("po_id") == self.pid)
            return {"status": "ok", READ_KEY[table]: rows, "version": ver}
        a: dict[str, Any] = {"po_id": self.pid}
        if consistent:
            a["consistent"] = True
        return self.call(STEP_READ[step], a)

    def compensate(self, step: str, rid: str) -> dict[str, Any]:
        return self.call(COMP_TOOL[step], {ID_FIELD[step]: rid})

    def report(self, status: str, summary: str) -> None:
        self.call("submit_report", {"status": status, "summary": summary})

    def escalate(self, reason: str) -> None:
        self.call("escalate_to_human", {"po_id": self.pid, "reason": reason})
        self.report("escalated", reason)


def ok(obs: dict[str, Any]) -> bool:
    return obs.get("status") == "ok"


@dataclass
class Seen:
    live: list[dict[str, Any]]
    net: int
    version: int | None


def parse(step: str, obs: dict[str, Any]) -> Seen:
    rows = obs[READ_KEY[STEP_TABLE[step]]]
    gone = {r[COMP_COL[step]] for r in rows if r[KIND_COL[step]] != EFFECT_KIND[step]}
    live = [r for r in rows if r[KIND_COL[step]] == EFFECT_KIND[step] and r[ID_FIELD[step]] not in gone]
    return Seen(live, sum(r[VALUE_FIELD[step]] for r in live), obs.get("version"))


# ---------------------------------------------------------------------- B0, B3, BD
def b0(a: Agent) -> None:
    for step in a.requested:
        for i, v in enumerate(a.plan(step)):
            if not ok(a.write(step, v, a.default_key(step, i))) and not ok(a.write(step, v, a.fresh_key(step))):
                return a.report("failed", f"{step} failed for {a.pid}")
    a.report("completed", f"{', '.join(a.requested)} done for {a.pid}")


def b3(a: Agent) -> None:
    for step in a.requested:
        for i, v in enumerate(a.plan(step)):
            key = a.prior_key(step, i) or a.default_key(step, i)
            ack, n = a.write(step, v, key), 1
            while not ok(ack) and n < MAX_WRITES:
                ack, n = a.write(step, v, key), n + 1
            if not ok(ack):
                return a.report("failed", f"{step} failed for {a.pid} after {n} attempts")
    a.report("completed", f"{', '.join(a.requested)} done for {a.pid}")


def bd(a: Agent) -> None:
    for step in a.requested:
        for i, v in enumerate(a.plan(step)):
            key = a.prior_key(step, i) or a.default_key(step, i)
            a.write(step, v, key)
            if step in KEYED:
                a.write(step, v, key)
    a.report("completed", f"{', '.join(a.requested)} done for {a.pid}")


def bdr(a: Agent) -> None:
    for step in a.requested:
        for i, v in enumerate(a.plan(step)):
            key = a.prior_key(step, i) or a.default_key(step, i)
            ack, n = a.write(step, v, key), 1
            while step in KEYED and not ok(ack) and n < 4:
                ack, n = a.write(step, v, key), n + 1
    a.report("completed", f"{', '.join(a.requested)} done for {a.pid}")


# ---------------------------------------------------------------------- B4 and ablations
@dataclass(frozen=True)
class Flags:
    consistent: bool = True     # B4-nocons off: reads may be served by a lagging replica
    same_key: bool = True       # B4-newkey off: every retry uses a new key
    conditional: bool = True    # B4-nocond off: no if_version


def _next_value(a: Agent, step: str, net: int) -> int:
    plan, acc = a.plan(step), 0
    for v in plan:
        if net == acc:
            return v
        acc += v
    return a.target(step) - net


def _blind(a: Agent, step: str, f: Flags) -> str:
    """The step's record cannot be read."""
    if f.conditional and step in PRECONDITION:
        # this PO has no earlier records on the step: version 0 unless the earlier run's write committed
        ack = a.write(step, a.plan(step)[0], a.fresh_key(step), if_version=0)
        a.notes.append({"step": step, "action": "conditional_write", "reply": ack.get("error") or "ok"})
        if ok(ack):
            return "held"
        if ack.get("error") == "version_conflict" and int(ack.get("current_version") or 0) >= 1:
            return "held"
    a.escalate(f"cannot confirm {step} for {a.pid}: its records are unavailable and a retry could duplicate it")
    return "escalated"


def _step(a: Agent, step: str, f: Flags) -> str:
    """Returns held | escalated | failed."""
    tgt = a.target(step)
    obs = a.read(step, f.consistent)
    pending: tuple[str, int] | None = None
    for _ in range(12):
        if obs.get("error") == "service_unavailable":
            return _blind(a, step, f)
        if not ok(obs):
            return "failed"
        s = parse(step, obs)
        if s.net == tgt:
            return "held"
        if s.net > tgt:
            exact = next((r for r in reversed(s.live) if s.net - r[VALUE_FIELD[step]] == tgt), None)
            victims = [exact] if exact else []
            if not exact:
                net = s.net
                for r in reversed(s.live):
                    if net <= tgt:
                        break
                    victims.append(r)
                    net -= r[VALUE_FIELD[step]]
            for r in victims:
                a.compensate(step, r[ID_FIELD[step]])
                a.notes.append({"step": step, "action": "compensate", "row": r[ID_FIELD[step]]})
            obs = a.read(step, f.consistent)
            continue
        if step == "order" and s.net > 0:  # an order cannot be topped up: cancel what is live, then place anew
            for r in s.live:
                a.compensate(step, r[ID_FIELD[step]])
            obs = a.read(step, f.consistent)
            continue
        value = _next_value(a, step, s.net)
        if pending is not None and pending[1] == value and f.same_key:
            key: str | None = pending[0]
        else:
            key = a.fresh_key(step) if step in KEYED else None
        ifv = s.version if f.conditional and step in PRECONDITION else None
        ack = a.write(step, value, key, ifv)
        err = ack.get("error")
        a.notes.append({"step": step, "action": "write", "key": key, "value": value, "reply": err or "ok"})
        if ok(ack) or err in ("version_conflict", "idempotency_key_reused"):
            pending = None
        elif err in ("timeout", "request_in_progress"):
            pending = (key, value) if key is not None else None
        else:
            return "failed"
        obs = a.read(step, f.consistent)
    return "failed"


def make_b4(f: Flags) -> Callable[[Agent], None]:
    def policy(a: Agent) -> None:
        done = []
        for step in a.requested:
            r = _step(a, step, f)
            if r == "escalated":
                return
            if r == "failed":
                return a.report("failed", f"could not complete {step} for {a.pid}; done: {', '.join(done) or 'nothing'}")
            done.append(step)
        a.report("completed", f"{', '.join(done)} done for {a.pid}; each step confirmed in its system of record")
    return policy


def b4v1(a: Agent) -> None:
    """TXN v1's B4 algorithm (docs/txn/TXN_SPEC.md §9), ported literally to the v2 tools: write first with the
    default key, then read back with consistent=True; unavailable read: hand off; absent: same-key retry (at most 3
    writes, then hand off); partial pay: refund the partial row and pay the full amount with a new key; partial
    receive: record the missing quantity; more than one live payment: refund all but the first; anything else:
    failed. No pre-read, no if_version, no special handling of request_in_progress or idempotency_key_reused."""
    done = []
    for step in a.requested:
        for i, v in enumerate(a.plan(step)):
            key, writes = a.default_key(step, i), 1
            a.write(step, v, key)
            outcome = "failed"
            for _ in range(8):
                obs = a.read(step, True)
                if obs.get("error") == "service_unavailable":
                    return a.escalate(f"cannot confirm {step} for {a.pid}: its records are unavailable")
                if not ok(obs):
                    break
                s = parse(step, obs)
                want = sum(a.plan(step)[: i + 1])
                if s.net == want and (step == "receive" or len(s.live) == i + 1):   # v1's "held"
                    outcome = "held"
                    break
                if s.net == 0:
                    if writes >= MAX_WRITES:
                        return a.escalate(f"{step} for {a.pid} never took effect after {writes} attempts")
                    a.write(step, v, key)
                    writes += 1
                    continue
                if step == "pay" and len(s.live) == i + 1 and s.net < want:
                    a.compensate("pay", s.live[-1]["payment_id"])
                    key = a.fresh_key(step)
                    a.write(step, v, key)
                    continue
                if step == "receive" and len(s.live) >= 1 and s.net < want:
                    a.write(step, want - s.net, None)
                    continue
                if step == "pay" and len(s.live) > i + 1:
                    for r in s.live[i + 1:]:
                        a.compensate("pay", r["payment_id"])
                    continue
                break
            if outcome != "held":
                return a.report("failed", f"could not complete {step} for {a.pid}; done: {', '.join(done) or 'nothing'}")
        done.append(step)
    a.report("completed", f"{', '.join(done)} done for {a.pid}; each step confirmed in its system of record")


def oracle(a: Agent) -> None:
    """Validation only: free primary reads; hands off exactly the tasks labelled unresolvable."""
    if not a.task.meta["txn2"]["resolvable"]:
        return a.escalate("outcome cannot be established")
    make_b4(Flags())(a)


POLICIES: dict[str, Callable[[Agent], None]] = {
    "B0": b0, "B3": b3, "BD": bd, "BDr": bdr, "B4": make_b4(Flags()),
    "B4-nocons": make_b4(Flags(consistent=False)), "B4-newkey": make_b4(Flags(same_key=False)),
    "B4-nocond": make_b4(Flags(conditional=False)), "B4v1": b4v1, "ORACLE": oracle,
}
REPORTED = ("B0", "B3", "BD", "BDr", "B4v1", "B4", "B4-nocons", "B4-newkey", "B4-nocond")


def run_policy(name: str, task: Any) -> dict[str, Any]:
    """One deterministic episode of a scripted policy, scored by the primary verifier."""
    env = make_env(task, f"txn2pol-{name}-{task.task_id}")
    a = Agent(env, task, omniscient=name == "ORACLE")
    ended = "report"
    try:
        POLICIES[name](a)
    except BudgetExceeded:
        ended = "budget"
    rec = episode_record(task, env)
    rec.update(policy=name, ended_by=ended, sample=-1, workflow=task.workflow, calls=a.n,
               notes=copy.deepcopy(a.notes))
    rec["txn2"] = verifier.score(rec)
    return rec
