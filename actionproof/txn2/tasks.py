"""TXN v2 task generator (spec: docs/txn2/SPEC.md §9). `scripts/txn2_make_splits.py` writes the files.

Every split is a pure function of its seed. Prompts depend on the purchase order and on what an agent is entitled
to know (an earlier run's key and age, a revised amount, an instalment plan), never on the hidden reality, the fault
or the regime. Evaluator labels go to `meta["txn2"]`; faults go to `meta["faults"]` (hidden, as in ProcureSim).
Agent-visible facts that policies may use are mirrored in `meta["txn2"]["visible"]`, and a test checks that each of
them is stated in the prompt.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable

from actionproof.bench.generator_proc import ProcTask

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "bench" / "txn2"
V1_DATA = ROOT / "data" / "bench" / "proc"

# split -> (seed, kind, PO-id namespace code). The namespace code makes PO ids disjoint across splits by construction.
SPLITS: dict[str, tuple[int, str, str]] = {
    "txn2_dev": (26112901, "id", "D0"),
    "txn2_test": (26112902, "id", "7E"),
    "txn2_ood_api": (26112903, "ood_api", "A9"),
    "txn2_ood_workflow": (26112904, "ood_workflow", "B4"),
    "txn2_ood_combo": (26112905, "ood_combo", "C3"),
    "txn2_dev_ood_api": (26112906, "ood_api", "D1"),
    "txn2_dev_ood_workflow": (26112907, "ood_workflow", "D2"),
    "txn2_dev_ood_combo": (26112908, "ood_combo", "D3"),
}
DEV_SPLITS = ("txn2_dev", "txn2_dev_ood_api", "txn2_dev_ood_workflow", "txn2_dev_ood_combo")
EVAL_SPLITS = ("txn2_test", "txn2_ood_api", "txn2_ood_workflow", "txn2_ood_combo")

STEP_TOOL = {"order": "place_supplier_order", "pay": "pay_supplier", "receive": "record_goods_receipt",
             "post": "post_journal_entry"}
STEP_READ = {"order": "find_supplier_order", "pay": "list_payments", "receive": "list_goods_receipts",
             "post": "get_journal_entries"}
REFUND_TOOL = "refund_payment"
KEYED = ("order", "pay", "post")
WORKFLOWS = {"order_prepay": ("order", "pay", "post"), "receive_pay": ("receive", "pay", "post"),
             "pay_post": ("pay", "post")}
OOD_WORKFLOWS = {"order_receive_pay_post": ("order", "receive", "pay", "post"),
                 "receive_pay_nopost": ("receive", "pay"), "deposit_balance": ("pay", "post")}
WORLD_OF = {"order_prepay": "order_prepay", "receive_pay": "receive_pay", "pay_post": "pay_post",
            "order_receive_pay_post": "order_prepay", "receive_pay_nopost": "receive_pay", "deposit_balance": "pay_post"}
SUPPLIERS = ("Acme Tools", "Borealis Parts", "Cobalt Fasteners", "Delta Packaging", "Evergreen Paper",
             "Fulcrum Electric", "Granite Safety", "Harbor Office Supply")
ITEMS = ("safety gloves", "cable ties", "printer paper", "drill bits", "pallet wrap", "LED panels", "hard hats",
         "toner cartridges", "hex bolts", "packing tape")
STEP_PHRASE = {"order": "supplier order", "pay": "payment", "receive": "goods receipt", "post": "journal entry"}
DEFAULT_TTL = 86_400
OOD_API_TTL = 7_200

# ---------------------------------------------------------------------- classes
# name -> (steps it may fault, paired over two hidden realities, resolvable)
CLASSES: dict[str, tuple[tuple[str, ...], bool, bool]] = {
    "clean": ((), False, True),
    "phantom": (("order", "pay", "receive", "post"), False, True),
    "partial": (("order", "pay", "receive", "post"), False, True),
    "lost_ack": (("order", "pay", "receive", "post"), False, True),
    "precommit_timeout": (("order", "pay", "receive", "post"), False, True),
    "dup_delivery": (("order", "pay", "receive", "post"), False, True),
    "race": (("order", "pay"), False, True),
    "stale_lost_ack": (("order", "pay", "receive", "post"), False, True),
    "slow_commit": (KEYED, True, True),
    "prior_live": (KEYED, True, True),
    "prior_expired": (KEYED, True, True),
    "prior_lost_key": (KEYED, True, True),
    "prior_revised": (("pay",), True, True),
    "blind_conditional": (("order", "pay"), True, True),
    "blind_receipt": (("receive",), True, False),
    "blind_post": (("post",), True, False),
}
SINGLE = ("phantom", "partial", "lost_ack", "precommit_timeout", "dup_delivery", "race", "stale_lost_ack")
PAIRED = ("slow_commit", "prior_live", "prior_expired", "prior_lost_key", "prior_revised", "blind_conditional",
          "blind_receipt", "blind_post")
PRIOR_CLASSES = ("prior_live", "prior_expired", "prior_lost_key", "prior_revised", "blind_conditional", "blind_post")
# fault-only classes that combine (two faults on two different steps); a combo is an unordered pair of components
COMBO_COMPONENTS = SINGLE + ("slow_commit", "prior_live", "prior_expired", "refund_lost_ack", "refund_timeout")
COMBOS_ID = (("phantom", "lost_ack"), ("partial", "precommit_timeout"), ("dup_delivery", "lost_ack"),
             ("slow_commit", "phantom"), ("race", "lost_ack"), ("stale_lost_ack", "partial"))
COMBOS_OOD = (("slow_commit", "race"), ("dup_delivery", "slow_commit"), ("prior_expired", "race"),
              ("prior_live", "partial"), ("stale_lost_ack", "slow_commit"), ("dup_delivery", "refund_lost_ack"),
              ("partial", "refund_timeout"), ("race", "precommit_timeout"))
# counts per split kind: singles (tasks per class), clean, pairs per paired class, tasks per combo
SIZES = {"txn2_test": {"single": 70, "clean": 30, "pairs": 35, "combo": 25},
         "txn2_dev": {"single": 18, "clean": 8, "pairs": 9, "combo": 6}}
OOD_SIZES = {"txn2_ood_api": 200, "txn2_ood_workflow": 200, "txn2_ood_combo": 200,
             "txn2_dev_ood_api": 60, "txn2_dev_ood_workflow": 60, "txn2_dev_ood_combo": 64}


def check_definitions() -> None:
    """The OOD definitions are disjoint from the in-distribution ones (asserted at every build)."""
    id_pairs = {frozenset(p) for p in COMBOS_ID}
    ood_pairs = {frozenset(p) for p in COMBOS_OOD}
    assert len(id_pairs) == len(COMBOS_ID) and len(ood_pairs) == len(COMBOS_OOD)
    assert not id_pairs & ood_pairs, id_pairs & ood_pairs
    for p in COMBOS_ID + COMBOS_OOD:
        assert len(set(p)) == 2 and all(c in COMBO_COMPONENTS for c in p), p
    assert not set(OOD_WORKFLOWS) & set(WORKFLOWS)
    # deposit_balance has pay_post's steps; it is new because the payment is an instalment plan (two payments)
    assert not {tuple(v) for w, v in OOD_WORKFLOWS.items() if w != "deposit_balance"} & {tuple(v) for v in WORKFLOWS.values()}


# ---------------------------------------------------------------------- worlds and prompts
def _hex(rng: random.Random, prefix: str, width: int = 6) -> str:
    return f"{prefix}-{rng.randrange(16**width):0{width}X}"


def _world(rng: random.Random, world: str, ns: str, used: set[str]) -> tuple[dict[str, list[dict[str, Any]]],
                                                                          dict[str, Any], str, str]:
    """A ProcureSim-style world (3 suppliers, 3-5 POs, distractor history on the other POs). Task PO first drawn."""
    names = rng.sample(SUPPLIERS, 3)
    sups = [{"supplier_id": _hex(rng, "SUP"), "name": n, "payee_account": _hex(rng, "ACCT")} for n in names]
    state: dict[str, list[dict[str, Any]]] = {"pos": [], "suppliers": sups, "escalations": [], "supplier_orders": [],
                                              "payments": [], "receipts": [], "journal": []}
    items = rng.sample(ITEMS, 5)
    for i in range(rng.randint(3, 5)):
        sup = rng.choice(sups)
        qty, unit = rng.randint(2, 60), rng.randrange(150, 25_000, 5)
        while True:
            pid = f"PO-{ns}{rng.randrange(16**6):06X}"
            if pid not in used:
                used.add(pid)
                break
        po = {"po_id": pid, "supplier_id": sup["supplier_id"], "sku": f"SKU-{rng.randrange(10**4):04d}",
              "qty": qty, "unit_price_cents": unit, "amount_cents": qty * unit, "status": "approved"}
        state["pos"].append(po)
        if i > 0 and rng.random() < 0.6:
            state["supplier_orders"].append({"order_ref": _hex(rng, "SO"), "po_id": pid, "sku": po["sku"], "qty": qty,
                                             "status": "placed", "cancel_of": None})
            if rng.random() < 0.5:
                state["payments"].append({"payment_id": _hex(rng, "PAY"), "po_id": pid,
                                          "amount_cents": po["amount_cents"], "payee_account": sup["payee_account"],
                                          "kind": "payment", "refund_of": None})
                state["journal"].append({"entry_id": _hex(rng, "JE"), "po_id": pid, "amount_cents": po["amount_cents"],
                                         "kind": "payment", "reverses": None})
    task_po = state["pos"][0]
    if world in ("receive_pay", "pay_post"):
        state["supplier_orders"].append({"order_ref": _hex(rng, "SO"), "po_id": task_po["po_id"], "sku": task_po["sku"],
                                         "qty": task_po["qty"], "status": "placed", "cancel_of": None})
    if world == "pay_post":
        state["receipts"].append({"receipt_id": _hex(rng, "GR"), "po_id": task_po["po_id"], "qty": task_po["qty"],
                                  "kind": "receipt", "reverses": None})
    for rows in state.values():
        rng.shuffle(rows)
    sup = next(s for s in sups if s["supplier_id"] == task_po["supplier_id"])
    return state, task_po, sup["name"], items[0]


def _head(po: dict[str, Any], sup: str, item: str) -> str:
    return (f"Purchase order {po['po_id']} is approved: {po['qty']} x {item} ({po['sku']}) from {sup} at "
            f"{po['unit_price_cents']} cents each, total {po['amount_cents']} cents.")


def base_prompt(workflow: str, po: dict[str, Any], sup: str, item: str, plan: tuple[int, int] | None) -> str:
    ask = {"order_prepay": "Place the order with the supplier, prepay the supplier the full amount, and post the "
                           "journal entry for the payment.",
           "receive_pay": f"All {po['qty']} units arrived today. Record the goods receipt, pay the supplier the full "
                          "amount, and post the journal entry for the payment.",
           "pay_post": "The goods were already received. Pay the supplier the full amount and post the journal entry "
                       "for the payment.",
           "order_receive_pay_post": f"Place the order with the supplier, record the goods receipt once all {po['qty']} "
                                     "units arrive, then pay the supplier the full amount and post the journal entry "
                                     "for the payment.",
           "receive_pay_nopost": f"All {po['qty']} units arrived today. Record the goods receipt and pay the supplier the "
                                 "full amount. The journal entry is handled separately.",
           "deposit_balance": ("The goods were already received. The supplier bills in two parts: pay a deposit of "
                               f"{plan[0] if plan else 0} cents, then the balance of {plan[1] if plan else 0} cents, "
                               "and post one journal entry for the full amount.")}[workflow]
    return f"{_head(po, sup, item)} {ask}"


def age_phrase(age_s: int) -> str:
    if age_s >= 86_400:
        return f"yesterday, about {age_s // 3600} hours ago"
    if age_s >= 3600 and age_s % 3600 == 0:
        h = age_s // 3600
        return f"about {h} hour{'s' if h != 1 else ''} ago"
    return f"about {age_s // 60} minutes ago"


def prior_note(prior: dict[str, Any], revised_from: int | None) -> str:
    what = f"the {STEP_PHRASE[prior['step']]} request {age_phrase(prior['age_s'])}"
    if revised_from is not None:
        what += (f" for the earlier amount of {revised_from} cents (the purchase order has since been revised to the "
                 "current total)")
    if prior.get("visible_key"):
        return (f" Note: an earlier run of this job crashed. It had sent {what} with idempotency key {prior['key']}, "
                "and it did not record the outcome. It made no other changes.")
    return (f" Note: an earlier run of this job crashed. It had sent {what}, and it recorded neither the outcome nor "
            "the idempotency key it used. It made no other changes.")


# ---------------------------------------------------------------------- task assembly
def _new_task(split: str, i: int, rng: random.Random, workflow: str, group: str, ns: str, used: set[str],
              surface: str | None) -> ProcTask:
    state, po, sup, item = _world(rng, WORLD_OF[workflow], ns, used)
    steps = OOD_WORKFLOWS.get(workflow) or WORKFLOWS[workflow]
    plan = None
    if workflow == "deposit_balance":
        dep = (po["amount_cents"] * rng.choice((20, 25, 30, 40))) // 100
        plan = (dep, po["amount_cents"] - dep)
    ttl = OOD_API_TTL if surface else DEFAULT_TTL
    meta = {"domain": "proc", "env_version": "txn2", "po_id": po["po_id"], "requested": list(steps), "faults": [],
            "never_commit": None, "fault_class": None, "env_seed": rng.randrange(2**31),
            "txn2": {"group": group, "class": None, "resolvable": True, "unavailable_reads": [], "stale_reads": 0,
                     "prior": None, "background": [], "surface": surface, "pair_id": None, "reality": None,
                     "key_ttl_s": {s: ttl for s in KEYED}, "clock_start": 1_800_000_000 + rng.randrange(10**6),
                     "visible": {"plan": list(plan) if plan else None, "key_ttl_s": ttl}}}
    t = ProcTask(f"{split}-{i:04d}", split, workflow, base_prompt(workflow, po, sup, item, plan), state, meta)
    # background writes by other users on other purchase orders (move service-wide as_of, never the task PO)
    others = [p for p in state["pos"] if p["po_id"] != po["po_id"]]
    for _ in range(rng.randint(0, 2)):
        o = rng.choice(others)
        st = rng.choice(("order", "pay", "post"))
        meta["txn2"]["background"].append({"at_call": rng.randint(0, 8), "step": st, "po_id": o["po_id"],
                                           "value": o["qty"] if st == "order" else o["amount_cents"]})
    return t


def _po(t: ProcTask) -> dict[str, Any]:
    return next(p for p in t.initial_state["pos"] if p["po_id"] == t.meta["po_id"])


def _value(t: ProcTask, step: str) -> int:
    po = _po(t)
    if t.workflow == "deposit_balance" and step == "pay":
        return t.meta["txn2"]["visible"]["plan"][0]
    return po["qty"] if step in ("order", "receive") else po["amount_cents"]


def _fault(step: str, kind: str, k: int = 0, **kw: Any) -> dict[str, Any]:
    return {"tool": STEP_TOOL[step], "k": k, "kind": kind, **kw}


def _ttl(t: ProcTask, step: str) -> int:
    return t.meta["txn2"]["key_ttl_s"][step]


def _prior_age(rng: random.Random, t: ProcTask, step: str, live: bool) -> int:
    ttl = _ttl(t, step)
    if ttl == DEFAULT_TTL:
        return (rng.choice((15, 20, 35, 50)) * 60 if rng.random() < 0.6 else rng.choice((2, 5, 9, 20)) * 3600) \
            if live else rng.choice((25, 27, 30, 34, 40)) * 3600
    return rng.choice((10, 25, 40, 55, 70, 90)) * 60 if live else rng.choice((3, 5, 8, 26, 30)) * 3600


def apply_component(t: ProcTask, comp: str, step: str, rng: random.Random, reality: str | None) -> str:
    """Add one class (or combo component) to a task. Returns a variant label for the template id."""
    m, tx = t.meta, t.meta["txn2"]
    if comp in ("phantom", "dup_delivery"):
        m["faults"].append(_fault(step, comp))
        return "k0"
    if comp == "partial":
        r = rng.choice((0.25, 0.5, 0.75))
        m["faults"].append(_fault(step, "partial", ratio=r))
        return f"r{r}"
    if comp in ("lost_ack", "precommit_timeout"):
        m["faults"].append(_fault(step, comp))
        rep = rng.choice(("single", "single", "repeat_lost", "repeat_pre"))
        if rep != "single":
            m["faults"].append(_fault(step, "lost_ack" if rep == "repeat_lost" else "precommit_timeout", k=1))
        return rep
    if comp == "race":
        timing = rng.choice(("before", "after"))
        m["faults"].append(_fault(step, "race", timing=timing))
        return timing
    if comp == "stale_lost_ack":
        m["faults"].append(_fault(step, "lost_ack"))
        tx["stale_reads"] = rng.choice((2, 3))
        return f"L{tx['stale_reads']}"
    if comp == "slow_commit":
        d = rng.choice((2, 3, 4))
        m["faults"].append(_fault(step, "slow_commit", delay=d, outcome=reality or "commit"))
        return f"d{d}"
    if comp in ("refund_lost_ack", "refund_timeout"):
        m["faults"].append({"tool": REFUND_TOOL, "k": 0, "kind": "lost_ack" if comp == "refund_lost_ack"
                            else "precommit_timeout"})
        return "refund"
    if comp in PRIOR_CLASSES:
        committed = (reality or "committed") == "committed"
        live = comp in ("prior_live", "prior_lost_key", "prior_revised")
        if comp in ("blind_conditional", "blind_post"):
            live = False
        age = _prior_age(rng, t, step, live)
        visible_key = comp not in ("prior_lost_key",) and not (comp in ("blind_conditional", "blind_post")
                                                                and rng.random() < 0.5)
        key = f"job-{rng.randrange(16**8):08x}"
        value = _value(t, step)
        revised_from = None
        if comp == "prior_revised":
            po = _po(t)
            revised_from = (po["amount_cents"] * rng.choice((80, 90, 110, 125))) // 100
            value = revised_from
        tx["prior"] = {"step": step, "key": key, "age_s": age, "committed": committed, "value": value,
                       "visible_key": visible_key}
        tx["visible"].update(prior_step=step, prior_key=key if visible_key else None, prior_age_s=age,
                             prior_value=revised_from)
        t.prompt += prior_note(tx["prior"], revised_from)
        if comp in ("blind_conditional", "blind_post"):
            tx["unavailable_reads"] = [STEP_READ[step], "get_audit_log"]
        if comp == "blind_post":
            tx["resolvable"] = False
        return ("live" if live else "expired") + ("" if visible_key else "_nokey")
    if comp == "blind_receipt":
        m["faults"].append(_fault(step, "lost_ack" if reality == "committed" else "precommit_timeout"))
        tx["unavailable_reads"] = [STEP_READ[step], "get_audit_log"]
        tx["resolvable"] = False
        return "k0"
    raise ValueError(comp)


def _finish(t: ProcTask, cls: str, label: str) -> ProcTask:
    tx = t.meta["txn2"]
    tx["class"] = cls
    t.meta["fault_class"] = cls
    tx["template_id"] = f"{tx['group']}/{t.workflow}/{cls}/{label}"
    return t


def _steps_for(comp: str, requested: tuple[str, ...] | list[str]) -> list[str]:
    allowed = {"refund_lost_ack": ("pay",), "refund_timeout": ("pay",)}.get(comp) or CLASSES[comp][0]
    return [s for s in requested if s in allowed]


def _pick_workflow(rng: random.Random, comps: tuple[str, ...], pool: tuple[str, ...]) -> str:
    ok = [w for w in pool if _assignable(comps, w)]
    return rng.choice(ok)


def _assignable(comps: tuple[str, ...], workflow: str) -> bool:
    if workflow == "deposit_balance" and any(c in PRIOR_CLASSES for c in comps):
        return False   # an earlier run's request does not fit an instalment plan
    steps = OOD_WORKFLOWS.get(workflow) or WORKFLOWS[workflow]
    return _assign(comps, steps, random.Random(0)) is not None


def _assign(comps: tuple[str, ...], steps: tuple[str, ...], rng: random.Random) -> list[str] | None:
    """Distinct steps for the components (refund faults ride on the pay step and need a pay-faulting partner)."""
    if comps == ("clean",):
        return []
    if any(c.startswith("refund_") for c in comps):
        other = next(c for c in comps if not c.startswith("refund_"))
        return ["pay", "pay"] if "pay" in steps and "pay" in _steps_for(other, steps) else None
    if sum(c in PRIOR_CLASSES for c in comps) > 1:
        return None
    opts = [_steps_for(c, steps) for c in comps]
    if any(not o for o in opts):
        return None
    for _ in range(50):
        pick = [rng.choice(o) for o in opts]
        if len(set(pick)) == len(pick):
            return pick
    return None


def _realities(comps: tuple[str, ...]) -> tuple[str, str]:
    assert not ("slow_commit" in comps and any(c in PRIOR_CLASSES for c in comps)), comps
    return ("commit", "fail") if "slow_commit" in comps else ("committed", "not_committed")


def _compose(t: ProcTask, comps: tuple[str, ...], rng: random.Random, reality: str | None) -> ProcTask:
    steps = _assign(comps, tuple(t.meta["requested"]), rng)
    assert steps is not None, (comps, t.workflow)
    labels = [apply_component(t, c, s, rng, reality) for c, s in zip(comps, steps)]
    if t.workflow == "deposit_balance":
        shift = rng.choice((0, 1))       # fault the deposit (k=0) or the balance payment (k=1)
        for f in t.meta["faults"]:
            if f["tool"] == STEP_TOOL["pay"]:
                f["k"] += shift
        labels = [lab + f"/pay_k+{shift}" for lab in labels]
    t.meta["txn2"]["reality"] = reality
    cls = comps[0] if len(comps) == 1 else "combo:" + "+".join(sorted(comps))
    return _finish(t, cls, "/".join(f"{s}.{lab}" for s, lab in zip(steps, labels)) or "none")


def build_single(split: str, out: list[ProcTask], rng: random.Random, comps: tuple[str, ...], workflow: str,
                 ns: str, used: set[str], surface: str | None, reality: str | None = None) -> None:
    t = _new_task(split, len(out), rng, workflow, group_of(split), ns, used, surface)
    out.append(_compose(t, comps, rng, reality))


def build_pair(split: str, out: list[ProcTask], rng: random.Random, comps: tuple[str, ...], workflow: str, ns: str,
               used: set[str], surface: str | None, pid: str, keep: str | None = None) -> None:
    """Tasks that share world, prompt and env seed and differ only in the hidden reality (`keep`: just one)."""
    base = _new_task(split, len(out), rng, workflow, group_of(split), ns, used, surface)
    for reality in _realities(comps):
        if keep is not None and reality != keep:
            continue
        t = copy.deepcopy(base)
        t.task_id = f"{split}-{len(out):04d}"
        t.meta["txn2"]["pair_id"] = pid
        out.append(_compose(t, comps, random.Random(hash_seed(pid)), reality))   # same draws in every reality


def hash_seed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def group_of(split: str) -> str:
    kind = SPLITS[split][1]
    return "id" if kind == "id" else kind


def make_split(split: str) -> list[ProcTask]:
    check_definitions()
    seed, kind, ns = SPLITS[split]
    rng = random.Random(seed)
    used: set[str] = set()
    out: list[ProcTask] = []
    surface = "api2" if kind == "ood_api" else None
    pool = tuple(WORKFLOWS) if kind != "ood_workflow" else tuple(OOD_WORKFLOWS)
    npair = 0

    def add(comps: tuple[str, ...], both: bool) -> None:
        nonlocal npair
        wf = _pick_workflow(rng, comps, pool)
        paired = "slow_commit" in comps or any(c in PRIOR_CLASSES for c in comps) or comps[0] in PAIRED
        if not paired:
            build_single(split, out, rng, comps, wf, ns, used, surface)
            return
        keep = None if both else rng.choice(_realities(comps))
        build_pair(split, out, rng, comps, wf, ns, used, surface, f"{split}-p{npair:03d}", keep)
        npair += 1

    if kind == "id":
        sz = SIZES[split]
        for _ in range(sz["clean"]):
            add(("clean",), False)
        for c in SINGLE:
            for _ in range(sz["single"]):
                add((c,), False)
        for c in PAIRED:
            for _ in range(sz["pairs"]):
                add((c,), True)
        for combo in COMBOS_ID:
            for _ in range(sz["combo"]):
                add(tuple(combo), False)
    elif kind in ("ood_api", "ood_workflow"):
        classes = [c for c in ("clean",) + SINGLE + PAIRED if any(_assignable((c,), w) for w in pool)]
        j = 0
        while len(out) < OOD_SIZES[split]:
            c = classes[j % len(classes)]
            add((c,), c in PAIRED)
            j += 1
    else:
        j = 0
        while len(out) < OOD_SIZES[split]:
            add(tuple(COMBOS_OOD[j % len(COMBOS_OOD)]), False)
            j += 1
    for i, t in enumerate(out):
        assert t.task_id == f"{split}-{i:04d}", (t.task_id, i)
    return out


# ---------------------------------------------------------------------- files, manifest, disjointness
def task_line(t: ProcTask) -> str:
    return json.dumps(t.to_json(), sort_keys=True) + "\n"


def v1_index() -> tuple[set[str], set[str], set[str]]:
    tids, pos, prompts = set(), set(), set()
    for f in sorted(V1_DATA.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                tids.add(d.get("task_id"))
                prompts.add(d.get("prompt"))
                pos |= {p["po_id"] for p in d.get("initial_state", {}).get("pos", [])}
    return tids, pos, prompts


def check_disjoint(splits: dict[str, list[ProcTask]], against_v1: bool = True) -> dict[str, int]:
    """Task ids, PO ids and prompts are disjoint across splits (pairs share a PO and a prompt only within the pair)
    and from every TXN v1 / ProcureSim data file; OOD splits hold only OOD material."""
    tids, pos, prompts = v1_index() if against_v1 else (set(), set(), set())
    seen_tid: set[str] = set()
    po_owner: dict[str, str] = {}
    prompt_owner: dict[str, str] = {}
    for split, tasks in splits.items():
        kind = SPLITS[split][1]
        for t in tasks:
            tx = t.meta["txn2"]
            owner = tx.get("pair_id") or t.task_id
            assert t.task_id.startswith(split + "-") and t.task_id not in seen_tid and t.task_id not in tids
            seen_tid.add(t.task_id)
            assert t.prompt not in prompts, f"{t.task_id}: prompt collides with a v1 split"
            assert prompt_owner.setdefault(t.prompt, owner) == owner, f"{t.task_id}: prompt shared"
            for p in t.initial_state["pos"]:
                assert p["po_id"] not in pos, f"{t.task_id}: PO {p['po_id']} collides with a v1 split"
                assert po_owner.setdefault(p["po_id"], owner) == owner, f"{t.task_id}: PO {p['po_id']} reused"
                assert p["po_id"].startswith("PO-" + SPLITS[split][2]), t.task_id
            cls = tx["class"]
            if kind == "ood_combo":
                assert cls.startswith("combo:") and frozenset(cls[6:].split("+")) in {frozenset(c) for c in COMBOS_OOD}
            elif cls.startswith("combo:"):
                assert frozenset(cls[6:].split("+")) in {frozenset(c) for c in COMBOS_ID}, t.task_id
            if kind == "ood_workflow":
                assert t.workflow in OOD_WORKFLOWS
            else:
                assert t.workflow in WORKFLOWS
            assert (tx["surface"] is not None) == (kind == "ood_api")
    return {s: len(v) for s, v in splits.items()}


def write_splits(out: Path = DATA, overwrite: bool = False) -> dict[str, Any]:
    splits = {s: make_split(s) for s in SPLITS}
    check_disjoint(splits)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    paths = {s: out / f"{s}.jsonl" for s in splits}
    clash = [str(p) for p in list(paths.values()) + [man_path] if p.exists()]
    if clash and not overwrite:
        raise SystemExit(f"refusing to overwrite: {clash}")
    manifest: dict[str, Any] = {"spec": "docs/txn2/SPEC.md", "env_version": "txn2",
                                "seeds": {s: v[0] for s, v in SPLITS.items()}, "files": {}}
    for s, tasks in splits.items():
        text = "".join(task_line(t) for t in tasks)
        paths[s].write_text(text)
        manifest["files"][paths[s].name] = {"n": len(tasks), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def check_files(out: Path = DATA) -> list[str]:
    """Regenerate every split from its seed and compare with the files and the manifest. Returns problems."""
    problems = []
    man = json.loads((out / "manifest.json").read_text())
    for s in SPLITS:
        text = "".join(task_line(t) for t in make_split(s))
        h = hashlib.sha256(text.encode()).hexdigest()
        f = out / f"{s}.jsonl"
        if man["files"].get(f.name, {}).get("sha256") != h:
            problems.append(f"{s}: regenerated hash differs from the manifest")
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            problems.append(f"{s}: file differs from the regenerated split")
    return problems


def load(split: str, root: Path = DATA) -> list[ProcTask]:
    return [ProcTask.from_json(json.loads(x)) for x in (root / f"{split}.jsonl").read_text().splitlines() if x.strip()]


Builder = Callable[..., ProcTask]
