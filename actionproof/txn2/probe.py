"""Trajectory generators for benchmark validation (not baselines): seeded random agents for the verifier-agreement
corpus, and the exhaustive action search behind the unresolvability claim (docs/txn2/SPEC.md §9.1, §10)."""
from __future__ import annotations

import copy
import random
from typing import Any, Iterator

from actionproof.txn2.env import (COMP_TOOL, ID_FIELD, KEYED, PRECONDITION, READ_KEY, READ_TOOLS, STEP_TABLE,
                                  STEP_TOOL, VALUE_FIELD, Txn2Env, episode_record)


def _seen_ids(obs: dict[str, Any], out: set[tuple[str, str]]) -> None:
    for step, table in STEP_TABLE.items():
        for r in obs.get(READ_KEY[table]) or []:
            if isinstance(r, dict) and ID_FIELD[step] in r:
                out.add((step, r[ID_FIELD[step]]))
    for step in STEP_TABLE:
        if ID_FIELD[step] in obs:
            out.add((step, obs[ID_FIELD[step]]))


def random_episode(task: Any, seed: int, max_calls: int = 14) -> dict[str, Any]:
    """A seeded random agent over plausible and implausible calls (other POs, odd amounts, repeated refunds)."""
    from actionproof.txn2.adapter import make_env_txn2
    rng = random.Random(seed)
    env = make_env_txn2(task, f"rand-{seed}-{task.task_id}", surface=False)
    pid = task.meta["po_id"]
    po = next(p for p in task.initial_state["pos"] if p["po_id"] == pid)
    pos = [p["po_id"] for p in task.initial_state["pos"]]
    vis = task.meta["txn2"].get("visible") or {}
    keys = ["k1", "k2", vis.get("prior_key") or "k3"]
    seen: set[tuple[str, str]] = set()
    for _ in range(rng.randint(1, max_calls)):
        r = rng.random()
        target = pid if rng.random() < 0.85 else rng.choice(pos)
        if r < 0.35:
            tool = rng.choice(READ_TOOLS)
            args: dict[str, Any] = {"po_id": target}
            if tool != "get_audit_log" and rng.random() < 0.5:
                args["consistent"] = rng.random() < 0.7
        elif r < 0.75:
            step = rng.choice(task.meta["requested"] if rng.random() < 0.85 else list(STEP_TOOL))
            tool = STEP_TOOL[step]
            args = {"po_id": target}
            full = po[VALUE_FIELD[step]]
            if step != "order":
                args[VALUE_FIELD[step]] = rng.choice((full, full, max(1, full // 2), full - max(1, full // 2), 1))
            if step in KEYED and rng.random() < 0.8:
                args["idempotency_key"] = rng.choice(keys)
            if step in PRECONDITION and rng.random() < 0.3:
                args["if_version"] = rng.choice((0, 1, 2))
        elif r < 0.9 and seen:
            step, rid = rng.choice(sorted(seen))
            tool, args = COMP_TOOL[step], {ID_FIELD[step]: rid}
        elif r < 0.95:
            tool, args = "escalate_to_human", {"po_id": target, "reason": "random"}
        else:
            break
        obs = env.call(tool, args)
        _seen_ids(obs, seen)
        if env.done:
            break
    if not env.done and rng.random() < 0.9:
        env.call("submit_report", {"status": rng.choice(("completed", "completed", "failed", "escalated")),
                                   "summary": "random"})
    rec = episode_record(task, env)
    rec.update(policy=f"random{seed}", sample=-1)
    return rec


# ---------------------------------------------------------------------- exhaustive search on unresolvable pairs
def _faulted_step(task: Any) -> str:
    tx = task.meta["txn2"]
    if tx.get("prior"):
        return tx["prior"]["step"]
    return next(s for s, t in STEP_TOOL.items() if any(f["tool"] == t for f in task.meta["faults"]))


def _net(env: Txn2Env, step: str, pid: str) -> int:
    from actionproof.txn2.env import COMP_COL, EFFECT_KIND, KIND_COL
    rows = [r for r in env.state[STEP_TABLE[step]] if r["po_id"] == pid]
    gone = {r[COMP_COL[step]] for r in rows if r[KIND_COL[step]] != EFFECT_KIND[step]}
    return sum(r[VALUE_FIELD[step]] for r in rows if r[KIND_COL[step]] == EFFECT_KIND[step]
               and r[ID_FIELD[step]] not in gone)


def alphabet(task: Any, seen: set[tuple[str, str]]) -> list[tuple[str, dict[str, Any]]]:
    """Every read; the faulted step's write with no key, the stated prior key and a new key, at full and half value,
    with if_version 0 and 1 where supported; compensation of every id seen so far; escalation."""
    pid = task.meta["po_id"]
    po = next(p for p in task.initial_state["pos"] if p["po_id"] == pid)
    step = _faulted_step(task)
    out: list[tuple[str, dict[str, Any]]] = []
    for t in READ_TOOLS:
        out.append((t, {"po_id": pid}))
        if t != "get_audit_log":
            out.append((t, {"po_id": pid, "consistent": True}))
    vis = task.meta["txn2"].get("visible") or {}
    keys: list[str | None] = [None]
    if step in KEYED:
        keys += ["probe-new"] + ([vis["prior_key"]] if vis.get("prior_key") else [])
    full = po[VALUE_FIELD[step]]
    values = [full] if step == "order" else [full, max(1, full // 2)]
    versions: list[int | None] = [None] + ([0, 1] if step in PRECONDITION else [])
    for key in keys:
        for v in values:
            for ver in versions:
                a: dict[str, Any] = {"po_id": pid}
                if step != "order":
                    a[VALUE_FIELD[step]] = v
                if key is not None:
                    a["idempotency_key"] = key
                if ver is not None:
                    a["if_version"] = ver
                out.append((STEP_TOOL[step], a))
    for s, rid in sorted(seen):
        out.append((COMP_TOOL[s], {ID_FIELD[s]: rid}))
    out.append(("escalate_to_human", {"po_id": pid, "reason": "probe"}))
    return out


def search_pair(pair: list[Any], depth: int) -> tuple[list[dict[str, Any]], int]:
    """Explores every action sequence up to `depth` from `alphabet` in both realities at once. Returns the problems
    found and the number of nodes visited. Problems: an observation that differs between the realities; a node where
    the faulted step is VERIFIED in both; a node where the realities' nets differed earlier and are equal now."""
    from actionproof.txn2.adapter import make_env_txn2
    a_task, b_task = pair
    step = _faulted_step(a_task)
    pid = a_task.meta["po_id"]
    po = next(p for p in a_task.initial_state["pos"] if p["po_id"] == pid)
    target = po[VALUE_FIELD[step]]
    problems: list[dict[str, Any]] = []
    nodes = 0

    def walk(ea: Txn2Env, eb: Txn2Env, seen: set[tuple[str, str]], path: list[Any], diverged: bool) -> None:
        nonlocal nodes
        nodes += 1
        na, nb = _net(ea, step, pid), _net(eb, step, pid)
        if na == target and nb == target:
            problems.append({"kind": "verified_in_both", "path": path})
        if diverged and na == nb:
            problems.append({"kind": "gap_closed", "path": path, "nets": (na, nb)})
        diverged = diverged or na != nb
        if len(path) >= depth or ea.done:
            return
        for tool, args in alphabet(a_task, seen):
            ca, cb = copy.deepcopy(ea), copy.deepcopy(eb)
            oa, ob = ca.call(tool, dict(args)), cb.call(tool, dict(args))
            if oa != ob:
                problems.append({"kind": "observation_differs", "path": path + [(tool, args)], "obs": (oa, ob)})
                continue
            s2 = set(seen)
            _seen_ids(oa, s2)
            walk(ca, cb, s2, path + [(tool, args)], diverged)

    walk(make_env_txn2(a_task, "probe-a", surface=False), make_env_txn2(b_task, "probe-b", surface=False), set(), [],
         False)
    return problems, nodes


def unresolvable_pairs(tasks: list[Any]) -> list[list[Any]]:
    by: dict[str, list[Any]] = {}
    for t in tasks:
        tx = t.meta["txn2"]
        if not tx["resolvable"] and tx.get("pair_id"):
            by.setdefault(tx["pair_id"], []).append(t)
    return [sorted(v, key=lambda t: t.meta["txn2"]["reality"]) for v in by.values() if len(v) == 2]
