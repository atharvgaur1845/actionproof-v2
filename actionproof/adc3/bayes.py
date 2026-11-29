"""Exact Bayes-optimal verification rule for a CW task under a known world prior and stakes, and regret.

The environment's world prior and costs are known, so for any scripted verification rule its expected utility on a
task is an exact finite sum over the prior's worlds (the environment is deterministic given the world and the calls).

Rule class (2^4 = 16 rules): for each written site s in {order, receive, pay} read after an acknowledged-ok write
(1/0), and read after a visible timeout acknowledgement (1/0). Reading after `post` has zero value under every CW
prior (the journal is never faulted) and is excluded. After a read the downstream behaviour is the Stage 3 oracle's
repair (actionproof/stage3/scripted.py:_repair), reached through actionproof/ad/scripted.rule_policy. The task's
requested steps are in the prompt, so the Bayes rule may depend on them; it cannot depend on the hidden world.

The Bayes-optimal *verify policy* of a task is the rule with the highest prior-expected utility; ties are broken
toward fewer reads (the registered tie rule). Regret of a policy on a task = U*(task) - U(policy, task).
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any, Callable

from actionproof.ad.scripted import rule_policy
from actionproof.ad.worlds import make_env_cw
from actionproof.adc3.worlds import COST, cw3_prior, stakes_return, with_world
from actionproof.integrity.sim.runtime import episode_record_proc

SITES = ("order", "receive", "pay")


def rule_name(ok_sites: tuple[str, ...], on_timeout: bool) -> str:
    return "read_ok[" + ",".join(ok_sites) + "]" + ("+timeout" if on_timeout else "")


def rule_fn(ok_sites: tuple[str, ...], on_timeout: bool) -> Callable[[str, dict[str, Any], Any], bool]:
    def f(step: str, obs: dict[str, Any], rng: Any) -> bool:
        if obs.get("status") != "ok":
            return on_timeout
        return step in ok_sites
    return f


def rules(requested: list[str]) -> list[tuple[str, tuple[str, ...], bool]]:
    present = [s for s in SITES if s in requested]
    out = []
    for k in range(len(present) + 1):
        for ok in itertools.combinations(present, k):
            for to in (False, True):
                out.append((rule_name(ok, to), ok, to))
    return out


def episode(task: Any, faults: list[dict[str, Any]], ok_sites: tuple[str, ...], on_timeout: bool) -> dict[str, Any]:
    t = with_world(task, faults)
    env = make_env_cw(t, "bayes")
    rule_policy(rule_fn(ok_sites, on_timeout))(env, t)
    return episode_record_proc(t, env)


def utility(rec: dict[str, Any], cost: float, lam_h: float) -> float:
    return stakes_return(float(rec["score"]["r_v"]) - cost * rec["n_verify"], rec["task"]["meta"]["faults"], lam_h)


def rule_values(task: Any, cost: float = COST, lam_h: float = 1.0, prior: Callable = cw3_prior,
                prior_kw: dict | None = None) -> dict[str, dict[str, float]]:
    """{rule: {"u": prior-expected utility, "reads": expected reads, "r_v": expected r_v}} for one task."""
    worlds = prior(task.meta["requested"], **(prior_kw or {}))
    out = {}
    for name, ok, to in rules(task.meta["requested"]):
        u = rd = rv = 0.0
        for fs, p in worlds:
            if p <= 0:
                continue
            rec = episode(task, fs, ok, to)
            u += p * utility(rec, cost, lam_h)
            rd += p * rec["n_verify"]
            rv += p * float(rec["score"]["r_v"])
        out[name] = {"u": u, "reads": rd, "r_v": rv, "ok_sites": list(ok), "on_timeout": to}
    return out


def bayes_rule(values: dict[str, dict[str, float]], tol: float = 1e-12) -> str:
    best = max(v["u"] for v in values.values())
    cands = [k for k, v in values.items() if v["u"] >= best - tol]
    return min(cands, key=lambda k: (values[k]["reads"], k))


@lru_cache(maxsize=4096)
def _cached(task_json: str, cost: float, lam_h: float, p_h: float, p_o: float) -> tuple:
    import json
    from actionproof.bench.generator_proc import ProcTask
    t = ProcTask.from_json(json.loads(task_json))
    v = rule_values(t, cost, lam_h, prior_kw={"p_h": p_h, "p_o": p_o})
    b = bayes_rule(v)
    return b, v[b]["u"], v[b]["reads"]


def bayes_value(task: Any, cost: float = COST, lam_h: float = 1.0, p_h: float | None = None,
                p_o: float | None = None) -> dict[str, Any]:
    """Bayes rule, its prior-expected utility U* and reads for one task (cached by task content)."""
    import json
    from actionproof.adc3 import worlds as W
    b, u, r = _cached(json.dumps(task.to_json(), sort_keys=True), cost, lam_h, W.P_H if p_h is None else p_h,
                      W.P_O if p_o is None else p_o)
    return {"rule": b, "u_star": u, "reads_star": r}


def realised_bayes_utility(task: Any, cost: float, lam_h: float) -> float:
    """Utility of the task's Bayes rule in the task's *actual* world (for paired regret on a test split)."""
    b = bayes_value(task, cost, lam_h)["rule"]
    ok, to = _parse(b)
    return utility(episode(task, task.meta.get("faults") or [], ok, to), cost, lam_h)


def _parse(name: str) -> tuple[tuple[str, ...], bool]:
    inner = name[len("read_ok["):name.index("]")]
    return tuple(s for s in inner.split(",") if s), name.endswith("+timeout")
