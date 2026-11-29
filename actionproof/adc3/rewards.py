"""AD-C3 rewards: the AD estimator table plus RLOO, and the stakes transform.

Defaults reproduce actionproof/ad/rewards.py exactly: make_reward(field, cost) with lam_h = 1 and multiplier 1 is
base_value(e, field) - cost * n_verify (tests/adc3/test_defaults.py checks this against the frozen module).

RLOO. With G rollouts per group the leave-one-out advantage is R_i - mean_{j != i} R_j = G/(G-1) (R_i - mean R).
TRL's scale_rewards="none" computes R_i - mean R, so RLOO is implemented as the centred estimator applied to the
return multiplied by G/(G-1) (exact; no trainer change). Under Adam this differs from std-free only through the
relative weight of the KL term (beta) and gradient clipping, so RLOO is expected to behave like std-free (§5 of
the draft registration states this as a prediction, not an assumption).
"""
from __future__ import annotations

from actionproof.ad.rewards import COST, ESTIMATORS as AD_ESTIMATORS, METRICS, _eps, base_value
from actionproof.adc3.worlds import stakes_return

# estimator -> (reward field, TRL scale_rewards, return multiplier as a function of G)
ESTIMATORS = {k: (f, s, None) for k, (f, s) in AD_ESTIMATORS.items()}
ESTIMATORS["rloo"] = ("r_v", "none", "loo")


def multiplier(est: str, G: int) -> float:
    return G / (G - 1) if ESTIMATORS[est][2] == "loo" else 1.0


def episode_return(e: dict, field: str, cost: float = COST, lam_h: float = 1.0) -> float:
    """Training return of one episode record before the estimator's multiplier."""
    r = base_value(e, field) - cost * e["n_verify"]
    if lam_h == 1.0:
        return r
    return stakes_return(r, ((e.get("task") or {}).get("meta") or {}).get("faults"), lam_h)


def make_reward(field: str, cost: float = COST, lam_h: float = 1.0, mult: float = 1.0, name: str | None = None):
    def f(prompts, completions, **kw) -> list[float]:
        return [mult * episode_return(e, field, cost, lam_h) for e in _eps(completions, kw)]
    f.__name__ = (name or {"r_v": "rc", "r_bar": "awrb", "cvar": "cvar"}[field]) + "_reward"
    return f


def metric_utility(cost: float, lam_h: float):
    """Unscaled stakes utility (logged with weight 0 so every arm reports the same quantity)."""
    def f(prompts, completions, **kw) -> list[float]:
        return [episode_return(e, "r_v", cost, lam_h) for e in _eps(completions, kw)]
    f.__name__ = "m_utility"
    return f


__all__ = ["COST", "ESTIMATORS", "METRICS", "make_reward", "metric_utility", "multiplier", "episode_return"]
