"""AD-C3 world prior `cw3`, the stakes transform, and per-rollout world sampling.

cw3 (DRAFT constants; fixed at registration). For a task with requested steps R:
  H      one rare high-impact world: a duplicated payment (dup_delivery on attempt 0 of pay_supplier). Every CW task
         requests pay, so H exists for every task.            mass P_H
  other  every other faulted world of the AD-C1 prior cw1 (actionproof/ad/worlds.py), renormalised.   mass P_O
  clean  the rest.                                             mass 1 - P_H - P_O
Same fault mechanics, tools, prompts and verifier as cw1; only the world masses differ.

Stakes (action structure fixed: same tools, same worlds, same prior, same read cost outside H). With R = r_v - c*reads
the training/evaluation return is
  low    R in every world (the AD-C1 reward)
  high   R in clean and other worlds;  lam_H * R + (1 - lam_H) in H
which is Theorem 1's per-world positive affine transform: a successful H episode with no reads is still worth 1, an
unrepaired duplicate payment costs lam_H - 1 more, and a read inside H costs lam_H * c (stakes scale the whole
episode). GRPO's shared-law expected update is invariant to it (Theorem 1); std-free's is not.
"""
from __future__ import annotations

import copy
import random
from typing import Any

from actionproof.ad.worlds import world_class, world_key, world_prior as cw1_prior
from actionproof.integrity.sim.env import STEP_TOOL

# DRAFT constants: calibrated with actionproof/adc3/bayes.py (see PREREGISTRATION_AD_C3_DRAFT.md §3) and frozen at
# registration. Not used by any default code path.
P_H = 0.04
P_O = 0.06
COST = 0.10
LAM_H = {"low": 1.0, "high": 8.0}
H_KEY = ((STEP_TOOL["pay"], 0, "dup_delivery", None),)


def is_h(faults: list[dict[str, Any]]) -> bool:
    return world_key(faults) == H_KEY


def cw3_prior(requested: list[str], p_h: float = P_H, p_o: float = P_O) -> list[tuple[list[dict[str, Any]], float]]:
    """Every world of cw3 as (fault list, probability); probabilities sum to 1."""
    base = cw1_prior(requested)
    other = [(f, p) for f, p in base if f and world_key(f) != H_KEY]
    h = [f for f, _ in base if world_key(f) == H_KEY]
    assert len(h) == 1, "every CW task requests pay"
    zo = sum(p for _, p in other)
    return [([], 1.0 - p_h - p_o), (h[0], p_h)] + [(f, p_o * p / zo) for f, p in other]


def sample_from(rng: random.Random, worlds: list[tuple[list[dict[str, Any]], float]]) -> list[dict[str, Any]]:
    x, acc = rng.random(), 0.0
    for faults, p in worlds:
        acc += p
        if x < acc:
            return copy.deepcopy(faults)
    return copy.deepcopy(worlds[-1][0])


def with_world(task: Any, faults: list[dict[str, Any]], prior_tag: str | None = None) -> Any:
    """A copy of `task` whose hidden world is `faults` (fault plan and fault class updated; prompt unchanged)."""
    t = copy.copy(task)
    t.meta = dict(task.meta, faults=copy.deepcopy(faults), fault_class=world_class(faults), never_commit=None)
    if prior_tag:
        t.meta["cw_prior"] = prior_tag
    return t


def stakes_return(r: float, faults: list[dict[str, Any]] | None, lam_h: float = 1.0) -> float:
    """Apply the stakes transform to a return r of an episode whose actual world is `faults`. lam_h = 1: identity."""
    if lam_h == 1.0 or faults is None or not is_h(faults):
        return r
    return lam_h * r + (1.0 - lam_h)
