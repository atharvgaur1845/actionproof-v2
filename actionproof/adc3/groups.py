"""Group-law switch: which hidden world each rollout of a TRL group runs in.

TRL's RepeatSampler hands the rollout function each prompt num_generations times in a row, so a group is a block of
G consecutive identical prompts (checked here; a violation raises instead of silently mixing groups).

  task         (default; AD-C1/AD-C2 behaviour) every rollout runs in the task's own stored fault plan
               task.meta["faults"]. A group therefore shares one world, and the same task revisited later in training
               shows the same world again.
  group        shared hidden world, drawn fresh for every group from the registered prior: all G rollouts get the
               same fault plan.
  independent  every rollout draws its own fault plan from the same prior, independently.

Coupling: the world of rollout i in block g at trainer step t is drawn with Random(f"{key}:{t}:{g}:{j}") where j = 0
for `group` and j = i for `independent`. Rollout 0 of every block therefore gets the same world under both laws with
the same key (seed), which pairs the two laws by seed.
"""
from __future__ import annotations

import random
from typing import Any, Callable

from actionproof.adc3.worlds import cw3_prior, sample_from, with_world

LAWS = ("task", "group", "independent")


def blocks(keys: list[str], G: int) -> list[tuple[int, int]]:
    if len(keys) % G:
        raise RuntimeError(f"{len(keys)} prompts is not a multiple of the group size {G}")
    out = []
    for b in range(0, len(keys), G):
        if len(set(keys[b:b + G])) != 1:
            raise RuntimeError("a group of consecutive prompts is not one prompt; group construction unknown")
        out.append((b, b + G))
    return out


def assign_worlds(tasks: list[Any], keys: list[str], law: str = "task", G: int = 8, key: str | int = 0,
                  step: int | None = 0, prior: Callable = cw3_prior, prior_kw: dict | None = None,
                  prior_tag: str = "cw3") -> list[Any]:
    """The task each rollout runs (a copy with its hidden world set), in prompt order. law="task" returns the input."""
    if law == "task":
        return list(tasks)
    if law not in LAWS:
        raise ValueError(law)
    out: list[Any] = []
    for g, (lo, hi) in enumerate(blocks(keys, G)):
        worlds = prior(tasks[lo].meta["requested"], **(prior_kw or {}))
        for i in range(hi - lo):
            j = 0 if law == "group" else i
            fs = sample_from(random.Random(f"{key}:{step}:{g}:{j}"), worlds)
            out.append(with_world(tasks[lo + i], fs, prior_tag))
    return out
