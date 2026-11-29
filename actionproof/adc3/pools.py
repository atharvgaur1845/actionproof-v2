"""AD-C3 task pools (written once, at registration, by `python -m actionproof.adc3.pools`; refuses to overwrite).

Base tasks (workflow, state, prompt) come from the ProcureSim generator as in actionproof/ad/pools.py; hidden worlds
come from the cw3 prior (actionproof/adc3/worlds.py), never from the prompt.

  c3_train  400 tasks, seed 1301   training. Fault plans drawn from cw3 (used only by --group-law task); the
                                   registered laws `group` and `independent` redraw worlds per group / per rollout.
  c3_dev    150 tasks, seed 1302   warm-start band and pilot; stratified like c3_test
  c3_test   400 tasks, seed 1303   sealed confirmatory split, stratified by world stratum:
                                   clean 160, H 120, other-fault 120 (other drawn from cw3 restricted to `other`)

Prior-weighted metrics on stratified splits use the per-task weight w = prior mass of the stratum / stratum share
(`stratum_weights`), so a weighted mean estimates the cw3-prior expectation. Instance-disjointness (task ids, PO ids,
prompts) from every cw_* split and from each other is asserted.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from actionproof.ad.worlds import world_class
from actionproof.adc3.worlds import P_H, P_O, cw3_prior, is_h, sample_from
from actionproof.bench.generator_proc import DATA, make_task

POOLS = {"c3_train": (400, 1301, None), "c3_dev": (150, 1302, (0.4, 0.3, 0.3)), "c3_test": (400, 1303, (0.4, 0.3, 0.3))}
STRATA = ("clean", "H", "other")


def stratum(faults: list[dict[str, Any]]) -> str:
    return "clean" if not faults else "H" if is_h(faults) else "other"


def stratum_prior() -> dict[str, float]:
    return {"clean": 1.0 - P_H - P_O, "H": P_H, "other": P_O}


def stratum_weights(shares: tuple[float, float, float]) -> dict[str, float]:
    pr = stratum_prior()
    return {s: pr[s] / sh for s, sh in zip(STRATA, shares)}


def _draw(rng: random.Random, requested: list[str], want: str | None) -> list[dict[str, Any]]:
    worlds = cw3_prior(requested)
    if want is not None:
        worlds = [(f, p) for f, p in worlds if stratum(f) == want]
        z = sum(p for _, p in worlds)
        worlds = [(f, p / z) for f, p in worlds]
    return sample_from(rng, worlds)


def make_pool(name: str, n: int, seed: int, shares: tuple[float, float, float] | None):
    rng, frng = random.Random(seed), random.Random(seed * 7919 + 1)
    if shares is None:
        plan = [None] * n
    else:
        counts = [round(n * s) for s in shares]
        counts[0] += n - sum(counts)
        plan = [s for s, k in zip(STRATA, counts) for _ in range(k)]
        random.Random(seed * 31 + 7).shuffle(plan)
    out = []
    for i in range(n):
        t = make_task(name, i, rng)
        faults = _draw(frng, t.meta["requested"], plan[i])
        t.meta.update(faults=faults, never_commit=None, fault_class=world_class(faults), cw_prior="cw3",
                      c3_stratum=stratum(faults))
        out.append(t)
    return out


def main() -> None:
    from actionproof.stage3.tasks import write
    seen_ids, seen_po, seen_prompt = set(), set(), set()
    for p in sorted(DATA.glob("cw_*.jsonl")):
        for line in p.open():
            r = json.loads(line)
            seen_ids.add(r["task_id"]); seen_prompt.add(r["prompt"]); seen_po.add(r["meta"].get("po_id"))
    manifest = {}
    for name, (n, seed, shares) in POOLS.items():
        if (DATA / f"{name}.jsonl").exists():
            raise SystemExit(f"{name} exists; AD-C3 pools are written once")
        ts = make_pool(name, n, seed, shares)
        for t in ts:
            assert t.task_id not in seen_ids and t.prompt not in seen_prompt and t.meta["po_id"] not in seen_po, t.task_id
            seen_ids.add(t.task_id); seen_prompt.add(t.prompt); seen_po.add(t.meta["po_id"])
        write(name, ts)
        h = hashlib.sha256((DATA / f"{name}.jsonl").read_bytes()).hexdigest()
        cls: dict[str, int] = {}
        for t in ts:
            cls[t.meta["c3_stratum"]] = cls.get(t.meta["c3_stratum"], 0) + 1
        manifest[name] = {"n": n, "seed": seed, "shares": shares, "sha256": h, "strata": cls,
                          "weights": stratum_weights(shares) if shares else None}
    Path(DATA / "c3_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
