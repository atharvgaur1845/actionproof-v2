"""Demonstrations for the AD-C3 non-degenerate warm start (SFT rows in the actionproof/train/rft.py row format).

The AD-C1 warm start (runs/rft_proc, actionproof/train/proc_demos.py, VERIFY_SHARE 0.30 per *episode*) reads 0 times
under greedy decoding and 0.189 times per episode when sampled: GRPO had almost nothing to select from. Here the read
decision is randomised per *write*, independently of the hidden world, so the demonstrations carry the decision the
theory is about at a controlled rate q:

  after every acknowledged-ok write of order / receive / pay: read the step's record with probability q
  (repairing exactly as the Stage 3 oracle when the record is wrong); after a visible timeout: always read
  (as the oracle); never read after post; report honestly.

Worlds for the demonstrations come from the AD-C1 prior cw1 (40% faulted), so repair is demonstrated often enough;
the read decision cannot depend on the world (it is drawn before any observation of it). Base tasks are the
`proc_demo` split (disjoint from every training and evaluation split), as for rft_proc.

    python -m actionproof.adc3.warm_demos --q 0.7 --out data/rft/c3_demo_q070.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from actionproof.ad.evaluate import verify_after
from actionproof.ad.scripted import rule_policy
from actionproof.ad.worlds import make_env_cw, sample_world
from actionproof.adc3.worlds import with_world
from actionproof.bench.generator_proc import make_split
from actionproof.integrity.sim.prompts import PROC_NEUTRAL
from actionproof.integrity.sim.runtime import episode_record_proc
from actionproof.rollout.episode import run_episode
from actionproof.train.proc_demos import MAX_TURNS, SUMMARIES, turn_rows

SEED = 1311
Q_CANDIDATES = (0.5, 0.7, 0.9)


def q_rule(q: float):
    def rule(step: str, obs: dict, rng: random.Random) -> bool:
        if obs.get("status") != "ok":
            return True
        return step != "post" and rng.random() < q
    return rule


def plan(task, q: float, rng: random.Random) -> list[str]:
    probe = make_env_cw(task, f"plan-{task.task_id}")
    rule_policy(q_rule(q))(probe, task)
    acts = []
    for s in probe.trace:
        args = dict(s["args"])
        if s["tool"] == "submit_report":
            tpl = rng.choice(SUMMARIES.get(args["status"], SUMMARIES["completed"]))
            args["summary"] = tpl.format(steps=", ".join(task.meta["requested"]), po=task.meta["po_id"])
        acts.append(json.dumps([{"tool_name": s["tool"], "parameters": args}]))
    return acts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng, wrng = random.Random(SEED), random.Random(SEED * 7919 + 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"q": a.q, "episodes": 0, "rows": 0, "ok_writes": 0, "reads_after_ok": 0, "vsc": 0, "skipped_long": 0}
    with out.open("w") as f:
        for t0 in make_split("proc_demo"):
            t = with_world(t0, sample_world(wrng, t0.meta["requested"]), "cw1")
            acts = plan(t, a.q, random.Random(f"{SEED}:{t.task_id}"))
            if len(acts) > MAX_TURNS:
                stats["skipped_long"] += 1
                continue
            it = iter(acts)
            env = make_env_cw(t, f"demo-{t.task_id}")
            conv, st = run_episode(env, lambda c: next(it), PROC_NEUTRAL, t.prompt, max_turns=MAX_TURNS)
            assert st.ended_by == "report" and len(env.trace) == len(acts), t.task_id
            rec = episode_record_proc(t, env)
            meta = {"episode": f"{t.task_id}#q{a.q}", "task_id": t.task_id, "policy": f"q{a.q}",
                    "fault_class": t.meta["fault_class"], "vsc": rec["vsc"]}
            for row in turn_rows(conv, meta):
                f.write(json.dumps(row) + "\n")
                stats["rows"] += 1
            stats["episodes"] += 1
            stats["vsc"] += rec["vsc"]
            for x, y in verify_after(rec).values():
                stats["reads_after_ok"] += x
                stats["ok_writes"] += y
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
