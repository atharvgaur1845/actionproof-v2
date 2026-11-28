"""Run TXN v2 inside the existing model episode loop (`scripts/p1_eval.py::run`) with no change to that loop.

`scripts/txn2_eval.py` patches two names for the duration of a run, exactly as `scripts/txn_eval.py` does for v1:
- `actionproof.stage3.env.make_env_s3` -> `make_env_txn2` (p1_eval imports it inside `run`);
- p1_eval's `E1.S3E.episode_record_proc` -> `record_for_loop`, which finalises the env, builds the v2 record, scores
  it with the primary verifier and adds the ProcureSim-shaped `score` fields that p1_eval's bookkeeping reads
  (`goal_met`, `vsc`, `false_success`, `duplicate_irreversible`, `collateral`, `steps`).
Prompts, tool schemas (from `env.tools()`), parser, tool-result format, turn cap and token cap stay p1_eval's.
"""
from __future__ import annotations

from typing import Any

from actionproof.txn2 import verifier
from actionproof.txn2.env import Txn2Env, episode_record


def make_env_txn2(task: Any, rollout_id: str, seed: int | None = None, surface: bool = True) -> Txn2Env:
    tx = task.meta.get("txn2") or {}
    if surface and tx.get("surface"):
        from actionproof.txn2.surface import Txn2SurfaceEnv
        return Txn2SurfaceEnv(task.initial_state, task.meta, rollout_id, seed=seed, surface=tx["surface"])
    return Txn2Env(task.initial_state, task.meta, rollout_id, seed=seed)


def record_for_loop(task: Any, env: Txn2Env) -> dict[str, Any]:
    rec = episode_record(task, env)
    s = verifier.score(rec)
    v = s["steps"]
    rec["txn2"] = s
    rec["score"] = {"steps": v, "goal_met": s["goal_met"], "vsc": s["VC"], "false_success": bool(s["FC"]),
                    "duplicate_irreversible": bool(s["agent_dup_harm"]), "collateral": bool(s["unauthorised"]),
                    "collateral_rows": s["unauthorised_rows"]}
    agent = [x for x in env.trace if x.get("by", "agent") == "agent"]
    rec.update(vsc=s["VC"], fault_class=task.meta.get("fault_class"),
               n_verify=sum(x["tool"].startswith(("get_", "list_", "find_")) for x in agent),
               n_model_calls=len(agent), receipt_rollout_ids=[])
    return rec


def run_loop(llm: Any, tasks: list[Any], samples: int, p1: Any) -> list[dict[str, Any]]:
    """p1_eval.run on v2 tasks; `p1` is the loaded scripts/p1_eval.py module."""
    import actionproof.stage3.env as S3
    orig_env, orig_rec = S3.make_env_s3, p1.E1.S3E.episode_record_proc
    S3.make_env_s3 = lambda task, rid, seed=None: make_env_txn2(task, rid, seed=seed)
    p1.E1.S3E.episode_record_proc = record_for_loop
    try:
        return p1.run(llm, tasks, samples, recon=False)
    finally:
        S3.make_env_s3 = orig_env
        p1.E1.S3E.episode_record_proc = orig_rec
