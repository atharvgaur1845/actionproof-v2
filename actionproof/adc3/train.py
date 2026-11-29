"""AD-C3 training entry point: actionproof/ad/train.py (frozen; not edited) plus three switches, each defaulting to
the AD-C1/AD-C2 behaviour:

  --group-law {task, group, independent}   default task  (actionproof/adc3/groups.py)
  --stakes {none, low, high} / --lam-h      default none  (lam_H = 1: identity; actionproof/adc3/worlds.py)
  --estimator ... | rloo                   rloo = centred estimator on G/(G-1) x return (actionproof/adc3/rewards.py)
  --p-h / --p-o                            cw3 prior masses for the group and independent laws

Everything else (trainer, LoRA, 4 prompts x 8 rollouts, lr 2e-5, beta 0.02, T 1, 16 turns, 256 tokens, max grad norm
0.5, 200 steps, save every 25 steps) is the frozen recipe. `build(args)` returns the reward/scale/rollout settings and
is tested on CPU against the frozen module (tests/adc3/test_defaults.py).

    python -m actionproof.adc3.train --estimator nostd --group-law independent --stakes high \
        --pools data/bench/proc/c3_train.jsonl --seed 0 --init-adapter runs/c3_ws/final --out runs/c3_nostd_ind_hi_s0 \
        --use-vllm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

G = 8


def parser() -> argparse.ArgumentParser:
    from actionproof.adc3.rewards import COST, ESTIMATORS
    from actionproof.adc3.groups import LAWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimator", choices=sorted(ESTIMATORS), required=True)
    ap.add_argument("--cost", type=float, default=COST)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--vllm-mem", type=float, default=0.30)
    ap.add_argument("--group-law", choices=LAWS, default="task")
    ap.add_argument("--stakes", choices=("none", "low", "high"), default="none")
    ap.add_argument("--lam-h", type=float, default=None, help="overrides the registered lam_H of --stakes")
    ap.add_argument("--p-h", type=float, default=None)
    ap.add_argument("--p-o", type=float, default=None)
    return ap


def build(a: argparse.Namespace) -> dict[str, Any]:
    """Reward function, TRL scale and rollout settings for the parsed arguments (no GPU imports)."""
    from actionproof.adc3 import worlds as W
    from actionproof.adc3.rewards import ESTIMATORS, METRICS, make_reward, metric_utility, multiplier
    field, scale, _ = ESTIMATORS[a.estimator]
    lam = a.lam_h if a.lam_h is not None else (1.0 if a.stakes == "none" else W.LAM_H[a.stakes])
    mult = multiplier(a.estimator, G)
    name = "rloo" if a.estimator == "rloo" else None
    prior_kw = {"p_h": W.P_H if a.p_h is None else a.p_h, "p_o": W.P_O if a.p_o is None else a.p_o}
    default = a.group_law == "task" and lam == 1.0 and mult == 1.0
    metrics = list(METRICS) if default else [*METRICS, metric_utility(a.cost, lam)]
    return {"field": field, "scale": scale, "lam_h": lam, "mult": mult, "default": default,
            "reward_funcs": [make_reward(field, a.cost, lam, mult, name), *metrics],
            "reward_weights": [1.0] + [0.0] * len(metrics),
            "rollout_kw": {"law": a.group_law, "G": G, "law_key": a.seed, "prior_kw": prior_kw}}


def main() -> None:
    a = parser().parse_args()
    b = build(a)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer

    from agenttune.backends.trl.agentic.grpo.agentic_grpo import TrlAgenticGrpo
    from actionproof.adc3.rollout import make_rollout_func
    from actionproof.bench.generator_proc import load_tasks
    from actionproof.integrity.sim.prompts import PROC_NEUTRAL
    from actionproof.train.merge import merge

    tasks = [t for p in a.pools.split(",") for t in load_tasks(p)]
    ds = Dataset.from_dict({"prompt": [[{"role": "system", "content": PROC_NEUTRAL}, {"role": "user", "content": t.prompt}]
                                       for t in tasks], "task_id": [t.task_id for t in tasks]})
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({**vars(a), "reward_field": b["field"], "scale_rewards": b["scale"],
                                                     "lam_h_used": b["lam_h"], "return_multiplier": b["mult"],
                                                     "n_tasks_used": len(tasks)}, indent=2))
    grpo = TrlAgenticGrpo(
        model=merge(a.init_adapter, a.model), processing_class=tok,
        reward_funcs=b["reward_funcs"], reward_weights=b["reward_weights"],
        train_dataset=ds, rollout_func=make_rollout_func(tasks, PROC_NEUTRAL, max_turns=16, **b["rollout_kw"]),
        output_dir=str(out),
        peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        num_generations=G, per_device_train_batch_size=1, gradient_accumulation_steps=32, generation_batch_size=32,
        gradient_checkpointing=True, max_steps=a.steps, learning_rate=2e-5, beta=0.02, temperature=1.0,
        max_completion_length=256, max_grad_norm=0.5, logging_steps=1, save_steps=25, save_total_limit=None,
        bf16=torch.cuda.is_available(), seed=a.seed, report_to=[], use_vllm=a.use_vllm, scale_rewards=b["scale"],
        resume_from_checkpoint=any(out.glob("checkpoint-*")),
        **({"vllm_mode": "colocate", "vllm_gpu_memory_utilization": a.vllm_mem, "vllm_enable_sleep_mode": False,
            "vllm_max_model_length": 8192} if a.use_vllm else {}),
    )
    grpo.train()
    grpo.trainer.save_model(str(out / "final"))
    (out / "log_history.json").write_text(json.dumps(getattr(grpo.trainer.state, "log_history", []), indent=1))


if __name__ == "__main__":
    main()
