"""AD-C3 frozen-gradient mechanism pilot (PREREGISTRATION_AD_C3_DRAFT.md §4). Runs BEFORE any AD-C3 training.

Question. At a fixed (frozen) policy, does the policy-gradient update the trainer would take behave as the theory
says when the stakes of one hidden world change? Theorem 1: under the shared group law GRPO's update is invariant to a
positive affine rescaling of the returns inside any one world (up to the eps factor); the std-free update is not.
Proposition 1: the std-free expected update is the same under every group law. Nothing is trained.

Procedure (--llm, one GPU):
  1. Load a frozen policy (base + optional adapter, merged) in vLLM and in HF with a fresh LoRA (r 16, the trainer's
     targets; at a fresh LoRA only lora_B has a gradient, exactly as at the trainer's first step).
  2. For each of N tasks and each pilot world z (clean, H = duplicated payment, phantom at pay, partial 1/2 at pay),
     sample G rollouts at T = 1 with the world forced (actionproof/adc3/rollout.py, world_override).
  3. For every rollout i: R_i = r_v - c * reads (low stakes), reads, pay-read indicator, completion-token count n_i
     and g_i = grad_theta sum_t log pi(a_t | h_t) over the policy's own tokens. g_i is stored as a CountSketch of
     dimension D (inner products preserved in expectation); the full-space check (5) keeps exact vectors.
  4. Counterfactual stakes: R^lam = stakes(R, z, lam) for lam in LAMS (H only; the other worlds untouched), and a
     control rescaling of the clean world. For every estimator (grpo, nostd, rloo) and law:
        shared       U = sum_task sum_z w_z sum_{i in group(task, z)} A_i g_i
        independent  U = sum_task mean_b sum_i A_i g_i over B resampled groups whose members' worlds are drawn iid
                     from w (members drawn without replacement from that world's pool of the task)
     and report ||U||, relative change ||U(lam) - U(1)|| / ||U(1)||, the projection on the read direction
     v = sum_i (x_i - mean x) g_i (x = pay-read indicator; estimated on the held-out half of the rollouts), and the
     cosine with the value gradient grad J(lam) estimated on the held-out half (per-world-centred REINFORCE).
     Task bootstrap (B_BOOT) gives intervals.
  5. Full-space invariance: for the first K tasks the exact LoRA gradients of the shared groups are kept and
     ||U_grpo(lam) - U_grpo(1)|| / ||U_grpo(1)|| is computed without sketching.

Everything in 4 is numpy over (R, world, x, sketch) and is the same code that --toy runs on a one-logit policy
(score r - pi), where tests/adc3/test_frozen_gradient_pilot.py checks it against actionproof/theory/exact.py.

    python scripts/theory/frozen_gradient_pilot.py --toy
    python scripts/theory/frozen_gradient_pilot.py --llm --base runs/rft_proc/merged --tag ws_c1 \
        --tasks data/bench/proc/cw_dev.jsonl --n-tasks 40 --out results/ad/c3_pilot
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EPS = 1e-4
ESTS = ("grpo", "nostd", "rloo")
LAWS = ("shared", "independent")
LAMS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


# ------------------------------------------------------------------------------------------------ estimators
def advantages(R: np.ndarray, est: str, eps: float = EPS) -> np.ndarray:
    """Per-rollout advantages of one group (TRL conventions: Bessel std + eps for GRPO; exact.py's definitions)."""
    R = np.asarray(R, dtype=float)
    G = len(R)
    d = R - R.mean()
    if est == "grpo":
        den = math.sqrt((d ** 2).sum() / (G - 1)) + eps
        return d / den if den > 1e-15 else np.zeros_like(d)
    if est == "nostd":
        return d
    if est == "rloo":
        return d * G / (G - 1)
    raise ValueError(est)


def stakes(R: np.ndarray, target: np.ndarray, lam: float, kappa: float | None = None) -> np.ndarray:
    """Per-world positive affine transform lam R + kappa on the rollouts flagged by `target` (default kappa 1 - lam,
    the registered stakes transform of actionproof/adc3/worlds.py)."""
    k = (1.0 - lam) if kappa is None else kappa
    return np.where(target, lam * R + k, R)


# ------------------------------------------------------------------------------------------------ toy (exact)
def _rollout_cats(pb: Any, z: int, pi: float) -> list[tuple[float, int, float]]:
    """(probability, r, return) of one rollout in state z under verify probability pi."""
    out = []
    for r in (0, 1):
        pr = pi if r else 1.0 - pi
        for p, R, _, _ in pb.out[z][r]:
            if pr * p > 0:
                out.append((pr * p, r, R))
    return out


def toy_expected_update(pb: Any, pi: float, G: int, law: str, est: str, eps: float = EPS) -> float:
    """Exact expected group update sum_i A_i (r_i - pi) of the pilot's estimator code on a one-logit policy, by
    enumerating every G-tuple of rollouts (law: shared or independent). Matches exact.expected_update."""
    tot = 0.0
    if law == "shared":
        for z, wz in enumerate(pb.w):
            if wz <= 0:
                continue
            cats = _rollout_cats(pb, z, pi)
            for tup in itertools.product(cats, repeat=G):
                p = wz * math.prod(c[0] for c in tup)
                A = advantages(np.array([c[2] for c in tup]), est, eps)
                tot += p * float((A * (np.array([c[1] for c in tup]) - pi)).sum())
        return tot
    if law in ("independent", "iid"):
        cats = [(wz * p, r, R) for z, wz in enumerate(pb.w) if wz > 0 for p, r, R in _rollout_cats(pb, z, pi)]
        for tup in itertools.product(cats, repeat=G):
            p = math.prod(c[0] for c in tup)
            A = advantages(np.array([c[2] for c in tup]), est, eps)
            tot += p * float((A * (np.array([c[1] for c in tup]) - pi)).sum())
        return tot
    raise ValueError(law)


def toy_sample(pb: Any, pi: float, n_tasks: int, G: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Pilot-format data from a one-logit policy: every task has G rollouts in every state; the 'gradient' of a
    rollout is its score r - pi (D = 1)."""
    rows = {"task": [], "world": [], "R": [], "x": [], "g": []}
    for t in range(n_tasks):
        for z in range(pb.K):
            for _ in range(G):
                r = int(rng.random() < pi)
                outs = pb.out[z][r]
                ps = np.array([o[0] for o in outs])
                o = outs[rng.choice(len(outs), p=ps / ps.sum())]
                rows["task"].append(t); rows["world"].append(z); rows["R"].append(o[1]); rows["x"].append(r)
                rows["g"].append([r - pi])
    return {k: np.array(v, dtype=float if k in ("R", "x", "g") else int) for k, v in rows.items()}


# ------------------------------------------------------------------------------------------------ analysis
def law_update(data: dict[str, np.ndarray], w: np.ndarray, R: np.ndarray, est: str, law: str, G: int,
               rng: np.random.Generator | None = None, B: int = 64, eps: float = EPS,
               idx: np.ndarray | None = None) -> np.ndarray:
    """Per-task updates (rows) of `est` under `law`, as linear combinations of the rollouts' gradient rows.
    Shared: sum_z w_z U(group of task's z-rollouts). Independent: mean over B groups with iid worlds ~ w."""
    g = data["g"]
    tasks = np.unique(data["task"]) if idx is None else idx
    out = np.zeros((len(tasks), g.shape[1]))
    for j, t in enumerate(tasks):
        m = data["task"] == t
        ii = np.where(m)[0]
        pools = {z: ii[data["world"][ii] == z] for z in range(len(w))}
        if law == "shared":
            for z, wz in enumerate(w):
                if wz <= 0 or len(pools[z]) < G:
                    continue
                sel = pools[z][:G]
                out[j] += wz * (advantages(R[sel], est, eps)[:, None] * g[sel]).sum(axis=0)
        elif law == "independent":
            rng = rng or np.random.default_rng(0)
            acc = np.zeros(g.shape[1])
            for _ in range(B):
                zs = rng.choice(len(w), size=G, p=w)
                sel = []
                for z, k in zip(*np.unique(zs, return_counts=True)):
                    sel.extend(rng.choice(pools[z], size=k, replace=len(pools[z]) < k))
                sel = np.array(sel)
                acc += (advantages(R[sel], est, eps)[:, None] * g[sel]).sum(axis=0)
            out[j] = acc / B
        else:
            raise ValueError(law)
    return out


def value_gradient(data: dict[str, np.ndarray], w: np.ndarray, R: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per-task unbiased estimate of grad J = sum_z w_z E[(R - b_z) grad log p | z] (per-world-centred REINFORCE)."""
    g = data["g"]
    out = np.zeros((len(idx), g.shape[1]))
    for j, t in enumerate(idx):
        for z, wz in enumerate(w):
            sel = np.where((data["task"] == t) & (data["world"] == z))[0]
            if wz <= 0 or len(sel) < 2:
                continue
            d = R[sel] - R[sel].mean()
            out[j] += wz * (d[:, None] * g[sel]).sum(axis=0) * len(sel) / (len(sel) - 1) / len(sel)
    return out


def read_direction(data: dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    m = np.isin(data["task"], idx)
    x, g = data["x"][m], data["g"][m]
    v = ((x - x.mean())[:, None] * g).sum(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def analyse(data: dict[str, np.ndarray], w: np.ndarray, target_world: int, G: int = 8, lams=LAMS,
            seed: int = 0, B: int = 64, n_boot: int = 1000, eps: float = EPS, control_world: int | None = 0) -> dict:
    """All pilot statistics. data: task, world, R (low-stakes return), x (pay-read indicator), g (gradient rows)."""
    rng = np.random.default_rng(seed)
    tasks = np.unique(data["task"])
    perm = rng.permutation(tasks)
    half_a, half_b = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])
    v = read_direction(data, half_b)
    target = data["world"] == target_world
    res: dict[str, Any] = {"lams": list(lams), "n_tasks": int(len(tasks)), "rows": []}
    per_task: dict[tuple, np.ndarray] = {}
    for law in LAWS:
        for est in ESTS:
            for lam in lams:
                Rl = stakes(data["R"], target, lam)
                per_task[(law, est, lam)] = law_update(data, w, Rl, est, law, G, np.random.default_rng(seed + 1), B,
                                                       eps, idx=tasks)
    gj = {lam: value_gradient(data, w, stakes(data["R"], target, lam), half_b) for lam in lams}
    ia = np.isin(tasks, half_a)
    for (law, est, lam), U in per_task.items():
        U1 = per_task[(law, est, lams[0])].sum(axis=0)
        Ul = U.sum(axis=0)
        boot = []
        for _ in range(n_boot):
            k = rng.integers(0, len(tasks), len(tasks))
            boot.append(float(U[k].sum(axis=0) @ v))
        res["rows"].append({
            "law": law, "est": est, "lam": lam, "norm": float(np.linalg.norm(Ul)),
            "rel_change": float(np.linalg.norm(Ul - U1) / max(np.linalg.norm(U1), 1e-300)),
            "cos_with_lam1": _cos(Ul, U1),
            "proj_read": float(Ul @ v), "proj_read_ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
            "cos_value_grad_heldout": _cos(U[ia].sum(axis=0), gj[lam].sum(axis=0))})
    if control_world is not None:
        ctrl = data["world"] == control_world
        for est in ESTS:
            U1 = law_update(data, w, data["R"], est, "shared", G, eps=eps, idx=tasks).sum(axis=0)
            U5 = law_update(data, w, stakes(data["R"], ctrl, 5.0, -2.0), est, "shared", G, eps=eps, idx=tasks).sum(axis=0)
            res.setdefault("control_rescale", {})[est] = float(np.linalg.norm(U5 - U1) / max(np.linalg.norm(U1), 1e-300))
    return res


# ------------------------------------------------------------------------------------------------ toy driver
def run_toy() -> dict:
    from actionproof.theory import exact as ex
    from actionproof.theory.problems import rescale_states, verification
    pb = verification(p=[0.06, 0.04], L=[0.0, 0.0], s=[0.75, 0.75], c=0.10, V=1.0)
    out = {"exact_match": [], "invariance": []}
    for law, est, pi in itertools.product(("shared", "iid"), ESTS, (0.3, 0.5)):
        a = toy_expected_update(pb, pi, 4, law, est)
        b = ex.expected_update(pb, pi, 4, law, est)
        out["exact_match"].append({"law": law, "est": est, "pi": pi, "pilot": a, "exact": b, "abs_diff": abs(a - b)})
    for lam in (2.0, 8.0, 32.0):
        hi = rescale_states(pb, [1.0, 1.0, lam], [0.0, 0.0, 1.0 - lam])
        for law, est in itertools.product(("shared", "iid"), ESTS):
            u0 = toy_expected_update(pb, 0.5, 4, law, est, eps=1e-12)
            u1 = toy_expected_update(hi, 0.5, 4, law, est, eps=1e-12)
            out["invariance"].append({"lam": lam, "law": law, "est": est, "U_low": u0, "U_high": u1,
                                      "U_high_exact": ex.expected_update(hi, 0.5, 4, law, est, eps=1e-12),
                                      "rel_change": abs(u1 - u0) / abs(u0)})
    data = toy_sample(pb, 0.5, 300, 8, np.random.default_rng(1))
    out["sampled"] = analyse(data, np.array(pb.w), target_world=2, n_boot=200, B=16)
    return out


# ------------------------------------------------------------------------------------------------ LLM driver
PILOT_WORLDS = ("clean", "H", "phantom:pay", "partial:pay")


def pilot_worlds(requested: list[str]) -> tuple[list[list[dict]], np.ndarray]:
    """The four pilot worlds of a task and their weights: cw3 masses conditional on an ok pay acknowledgement, with
    clean absorbing every world that leaves pay unfaulted (actionproof/adc3/worlds.py)."""
    from actionproof.ad.worlds import world_key
    from actionproof.adc3.worlds import H_KEY, cw3_prior
    from actionproof.integrity.sim.env import STEP_TOOL
    pay = STEP_TOOL["pay"]
    m = np.zeros(4)
    for fs, p in cw3_prior(requested):
        if world_key(fs) == H_KEY:
            m[1] += p
        elif fs and fs[0]["tool"] == pay and fs[0]["kind"] == "phantom":
            m[2] += p
        elif fs and fs[0]["tool"] == pay and fs[0]["kind"] == "partial":
            m[3] += p
        elif not (fs and fs[0]["tool"] == pay):
            m[0] += p
    worlds = [[], [{"tool": pay, "k": 0, "kind": "dup_delivery"}], [{"tool": pay, "k": 0, "kind": "phantom"}],
              [{"tool": pay, "k": 0, "kind": "partial", "ratio": 0.5}]]
    return worlds, m / m.sum()


def run_llm(a: argparse.Namespace) -> None:  # pragma: no cover - GPU only
    import types
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    from actionproof.ad.evaluate import verify_after
    from actionproof.adc3.rollout import make_rollout_func
    from actionproof.bench.generator_proc import load_tasks
    from actionproof.integrity.sim.prompts import PROC_NEUTRAL
    from actionproof.train.merge import merge

    path = merge(a.adapter, a.base) if a.adapter else a.base
    tasks = load_tasks(a.tasks)[: a.n_tasks]
    tok = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, gpu_memory_utilization=a.vllm_mem, max_model_len=8192, dtype="bfloat16", seed=a.seed)
    shim = types.SimpleNamespace(processing_class=tok, vllm_generation=types.SimpleNamespace(llm=llm),
                                 state=types.SimpleNamespace(global_step=0))
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    torch.manual_seed(a.seed)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    P = sum(p.numel() for p in params)
    gen = torch.Generator(device="cpu").manual_seed(20261129)
    h_idx = torch.randint(0, a.sketch_dim, (P,), generator=gen).cuda()
    h_sgn = (torch.randint(0, 2, (P,), generator=gen) * 2 - 1).to(torch.float32).cuda()
    rows: dict[str, list] = {"task": [], "world": [], "R": [], "x": [], "reads": [], "n_tok": [], "g": [], "fc": []}
    full: list[torch.Tensor] = []
    weights = []
    for ti, t in enumerate(tasks):
        worlds, wv = pilot_worlds(t.meta["requested"])
        weights.append(wv.tolist())
        prompts = [[{"role": "system", "content": PROC_NEUTRAL}, {"role": "user", "content": t.prompt}]] * (4 * a.G)
        rf = make_rollout_func([t], PROC_NEUTRAL, max_turns=16, world_override=lambda i, _t: worlds[i // a.G])
        out = rf(prompts, trainer=shim)
        for i, rec in enumerate(out["ap_episodes"]):
            ids = torch.tensor(out["prompt_ids"][i] + out["completion_ids"][i]).cuda()[None]
            mask = torch.tensor([0] * len(out["prompt_ids"][i]) + out["env_mask"][i], dtype=torch.float32).cuda()
            model.zero_grad(set_to_none=True)
            pos = mask[1:].nonzero()[:, 0]  # positions whose next token is the policy's own
            logits = model(ids).logits[0, :-1][pos].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[0, 1:][pos][:, None])[:, 0]
            lp.sum().backward()
            flat = torch.cat([p.grad.reshape(-1).float() for p in params])
            sk = torch.zeros(a.sketch_dim, device="cuda").index_add_(0, h_idx, h_sgn * flat)
            if ti < a.full_k:
                full.append(flat.cpu())
            va = verify_after(rec).get("pay", [0, 0])
            rows["task"].append(ti); rows["world"].append(i // a.G)
            rows["R"].append(float(rec["score"]["r_v"]) - a.cost * rec["n_verify"])
            rows["x"].append(float(va[0] > 0)); rows["reads"].append(rec["n_verify"])
            rows["n_tok"].append(int(mask.sum().item())); rows["g"].append(sk.cpu().numpy()); rows["fc"].append(rec["fault_class"])
        print(f"task {ti + 1}/{len(tasks)}", flush=True)
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    data = {"task": np.array(rows["task"]), "world": np.array(rows["world"]), "R": np.array(rows["R"]),
            "x": np.array(rows["x"]), "g": np.stack(rows["g"]).astype(np.float64)}
    np.savez_compressed(outd / f"{a.tag}.npz", reads=np.array(rows["reads"]), n_tok=np.array(rows["n_tok"]),
                        weights=np.array(weights), **data)
    w = np.array(weights).mean(axis=0)
    res = {"tag": a.tag, "base": a.base, "adapter": a.adapter, "cost": a.cost, "G": a.G, "sketch_dim": a.sketch_dim,
           "lora_params": P, "pilot_worlds": PILOT_WORLDS, "w": w.tolist(),
           "read_rate_by_world": {PILOT_WORLDS[z]: float(data["x"][data["world"] == z].mean()) for z in range(4)}}
    for norm in ("sequence", "batch"):
        d = dict(data)
        if norm == "sequence":
            d["g"] = data["g"] / np.maximum(np.array(rows["n_tok"]), 1)[:, None]
        res[f"analysis_{norm}"] = analyse(d, w, target_world=1, G=a.G, seed=a.seed)
    if full:  # exact full-space Theorem 1 check on the first full_k tasks (shared groups)
        F = torch.stack(full).double()
        m = data["task"] < a.full_k
        sub = {k: v[m] for k, v in data.items() if k != "g"}
        chk = {}
        for lam in LAMS[1:]:
            Rl = stakes(sub["R"], sub["world"] == 1, lam)
            for est in ESTS:
                u = {}
                for name, RR in (("1", sub["R"]), ("lam", Rl)):
                    acc = torch.zeros(F.shape[1], dtype=torch.float64)
                    for t in np.unique(sub["task"]):
                        for z in range(4):
                            sel = np.where((sub["task"] == t) & (sub["world"] == z))[0]
                            A = torch.tensor(advantages(RR[sel], est), dtype=torch.float64)
                            acc += w[z] * (A[:, None] * F[sel]).sum(0)
                    u[name] = acc
                chk[f"{est}@{lam}"] = float((u["lam"] - u["1"]).norm() / u["1"].norm().clamp_min(1e-300))
        res["full_space_rel_change_shared"] = chk
    (outd / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("analysis")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--base", default="runs/rft_proc/merged")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--tasks", default="data/bench/proc/cw_dev.jsonl")
    ap.add_argument("--n-tasks", type=int, default=40)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--cost", type=float, default=0.10)
    ap.add_argument("--sketch-dim", type=int, default=16384)
    ap.add_argument("--full-k", type=int, default=3)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/ad/c3_pilot")
    a = ap.parse_args()
    if a.toy:
        r = run_toy()
        print("max |pilot - exact|:", max(x["abs_diff"] for x in r["exact_match"]))
        for x in r["invariance"]:
            print(f"lam {x['lam']:>4} {x['law']:>6} {x['est']:>5} rel change {x['rel_change']:.3e}")
        return
    if a.llm:
        run_llm(a)
        return
    ap.error("--toy or --llm")


if __name__ == "__main__":
    main()
