"""Group-level table of every GRPO group in the released hidden-world training runs.

Input: the released training rollouts (HF dataset atharvgaur18/actionproof-traces, hidden_world/training_rollouts/
<run>.jsonl.gz; one row per rollout, 200 steps x 32 rollouts = 4 groups of 8 per step) and the logged trainer state
(hidden_world/train_state/<run>.json = TRL log_history; <run>.ema_scale.jsonl / .irc_scale.jsonl for the EMA arms).

A group is one block of 8 consecutive rollouts of one step (TRL's num_generations = 8; the block is checked to share
one task_id). For each group the table records the hidden world (fault_class, a property of the task), the reward the
trainer optimised, exactly as actionproof/ad/rewards.py and the run's entry point define it,

  grpo, nostd, awrb, awrbn (actionproof/ad/train.py)   R = field - c * n_verify, field = r_v (grpo, nostd) or
                                                        ad.r_bar (awrb, awrbn); c = 0.05 (c30 runs: 0.30; AD-C2 runs:
                                                        c001 = 0.01, c000 = 0)
  nostd_ema, awrbn_ema (actionproof/ad/train_ema.py)   same R (r_v / r_bar), scale 'none', advantages / EMA divisor
  nostd_ema_irc (actionproof/ad/train_irc.py)          episode bracket R = r_v - c * n_inf_reads; the -c of each
                                                        uninformative read is credited token-locally (not in this table)

and the advantages computed the way TRL 1.7.1 computes them (GRPOTrainer._generate_and_score_completions,
multi_objective_aggregation = sum_then_normalize): mean over the group, std = nanstd (Bessel-corrected), and

  adv_grpo    (R - mean) / (std + 1e-4)          scale_rewards = 'group'  (grpo, awrb)
  adv_nostd   R - mean                           scale_rewards = 'none'   (nostd, awrbn; Dr. GRPO-style)
  adv_trainer the episode-level advantage the run's trainer used: adv_grpo, adv_nostd, or adv_nostd / divisor_t
              (EMA runs; divisor recomputed with actionproof/ad/scale.py and checked against the logged one)

`read` marks rollouts that called at least one read tool (n_verify > 0).

Cross-checks against the logged trainer state (per step; TRL logs step t + 1 for rollout step t):
  reward        mean of R over the 32 rollouts               vs log_history[].reward
  reward_std    nanstd of R over the 32 rollouts             vs log_history[].reward_std
  zero_std      share of groups with std == 0 (torch.isclose) vs log_history[].frac_reward_zero_std
  ema           batch_mean_group_std and divisor             vs <run>.ema_scale.jsonl / .irc_scale.jsonl

    python scripts/theory/training_groups.py --src <dir with training_rollouts/ and train_state/> \
        --out results/theory/training_groups
    python scripts/theory/training_groups.py --download --out results/theory/training_groups   # anonymous HF
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from actionproof.ad.scale import EmaScale, group_stds  # noqa: E402

G = 8
EPS = 1e-4  # TRL 1.7.1: advantages / (std_rewards + 1e-4)
TOL = 1e-5  # logged values are float32
BASE = {"grpo": ("r_v", "group"), "nostd": ("r_v", "none"), "awrb": ("r_bar", "group"), "awrbn": ("r_bar", "none"),
        "nostd_ema": ("r_v", "ema"), "awrbn_ema": ("r_bar", "ema"), "nostd_ema_irc": ("r_v", "ema+irc")}
C2_COST = {"c000": 0.0, "c001": 0.01, "c005": 0.05}


def run_spec(run: str) -> dict[str, Any]:
    """Estimator, reward field, advantage scaling and read cost of a released run, from its registered tag."""
    m = re.fullmatch(r"ad_c2_([a-z_]+?)_(c\d{3})_s(\d+)", run)
    if m:
        est, cost, seed = m.group(1), C2_COST[m.group(2)], int(m.group(3))
    else:
        m = re.fullmatch(r"ad_([a-z_]+?)(c30)?_s(\d+)", run)
        if not m:
            raise ValueError(run)
        est, cost, seed = m.group(1), 0.30 if m.group(2) else 0.05, int(m.group(3))
    field, scale = BASE[est]
    entry = {"group": "actionproof.ad.train", "none": "actionproof.ad.train", "ema": "actionproof.ad.train_ema",
             "ema+irc": "actionproof.ad.train_irc"}[scale]
    return {"run": run, "estimator": est, "seed": seed, "cost": cost, "reward_field": field, "scale": scale,
            "entry_point": entry, "reads_charged": "n_inf_reads" if scale == "ema+irc" else "n_verify"}


def reward(e: dict[str, Any], spec: dict[str, Any]) -> float:
    base = float(e["score"]["r_v"]) if spec["reward_field"] == "r_v" else float(e["ad"]["r_bar"])
    return base - spec["cost"] * e[spec["reads_charged"]]


def nanstd(x: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    mu = sum(x) / len(x)
    return math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1))


def groups_of_run(rows: list[dict], spec: dict, ema_log: list[dict] | None) -> tuple[list[dict], dict]:
    by_step: dict[int, list[dict]] = {}
    for r in rows:
        by_step.setdefault(int(r["step"]), []).append(r)
    out, per_step = [], {}
    ema = EmaScale() if spec["scale"].startswith("ema") else None
    bad_blocks = 0
    for step in sorted(by_step):
        batch = by_step[step]
        R = [reward(e, spec) for e in batch]
        centred = []
        blocks = []
        for gi in range(0, len(batch), G):
            blk, rw = batch[gi:gi + G], R[gi:gi + G]
            if len({e["task_id"] for e in blk}) != 1 or len(blk) != G:
                bad_blocks += 1
            mu = sum(rw) / len(rw)
            sd = nanstd(rw)
            centred += [x - mu for x in rw]
            blocks.append((gi // G, blk, rw, mu, sd))
        div = m_t = None
        if ema is not None:
            div, m_t = ema.divisor_and_update(group_stds(centred, G))
        for gidx, blk, rw, mu, sd in blocks:
            a_g = [(x - mu) / (sd + EPS) for x in rw]
            a_n = [x - mu for x in rw]
            a_t = a_g if spec["scale"] == "group" else a_n if spec["scale"] == "none" else [x / div for x in a_n]
            worlds = sorted({e["fault_class"] for e in blk})
            out.append({
                "run": spec["run"], "estimator": spec["estimator"], "seed": spec["seed"], "cost": spec["cost"],
                "reward_field": spec["reward_field"], "scale": spec["scale"], "step": step, "group": gidx,
                "task_id": blk[0]["task_id"], "fault_class": worlds[0] if len(worlds) == 1 else worlds,
                "rollout_id": [e["rollout_id"] for e in blk],
                "reward": rw, "r_v": [float(e["score"]["r_v"]) for e in blk],
                "r_bar": [(e.get("ad") or {}).get("r_bar") for e in blk],
                "n_worlds": [(e.get("ad") or {}).get("n_worlds") for e in blk],
                "n_verify": [int(e["n_verify"]) for e in blk],
                **({"n_inf_reads": [int(e["n_inf_reads"]) for e in blk]} if spec["scale"] == "ema+irc" else {}),
                "read": [e["n_verify"] > 0 for e in blk], "vsc": [int(e["score"]["vsc"]) for e in blk],
                "mean": mu, "std": sd, "zero_std": abs(sd) <= 1e-8,
                "adv_grpo": a_g, "adv_nostd": a_n, "adv_trainer": a_t, "ema_divisor": div})
        per_step[step] = {"reward": sum(R) / len(R), "reward_std": nanstd(R),
                          "frac_zero_std": sum(abs(b[4]) <= 1e-8 for b in blocks) / len(blocks),
                          "divisor": div, "m_t": m_t}
    cc: dict[str, Any] = {"steps": len(by_step), "groups": len(out), "rollouts": len(rows),
                          "blocks_not_one_task_of_8": bad_blocks,
                          "groups_with_one_world": sum(isinstance(g["fault_class"], str) for g in out)}
    return out, {"per_step": per_step, **cc}


def crosscheck(per_step: dict, log: list[dict], ema_log: list[dict] | None) -> dict:
    logged = {}
    for e in log:  # last entry per step wins (a resumed run re-logs nothing it did not redo)
        if "reward" in e and "step" in e:
            logged[int(e["step"]) - 1] = e
    res: dict[str, Any] = {"logged_steps": len(logged)}
    for key, lk in (("reward", "reward"), ("reward_std", "reward_std"), ("frac_zero_std", "frac_reward_zero_std")):
        d = [abs(per_step[s][key] - float(logged[s][lk])) for s in per_step if s in logged and lk in logged[s]]
        res[key] = {"n": len(d), "agree": sum(x <= TOL for x in d), "max_abs_diff": max(d) if d else None}
    if ema_log is not None:
        el = {int(r["step"]): r for r in ema_log}
        for key, lk in (("divisor", "divisor"), ("m_t", "batch_mean_group_std")):
            d = [abs(per_step[s][key] - float(el[s][lk])) for s in per_step if s in el]
            res[f"ema_{key}"] = {"n": len(d), "agree": sum(x <= TOL for x in d), "max_abs_diff": max(d) if d else None}
    return res


def download(dst: Path) -> tuple[Path, str]:
    from huggingface_hub import HfApi, snapshot_download
    rev = HfApi(token=False).dataset_info("atharvgaur18/actionproof-traces").sha
    snapshot_download("atharvgaur18/actionproof-traces", repo_type="dataset", revision=rev, local_dir=str(dst),
                      allow_patterns=["hidden_world/training_rollouts/*", "hidden_world/train_state/*"], token=False)
    return dst / "hidden_world", rev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="directory holding training_rollouts/ and train_state/")
    ap.add_argument("--download", action="store_true", help="fetch them anonymously from the HF dataset")
    ap.add_argument("--cache", default=str(Path.home() / ".cache/actionproof_verify/traces"))
    ap.add_argument("--out", default=str(ROOT / "results/theory/training_groups"))
    ap.add_argument("--max-mb", type=float, default=50.0)
    a = ap.parse_args()
    rev = None
    if a.download:
        src, rev = download(Path(a.cache))
    else:
        src = Path(a.src)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.name[:-len(".jsonl.gz")] for p in (src / "training_rollouts").glob("*.jsonl.gz"))
    report: dict[str, Any] = {"source": str(src) if not a.download else "atharvgaur18/actionproof-traces",
                              "dataset_revision": rev, "trl": "1.7.1", "eps": EPS, "tolerance": TOL, "runs": {}}
    table = out / "training_groups.jsonl.gz"
    n_groups = 0
    with gzip.open(table, "wt") as f:
        for run in runs:
            spec = run_spec(run)
            rows = [json.loads(line) for line in gzip.open(src / "training_rollouts" / f"{run}.jsonl.gz", "rt")]
            ts = src / "train_state"
            ema_p = next((p for p in (ts / f"{run}.ema_scale.jsonl", ts / f"{run}.irc_scale.jsonl") if p.exists()), None)
            ema_log = [json.loads(x) for x in ema_p.read_text().splitlines() if x.strip()] if ema_p else None
            groups, info = groups_of_run(rows, spec, ema_log)
            for g in groups:
                f.write(json.dumps(g) + "\n")
            n_groups += len(groups)
            log = json.loads((ts / f"{run}.json").read_text()) if (ts / f"{run}.json").exists() else []
            cc = crosscheck(info.pop("per_step"), log, ema_log)
            report["runs"][run] = {**spec, **info, "crosscheck": cc}
            ok = all(v["agree"] == v["n"] for k, v in cc.items() if isinstance(v, dict))
            print(f"{run:24s} {spec['scale']:8s} c={spec['cost']:.2f} groups {len(groups)} "
                  + " ".join(f"{k} {v['agree']}/{v['n']}" for k, v in cc.items() if isinstance(v, dict))
                  + ("" if ok else "  <-- disagreement"), flush=True)
    mb = table.stat().st_size / 2 ** 20
    tot = {k: [0, 0] for k in ("reward", "reward_std", "frac_zero_std", "ema_divisor", "ema_m_t")}
    for r in report["runs"].values():
        for k, v in r["crosscheck"].items():
            if isinstance(v, dict):
                tot[k][0] += v["agree"]
                tot[k][1] += v["n"]
    report["totals"] = {"runs": len(runs), "groups": n_groups, "file": table.name, "size_mb": round(mb, 2),
                        "crosscheck_agree_of_n": tot}
    (out / "training_groups_crosscheck.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["totals"], indent=1))
    if mb > a.max_mb:
        print(f"WARNING: {table} is {mb:.1f} MB > {a.max_mb} MB")


if __name__ == "__main__":
    main()
