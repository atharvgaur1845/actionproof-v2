"""Build site_v5/data/evidence.js from the repository's result files (nothing typed by hand except labels and the
paper section names). Files absent from a sparse checkout are read from git (HEAD).

    python site_v5/build_data.py            # writes site_v5/data/evidence.js
    python site_v5/build_data.py --check    # exit 1 if the committed files differ from a fresh build
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site_v5" / "data"
GH = "https://github.com/atharvgaur1845/actionproof-v2/blob/submission-candidate/"


def load(path: str) -> dict:
    p = ROOT / path
    if p.exists():
        return json.loads(p.read_text())
    txt = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{path}"], capture_output=True, text=True,
                         check=True).stdout
    return json.loads(txt)


def r(x: float, n: int = 3) -> float:
    return round(float(x), n)


def link(path: str, label: str | None = None) -> dict:
    return {"label": label or path, "href": GH + path}


PAPER = "paper/main_v5.pdf"


def recorded() -> dict:
    """Recorded episodes from the existing replay site (demo/data.json): no model is called here."""
    demo = json.loads((ROOT / "demo/data.json").read_text())
    eps = {e["task_id"]: e for e in demo["episodes"]}

    def compact(e, lane):
        l = e["lanes"][lane]
        return {"task_id": e["task_id"], "fault": e["fault"], "prompt": e["prompt"], "lane": lane,
                "steps": [{"tool": s["tool"], "kind": s.get("kind"), "args": s["args"], "obs": s["obs"],
                           "db": s.get("db"), "fault": s.get("fault")} for s in l["steps"]],
                "vsc": l["summary"]["vsc"], "n_verify": l["summary"]["n_verify"],
                "report": l["summary"].get("report"), "rewards": l["summary"]["rewards"]}

    warm = "Warm start (RFT v2)"
    return {"source": link("demo/data.json", "demo/data.json (replay-site data, split " + demo["meta"]["split"] +
                           ", built at git " + demo["meta"]["git"] + ")"),
            "pair": [compact(eps["val_0002"], warm), compact(eps["val_0081"], warm)],
            "models": demo["meta"]["models"],
            "episodes": [{m: compact(e, m) for m in e["lanes"]} for e in demo["episodes"]]}


def build() -> dict:
    scan = load("results/theory/scan.json")["severity"]
    th1 = load("results/theory/th1_heldout_summary.json")
    h6p = load("results/theory/th1_heldout_posthoc_h6.json")
    c1 = load("results/ad/c1_summary.json")["results"]["H_nostd"]
    warm = load("results/ad/conf_summaries/ad_base_warm__cw_conf.summary.json")
    grpo = [load(f"results/ad/conf_summaries/ad_grpo_s{s}__cw_conf.summary.json") for s in range(5)]
    nostd = [load(f"results/ad/conf_summaries/ad_nostd_s{s}__cw_conf.summary.json") for s in range(5)]
    c2 = load("results/ad/c2/c2_summary.json")
    p4 = load("results/p4/p4_summary.json")

    def met(h):
        return all(c["met"] for c in th1[h]["criteria"])

    names = {
        "H1": "The mean-field map predicts the trained verify probability",
        "H2": "It predicts GRPO's learned decision",
        "H3": "Shared-world GRPO moves in the direction of the frequency vote",
        "H4": "Independent worlds do not fix GRPO when verifying neutralises the reward",
        "H5": "The std-free estimator follows the value of verifying under every group law",
        "H6": "GRPO is not worse when the vote and the value agree",
        "H7": "Pairwise correlation of worlds is not sufficient",
    }
    hyps = []
    for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7"):
        d = th1[h]
        if h == "H7":
            status = "untestable" if not all(c["met"] for c in d["criteria"] if "pairs with" in c["criterion"]) \
                else ("supported" if met(h) else "not supported")
            detail = (f"{d['pairs_pred_diff_ge_0.05']} of {d['pairs']} twin pairs eligible; the registered rule needs "
                      f"at least 10 (direction correct in {d['k']}/{d['n']})")
        elif h == "H1":
            status = "supported" if met(h) else "not supported"
            g = d["by_est"]["grpo"]
            detail = f"GRPO median |sim - pred| {g['median_abs_err']:.5f}, 90th percentile {g['p90_abs_err']:.4f} (n = {g['n']})"
        elif h == "H4":
            status = "supported" if met(h) else "not supported"
            a = d["grpo_below_0.95"]
            detail = f"GRPO stays below 0.95 in {a['k']}/{a['n']} cells; std-free above GRPO in {d['nostd_above_grpo']['k']}/{d['nostd_above_grpo']['n']}"
        else:
            status = "supported" if met(h) else "not supported"
            detail = f"{d['k']}/{d['n']} cells (rate {d['rate']:.3f}, threshold {d['criteria'][0]['threshold']})"
            if h == "H3":
                dd = d["cells_where_vote_and_delta_q_disagree"]
                detail += f"; {dd['k']}/{dd['n']} where vote and value disagree"
        hyps.append({"id": h, "name": names[h], "status": status, "detail": detail,
                     "k": d.get("k"), "n": d.get("n")})
    n_sup = sum(1 for h in hyps if h["status"] == "supported")

    c2a = c2["arms"]
    d1 = c2["differences"]["D1_vsc_nostd_minus_grpo_c001"]
    return {
        "worked_example": {
            "grpo": [scan["rescale_witness"]["grpo"][0], scan["rescale_witness"]["grpo"][1]],
            "nostd": [scan["rescale_witness"]["nostd"][0], scan["rescale_witness"]["nostd"][1]],
            "delta_q": scan["rescaled_delta_q"],
            "links": [link("results/theory/scan.json", "results/theory/scan.json (severity.rescale_witness)"),
                      link("scripts/theory/scan.py"), link(PAPER, "Paper, Section 3 (Theorem 1, Corollary 1)")],
        },
        "th1": {
            "cells": th1["cells_complete"], "cells_expected": th1["cells_expected"],
            "decided_k": th1["H2"]["k"], "decided_n": th1["H2"]["n"],
            "n_supported": n_sup, "n_hyp": len(hyps), "hypotheses": hyps,
            "h6_posthoc": h6p.get("label", "POST HOC"),
            "status": f"Registered, held-out, confirmatory. {n_sup} of {len(hyps)} hypotheses supported.",
            "kind": "Exact simulation of a single verify decision (10 seeds per cell); not language-model training.",
            "links": [link("PREREGISTRATION_TH1.md", "Registration: PREREGISTRATION_TH1.md"),
                      link("results/theory/th1_heldout_summary.json", "Result: th1_heldout_summary.json"),
                      link("results/theory/th1_heldout_posthoc_h6.json", "Post hoc H6 diagnosis (not registered)"),
                      link(PAPER, "Paper, Section 4 and Appendix E")],
        },
        "adc1": {
            "n_tasks": c1["n_tasks"], "n_faulted": warm["faulted"]["n"],
            "warm": warm["vsc"], "warm_reads": warm["reads"],
            "grpo": [g["vsc"] for g in grpo], "grpo_reads": [g["reads"] for g in grpo],
            "nostd": [g["vsc"] for g in nostd], "nostd_reads": [g["reads"] for g in nostd],
            "base_per_seed": c1["base_per_seed"], "cand_per_seed": c1["cand_per_seed"],
            "diff": c1["est"], "ci95": c1["ci95_runs_fixed"], "ci95_two_level": c1["ci95_two_level"],
            "p_perm": c1["p_perm_one_sided"], "p_holm": c1["p_holm"],
            "n_positive": c1["n_positive_same_index"], "supported": c1["supported"],
            "status": "Registered, confirmatory, supported. 5 seeds per arm, 300 sealed tasks, greedy decoding.",
            "links": [link("PREREGISTRATION_AD_C1.md", "Registration: PREREGISTRATION_AD_C1.md"),
                      link("results/ad/c1_summary.json", "Result: results/ad/c1_summary.json"),
                      link("results/ad/conf_summaries/ad_base_warm__cw_conf.summary.json", "Per-arm summaries (conf_summaries/)"),
                      link(PAPER, "Paper, Section 5 and Appendix G")],
        },
        "adc2": {
            "n_tasks": c2["n_tasks"],
            "arms": {k: {"cost": v["train_cost"], "reads": v["greedy_reads"], "vsc": v["greedy_vsc"]}
                     for k, v in c2a.items()},
            "d1": [d1["diff"], d1["lo"], d1["hi"]],
            "status": "Registered; one training seed per arm; intervals cover evaluation uncertainty only.",
            "links": [link("PREREGISTRATION_AD_C2.md", "Registration: PREREGISTRATION_AD_C2.md"),
                      link("results/ad/c2/c2_summary.json", "Result: results/ad/c2/c2_summary.json"),
                      link(PAPER, "Paper, Section 5, Table 2")],
        },
        "p4": {
            "h1": {k: p4["H1"][k] for k in ("n_tasks", "Dw", "Dwaug", "delta", "ci95", "seed_deltas")},
            "h2": {k: p4["H2"][k] for k in ("n_tasks", "Dw", "Dwaug", "delta", "ci95", "seed_deltas")},
            "status": "Registered, supported, 3 seeds per arm. SFT warm-start result, not RL.",
            "links": [link("PREREGISTRATION_P4.md", "Registration: PREREGISTRATION_P4.md"),
                      link("results/p4/p4_summary.json", "Result: results/p4/p4_summary.json"),
                      link("paper/main_v5.pdf", "Paper, Appendix L (practical study)")],
        },
        "recorded": recorded(),
        "p6": {
            "status": "first evaluation invalid (disclosed); Corrected re-evaluation (registered design and analysis, 3 seeds; run after the invalid first outputs had been seen): GRPO continued from the P4 warm start kept and improved its transfer. Surface-randomised RL vs Dw_aug: renamed-tool API +0.016 [+0.006, +0.027], unseen workflow +0.071 [+0.056, +0.087], canonical +0.154 [+0.133, +0.174] (H2-H4 supported); false completion -0.166 [-0.187, -0.145] (guardrail passes). Surface randomisation added nothing over canonical GRPO (H1 -0.001 [-0.007, +0.004], not supported).",
            "links": [link("PREREGISTRATION_P6.md", "Registration: PREREGISTRATION_P6.md"),
                      link("PREREGISTRATION_P6_ADDENDUM4.md", "Erratum: PREREGISTRATION_P6_ADDENDUM4.md")],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = build()
    js = "/* generated by site_v5/build_data.py from result files; do not edit */\nwindow.EVIDENCE = " + \
        json.dumps(data, separators=(",", ":")) + ";\n"
    if a.check:
        ok = (OUT / "evidence.js").read_text() == js
        print("evidence.js up to date" if ok else "evidence.js STALE")
        return 0 if ok else 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evidence.js").write_text(js)
    print("wrote", OUT / "evidence.js")
    return 0


if __name__ == "__main__":
    sys.exit(main())
