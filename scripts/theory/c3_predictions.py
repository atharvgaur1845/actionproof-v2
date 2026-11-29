"""AD-C3 exact predictions on the one-decision analogue of the pay-site read (exact, no Monte Carlo; CPU, seconds).

    python scripts/theory/c3_predictions.py --out results/theory/c3_predictions.json

The decision is "read the payment record after pay_supplier acknowledged ok". Conditional on an ok acknowledgement
the cw3 worlds collapse to three states for this decision:
  clean   no fault at pay (clean worlds and faults at other sites; a pay read only costs c)
  O       a silent non-H fault at pay (phantom or partial): detected by the read, repaired with probability s
  H       the duplicated payment (rare, high-impact under `high` stakes), repaired with probability s
Masses come from actionproof.adc3.worlds.cw3_prior for each workflow type (pay only; order+pay; receive+pay).
Returns: success 1, unrepaired 0, minus c per read; `high` applies Theorem 1's transform lam R + (1 - lam) to H
(actionproof.theory.problems.rescale_states). s (the language agent's repair success after a detected fault) is not
known in advance, so every prediction is reported on a grid of s and must hold on the whole registered range.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from actionproof.ad.worlds import world_key  # noqa: E402
from actionproof.adc3.worlds import COST, H_KEY, LAM_H, P_H, P_O, cw3_prior  # noqa: E402
from actionproof.integrity.sim.env import STEP_TOOL  # noqa: E402
from actionproof.theory import exact as ex  # noqa: E402
from actionproof.theory.problems import rescale_states, verification  # noqa: E402

WORKFLOWS = {"pay": ["pay", "post"], "order": ["order", "pay", "post"], "receive": ["receive", "pay", "post"]}
S_GRID = (0.5, 0.75, 1.0)
PI0 = (0.3, 0.5, 0.7)
LAWS = ("shared", "iid")
ESTS = ("grpo", "nostd", "rloo")
G = 8


def masses(requested: list[str], p_h: float = P_H, p_o: float = P_O) -> dict[str, float]:
    """Masses of (clean, O, H) for the pay-read decision, conditional on an ok acknowledgement of pay."""
    pay = STEP_TOOL["pay"]
    m = {"clean": 0.0, "O": 0.0, "H": 0.0, "visible": 0.0}
    for fs, p in cw3_prior(requested, p_h, p_o):
        if world_key(fs) == H_KEY:
            m["H"] += p
        elif fs and fs[0]["tool"] == pay and fs[0]["kind"] in ("phantom", "partial"):
            m["O"] += p
        elif fs and fs[0]["tool"] == pay:
            m["visible"] += p  # lost_ack / precommit_timeout at pay: the acknowledgement is not ok
        else:
            m["clean"] += p
    z = 1.0 - m.pop("visible")
    return {k: v / z for k, v in m.items()}


def problem(requested: list[str], s: float, lam: float, c: float = COST):
    m = masses(requested)
    low = verification(p=[m["O"], m["H"]], L=[0.0, 0.0], s=[s, s], c=c, V=1.0)
    return low if lam == 1.0 else rescale_states(low, [1.0, 1.0, lam], [0.0, 0.0, 1.0 - lam])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/theory/c3_predictions.json"))
    a = ap.parse_args()
    rows = []
    for wf, req in WORKFLOWS.items():
        for s in S_GRID:
            for stakes, lam in LAM_H.items():
                pb = problem(req, s, lam)
                for law in LAWS:
                    for est in ESTS:
                        b = ex.bernstein(pb, G, law, est)
                        rows.append({"workflow": wf, "s": s, "stakes": stakes, "lam_h": lam, "law": law, "est": est,
                                     "masses": masses(req), "vote": pb.vote(), "delta_q": pb.delta_q(),
                                     "U": {str(p): float(ex.U_from_b(b, p)) for p in PI0},
                                     "endpoint_from_0.5": ex.endpoint(b, 0.5), **ex.corner_derivatives(b),
                                     "sign_changes": ex.sign_changes(b)})
    # Theorem 1 check on these problems: GRPO's shared-law update is the same at low and high stakes (eps -> 0).
    inv = []
    for wf, req in WORKFLOWS.items():
        for s in S_GRID:
            for p in PI0:
                u = [ex.expected_update(problem(req, s, lam), p, G, "shared", "grpo", eps=1e-12)
                     for lam in LAM_H.values()]
                inv.append({"workflow": wf, "s": s, "pi": p, "U_low": u[0], "U_high": u[1],
                            "rel_diff": abs(u[1] - u[0]) / max(abs(u[0]), 1e-300)})
    out = {"G": G, "cost": COST, "P_H": P_H, "P_O": P_O, "lam_h": LAM_H, "rows": rows, "theorem1_check": inv}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for r in rows:
        if r["workflow"] == "order":
            print(r["s"], r["stakes"], r["law"], r["est"], "vote %+.3f dQ %+.4f" % (r["vote"], r["delta_q"]),
                  "U(.5) %+.4f" % r["U"]["0.5"], "end %.3f" % r["endpoint_from_0.5"])
    print("max rel diff (Theorem 1, shared GRPO, low vs high):", max(x["rel_diff"] for x in inv))


if __name__ == "__main__":
    main()
