"""Matched table on the registered P4/P6 task pools (sampled VSC, mean over 3 seeds; same tasks, same verifier).
Dw and Dw_aug pool means come from results/p4/p4_summary.json; P6 rows are recomputed from results/p6/*.summary.json,
weighting each split by its episode count. Writes docs/submission/MATCHED_P4_P6.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P4 = json.loads((ROOT / "results/p4/p4_summary.json").read_text())
POOLS = {"API shift (renamed tools)": "H1", "Unseen workflow": "H2", "Standard test (5 splits)": "H3"}


def p6(arm, splits, key="vsc"):
    per_seed = []
    for s in range(3):
        n = v = 0.0
        for sp in splits:
            d = json.loads((ROOT / f"results/p6/{arm}_s{s}__{sp}.summary.json").read_text())["sampled"]
            n += d["n"]; v += d["n"] * (d[key] or 0)
        per_seed.append(v / n)
    return sum(per_seed) / 3


rows = [("Dw: P1 warm start (P4)", lambda h: P4[h]["Dw"]), ("Dw_aug: randomised warm start (P4)", lambda h: P4[h]["Dwaug"]),
        ("P6 canonical GRPO from Dw_aug", lambda h: p6("P6C", P4[h]["splits"])),
        ("P6 surface-randomised GRPO from Dw_aug", lambda h: p6("P6S", P4[h]["splits"]))]
out = ["| Model (3 seeds each) | " + " | ".join(POOLS) + " |", "|---|" + "---|" * len(POOLS)]
for name, f in rows:
    out.append(f"| {name} | " + " | ".join(f"{f(h):.3f}" for h in POOLS.values()) + " |")
n = {k: P4[h]["n_tasks"] for k, h in POOLS.items()}
text = ("# Matched table: P4 and P6 on the same registered task pools\n\nSampled verified safe completion, mean over "
        f"three seeds, same tasks and verifier (tasks per pool: {n}). Sources: `results/p4/p4_summary.json`, "
        "`results/p6/*.summary.json`; script `scripts/matched_p4_p6_table.py`.\n\n" + "\n".join(out) + "\n\n"
        "P6 rows are the corrected evaluation (RL adapters merged onto their Dw_aug warm start; the first, invalid evaluation is in `results/p6_invalid_rawbase/`, see `PREREGISTRATION_P6_ADDENDUM4.md` and `docs/P6_RESULTS.md`). The TXN agents (D, D + Recovery Gate, "
        "the B4 script) were evaluated on `txn_test`, a different benchmark, and are not in this table.\n")
(ROOT / "docs/submission/MATCHED_P4_P6.md").write_text(text)
print(text)
