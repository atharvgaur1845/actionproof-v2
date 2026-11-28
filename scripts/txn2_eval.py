"""TXN v2 model evaluation through the unchanged P1 episode loop (docs/txn2/SPEC.md; adapter:
actionproof/txn2/adapter.py). Same prompts, parser, tool-result format, 16 turns and 256 new tokens as
scripts/p1_eval.py and scripts/txn_eval.py; the env and the episode record are v2's.

    python scripts/txn2_eval.py --model runs/rft_proc/merged --adapter runs/X/final --tag D_s0 --split txn2_dev --samples 2

Evaluation splits (txn2_test, txn2_ood_*) are refused unless --registered names a frozen preregistration file that
exists; PREREGISTRATION_TXN2_DRAFT.md is a draft and is refused. Output: results/txn2/<tag>__<split>.jsonl (never
overwritten) and .summary.json (p1_eval's summary plus the v2 metrics with numerators and denominators).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_p1():
    spec = importlib.util.spec_from_file_location("p1_eval", ROOT / "scripts/p1_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summary(rows: list[dict]) -> dict:
    from actionproof.txn2.verifier import summarise
    g = [r["txn2"] for r in rows if r.get("sample", -1) < 0]
    s = [r["txn2"] for r in rows if r.get("sample", -1) >= 0]
    by_class: dict[str, list] = {}
    for r in rows:
        by_class.setdefault(r["task"]["meta"]["txn2"]["class"], []).append(r["txn2"])
    return {"all": summarise([r["txn2"] for r in rows]), "greedy": summarise(g), "sampled": summarise(s) if s else None,
            "by_class": {c: summarise(v) for c, v in sorted(by_class.items())}}


def main() -> None:
    from actionproof.txn2 import tasks as T
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=tuple(T.SPLITS), required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--registered", default=None, help="path of the frozen preregistration (evaluation splits)")
    a = ap.parse_args()
    if a.split in T.EVAL_SPLITS:
        reg = Path(a.registered or "")
        if not a.registered or not reg.exists() or "DRAFT" in reg.name.upper():
            raise SystemExit(f"{a.split} is an evaluation split: pass --registered <frozen preregistration file>")
        if a.n_tasks is not None:
            raise SystemExit("evaluation splits are run in full")
    out = ROOT / f"results/txn2/{a.tag}__{a.split}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; each tag and split is run once")
    from vllm import LLM
    from actionproof.train.merge import merge
    from actionproof.txn2.adapter import run_loop
    tasks = T.load(a.split)[: a.n_tasks]
    model = merge(a.adapter, a.model) if a.adapter else a.model
    kw = {"quantization": "fp8"} if a.fp8 else {}
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=a.gpu_mem, seed=0, enable_prefix_caching=True, **kw)
    t0 = time.time()
    p1 = load_p1()
    rows = run_loop(llm, tasks, a.samples, p1)
    for r in rows:
        r["tag"] = a.tag
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    s = {"tag": a.tag, "split": a.split, "model": a.model, "adapter": a.adapter, "samples": a.samples,
         "registered": a.registered, "n_tasks": len(tasks), "seconds": round(time.time() - t0, 1),
         **p1.summarise(rows), "txn2": summary(rows)}
    out.with_suffix(".summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps({"tag": a.tag, "split": a.split, "success": s["txn2"]["all"]["success"]}))


if __name__ == "__main__":
    main()
