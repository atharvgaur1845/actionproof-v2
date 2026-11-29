"""Independent verification of the main paper (paper/main_v5.pdf) from a clone of this repository plus anonymous
Hugging Face access. Each part reports at its own level; the levels are never merged.

  (a) --theory    EXACT ANALYTICAL REPRODUCTION. Regenerates the registered TH1 testbed (731 held-out cells) with the
                  repository's own theory code (scripts/theory/th1_grid.py, th1_run.py:run_cell,
                  actionproof/theory/{exact,sim,problems}.py) and compares every row with the committed shards
                  (results/theory/th1_heldout/), then reruns th1_analyze.py / th1_posthoc_h6.py and compares with the
                  committed summaries. Also checks the TH1 code against its registered hashes (freeze_th1.py --check).
                    --theory-mode quick  exact mean-field predictions for all 731 cells x 5 estimators, simulations
                                         (10 estimators x 10 registered seeds) for every --stride-th cell, and the
                                         registered analysis rerun on the RELEASED shards (a few minutes, 4 cores)
                    --theory-mode full   everything, all 731 cells simulated (about 6 CPU-hours; 15 min on 32 cores);
                                         the registered analysis is rerun on the REGENERATED shards
  (b) --episodes  RECOMPUTATION FROM RELEASED EPISODES (not a model reproduction: no model is run). Downloads the
                  released AD-C1 (test2_episodes, cw_conf) and AD-C2 (test3_episodes, cw_c2) episodes, reruns the
                  registered statistics scripts unchanged (scripts/ad/c1_stats.py, scripts/ad/c2_stats.py) and
                  compares with results/ad/c1_summary.json and results/ad/c2/c2_summary.{json,md}; recomputes every
                  released per-model evaluation summary from its episodes with actionproof.ad.evaluate.summarize.
  (c) --adapters  ARTIFACT INTEGRITY. For every adapter folder in the model repo, the HF revision and per-file sha256
                  (LFS metadata; small non-LFS files are downloaded and hashed) against release/HIDDEN_WORLD_ADAPTERS.json
                  (--write-adapter-manifest regenerates that file). Also: released dataset copies vs repository copies.
  (d) --numcheck  NUMBER CHECK. scripts/s2_numcheck.py (every published number resolves through claims/claims.yaml).

    python scripts/verify_paper.py --all                       # quick theory mode
    python scripts/verify_paper.py --all --theory-mode full --workers 32
    python scripts/verify_paper.py --episodes --adapters

Re-running model training or inference is NOT part of this script (gated base model + GPU): docs/REPRODUCE_PAPER.md.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASET = "atharvgaur18/actionproof-traces"
ADAPTERS = "atharvgaur18/actionproof-hidden-world-adapters"
ADAPTER_MANIFEST = ROOT / "release/HIDDEN_WORLD_ADAPTERS.json"
EXPECTED_ADAPTER_FOLDERS = (["warm_start"] + [f"ad_{a}_s{s}" for a in ("grpo", "nostd", "awrb", "awrbn") for s in range(5)]
                            + ["ad_c2_grpo_c000_s0", "ad_c2_grpo_c001_s0", "ad_c2_nostd_c001_s0"])
LEVELS = {"a": "exact analytical reproduction", "b": "recomputation from released episodes",
          "c": "artifact integrity", "d": "number check"}
SUMMARY_META = ("seconds", "tag", "split", "mode", "cost")  # added by evaluate.main, not by summarize()


# ----------------------------------------------------------------------------------------------------------- helpers
def check(level: str, name: str, ok: bool | None, detail: str) -> dict:
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    print(f"  [{status}] ({level}) {name}: {detail}", flush=True)
    return {"level": level, "level_name": LEVELS[level], "check": name, "status": status, "detail": detail}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jround(x: Any) -> Any:
    """What the repo's writers store: json.dumps(..., default=float) then json.loads."""
    return json.loads(json.dumps(x, default=float))


def deep_diff(a: Any, b: Any, tol: float = 1e-9, path: str = "", st: dict | None = None) -> dict:
    """Leaf-by-leaf comparison. Numbers: equal iff |a - b| <= tol * max(1, |a|, |b|); everything else exactly."""
    st = st if st is not None else {"leaves": 0, "identical": 0, "max_abs": 0.0, "bad": []}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                st["leaves"] += 1
                st["bad"].append(f"{path}/{k}: key only in {'new' if k in a else 'reference'}")
            else:
                deep_diff(a[k], b[k], tol, f"{path}/{k}", st)
        return st
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            st["leaves"] += 1
            st["bad"].append(f"{path}: length {len(a)} vs {len(b)}")
            return st
        for i, (x, y) in enumerate(zip(a, b)):
            deep_diff(x, y, tol, f"{path}[{i}]", st)
        return st
    st["leaves"] += 1
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(a) and num(b):
        d = abs(float(a) - float(b))
        st["max_abs"] = max(st["max_abs"], d)
        if d == 0:
            st["identical"] += 1
        elif d > tol * max(1.0, abs(float(a)), abs(float(b))):
            st["bad"].append(f"{path}: {a!r} vs {b!r} (|diff| {d:.3g})")
    elif a == b and isinstance(a, bool) == isinstance(b, bool):
        st["identical"] += 1
    else:
        st["bad"].append(f"{path}: {a!r} vs {b!r}")
    return st


def diff_text(st: dict) -> str:
    s = f"{st['leaves']} values, {st['identical']} bit-identical, max abs diff {st['max_abs']:.3g}, {len(st['bad'])} mismatches"
    if st["bad"]:
        s += "; first: " + "; ".join(st["bad"][:3])
    return s


def hf_api():
    from huggingface_hub import HfApi
    return HfApi(token=False)


def fetch_dataset(cache: Path, patterns: list[str]) -> tuple[Path, str]:
    """Anonymous download of `patterns` from the traces dataset at its current revision -> (local dir, revision)."""
    from huggingface_hub import snapshot_download
    rev = hf_api().dataset_info(DATASET).sha
    local = cache / "traces"
    snapshot_download(DATASET, repo_type="dataset", revision=rev, allow_patterns=patterns, local_dir=str(local),
                      token=False)
    return local / "hidden_world", rev


def mirror_root(tmp: Path, scripts: list[str]) -> Path:
    """A throwaway tree in which the repo's scripts run unchanged: their ROOT (parents of the script file) points here,
    so inputs and outputs live under tmp/results. Scripts are copied (ROOT uses resolve()); the package is linked."""
    for s in scripts:
        (tmp / s).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / s, tmp / s)
    if not (tmp / "actionproof").exists():
        os.symlink(ROOT / "actionproof", tmp / "actionproof")
    return tmp


def run_py(args: list[str], cwd: Path, timeout: int = 7200) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(cwd), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


# ------------------------------------------------------------------------------------------------- (a) TH1 theory
def _th1_modules():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts/theory"))
    import th1_grid  # noqa: E402
    import th1_run  # noqa: E402
    return th1_grid, th1_run


def _run_cell(args: tuple[dict, bool]) -> list[dict]:
    """th1_run.run_cell, unchanged; exact_only sets the seed count to 0 so only the exact predictions are computed."""
    cell, exact_only = args
    _, th1_run = _th1_modules()
    th1_run.SETTINGS["seeds"] = 0 if exact_only else 10
    return [jround(r) for r in th1_run.run_cell(cell)]


def load_shards(d: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    for f in sorted(d.glob("shard_*.jsonl*")):
        op = gzip.open if f.suffix == ".gz" else open
        with op(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                rows[(r["cell"], r["est"])] = r
    return rows


def compare_rows(new: list[dict], ref: dict, drop: tuple[str, ...]) -> dict:
    st = {"leaves": 0, "identical": 0, "max_abs": 0.0, "bad": []}
    rows_identical = 0
    for r in new:
        a = {k: v for k, v in r.items() if k not in drop}
        b = {k: v for k, v in ref[(r["cell"], r["est"])].items() if k not in drop}
        before = (st["identical"], st["leaves"])
        deep_diff(a, b, 1e-9, f"{r['cell']}:{r['est']}", st)
        rows_identical += (st["identical"] - before[0]) == (st["leaves"] - before[1])
    st["rows"], st["rows_identical"] = len(new), rows_identical
    return st


def part_theory(mode: str, workers: int, stride: int, cache: Path) -> list[dict]:
    print(f"\n(a) TH1 exact analytical reproduction, mode={mode}, workers={workers}", flush=True)
    out = []
    t0 = time.time()
    r = run_py(["scripts/theory/freeze_th1.py", "--check"], ROOT)
    out.append(check("a", "TH1 code = registered hashes (freeze_th1.py --check)", r.returncode == 0,
                     (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "no output"))
    th1_grid, _ = _th1_modules()
    cells = th1_grid.grid("heldout")
    ref = load_shards(ROOT / "results/theory/th1_heldout")
    ref_cells = {c for c, _ in ref}
    out.append(check("a", "held-out grid regenerated from seed 20261124", len(cells) == 731 and
                     {c["id"] for c in cells} == ref_cells,
                     f"{len(cells)} cells generated; committed shards hold {len(ref_cells)} cells, {len(ref)} rows"))
    # exact predictions for every cell (all modes)
    with ProcessPoolExecutor(workers) as pool:
        exact_rows = [r for rows in pool.map(_run_cell, [(c, True) for c in cells], chunksize=4) for r in rows]
    st = compare_rows(exact_rows, ref, drop=("seconds", "sim"))
    out.append(check("a", "exact mean-field predictions + cell quantities, all 731 cells x 10 estimators",
                     not st["bad"], f"{st['rows']} rows ({st['rows_identical']} fully bit-identical); " + diff_text(st)))
    sim_cells = cells if mode == "full" else [c for i, c in enumerate(cells) if i % stride == 0]
    t1 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        sim_rows = [r for rows in pool.map(_run_cell, [(c, False) for c in sim_cells], chunksize=1) for r in rows]
    st = compare_rows(sim_rows, ref, drop=("seconds",))
    label = "all 731 cells" if mode == "full" else f"{len(sim_cells)} cells (grid index % {stride} == 0)"
    out.append(check("a", f"sampled-group training simulations (10 registered seeds), {label}", not st["bad"],
                     f"{st['rows']} rows ({st['rows_identical']} fully bit-identical); " + diff_text(st)
                     + f"; {time.time() - t1:.0f} s"))
    # registered analysis
    with tempfile.TemporaryDirectory() as td:
        m = mirror_root(Path(td), ["scripts/theory/th1_grid.py", "scripts/theory/th1_analyze.py",
                                   "scripts/theory/th1_posthoc_h6.py"])
        sd = m / "results/theory/th1_heldout"
        sd.mkdir(parents=True)
        if mode == "full":
            src = "regenerated shards"
            by_cell = {}
            for r in sim_rows:
                by_cell.setdefault(r["cell"], []).append(r)
            for k in range(12):  # committed layout: 12 shards, cells[k::12]
                with (sd / f"shard_{k:03d}.jsonl").open("w") as f:
                    for c in cells[k::12]:
                        for r in by_cell[c["id"]]:
                            f.write(json.dumps(r) + "\n")
        else:
            src = "released shards (HF test1_theory/th1_heldout)"
            hw, _ = fetch_dataset(cache, ["hidden_world/test1_theory/th1_heldout/*"])
            for f in sorted((hw / "test1_theory/th1_heldout").glob("shard_*.jsonl.gz")):
                with gzip.open(f, "rb") as fi, (sd / f.name[:-3]).open("wb") as fo:
                    shutil.copyfileobj(fi, fo)
        r = run_py(["scripts/theory/th1_analyze.py", "--split", "heldout"], m)
        new = m / "results/theory/th1_heldout_summary.json"
        if r.returncode or not new.exists():
            out.append(check("a", f"th1_analyze.py on {src}", False, r.stderr.strip()[-300:]))
        else:
            st = deep_diff(json.loads(new.read_text()),
                           json.loads((ROOT / "results/theory/th1_heldout_summary.json").read_text()), 1e-12)
            crit = json.loads(new.read_text())["all_criteria"]
            met = sum(bool(c["met"]) for c in crit)
            out.append(check("a", f"registered H1-H7 analysis (th1_analyze.py) on {src} vs committed summary",
                             not st["bad"], diff_text(st) + f"; criteria met {met}/{len(crit)} (as registered)"))
        r = run_py(["scripts/theory/th1_posthoc_h6.py", "--split", "heldout"], m)
        new = m / "results/theory/th1_heldout_posthoc_h6.json"
        if r.returncode or not new.exists():
            out.append(check("a", f"th1_posthoc_h6.py on {src}", False, r.stderr.strip()[-300:]))
        else:
            st = deep_diff(json.loads(new.read_text()),
                           json.loads((ROOT / "results/theory/th1_heldout_posthoc_h6.json").read_text()), 1e-12)
            out.append(check("a", f"post-hoc H6 table (th1_posthoc_h6.py) on {src}", not st["bad"], diff_text(st)))
    out.append(check("a", "TH1 part runtime", None, f"{time.time() - t0:.0f} s wall ({mode} mode)"))
    return out


# ----------------------------------------------------------------------------------- (b) recomputation from episodes
def part_episodes(cache: Path) -> list[dict]:
    print("\n(b) recomputation from released episodes (no model is run)", flush=True)
    out = []
    t0 = time.time()
    hw, rev = fetch_dataset(cache, ["hidden_world/test2_episodes/*", "hidden_world/test3_episodes/*",
                                    "hidden_world/c1_summary.json"])
    out.append(check("b", "released episodes downloaded anonymously", None, f"{DATASET} revision {rev}"))
    from actionproof.ad.evaluate import summarize
    with tempfile.TemporaryDirectory() as td:
        m = mirror_root(Path(td), ["scripts/ad/c1_stats.py", "scripts/ad/c2_stats.py"])
        conf, c2 = m / "results/ad/conf", m / "results/ad/c2"
        conf.mkdir(parents=True)
        c2.mkdir(parents=True)
        for f in ("d1_summary.json", "d2_summary.json", "d3_summary.json"):  # development gates: choose the arms
            shutil.copy2(ROOT / "results/ad" / f, m / "results/ad" / f)
        for f in (hw / "test2_episodes").glob("*"):
            os.symlink(f.resolve(), conf / f.name)
        for f in (hw / "test3_episodes").glob("*.summary.json"):
            shutil.copy2(f, c2 / f.name)
        for f in (hw / "test3_episodes").glob("*.jsonl"):
            os.symlink(f.resolve(), c2 / f.name)
        # AD-C1
        r = run_py(["scripts/ad/c1_stats.py", "--out", str(m / "c1_summary.json")], m)
        if r.returncode:
            out.append(check("b", "AD-C1 statistics (scripts/ad/c1_stats.py)", False, r.stderr.strip()[-300:]))
        else:
            new = json.loads((m / "c1_summary.json").read_text())
            st = deep_diff(new, json.loads((ROOT / "results/ad/c1_summary.json").read_text()), 1e-12)
            res = new["results"]
            brief = ", ".join(f"{h} {v['est']:+.3f} (Holm p {v['p_holm']:.3f})" for h, v in res.items() if "est" in v)
            out.append(check("b", "AD-C1 statistics (c1_stats.py) vs results/ad/c1_summary.json", not st["bad"],
                             diff_text(st) + f"; {brief}"))
            st = deep_diff(new, json.loads((hw / "c1_summary.json").read_text()), 1e-12)
            out.append(check("b", "AD-C1 statistics vs released hidden_world/c1_summary.json", not st["bad"],
                             diff_text(st)))
        # AD-C2
        r = run_py(["scripts/ad/c2_stats.py"], m)
        if r.returncode:
            out.append(check("b", "AD-C2 statistics (scripts/ad/c2_stats.py)", False, r.stderr.strip()[-300:]))
        else:
            new = json.loads((c2 / "c2_summary.json").read_text())
            st = deep_diff(new, json.loads((ROOT / "results/ad/c2/c2_summary.json").read_text()), 1e-12)
            d1 = new["differences"]["D1_vsc_nostd_minus_grpo_c001"]
            met = sum(bool(v) for v in new["predictions"].values())
            out.append(check("b", "AD-C2 statistics (c2_stats.py) vs results/ad/c2/c2_summary.json", not st["bad"],
                             diff_text(st) + f"; D1 {d1['diff']:+.3f} [{d1['lo']:+.3f}, {d1['hi']:+.3f}]; "
                             f"predictions met {met}/{len(new['predictions'])}"))
            same_md = (c2 / "c2_summary.md").read_text() == (ROOT / "results/ad/c2/c2_summary.md").read_text()
            out.append(check("b", "AD-C2 table (c2_summary.md) byte-identical", same_md, "c2_summary.md"))
        # every released per-model summary from its own episodes
        n = bad = 0
        firsts: list[str] = []
        repo_copies = 0
        for sub in ("test2_episodes", "test3_episodes"):
            for f in sorted((hw / sub).glob("*.jsonl")):
                s_path = f.with_name(f.name[:-6] + ".summary.json")
                ref = json.loads(s_path.read_text())
                recs = [json.loads(line) for line in f.open()]
                new = jround(summarize(recs, ref.get("cost", 0.05)))
                refs = [ref]
                for rp in (ROOT / "results/ad/conf_summaries" / s_path.name, ROOT / "results/ad/c2" / s_path.name):
                    if rp.exists():
                        refs.append(json.loads(rp.read_text()))
                        repo_copies += 1
                for rf in refs:
                    st = deep_diff(new, {k: v for k, v in rf.items() if k not in SUMMARY_META}, 1e-12)
                    n += 1
                    if st["bad"]:
                        bad += 1
                        firsts.append(f"{f.name}: {st['bad'][0]}")
        out.append(check("b", "per-model evaluation summaries recomputed from episodes (evaluate.summarize)",
                         bad == 0, f"{n} comparisons ({repo_copies} against repo copies, rest against released "
                         f"summaries), {bad} differ" + (f"; first: {firsts[:2]}" if firsts else "")))
    out.append(check("b", "episode part runtime", None, f"{time.time() - t0:.0f} s wall"))
    return out


# ------------------------------------------------------------------------------------------- (c) artifact integrity
def adapter_manifest(cache: Path) -> dict:
    from huggingface_hub import hf_hub_download
    info = hf_api().model_info(ADAPTERS, files_metadata=True)
    folders: dict[str, dict] = {}
    for s in sorted(info.siblings, key=lambda x: x.rfilename):
        top, _, rest = s.rfilename.partition("/")
        if not rest:
            continue
        if s.lfs:
            sha, lfs = s.lfs.sha256, True
        else:
            p = hf_hub_download(ADAPTERS, s.rfilename, revision=info.sha, cache_dir=str(cache / "hub"), token=False)
            sha, lfs = sha256(Path(p)), False
        folders.setdefault(top, {})[rest] = {"size": s.size, "sha256": sha, "lfs": lfs, "git_blob_id": s.blob_id}
    return {"repo": ADAPTERS, "revision": info.sha,
            "last_modified": info.last_modified.isoformat() if info.last_modified else None,
            "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "n_files": sum(len(v) for v in folders.values()), "folders": folders}


def part_adapters(cache: Path, write: bool) -> list[dict]:
    print("\n(c) artifact integrity", flush=True)
    out = []
    cur = adapter_manifest(cache)
    if write:
        ADAPTER_MANIFEST.write_text(json.dumps(cur, indent=1) + "\n")
        print(f"  wrote {ADAPTER_MANIFEST.relative_to(ROOT)} (revision {cur['revision']}, {cur['n_files']} files)")
    missing = [f for f in EXPECTED_ADAPTER_FOLDERS if f not in cur["folders"]]
    out.append(check("c", "adapter repo holds every adapter the paper names", not missing,
                     f"{len(cur['folders'])} folders, {cur['n_files']} files" + (f"; missing {missing}" if missing else "")))
    if not ADAPTER_MANIFEST.exists():
        out.append(check("c", "adapter files vs committed manifest", False, f"{ADAPTER_MANIFEST.name} not committed"))
    else:
        ref = json.loads(ADAPTER_MANIFEST.read_text())
        strip = lambda m: {f: {p: {k: v[k] for k in ("size", "sha256")} for p, v in d.items()}
                           for f, d in m["folders"].items()}
        st = deep_diff(strip(cur), strip(ref), 0.0)
        out.append(check("c", "adapter per-file sha256 + size vs release/HIDDEN_WORLD_ADAPTERS.json", not st["bad"],
                         f"{st['leaves']} values compared, {len(st['bad'])} differ"
                         + (f"; first: {st['bad'][:2]}" if st["bad"] else "")))
        out.append(check("c", "adapter repo revision vs manifest", cur["revision"] == ref["revision"],
                         f"live {cur['revision'][:12]} vs manifest {ref['revision'][:12]}"
                         + ("" if cur["revision"] == ref["revision"] else
                            " (a new commit; the per-file check above decides whether any adapter changed)")))
    # released dataset copies vs the repository copies the paper's numbers resolve to
    hw, rev = fetch_dataset(cache, ["hidden_world/test1_theory/*",
                                    "hidden_world/test3_episodes/c2_summary.*", "hidden_world/c1_summary.json"])
    pairs = [(hw / "test1_theory/th1_heldout" / f.name, f) for f in sorted((ROOT / "results/theory/th1_heldout").glob("*.gz"))]
    pairs += [(hw / "test1_theory/th1_dev" / f.name, f) for f in sorted((ROOT / "results/theory/th1_dev").glob("*.gz"))]
    pairs += [(hw / "test1_theory" / n, ROOT / "results/theory" / n) for n in
              ("th1_heldout_summary.json", "th1_dev_summary.json", "th1_heldout_posthoc_h6.json", "scan.json",
               "site_theory.json")]
    pairs += [(hw / "test3_episodes/c2_summary.json", ROOT / "results/ad/c2/c2_summary.json"),
              (hw / "test3_episodes/c2_summary.md", ROOT / "results/ad/c2/c2_summary.md"),
              (hw / "c1_summary.json", ROOT / "results/ad/c1_summary.json")]
    diff = [str(b.relative_to(ROOT)) for a, b in pairs if not a.exists() or sha256(a) != sha256(b)]
    out.append(check("c", "released dataset files = repository copies (sha256)", not diff,
                     f"{len(pairs)} files, dataset revision {rev[:12]}" + (f"; differ: {diff[:4]}" if diff else "")))
    return out


# ------------------------------------------------------------------------------------------------ (d) number check
def part_numcheck() -> list[dict]:
    print("\n(d) number check", flush=True)
    r = run_py(["scripts/s2_numcheck.py"], ROOT, timeout=600)
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    return [check("d", "scripts/s2_numcheck.py (claims/claims.yaml)", r.returncode == 0, last)]


# ---------------------------------------------------------------------------------------------------------- report
def table(results: list[dict]) -> str:
    lines = ["| Level | Check | Status | Detail |", "|---|---|---|---|"]
    for lv in "abcd":
        for r in results:
            if r["level"] == lv:
                d = r["detail"].replace("|", "/")
                lines.append(f"| ({lv}) {r['level_name']} | {r['check']} | {r['status']} | {d[:400]} |")
    lines.append("")
    lines.append("| Level | Verdict |")
    lines.append("|---|---|")
    for lv in "abcd":
        rs = [r for r in results if r["level"] == lv and r["status"] != "INFO"]
        if rs:
            n_ok = sum(r["status"] == "PASS" for r in rs)
            lines.append(f"| ({lv}) {LEVELS[lv]} | {'PASS' if n_ok == len(rs) else 'FAIL'} ({n_ok}/{len(rs)} checks) |")
        else:
            lines.append(f"| ({lv}) {LEVELS[lv]} | not run |")
    return "\n".join(lines)


def git_head() -> str:
    if os.environ.get("AP_VERIFY_COMMIT"):  # a copy without .git (e.g. a cluster mirror) states its commit
        return os.environ["AP_VERIFY_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--theory", action="store_true")
    ap.add_argument("--episodes", action="store_true")
    ap.add_argument("--adapters", action="store_true")
    ap.add_argument("--numcheck", action="store_true")
    ap.add_argument("--theory-mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--stride", type=int, default=25, help="quick mode: simulate every stride-th held-out cell")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--cache", default=os.environ.get("AP_VERIFY_CACHE", str(Path.home() / ".cache/actionproof_verify")))
    ap.add_argument("--write-adapter-manifest", action="store_true")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    if not (a.all or a.theory or a.episodes or a.adapters or a.numcheck or a.write_adapter_manifest):
        ap.error("choose --all or at least one part")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now().astimezone()
    t0 = time.time()
    print(f"verify_paper: commit {git_head()}, python {platform.python_version()}, started {started.isoformat(timespec='seconds')}")
    res: list[dict] = []
    if a.all or a.theory:
        res += part_theory(a.theory_mode, a.workers, a.stride, cache)
    if a.all or a.episodes:
        res += part_episodes(cache)
    if a.all or a.adapters or a.write_adapter_manifest:
        res += part_adapters(cache, a.write_adapter_manifest)
    if a.all or a.numcheck:
        res += part_numcheck()
    ended = datetime.datetime.now().astimezone()
    print("\n" + table(res))
    print(f"\nstarted {started.isoformat(timespec='seconds')}, ended {ended.isoformat(timespec='seconds')}, "
          f"{time.time() - t0:.0f} s; theory mode {a.theory_mode if (a.all or a.theory) else 'not run'}")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"commit": git_head(), "started": started.isoformat(timespec="seconds"),
                                                "ended": ended.isoformat(timespec="seconds"),
                                                "theory_mode": a.theory_mode, "results": res}, indent=1))
    return 1 if any(r["status"] == "FAIL" for r in res) else 0


if __name__ == "__main__":
    sys.exit(main())
