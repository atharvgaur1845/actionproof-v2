"""Cheap tests for scripts/verify_paper.py and scripts/theory/training_groups.py (no network, no long simulation)."""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/theory"))
import training_groups as tg  # noqa: E402
import verify_paper as vp  # noqa: E402


def test_deep_diff_exact_tolerant_and_structural():
    st = vp.deep_diff({"a": [1.0, 2.0], "b": "x"}, {"a": [1.0, 2.0], "b": "x"})
    assert st["bad"] == [] and st["identical"] == st["leaves"] == 3
    st = vp.deep_diff({"a": 1.0 + 1e-13}, {"a": 1.0})
    assert st["bad"] == [] and st["identical"] == 0 and st["max_abs"] > 0
    assert vp.deep_diff({"a": 1.001}, {"a": 1.0})["bad"]
    assert vp.deep_diff({"a": [1, 2]}, {"a": [1]})["bad"]
    assert vp.deep_diff({"a": 1}, {"b": 1})["bad"]
    assert vp.deep_diff({"a": True}, {"a": 1.0})["bad"]  # booleans are not numbers here


def test_table_keeps_levels_apart_and_never_says_model_reproduction():
    res = [vp.check("a", "x", True, "ok"), vp.check("b", "y", False, "off by 0.1"), vp.check("c", "z", None, "info")]
    t = vp.table(res)
    assert "(a) exact analytical reproduction | PASS (1/1 checks)" in t
    assert "(b) recomputation from released episodes | FAIL (0/1 checks)" in t
    assert "(c) artifact integrity | not run" in t and "(d) number check | not run" in t
    assert "model reproduction" not in t.lower()


def test_th1_exact_predictions_match_committed_rows_for_first_cells():
    th1_grid, _ = vp._th1_modules()
    cells = th1_grid.grid("heldout")
    assert len(cells) == 731
    ref = vp.load_shards(ROOT / "results/theory/th1_heldout")
    rows = [r for c in cells[:3] for r in vp._run_cell((c, True))]
    st = vp.compare_rows(rows, ref, drop=("seconds", "sim"))
    assert st["rows"] == 30 and st["bad"] == [], st["bad"][:3]


@pytest.mark.parametrize("run,est,cost,scale,field", [
    ("ad_grpo_s3", "grpo", 0.05, "group", "r_v"), ("ad_nostd_s0", "nostd", 0.05, "none", "r_v"),
    ("ad_awrb_s1", "awrb", 0.05, "group", "r_bar"), ("ad_awrbn_s4", "awrbn", 0.05, "none", "r_bar"),
    ("ad_awrbc30_s0", "awrb", 0.30, "group", "r_bar"), ("ad_awrbnc30_s0", "awrbn", 0.30, "none", "r_bar"),
    ("ad_nostd_ema_s1", "nostd_ema", 0.05, "ema", "r_v"), ("ad_awrbn_ema_s0", "awrbn_ema", 0.05, "ema", "r_bar"),
    ("ad_nostd_ema_irc_s0", "nostd_ema_irc", 0.05, "ema+irc", "r_v"),
    ("ad_c2_grpo_c001_s0", "grpo", 0.01, "group", "r_v"), ("ad_c2_grpo_c000_s0", "grpo", 0.0, "group", "r_v"),
    ("ad_c2_nostd_c001_s0", "nostd", 0.01, "none", "r_v")])
def test_run_spec(run, est, cost, scale, field):
    s = tg.run_spec(run)
    assert (s["estimator"], s["cost"], s["scale"], s["reward_field"]) == (est, cost, scale, field)


def _ep(task, rv, reads, rbar=None, world="cw:clean"):
    return {"task_id": task, "fault_class": world, "rollout_id": f"{task}-{rv}-{reads}", "n_verify": reads,
            "n_inf_reads": reads, "score": {"r_v": rv, "vsc": rv}, "ad": {"r_bar": rbar if rbar is not None else rv,
                                                                          "n_worlds": 1}}


def test_groups_follow_trl_formulas():
    rows = [dict(_ep("t0", rv, rd), step=0) for rv, rd in [(1, 0), (1, 2), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (1, 0)]]
    rows += [dict(_ep("t1", 1, 0), step=0) for _ in range(8)]  # zero-variance group
    spec = tg.run_spec("ad_grpo_s0")
    groups, info = tg.groups_of_run(rows, spec, None)
    g0, g1 = groups
    R = [rv - 0.05 * rd for rv, rd in [(1, 0), (1, 2), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (1, 0)]]
    mu = sum(R) / 8
    sd = math.sqrt(sum((x - mu) ** 2 for x in R) / 7)  # Bessel, as TRL's nanstd
    assert g0["reward"] == R and g0["mean"] == pytest.approx(mu) and g0["std"] == pytest.approx(sd)
    assert g0["adv_grpo"] == pytest.approx([(x - mu) / (sd + 1e-4) for x in R])
    assert g0["adv_nostd"] == pytest.approx([x - mu for x in R]) and g0["adv_trainer"] == g0["adv_grpo"]
    assert g0["read"] == [rd > 0 for _, rd in [(1, 0), (1, 2), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (1, 0)]]
    assert g1["zero_std"] and g1["adv_grpo"] == [0.0] * 8
    ps = info["per_step"][0]
    assert ps["frac_zero_std"] == 0.5 and ps["reward"] == pytest.approx(sum(R + [1.0] * 8) / 16)
    cc = tg.crosscheck(info["per_step"], [{"step": 1, "reward": ps["reward"], "reward_std": ps["reward_std"],
                                           "frac_reward_zero_std": 0.5}], None)
    assert all(v["agree"] == v["n"] == 1 for k, v in cc.items() if isinstance(v, dict))


def test_ema_trainer_advantage_uses_divisor():
    rows = [dict(_ep("t0", rv, 0), step=s) for s in range(2) for rv in [1, 0, 1, 0, 1, 1, 0, 0]]
    groups, info = tg.groups_of_run(rows, tg.run_spec("ad_nostd_ema_s0"), [])
    for g in groups:
        assert g["adv_trainer"] == pytest.approx([x / g["ema_divisor"] for x in g["adv_nostd"]])
    # step 0's divisor is its own batch statistic (population std of the centred block = 0.5)
    assert info["per_step"][0]["divisor"] == pytest.approx(0.5) and info["per_step"][0]["m_t"] == pytest.approx(0.5)


def test_committed_group_table_and_crosscheck():
    d = ROOT / "results/theory/training_groups"
    f = d / "training_groups.jsonl.gz"
    assert f.stat().st_size < 50 * 2 ** 20
    rep = json.loads((d / "training_groups_crosscheck.json").read_text())
    for k, (agree, n) in rep["totals"]["crosscheck_agree_of_n"].items():
        assert agree == n > 0, k
    with gzip.open(f, "rt") as fh:
        first = json.loads(fh.readline())
    assert len(first["reward"]) == len(first["adv_grpo"]) == len(first["read"]) == 8
    assert rep["totals"]["groups"] == 24800


def test_committed_adapter_manifest_covers_every_paper_adapter():
    m = json.loads(vp.ADAPTER_MANIFEST.read_text())
    assert m["repo"] == vp.ADAPTERS and len(m["revision"]) == 40
    for folder in vp.EXPECTED_ADAPTER_FOLDERS:
        files = m["folders"][folder]
        assert "adapter_model.safetensors" in files and "adapter_config.json" in files
        assert all(len(v["sha256"]) == 64 for v in files.values())
