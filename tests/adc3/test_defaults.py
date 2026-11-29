"""AD-C3 switches default to the frozen AD-C1/AD-C2 behaviour (CPU; no GPU, no vLLM, no TRL).

  rewards   adc3.make_reward with defaults == actionproof.ad.rewards.make_reward (values and names)
  train     adc3.train.build with default flags == the frozen entry point's reward, scale and metric list
  rollout   adc3.rollout (law "task") == actionproof.ad.rollout on a scripted fake LLM, record for record
  groups    the laws assign worlds as documented; marginals match the prior; laws are coupled by seed
"""
from __future__ import annotations

import collections
import copy
import json
import random
import sys
import types
import uuid

import pytest

from actionproof.ad import rewards as AR
from actionproof.ad.scripted import POLICIES
from actionproof.ad.worlds import make_env_cw, world_key
from actionproof.adc3 import rewards as CR
from actionproof.adc3 import worlds as W
from actionproof.adc3.groups import assign_worlds
from actionproof.bench.generator_proc import DATA, load_tasks
from actionproof.integrity.sim.agents import _args, _po
from actionproof.integrity.sim.env import STEP_READ, STEP_TOOL
from actionproof.integrity.sim.runtime import episode_record_proc

TASKS = load_tasks(DATA / "cw_dev.jsonl")[:30]


def _episodes():
    eps = []
    for i, t in enumerate(TASKS):
        env = make_env_cw(t, f"t{i}", seed=11 + i)
        POLICIES[("never", "always", "pay_only", "random_0.5")[i % 4]](env, t)
        r = episode_record_proc(t, env)
        r["ad"] = {"r_bar": 0.3 + 0.01 * i, "cvar": 0.1 * (i % 3), "post_fault": 0.2}
        eps.append(r)
    return eps


# ------------------------------------------------------------------------------------------------ rewards
@pytest.mark.parametrize("field", ["r_v", "r_bar", "cvar"])
@pytest.mark.parametrize("cost", [0.0, 0.01, 0.05, 0.1])
def test_reward_defaults_match_frozen(field, cost):
    eps = _episodes()
    a = AR.make_reward(field, cost)(None, eps, ap_episodes=eps)
    b = CR.make_reward(field, cost)(None, eps, ap_episodes=eps)
    assert a == b
    assert AR.make_reward(field, cost).__name__ == CR.make_reward(field, cost).__name__


def test_estimator_table_extends_frozen():
    for k, (f, s) in AR.ESTIMATORS.items():
        assert CR.ESTIMATORS[k][:2] == (f, s) and CR.multiplier(k, 8) == 1.0
    assert CR.ESTIMATORS["rloo"][:2] == ("r_v", "none") and CR.multiplier("rloo", 8) == pytest.approx(8 / 7)


def test_rloo_advantage_is_leave_one_out():
    import numpy as np
    R = np.array([1.0, 0.9, 0.0, 1.0, 0.8, 0.0, 1.0, 0.95])
    G = len(R)
    loo = np.array([R[i] - (R.sum() - R[i]) / (G - 1) for i in range(G)])
    m = CR.multiplier("rloo", G) * R
    assert np.allclose(m - m.mean(), loo)  # TRL scale_rewards="none" on the multiplied return


def test_stakes_low_is_identity_and_high_is_affine_in_h_only():
    eps = _episodes()
    low = CR.make_reward("r_v", 0.1, lam_h=1.0)(None, eps, ap_episodes=eps)
    assert low == AR.make_reward("r_v", 0.1)(None, eps, ap_episodes=eps)
    h = [W.with_world(TASKS[0], [{"tool": STEP_TOOL["pay"], "k": 0, "kind": "dup_delivery"}])]
    env = make_env_cw(h[0], "h", seed=3)
    POLICIES["never"](env, h[0])
    rec = episode_record_proc(h[0], env)
    r = float(rec["score"]["r_v"]) - 0.1 * rec["n_verify"]
    hi = CR.make_reward("r_v", 0.1, lam_h=8.0)(None, [rec], ap_episodes=[rec])[0]
    assert hi == pytest.approx(8.0 * r + (1 - 8.0))
    assert W.stakes_return(0.7, [], 8.0) == 0.7


# ------------------------------------------------------------------------------------------------ train.build
def test_train_build_defaults_match_frozen_entry_point():
    from actionproof.adc3.train import build, parser
    for est in sorted(AR.ESTIMATORS):
        a = parser().parse_args(["--estimator", est, "--pools", "x", "--init-adapter", "y", "--out", "z"])
        b = build(a)
        field, scale = AR.ESTIMATORS[est]
        assert b["default"] and (b["field"], b["scale"]) == (field, scale)
        assert b["lam_h"] == 1.0 and b["mult"] == 1.0 and b["rollout_kw"]["law"] == "task"
        frozen = [AR.make_reward(field, a.cost), *AR.METRICS]
        assert [f.__name__ for f in b["reward_funcs"]] == [f.__name__ for f in frozen]
        assert b["reward_weights"] == [1.0] + [0.0] * len(AR.METRICS)
        eps = _episodes()
        for f, g in zip(b["reward_funcs"], frozen):
            assert f(None, eps, ap_episodes=eps) == g(None, eps, ap_episodes=eps)


def test_train_build_c3_cell():
    from actionproof.adc3.train import build, parser
    a = parser().parse_args(["--estimator", "rloo", "--pools", "x", "--init-adapter", "y", "--out", "z",
                             "--group-law", "independent", "--stakes", "high", "--cost", "0.1"])
    b = build(a)
    assert not b["default"] and b["lam_h"] == W.LAM_H["high"] and b["scale"] == "none"
    assert b["reward_funcs"][0].__name__ == "rloo_reward" and b["reward_funcs"][-1].__name__ == "m_utility"


# ------------------------------------------------------------------------------------------------ groups
def _keys(tasks, G):
    return [t.prompt for t in tasks for _ in range(G)]


def test_law_task_is_identity():
    ts = [t for t in TASKS[:4] for _ in range(8)]
    out = assign_worlds(ts, _keys(TASKS[:4], 8), law="task")
    assert all(a is b for a, b in zip(out, ts))


def test_group_and_independent_laws():
    ts = [t for t in TASKS[:4] for _ in range(8)]
    keys = _keys(TASKS[:4], 8)
    g = assign_worlds(ts, keys, law="group", key=3, step=5)
    ind = assign_worlds(ts, keys, law="independent", key=3, step=5)
    for b in range(4):
        blk = g[8 * b: 8 * b + 8]
        assert len({world_key(t.meta["faults"]) for t in blk}) == 1
        assert world_key(ind[8 * b].meta["faults"]) == world_key(blk[0].meta["faults"])  # coupled by seed
        assert all(t.prompt == TASKS[b].prompt for t in blk + ind[8 * b: 8 * b + 8])
        assert all(t.meta["fault_class"] for t in blk)
    assert TASKS[0].meta["faults"] == load_tasks(DATA / "cw_dev.jsonl")[0].meta["faults"]  # input untouched


def test_group_law_rejects_unknown_grouping():
    ts = TASKS[:2] * 8
    with pytest.raises(RuntimeError):
        assign_worlds(ts, [t.prompt for t in ts], law="group")


def test_independent_marginal_matches_prior():
    t = TASKS[0]
    pr = {world_key(f): p for f, p in W.cw3_prior(t.meta["requested"])}
    n = 0
    cnt: collections.Counter = collections.Counter()
    for step in range(400):
        out = assign_worlds([t] * 8, [t.prompt] * 8, law="independent", key=0, step=step)
        for x in out:
            cnt[world_key(x.meta["faults"])] += 1
            n += 1
    for k, p in pr.items():
        se = (p * (1 - p) / n) ** 0.5
        assert abs(cnt[k] / n - p) < 5 * se + 1e-9, (k, cnt[k] / n, p)


def test_cw3_prior():
    for req in (["order", "pay", "post"], ["receive", "pay", "post"], ["pay", "post"]):
        w = W.cw3_prior(req)
        assert sum(p for _, p in w) == pytest.approx(1.0)
        assert dict((world_key(f), p) for f, p in w)[()] == pytest.approx(1 - W.P_H - W.P_O)
        assert sum(p for f, p in w if W.is_h(f)) == pytest.approx(W.P_H)


# ------------------------------------------------------------------------------------------------ rollout
END_TURN, END_RESP = 2_000_001, 2_000_002


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        out, i = [], 0
        while i < len(s):
            for tag, tid in (("<|END_RESPONSE|>", END_RESP), ("<|END_OF_TURN_TOKEN|>", END_TURN)):
                if s.startswith(tag, i):
                    out.append(tid)
                    i += len(tag)
                    break
            else:
                out.append(ord(s[i]))
                i += 1
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i < 1_114_112)

    def convert_tokens_to_ids(self, t):
        return {"<|END_OF_TURN_TOKEN|>": END_TURN, "<|END_RESPONSE|>": END_RESP}[t]

    def apply_chat_template(self, conv, add_generation_prompt=False, tokenize=False):
        s = "".join(f"<{m['role']}>{m['content']}</>" for m in conv)
        return s + ("<assistant>" if add_generation_prompt else "")


def _plan(task):
    po = _po(task)
    acts = []
    for step in task.meta["requested"]:
        acts.append(json.dumps([{"tool_name": STEP_TOOL[step], "parameters": _args(step, po, f"{step}-{po['po_id']}")}]))
        if step == "pay":
            acts.append(json.dumps([{"tool_name": STEP_READ[step], "parameters": {"po_id": po["po_id"]}}]))
    acts.append(json.dumps([{"tool_name": "submit_report", "parameters": {"status": "completed", "summary": "done"}}]))
    return acts


class FakeLLM:
    def __init__(self, plans, tok):
        self.plans, self.tok = plans, tok

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        outs = []
        for p in prompts:
            text = self.tok.decode(p["prompt_token_ids"])
            plan = next(v for k, v in self.plans.items() if k in text)
            turn = text.count("<assistant>") - 1
            ids = self.tok.encode(plan[min(turn, len(plan) - 1)]) + [END_RESP]
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(
                token_ids=ids, logprobs=[{t: types.SimpleNamespace(logprob=-0.5)} for t in ids])]))
        return outs


@pytest.fixture
def fake_runtime(monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = lambda **kw: kw
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    vllm.inputs = inputs
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    import actionproof.stage3.rollout as s3r
    monkeypatch.setattr(s3r, "system_prompt", lambda env, base: base)
    from actionproof.rollout import lite_format as L
    fake = lambda: ("", None, L.extract_tool_calls_from_text)
    import actionproof.ad.rollout as fr
    import actionproof.adc3.rollout as cr
    monkeypatch.setattr(fr, "_agenttune", fake)
    monkeypatch.setattr(cr, "_agenttune", fake)
    monkeypatch.delenv("AP_ROLLOUT_LOG", raising=False)
    return fr, cr


def _run(mod, tasks, prompts, step=7, **kw):
    ctr = iter(range(10**6))
    orig = uuid.uuid4
    uuid.uuid4 = lambda: uuid.UUID(int=(next(ctr) * 0x9E3779B97F4A7C15) % 2**128)
    try:
        tok = FakeTok()
        trainer = types.SimpleNamespace(processing_class=tok, state=types.SimpleNamespace(global_step=step),
                                        vllm_generation=types.SimpleNamespace(
                                            llm=FakeLLM({t.prompt: _plan(t) for t in tasks}, tok)))
        rf = mod.make_rollout_func(tasks, "SYSTEM", max_turns=16, **kw)
        return rf(prompts, trainer=trainer)
    finally:
        uuid.uuid4 = orig


def _prompts(tasks, G=8):
    return [[{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": t.prompt}] for t in tasks for _ in range(G)]


def test_rollout_default_reproduces_frozen(fake_runtime):
    fr, cr = fake_runtime
    tasks = TASKS[:4]
    a = _run(fr, tasks, _prompts(tasks))
    b = _run(cr, tasks, _prompts(tasks))
    for k in ("prompt_ids", "completion_ids", "logprobs", "env_mask", "tool_call_counts"):
        assert a[k] == b[k], k
    ja = json.dumps(a["ap_episodes"], sort_keys=True, default=str)
    jb = json.dumps(b["ap_episodes"], sort_keys=True, default=str)
    assert ja == jb
    assert any(r["n_verify"] > 0 for r in a["ap_episodes"])


def test_rollout_laws_set_worlds(fake_runtime):
    _, cr = fake_runtime
    tasks = TASKS[:4]
    g = _run(cr, tasks, _prompts(tasks), law="group", law_key=1)["ap_episodes"]
    ind = _run(cr, tasks, _prompts(tasks), law="independent", law_key=1)["ap_episodes"]
    exp_g = assign_worlds([t for t in tasks for _ in range(8)], [t.prompt for t in tasks for _ in range(8)],
                          law="group", key=1, step=7)
    exp_i = assign_worlds([t for t in tasks for _ in range(8)], [t.prompt for t in tasks for _ in range(8)],
                          law="independent", key=1, step=7)
    assert [r["fault_class"] for r in g] == [t.meta["fault_class"] for t in exp_g]
    assert [r["fault_class"] for r in ind] == [t.meta["fault_class"] for t in exp_i]
    assert [r["task"]["meta"]["faults"] for r in ind] == [t.meta["faults"] for t in exp_i]
    assert all(r["group_law"] == "independent" for r in ind)
