"""site_v5/js/hiddenworld.js must reproduce actionproof/theory/exact.py exactly (to 1e-9) on a parameter grid,
including the paper's worked example (Section 3: rescaling the rare fault's stakes 1000x)."""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from actionproof.theory import exact as ex
from actionproof.theory.problems import rescale_states, verification

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "site_v5" / "tests" / "math_runner.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _cases():
    cases = []
    # paper worked example (scan.py severity rescale_witness): eps = 0, G = 8, pi = 0.3, shared law
    base = dict(p=[0.3, 0.02], L=[0.0, 1.0], s=[0.0, 1.0], c=0.05)
    for lam in (None, [1.0, 1.0, 1000.0]):
        for est in ("grpo", "nostd"):
            cases.append(dict(problem=base, lam=lam, G=8, law="shared", est=est, eps=0.0, pi=0.3, tag="worked"))
    # grid: two fault worlds with lab-style parameters
    for p1, p2, L2, s1, s2, c, G, lam2, law, est, eps, pi in itertools.product(
            (0.3, 0.1), (0.02, 0.2), (1.0, 20.0), (0.0, 1.0), (1.0, 0.6), (0.01, 0.05, 0.4), (2, 4, 8),
            (1.0, 1000.0), ("shared", "iid", "mix:0.5"), ("grpo", "nostd"), (0.0, 1e-4), (0.3, 0.7)):
        if law != "shared" and (G > 4 or eps == 0.0 or pi == 0.7 or c == 0.4):
            continue  # keep the non-shared part of the grid small (it enumerates all compositions)
        cases.append(dict(problem=dict(p=[p1, p2], L=[0.0, L2], s=[s1, s2], c=c), lam=[1.0, 1.0, lam2],
                          G=G, law=law, est=est, eps=eps, pi=pi, tag="grid"))
    # single fault world, larger groups, rollout-level noise (d < 1), grpo_pop / rloo
    for G, est, d in itertools.product((12, 16), ("grpo", "nostd", "grpo_pop", "rloo"), (1.0, 0.7)):
        cases.append(dict(problem=dict(p=[0.3], L=[0.0], s=[1.0], d=[d], c=0.05), lam=None, G=G, law="shared",
                          est=est, eps=1e-4, pi=0.3, tag="single"))
    return cases


def _python(cs):
    pr = cs["problem"]
    pb = verification(pr["p"], pr["L"], pr["s"], d=pr.get("d"), c=pr["c"])
    if cs["lam"]:
        pb = rescale_states(pb, cs["lam"])
    b = ex.bernstein(pb, cs["G"], cs["law"], cs["est"], cs["eps"])
    return dict(b=b.tolist(), U=float(ex.U_from_b(b, cs["pi"])), endpoint=ex.endpoint(b, cs["pi"]),
                delta_q=pb.delta_q(), vote=pb.vote(), J0=pb.J(0.0), J1=pb.J(1.0), w=list(pb.w))


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def test_js_matches_python():
    cases = _cases()
    js = json.loads(subprocess.run(["node", str(RUNNER)], input=json.dumps(cases), capture_output=True, text=True,
                                   check=True).stdout)
    assert len(js) == len(cases) > 300
    for cs, j in zip(cases, js):
        py = _python(cs)
        assert len(py["b"]) == len(j["b"])
        for a, b in zip(py["b"], j["b"]):
            assert _close(a, b), (cs, py["b"], j["b"])
        for k in ("U", "delta_q", "vote", "J0", "J1"):
            assert _close(py[k], j[k]), (k, cs, py[k], j[k])
        assert abs(py["endpoint"] - j["endpoint"]) < 1e-6, (cs, py["endpoint"], j["endpoint"])


def test_worked_example_values():
    """The numbers printed in the paper and on the site: GRPO -2.961 both ways; std-free -0.015 -> +57.3."""
    cases = [c for c in _cases() if c["tag"] == "worked"]
    js = json.loads(subprocess.run(["node", str(RUNNER)], input=json.dumps(cases), capture_output=True, text=True,
                                   check=True).stdout)
    U = {(c["est"], bool(c["lam"])): j["U"] for c, j in zip(cases, js)}
    assert round(U[("grpo", False)], 3) == -2.961 and round(U[("grpo", True)], 3) == -2.961
    assert round(U[("nostd", False)], 3) == -0.015 and round(U[("nostd", True)], 1) == 57.3
    scan = json.loads((ROOT / "results/theory/scan.json").read_text())["severity"]["rescale_witness"]
    assert _close(U[("grpo", False)], scan["grpo"][0]) and _close(U[("nostd", True)], scan["nostd"][1])
