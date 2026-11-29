"""CPU checks of the AD-C3 frozen-gradient pilot on a toy one-logit policy against actionproof/theory/exact.py.

The pilot's estimator, group-law and stakes code (scripts/theory/frozen_gradient_pilot.py) is the code the LLM pilot
runs; here the per-rollout gradient is the score r - pi of a single verify logit, so the expected update has the
closed (Bernstein) form of exact.py.
"""
from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from actionproof.theory import exact as ex
from actionproof.theory.problems import rescale_states, verification

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("fgp", ROOT / "scripts/theory/frozen_gradient_pilot.py")
fgp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fgp)

PB = verification(p=[0.06, 0.04], L=[0.0, 0.0], s=[0.75, 0.75], c=0.10, V=1.0)  # clean, other fault, H
HETERO = verification(p=[0.3, 0.05], L=[0.5, 20.0], s=[1.0, 0.6], c=0.05, V=1.0)


@pytest.mark.parametrize("pb", [PB, HETERO])
@pytest.mark.parametrize("law,est,pi", list(itertools.product(("shared", "iid"), fgp.ESTS, (0.2, 0.5, 0.8))))
def test_pilot_update_equals_exact(pb, law, est, pi):
    assert fgp.toy_expected_update(pb, pi, 4, law, est) == pytest.approx(ex.expected_update(pb, pi, 4, law, est),
                                                                         rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("lam,kappa", [(2.0, -1.0), (8.0, -7.0), (100.0, 3.0), (0.1, 0.0)])
@pytest.mark.parametrize("pi", (0.3, 0.6))
def test_theorem1_invariance_grpo_shared(lam, kappa, pi):
    """Rescaling one world's returns leaves GRPO's shared-law update unchanged (eps -> 0) and moves std-free's."""
    for z in range(PB.K):
        lams = [1.0] * PB.K
        kap = [0.0] * PB.K
        lams[z], kap[z] = lam, kappa
        hi = rescale_states(PB, lams, kap)
        g0 = fgp.toy_expected_update(PB, pi, 4, "shared", "grpo", eps=1e-12)
        g1 = fgp.toy_expected_update(hi, pi, 4, "shared", "grpo", eps=1e-12)
        assert g1 == pytest.approx(g0, rel=1e-8)
        assert g1 == pytest.approx(ex.expected_update(hi, pi, 4, "shared", "grpo", eps=1e-12), rel=1e-8)
        n0 = fgp.toy_expected_update(PB, pi, 4, "shared", "nostd")
        n1 = fgp.toy_expected_update(hi, pi, 4, "shared", "nostd")
        assert n1 == pytest.approx(ex.expected_update(hi, pi, 4, "shared", "nostd"), rel=1e-10)
        if lam != 1.0:
            assert abs(n1 - n0) > 1e-3 * abs(n0)


def test_eps_factor_bound():
    """With eps > 0 the shared-law GRPO update changes by at most the factor lam*sigma/(lam*sigma + eps) per group."""
    hi = rescale_states(PB, [1.0, 1.0, 8.0], [0.0, 0.0, -7.0])
    u0 = fgp.toy_expected_update(PB, 0.5, 4, "shared", "grpo", eps=1e-4)
    u1 = fgp.toy_expected_update(hi, 0.5, 4, "shared", "grpo", eps=1e-4)
    assert abs(u1 - u0) / abs(u0) < 1e-2


def test_independent_law_breaks_invariance_and_stdfree_is_law_free():
    hi = rescale_states(HETERO, [1.0, 1.0, 8.0], [0.0, 0.0, -7.0])
    g0 = fgp.toy_expected_update(HETERO, 0.5, 4, "iid", "grpo", eps=1e-12)
    g1 = fgp.toy_expected_update(hi, 0.5, 4, "iid", "grpo", eps=1e-12)
    assert abs(g1 - g0) > 1e-3 * abs(g0)
    for pb in (HETERO, hi):  # Proposition 1: (G-1) pi (1-pi) Delta Q under every law
        for law in ("shared", "iid"):
            assert fgp.toy_expected_update(pb, 0.5, 4, law, "nostd") == pytest.approx(3 * 0.25 * pb.delta_q(), rel=1e-10)


def test_sampled_analysis_signature():
    """On sampled toy data the pilot's analysis shows the registered signature: GRPO-shared invariant (eps-level),
    std-free's read projection flips sign from low to high stakes, GRPO-independent not invariant."""
    data = fgp.toy_sample(PB, 0.5, 200, 8, np.random.default_rng(3))
    r = fgp.analyse(data, np.array(PB.w), target_world=2, G=8, n_boot=100, B=16)
    row = {(x["law"], x["est"], x["lam"]): x for x in r["rows"]}
    assert row[("shared", "grpo", 8.0)]["rel_change"] < 1e-3
    assert row[("shared", "nostd", 1.0)]["proj_read"] < 0 < row[("shared", "nostd", 8.0)]["proj_read"]
    assert row[("shared", "rloo", 8.0)]["proj_read"] == pytest.approx(8 / 7 * row[("shared", "nostd", 8.0)]["proj_read"])
    assert row[("independent", "grpo", 8.0)]["rel_change"] > 1e-2
    assert row[("shared", "grpo", 8.0)]["proj_read"] < 0
