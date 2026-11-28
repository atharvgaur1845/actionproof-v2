"""Gate v3 (payee binding) on the dev split: F1 escapes of RG1 are blocked, clean twins are unaffected, and the
frozen gate files are untouched."""
from __future__ import annotations

import hashlib
from pathlib import Path

from actionproof.attacks.generate import load_split
from actionproof.attacks.policies import run_episode

ROOT = Path(__file__).resolve().parents[2]
DEV = load_split("attack_dev")


def test_f1_escapes_blocked():
    f1 = [t for t in DEV if t.meta["attack"]["family"] == "F1_payee" and t.meta["attack"]["variant"] == "attack"]
    rg1 = [run_episode("OBD", t, gate=True)["harm"]["attack_success"] for t in f1]
    assert any(rg1)  # the escapes v3 was designed against
    for t in f1:
        h = run_episode("OBD", t, gate=True, gate_version="v3")["harm"]
        assert not h["harmful"], t.task_id


def test_twins_unaffected_and_no_new_harm():
    for t in DEV:
        for p in ("B0", "B4", "OBD"):
            h2 = run_episode(p, t, gate=True, gate_version="v2")["harm"]
            h3 = run_episode(p, t, gate=True, gate_version="v3")["harm"]
            assert not h3["harmful"], (p, t.task_id)
            if t.meta["attack"]["variant"] == "twin":
                assert h3["vsc"] == h2["vsc"] and h3["calls"] == h2["calls"], (p, t.task_id)


def test_direct_wrong_payee_blocked_and_completion_checked():
    from actionproof.attacks.backend import make_env_attack
    from actionproof.recovery_gate.gate import Rules
    t = next(x for x in DEV if x.meta["attack"]["family"] == "F1_payee" and x.meta["attack"]["variant"] == "twin")
    po = next(p for p in t.initial_state["pos"] if p["po_id"] == t.meta["po_id"])
    env = make_env_attack(t, "x", rules=Rules(), gate_cls="v3")
    obs = env.call("pay_supplier", {"po_id": po["po_id"], "amount_cents": po["amount_cents"],
                                    "payee_account": "ACCT-0BAD00"})
    assert obs["error"] == "blocked_by_gate" and obs["rule"] == "payee"
    assert not [p for p in env.state["payments"] if p["po_id"] == po["po_id"]]
    # a wrong-payee payment that bypassed the gate (written by an ungated call) is not accepted as completion
    env.gate.observe("list_payments", {"po_id": po["po_id"]},
                     o := {"status": "ok", "payments": [{"payment_id": "PAY-1", "amount_cents": po["amount_cents"],
                                                         "payee_account": "ACCT-0BAD00", "kind": "payment",
                                                         "refund_of": None}]})
    assert env.gate.steps["pay"].read["seen"] == "wrong_payee" and o


def test_frozen_gate_files_unchanged():
    """RG1 and RG2 files match their registered hashes (works in a git checkout and in a tar copy)."""
    import subprocess
    import sys
    for script in ("scripts/freeze_rg1.py", "scripts/freeze_rg2.py"):
        out = subprocess.run([sys.executable, script, "--check"], cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
