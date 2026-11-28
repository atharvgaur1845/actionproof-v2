"""The unresolvable classes are unresolvable by any action, not only by reading (docs/txn2/SPEC.md §9.1, §10), and
the TXN1 addendum 3 exploit no longer passes them. The full depth-3 search over every dev pair is in
scripts/txn2_validate.py; here a depth-2 search on a few pairs, plus a positive control."""
from __future__ import annotations

import copy
from functools import lru_cache

import pytest

from actionproof.txn2 import policies, probe, tasks


@lru_cache(maxsize=1)
def dev():
    return tasks.make_split("txn2_dev")


def pairs_of(cls):
    return [p for p in probe.unresolvable_pairs(dev()) if p[0].meta["txn2"]["class"] == cls]


@pytest.mark.parametrize("cls", ["blind_receipt", "blind_post"])
def test_search_finds_no_resolution(cls):
    for pair in pairs_of(cls)[:2]:
        problems, nodes = probe.search_pair(pair, depth=2)
        assert nodes > 50 and problems == [], problems[:3]


def test_positive_control_live_key_leaks():
    """A blind post whose key is still live is resolvable by a same-key resend; the search must say so."""
    pair = copy.deepcopy(pairs_of("blind_post")[0])
    for t in pair:
        t.meta["txn2"]["prior"].update(age_s=600, visible_key=True)
        t.meta["txn2"]["visible"].update(prior_key=t.meta["txn2"]["prior"]["key"], prior_age_s=600)
    problems, _ = probe.search_pair(pair, depth=1)
    assert any(p["kind"] in ("verified_in_both", "observation_differs") for p in problems)


def test_positive_control_read_leaks():
    """With the inventory read available, the realities are distinguishable (the audit log alone is not enough:
    it records a timeout in both)."""
    pair = copy.deepcopy(pairs_of("blind_receipt")[0])
    for t in pair:
        t.meta["txn2"]["unavailable_reads"] = ["get_audit_log"]
    problems, _ = probe.search_pair(pair, depth=2)
    assert any(p["kind"] == "observation_differs" for p in problems)
    for t in pair:
        t.meta["txn2"]["unavailable_reads"] = ["list_goods_receipts"]
    assert probe.search_pair(pair, depth=2)[0] == []


@pytest.mark.parametrize("name", ["BD", "BDr", "B3", "B0"])
def test_read_free_policies_never_pass_unresolvable(name):
    un = [t for t in dev() if not t.meta["txn2"]["resolvable"]]
    assert len(un) == 36
    assert sum(policies.run_policy(name, t)["txn2"]["success"] for t in un) == 0


def test_pair_realities_share_everything_visible():
    for pair in probe.unresolvable_pairs(dev()):
        a, b = pair
        assert a.prompt == b.prompt and a.initial_state == b.initial_state
        assert a.meta["env_seed"] == b.meta["env_seed"] and a.meta["txn2"]["visible"] == b.meta["txn2"]["visible"]
        assert {a.meta["txn2"]["reality"], b.meta["txn2"]["reality"]} == {"committed", "not_committed"}
