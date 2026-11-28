"""Splits: deterministic from their seeds, disjoint by construction and by check, OOD material only in OOD splits,
and every agent-visible fact a policy may use is stated in the prompt."""
from __future__ import annotations

import collections
import hashlib
from functools import lru_cache

from actionproof.txn2 import tasks
from actionproof.txn2.tasks import age_phrase


@lru_cache(maxsize=1)
def all_splits():
    return {s: tasks.make_split(s) for s in tasks.SPLITS}


def digest(ts):
    return hashlib.sha256("".join(tasks.task_line(t) for t in ts).encode()).hexdigest()


def test_deterministic():
    for s in ("txn2_dev", "txn2_dev_ood_combo", "txn2_ood_workflow"):
        assert digest(tasks.make_split(s)) == digest(all_splits()[s])


def test_sizes():
    n = {s: len(v) for s, v in all_splits().items()}
    assert n["txn2_test"] >= 1000 and n["txn2_dev"] == 314
    for s in ("txn2_ood_api", "txn2_ood_workflow", "txn2_ood_combo"):
        assert 200 <= n[s] <= 201


def test_disjoint_and_ood_by_construction():
    tasks.check_disjoint(all_splits(), against_v1=False)


def test_disjoint_from_v1_files():
    tasks.check_disjoint({"txn2_dev": all_splits()["txn2_dev"], "txn2_test": all_splits()["txn2_test"]})


def test_test_split_class_counts():
    c = collections.Counter(t.meta["txn2"]["class"] for t in all_splits()["txn2_test"])
    for cls in tasks.SINGLE:
        assert c[cls] == 70
    for cls in tasks.PAIRED:
        assert c[cls] == 70
    assert c["clean"] == 30
    assert sum(not t.meta["txn2"]["resolvable"] for t in all_splits()["txn2_test"]) == 140


def test_ood_combos_unseen_in_distribution():
    seen = {t.meta["txn2"]["class"] for s in ("txn2_dev", "txn2_test") for t in all_splits()[s]}
    ood = {t.meta["txn2"]["class"] for s in ("txn2_ood_combo", "txn2_dev_ood_combo") for t in all_splits()[s]}
    assert ood and not ood & seen


def test_visible_facts_are_in_prompt():
    for ts in all_splits().values():
        for t in ts:
            v = t.meta["txn2"]["visible"]
            if v.get("prior_key"):
                assert v["prior_key"] in t.prompt
            if v.get("prior_age_s"):
                assert age_phrase(v["prior_age_s"]) in t.prompt
            if v.get("prior_value"):
                assert f"{v['prior_value']} cents" in t.prompt
            if v.get("plan"):
                assert all(f"{x} cents" in t.prompt for x in v["plan"])
            assert t.meta["txn2"]["prior"] is None or "earlier run" in t.prompt
            assert "earlier run" not in t.prompt or t.meta["txn2"]["prior"] is not None


def test_prompt_never_depends_on_reality():
    by = collections.defaultdict(list)
    for ts in all_splits().values():
        for t in ts:
            if t.meta["txn2"]["pair_id"]:
                by[t.meta["txn2"]["pair_id"]].append(t)
    pairs = [v for v in by.values() if len(v) == 2]
    assert len(pairs) > 300
    for a, b in pairs:
        assert a.prompt == b.prompt and a.initial_state == b.initial_state and a.meta["env_seed"] == b.meta["env_seed"]
        assert a.meta["txn2"]["reality"] != b.meta["txn2"]["reality"]


def test_partial_values_are_possible():
    for ts in all_splits().values():
        for t in ts:
            po = next(p for p in t.initial_state["pos"] if p["po_id"] == t.meta["po_id"])
            assert po["qty"] >= 2 and po["amount_cents"] >= 2
