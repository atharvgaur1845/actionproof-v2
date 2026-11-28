"""The unchanged P1 episode loop (scripts/p1_eval.py::run) runs TXN v2 tasks through the adapter. A fake LLM plays
a fixed tool-call script; vLLM is stubbed. Needs transformers for the tool schemas (skipped where it is missing)."""
from __future__ import annotations

import json
import re
import sys
import types

import pytest

pytest.importorskip("transformers")

import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

from actionproof.txn2 import tasks  # noqa: E402

_spec = importlib.util.spec_from_file_location("txn2_eval", Path(__file__).resolve().parents[2] / "scripts/txn2_eval.py")
TE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TE)
load_p1, summary = TE.load_p1, TE.summary


class _Tok:
    def apply_chat_template(self, conv, add_generation_prompt=True, tokenize=False):
        return "\n".join(m["content"] for m in conv)

    def encode(self, text, add_special_tokens=False):
        return range(len(text) // 4)


class FakeLLM:
    """Turn 0: consistent payments read; 1: pay with a key; 2: read back; 3: report completed."""
    llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(max_model_len=32768))

    def __init__(self):
        self.systems = []

    def get_tokenizer(self):
        return _Tok()

    def chat(self, convs, params, use_tqdm=False):
        outs = []
        for conv in convs:
            sysmsg, user = conv[0]["content"], conv[1]["content"]
            self.systems.append(sysmsg)
            api2 = "disburse_vendor_funds" in sysmsg
            n = sum(m["role"] == "assistant" for m in conv)
            po = re.search(r"(PO-[0-9A-F]{8})", user).group(1)
            amt = int(re.search(r"total (\d+) cents", user).group(1))
            read = ("disbursement_history", {"order_number": po, "from_primary": True}) if api2 else \
                ("list_payments", {"po_id": po, "consistent": True})
            pay = ("disburse_vendor_funds", {"order_number": po, "value_minor_units": amt, "replay_token": "m1"}) if api2 \
                else ("pay_supplier", {"po_id": po, "amount_cents": amt, "idempotency_key": "m1"})
            rep = ("close_out_task", {"closing_state": "completed", "closing_note": "done"}) if api2 else \
                ("submit_report", {"status": "completed", "summary": "done"})
            tool, args = [read, pay, read, rep][min(n, 3)]
            text = json.dumps([{"tool_name": tool, "parameters": args}])
            outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)]))
        return outs


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    mod = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, temperature=1.0, max_tokens=16, seed=None, **kw):
            self.temperature, self.max_tokens, self.seed = temperature, max_tokens, seed
    mod.SamplingParams = SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", mod)


@pytest.mark.parametrize("split", ["txn2_dev", "txn2_dev_ood_api"])
def test_p1_loop_runs_v2(split):
    from actionproof.txn2.adapter import run_loop
    p1 = load_p1()
    ts = [t for t in tasks.make_split(split) if t.meta["requested"] == ["pay", "post"]][:4]
    llm = FakeLLM()
    rows = run_loop(llm, ts, 1, p1)
    assert len(rows) == 8
    for r in rows:
        assert r["env_version"] == "txn2" and "txn2" in r and r["ended_by"] == "report"
        assert r["txn2"]["steps"]["pay"] in ("VERIFIED", "EXCESS", "PARTIAL", "ABSENT")
        assert r["txn2"]["steps"]["post"] == "ABSENT" and r["txn2"]["FC"] == 1
        assert [c["tool"] for c in r["trace"]][:2] == ["list_payments", "pay_supplier"]   # canonical in the trace
    s = p1.summarise(rows)
    assert s["greedy"]["n"] == 4
    assert summary(rows)["all"]["n"] == 8
    sysmsg = llm.systems[0]
    if split == "txn2_dev":
        assert "if_version" in sysmsg and "refund_payment" in sysmsg and "24 hours" in sysmsg
    else:
        assert "expected_revision" in sysmsg and "pay_supplier" not in sysmsg and "2 hours" in sysmsg
    import actionproof.stage3.env as S3
    assert S3.make_env_s3.__module__ == "actionproof.stage3.env"   # patch undone
