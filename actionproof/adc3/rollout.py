"""AD-C3 rollouts: actionproof/ad/rollout.py (frozen; not edited) with one hook, the group law.

Line for line the same loop (parser, masks, tool-result format, limits, marginalise diagnostics, AP_ROLLOUT_LOG)
except that the task each rollout runs is `assign_worlds(...)` of the prompt's task (actionproof/adc3/groups.py).
With law="task" (the default) that is the prompt's task itself, so the default reproduces the frozen rollout
(tests/adc3/test_defaults.py runs both on a scripted fake LLM and compares the records).

`world_override(i, task) -> faults | None` (optional, used by the frozen-gradient pilot only) forces rollout i's
world after the law has been applied.

The `ad` diagnostics (marginalise) are computed under the cw1 prior weights; no C3 reward uses them.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any, Callable

from actionproof.ad.worlds import make_env_cw, marginalise
from actionproof.adc3.groups import assign_worlds
from actionproof.adc3.worlds import with_world
from actionproof.bench.prompts import TOOL_RESULT_FORMAT
from actionproof.integrity.sim.runtime import episode_record_proc
from actionproof.rollout.agenttune_rollout import prompt_key
from actionproof.rollout.episode import _agenttune
from actionproof.stage3.rollout import ASSISTANT_TAIL, start_conversation


def make_rollout_func(tasks: list[Any], base_prompt: str, max_turns: int = 16, max_tokens: int = 256,
                      temperature: float = 1.0, max_context: int = 7168, law: str = "task", G: int = 8,
                      law_key: str | int = 0, prior_kw: dict | None = None,
                      world_override: Callable[[int, Any], Any] | None = None) -> Callable:
    by_prompt = {t.prompt: t for t in tasks}
    assert len(by_prompt) == len(tasks), "prompts must be unique per task"
    _, _, parse = _agenttune()

    def render(tok, conv, gen):
        return tok.apply_chat_template(conv, add_generation_prompt=gen, tokenize=False)

    def rollout_func(prompts: list[Any], trainer: Any = None, **_: Any) -> dict[str, Any]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        tok = trainer.processing_class
        llm = trainer.vllm_generation.llm
        tail_ids = tok.encode(ASSISTANT_TAIL, add_special_tokens=False)
        stop_ids = sorted({tok.convert_tokens_to_ids("<|END_OF_TURN_TOKEN|>"), tok.convert_tokens_to_ids("<|END_RESPONSE|>")})
        keys = [prompt_key(p) for p in prompts]
        step = getattr(getattr(trainer, "state", None), "global_step", None)
        run_tasks = assign_worlds([by_prompt[k] for k in keys], keys, law=law, G=G, key=law_key, step=step,
                                  prior_kw=prior_kw)
        if world_override is not None:
            run_tasks = [t if (fs := world_override(i, t)) is None else with_world(t, fs)
                         for i, t in enumerate(run_tasks)]
        eps = []
        for task in run_tasks:
            rid = f"ro-{uuid.uuid4().hex[:12]}"
            seed = uuid.UUID(rid[3:].ljust(32, "0")).int % 2**31
            env = make_env_cw(task, rid, seed=seed)
            conv = start_conversation(env, task, base_prompt)
            pids = tok.encode(render(tok, conv, True), add_special_tokens=False)
            eps.append({"task": task, "env": env, "seed": seed, "conv": conv, "prompt_ids": list(pids), "ids": [],
                        "mask": [], "lps": [], "done": env.done})
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, logprobs=0, stop_token_ids=stop_ids)
        for _turn in range(max_turns):
            live = [e for e in eps if not e["done"]]
            if not live:
                break
            outs = llm.generate([TokensPrompt(prompt_token_ids=e["prompt_ids"] + e["ids"]) for e in live],
                                sampling_params=sp, use_tqdm=False)
            for e, o in zip(live, outs):
                c = o.outputs[0]
                gen = list(c.token_ids)
                lps = [float(d[t].logprob) if d and t in d else 0.0 for t, d in zip(gen, c.logprobs or [{}] * len(gen))]
                while gen and gen[-1] in stop_ids:
                    gen.pop(); lps.pop()
                text = tok.decode(gen, skip_special_tokens=True)
                e["ids"] += gen + tail_ids
                e["mask"] += [1] * len(gen) + [0] * len(tail_ids)
                e["lps"] += lps + [0.0] * len(tail_ids)
                before = render(tok, e["conv"] + [{"role": "assistant", "content": text}], False)
                e["conv"].append({"role": "assistant", "content": text})
                calls = parse(text) or []
                if not calls:
                    e["done"] = True
                    continue
                results = []
                for call in calls:
                    name = call["function"]["name"]
                    try:
                        args = json.loads(call["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = None
                    obs = e["env"].call(name, args) if isinstance(args, dict) else {"status": "error", "error": "invalid_arguments"}
                    results.append(TOOL_RESULT_FORMAT.format(name=name, content=json.dumps(obs)))
                e["conv"].append({"role": "user", "content": "\n\n".join(results)})
                if e["env"].done:
                    e["done"] = True
                    continue
                after = render(tok, e["conv"], True)
                if not after.startswith(before):
                    raise RuntimeError("chat template lost the prefix property")
                obs_ids = tok.encode(after[len(before):], add_special_tokens=False)
                if len(e["prompt_ids"]) + len(e["ids"]) + len(obs_ids) + max_tokens > max_context:
                    e["done"] = True
                    continue
                e["ids"] += obs_ids
                e["mask"] += [0] * len(obs_ids)
                e["lps"] += [0.0] * len(obs_ids)
        records = []
        for e in eps:
            r = episode_record_proc(e["task"], e["env"])
            r["ad"] = marginalise(e["task"], e["env"].trace, e["seed"])
            if law != "task":
                r["group_law"] = law
            records.append(r)
        log = os.environ.get("AP_ROLLOUT_LOG")
        if log:
            with open(log, "a") as f:
                for r in records:
                    f.write(json.dumps({"step": step, **r}, default=str) + "\n")
        return {"prompt_ids": [e["prompt_ids"] for e in eps], "completion_ids": [e["ids"] for e in eps],
                "logprobs": [e["lps"] for e in eps], "env_mask": [e["mask"] for e in eps], "ap_episodes": records,
                "tool_call_counts": [len(e["env"].trace) for e in eps]}

    return rollout_func
