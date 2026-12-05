#!/usr/bin/env python3
"""Benchmark a model: sample controllers, grade them in Exudyn, write rollouts + summary.

Backends
  openai  any OpenAI-compatible endpoint: vLLM (e.g. on a Roihu GPU node), OpenRouter, Ollama, llama.cpp
  hf      local transformers model (+ optional LoRA adapter)
  ref     reference solutions (no model; smoke-tests the pipeline)

  python scripts/eval.py --backend ref
  python scripts/eval.py --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
  python scripts/eval.py --backend hf --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/grpo/final
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exuctrl import ParallelGrader, build_messages, load_tasks, make_sandbox  # noqa: E402
from exuctrl.metrics import format_summary, summarize  # noqa: E402
from exuctrl.multiturn import (conversation_rows, conversation_seed, format_turns, run_multiturn,  # noqa: E402
                               summarize_turns)
from exuctrl.prompts import PROMPT_VERSION  # noqa: E402

# requests that still failed after all retries (graded as no_code): (task_id, sample) or (conversation, turn)
GEN_FAILURES: list[tuple] = []


def sampler_ref(tasks, n, args):
    return {t.id: [f"```python\n{t.ref_source}```"] * n for t in tasks}


def sampler_openai(tasks, n, args):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "none"),
                    timeout=args.request_timeout, max_retries=3)

    def one(job):
        t, i = job
        for attempt in range(3):
            try:
                extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else None
                r = client.chat.completions.create(model=args.model, messages=build_messages(t),
                                                   temperature=args.temperature, top_p=args.top_p,
                                                   max_tokens=args.max_tokens, seed=args.seed + i, extra_body=extra)
                return t.id, r.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print(f"[warn] {t.id}#{i}: {e}", file=sys.stderr)
                    GEN_FAILURES.append((t.id, i))
                    return t.id, ""
                time.sleep(3 * 2 ** attempt)

    out = {t.id: [] for t in tasks}
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for tid, text in ex.map(one, [(t, i) for t in tasks for i in range(n)]):
            out[tid].append(text)
    return out


def sampler_hf(tasks, n, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto" if cuda else None)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    torch.manual_seed(args.seed)
    out = {}
    for idx, t in enumerate(tasks):
        prompt = tok.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True,
                                         **({"enable_thinking": False} if args.no_thinking else {}))
        enc = tok([prompt], return_tensors="pt").to(model.device)
        texts = []
        for start in range(0, n, args.hf_batch):
            m = min(args.hf_batch, n - start)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=args.temperature > 0, temperature=max(args.temperature, 1e-5),
                                     top_p=args.top_p, max_new_tokens=args.max_tokens, num_return_sequences=m,
                                     pad_token_id=tok.pad_token_id)
            texts += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out[t.id] = texts
        print(f"  generated {idx + 1}/{len(tasks)} {t.id}", file=sys.stderr)
    return out


SAMPLERS = {"ref": sampler_ref, "openai": sampler_openai, "hf": sampler_hf}


# ----------------------------------------------------------------------------- multi-turn (--turns > 1)
# chat(list of message lists, turn index) -> completions in the same order

def chat_openai(args):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "none"),
                    timeout=args.request_timeout, max_retries=3)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else None

    def chat(message_lists, turn):
        def one(job):
            i, msgs = job
            for attempt in range(3):
                try:
                    r = client.chat.completions.create(model=args.model, messages=msgs, temperature=args.temperature,
                                                       top_p=args.top_p, max_tokens=args.max_tokens,
                                                       seed=args.seed + i + 100_003 * turn, extra_body=extra)
                    return r.choices[0].message.content or ""
                except Exception as e:  # noqa: BLE001  (e.g. context too long: the turn counts as "no code")
                    if attempt == 2:
                        print(f"[warn] conversation {i} turn {turn + 1}: {e}", file=sys.stderr)
                        GEN_FAILURES.append((i, turn))
                        return ""
                    time.sleep(3 * 2 ** attempt)
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            return list(ex.map(one, enumerate(message_lists)))
    return chat


def chat_ref(tasks, samples):
    """Reference solutions at every turn (pipeline smoke test for --turns)."""
    refs = [f"```python\n{t.ref_source}```" for t in tasks for _ in range(samples)]
    return lambda message_lists, turn: refs[:len(message_lists)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=SAMPLERS, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--split", default="test,test_ood", help="comma list of train,test,test_ood or 'all'")
    ap.add_argument("--n-generated", type=int, default=20, help="generated instances per family for split=train")
    ap.add_argument("--families", default=None)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=None, help="override episodes per grade")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--request-timeout", type=float, default=300)
    ap.add_argument("--hf-batch", type=int, default=4)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--sandbox", default="subprocess", choices=["subprocess", "docker", "prefix", "auto"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="parallel grader processes")
    ap.add_argument("--heldout-generated", type=int, default=0,
                    help="also evaluate N generated instances per family that GRPO training never sees "
                         "(indices from --heldout-offset on), reported as split 'train_heldout'")
    ap.add_argument("--heldout-offset", type=int, default=200,
                    help="first unseen generated index = train_grpo.py --n-generated (default 200)")
    ap.add_argument("--turns", type=int, default=1,
                    help="multi-turn: after each answer the model gets simulation feedback on a test episode and may "
                         "revise its controller, up to TURNS answers (1 = the single-turn benchmark). Backends: openai, ref")
    ap.add_argument("--feedback-episodes", type=int, default=1, help="test episodes per feedback (multi-turn)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args()
    if args.turns > 1 and args.backend == "hf":
        sys.exit("--turns > 1 needs --backend openai (e.g. a vLLM server) or ref")

    split = None if args.split == "all" else args.split.split(",")
    fams = args.families.split(",") if args.families else None
    tasks = load_tasks(split=split, families=fams, n_generated=args.n_generated)
    if args.heldout_generated:
        # same generator and distribution as training, but instances training never saw:
        # separates "learned the task" from "memorised the training instances"
        gen = load_tasks(split="train", families=fams, n_generated=args.heldout_offset + args.heldout_generated)
        tasks += [replace(t, split="train_heldout") for t in gen if int(t.id.rsplit("/g", 1)[1]) >= args.heldout_offset]
    if not tasks:
        sys.exit("no tasks selected")
    if len({t.id for t in tasks}) < len(tasks):
        sys.exit(f"--heldout-generated: --n-generated {args.n_generated} > --heldout-offset {args.heldout_offset} "
                 "puts the same generated tasks in train and train_heldout")
    name = args.name or f"{args.backend}-{(args.model or 'ref').replace('/', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eval] {len(tasks)} tasks x {args.samples} samples, sandbox={args.sandbox}, workers={args.workers}",
          file=sys.stderr)

    t0 = time.time()
    if args.turns > 1:
        rows, t_gen = run_multiturn_eval(tasks, args, name)
    else:
        completions = SAMPLERS[args.backend](tasks, args.samples, args)
        t_gen = time.time() - t0
        by_id = {t.id: t for t in tasks}
        # same scoring seed as turn 1 of the multi-turn mode, so --seed reproduces the grades
        jobs = [(by_id[tid], i, c, conversation_seed(args.seed, tid, i)) for tid, cs in completions.items()
                for i, c in enumerate(cs)]
        with ParallelGrader(make_sandbox(args.sandbox), workers=args.workers) as g:
            results = g.grade_each([(task, c, {"episodes": args.episodes, "seed": s}) for task, _, c, s in jobs])

        rows, failed = [], set(GEN_FAILURES)
        for (task, i, comp, s), res in zip(jobs, results):
            rows.append({"run": name, "model": args.model, "adapter": args.adapter, "task_id": task.id,
                         "family": task.family, "split": task.split, "difficulty": task.difficulty, "sample": i,
                         "seed": s, "completion": comp, **res.to_dict(),
                         **({"generation_failed": True} if (task.id, i) in failed else {})})
    path = out_dir / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = summarize(rows)
    summary["meta"] = {"name": name, "prompt_version": PROMPT_VERSION, "backend": args.backend, "model": args.model,
                       "adapter": args.adapter, "samples": args.samples, "temperature": args.temperature,
                       "split": args.split, "sandbox": args.sandbox, "turns": args.turns,
                       "seed": args.seed, "generation_failures": len(GEN_FAILURES),
                       "gen_seconds": round(t_gen, 1), "grade_seconds": round(time.time() - t0 - t_gen, 1)}
    if args.turns > 1:
        summary["multiturn"] = summarize_turns(rows)
        summary["meta"]["feedback_episodes"] = args.feedback_episodes
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(format_summary(summary))
    if args.turns > 1:
        print("\n" + format_turns(summary["multiturn"]))
    print(f"\n[eval] rollouts -> {path}", file=sys.stderr)
    if GEN_FAILURES:
        print(f"[eval] WARNING: {len(GEN_FAILURES)} generation request(s) failed after 3 attempts; their answers are "
              "empty and count as no_code above (generation_failed* fields in the rollouts)", file=sys.stderr)


def run_multiturn_eval(tasks, args, name):
    """Generate, feed back and grade --turns turns; rows in the single-turn format plus a 'turns' list."""
    chat = chat_ref(tasks, args.samples) if args.backend == "ref" else chat_openai(args)
    t_gen = 0.0

    def timed_chat(message_lists, turn):
        nonlocal t_gen
        t = time.time()
        out = chat(message_lists, turn)
        t_gen += time.time() - t
        return out

    with ParallelGrader(make_sandbox(args.sandbox), workers=args.workers) as g:
        convs = run_multiturn(tasks, args.samples, timed_chat, g, turns=args.turns,
                              feedback_episodes=args.feedback_episodes, episodes=args.episodes, seed=args.seed,
                              log=lambda s: print(f"[eval] {s}", file=sys.stderr, flush=True))
    rows = conversation_rows(convs, {"run": name, "model": args.model, "adapter": args.adapter})
    for i, turn in GEN_FAILURES:  # conversation index = row index
        rows[i].setdefault("generation_failed_turns", []).append(turn + 1)
    return rows, t_gen


if __name__ == "__main__":
    main()
