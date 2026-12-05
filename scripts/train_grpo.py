#!/usr/bin/env python3
"""GRPO fine-tuning of an open model against the Exudyn control environment (TRL + LoRA).

One GH200 (96 GB) handles 7B with LoRA; a 16 GB T4 handles 0.5B-1.5B.

  python scripts/train_grpo.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --max-steps 200

What happens per optimizer step:
  prompts_per_step procedurally generated TRAIN tasks are drawn; for each, num_generations controllers are
  sampled; every controller is run in Exudyn for --train-episodes randomised episodes in a sandboxed child
  process (reward = mean episode score); GRPO normalises rewards within each group and updates LoRA weights.
  Grading runs in a persistent pool of worker processes, so CPU cores (72 per GH200 on Roihu) are used.

Outputs (in --output-dir):
  checkpoint-*/            LoRA checkpoints
  final/                   final LoRA adapter (use with scripts/eval.py --backend hf --adapter ...)
  train_rollouts.jsonl     every graded completion (for reward-hacking audits)
  trainer_state.json       TRL logs (reward curve etc.; plot with scripts/plot_training.py)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import secrets
import sys
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exuctrl import ParallelGrader, build_messages, get_task, load_tasks, make_sandbox  # noqa: E402


def completion_text(c) -> str:
    """TRL passes str for plain prompts and [{'role': 'assistant', 'content': ...}] for chat prompts."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        return c[-1].get("content", "") or ""
    return str(c)


# Answers whose code did not run properly (as opposed to running and letting the pendulum fall)
CODE_ERROR_STATUSES = ("load_error", "init_error", "runtime_error", "invalid_action", "timeout", "crash")


def train_episode_score(task, ep: dict, mode: str) -> float:
    """Episode score used as the TRAINING reward. Evaluation always uses the benchmark score (ep["score"]).

    mode "eval": the benchmark score unchanged.
    mode "cart": for surviving balance/track episodes, a score that rewards holding the cart at its target:
      the benchmark's cart term s_x = max(0, 1 - rms_x / x_tol) is 0 for any drift beyond x_tol, so a controller
      drifting 0.15 m scores the same as one drifting 0.5 m and GRPO gets no signal to improve the cart loop step
      by step. Here the cart term is smooth, exp(-rms_x / (2 x_tol)), and weighted more:
          0.3 + 0.7 * (0.5 * cart + 0.3 * s_angle + 0.2 * s_du)      (failed episodes keep 0.3 x survived fraction)
      Angle-only balancing that lets the cart drift 0.5 m then scores ~0.5 instead of ~0.75.
    """
    if mode == "eval" or not ep.get("survived") or "rms_x" not in ep:
        return float(ep["score"])
    cart = math.exp(-float(ep["rms_x"]) / (2.0 * task.scenario.x_tol))
    q = 0.5 * cart + 0.3 * float(ep.get("s_angle", 0.0)) + 0.2 * float(ep.get("s_du", 0.0))
    return 0.3 + 0.7 * q


class ExudynControlReward:
    """Callable reward function for TRL. Grades in a persistent process pool and logs every rollout."""

    def __init__(self, grader: ParallelGrader, episodes: int, n_generated: int, log_path: Path,
                 train_reward: str = "eval"):
        self.grader = grader
        self.episodes = episodes
        self.n_generated = n_generated
        self.log_path = log_path
        self.train_reward = train_reward
        self.lock = threading.Lock()
        self.tasks = {}  # task id -> Task, resolved once
        self.__name__ = "exudyn_control"  # TRL uses this name in its logs

    def __call__(self, prompts, completions, task_id, **kwargs):
        for t in set(task_id) - set(self.tasks):
            self.tasks[t] = get_task(t, n_generated=self.n_generated)
        tasks = [self.tasks[t] for t in task_id]
        texts = [completion_text(c) for c in completions]
        # Common random numbers: all completions of a task in this call (a GRPO group) are graded on the same
        # episodes, so the within-group advantage reflects the controllers, not the episode draw. New seeds per call.
        seeds = {t: secrets.randbelow(2**31) for t in set(task_id)}
        results = self.grader.grade_each([(t, text, {"episodes": self.episodes, "seed": seeds[t.id]})
                                          for t, text in zip(tasks, texts)])
        rewards = []
        for t, r in zip(tasks, results):
            if self.train_reward == "eval" or not r.episodes:
                rewards.append(float(r.reward))
            else:
                rewards.append(sum(train_episode_score(t, e, self.train_reward) for e in r.episodes) / len(r.episodes))

        status = Counter(r.status for r in results)
        log_metric = kwargs.get("log_metric")  # available in recent TRL versions
        if log_metric is not None:
            n = len(results)
            for s in ("pass", "partial", "fail", "init_error", "runtime_error", "load_error", "invalid_action",
                      "violation", "no_code", "timeout", "crash"):
                log_metric(f"env/{s}_rate", status.get(s, 0) / n)
            log_metric("env/code_error_rate", sum(status.get(s, 0) for s in CODE_ERROR_STATUSES) / n)
            eps = [e for r in results for e in r.episodes]
            if eps:
                log_metric("env/episode_survival", sum(e["survived"] for e in eps) / len(eps))
            # the benchmark reward, comparable across runs whatever --train-reward is
            log_metric("env/eval_reward", sum(r.reward for r in results) / n)
            rms = sorted(e["rms_x"] for e in eps if e.get("survived") and "rms_x" in e)
            if rms:
                log_metric("env/cart_rms_median", rms[len(rms) // 2])   # m, in surviving episodes

        state = kwargs.get("trainer_state")
        step = getattr(state, "global_step", None)
        sample = Counter()  # index of the completion within its group
        with self.lock, self.log_path.open("a", encoding="utf-8") as f:
            for t, text, r, tr in zip(tasks, texts, results, rewards):
                f.write(json.dumps({"step": step, "task_id": t.id, "family": t.family, "split": t.split,
                                    "sample": sample[t.id], "seed": seeds[t.id], "completion": text, **r.to_dict(),
                                    "train_reward": tr}) + "\n")
                sample[t.id] += 1
        return rewards


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--output-dir", default="outputs/grpo")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--num-generations", type=int, default=8, help="group size G")
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="completions per forward/backward pass (default: num_generations). Smaller saves GPU "
                         "memory (the logits over the whole vocabulary are the big item); the optimizer step still "
                         "sees num_generations x prompts_per_step completions")
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--n-generated", type=int, default=200, help="generated train tasks per family")
    ap.add_argument("--train-episodes", type=int, default=4, help="episodes per grade during training")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient (0 = no reference model)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--families", default=None, help="restrict training to these families (comma list)")
    ap.add_argument("--sandbox", default="subprocess", choices=["subprocess", "docker", "prefix", "auto"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--train-reward", choices=["eval", "cart"], default="eval",
                    help="training reward: 'eval' = the benchmark score; 'cart' = smooth, heavier cart-position term "
                         "(see train_episode_score). Evaluation is not affected.")
    ap.add_argument("--init-adapter", default=None,
                    help="continue training from this LoRA adapter (e.g. outputs/grpo-14b/final) with a fresh "
                         "optimizer; the KL reference (--beta) stays the base model")
    ap.add_argument("--kl-ref", choices=["base", "start"], default="base",
                    help="with --init-adapter and --beta > 0: KL towards the base model ('base') or towards the starting "
                         "adapter ('start', TRL's default). 'base' counteracts collapse onto the starting policy.")
    ap.add_argument("--use-vllm", action="store_true", help="vLLM colocate generation (Linux only)")
    ap.add_argument("--vllm-gpu-memory", type=float, default=0.35,
                    help="share of GPU memory for colocated vLLM (weights + KV cache); raise for 14B+ models")
    ap.add_argument("--no-thinking", action="store_true", help="enable_thinking=False in chat template (Qwen3)")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--save-total-limit", type=int, default=3,
                    help="checkpoints to keep (raise it to evaluate intermediate checkpoints afterwards)")
    ap.add_argument("--report-to", default="none", help="none | wandb | tensorboard")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ---- data: only the TRAIN split; test / test_ood stay unseen for the before/after eval
    fams = args.families.split(",") if args.families else None
    train_tasks = load_tasks(split="train", families=fams, n_generated=args.n_generated)
    if not train_tasks:
        sys.exit(f"no train tasks for --families {args.families} (holdout families have no train split)")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    random.seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = [{"prompt": build_messages(t), "task_id": t.id} for t in train_tasks]
    # repeat so the sampler never runs dry within max_steps
    reps = max(1, (args.max_steps * args.prompts_per_step) // len(rows) + 1)
    ds = Dataset.from_list(rows * reps).shuffle(seed=args.seed)
    print(f"[train] {len(train_tasks)} train task instances, dataset rows {len(ds)}")

    # ---- model
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)

    if args.init_adapter:
        # continue from an earlier run's adapter; GRPOTrainer gets the PeftModel itself, so no peft_config
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        model.print_trainable_parameters()
        peft_config = None
        print(f"[train] continuing from adapter {args.init_adapter}", flush=True)
    else:
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    per_step = args.num_generations * args.prompts_per_step          # completions per optimizer step
    micro = args.micro_batch or args.num_generations
    if per_step % micro:
        sys.exit(f"--micro-batch {micro} must divide num_generations x prompts_per_step = {per_step}")
    accum = per_step // micro
    print(f"[train] {per_step} completions per step = {accum} passes of {micro}", flush=True)

    cfg_kwargs = dict(
        output_dir=str(out),
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        per_device_train_batch_size=micro,                  # completions per forward/backward pass
        gradient_accumulation_steps=accum,                  # -> prompts_per_step groups per optimizer step
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        gradient_checkpointing=True,
        # non-reentrant checkpointing also works for a pre-wrapped PeftModel (--init-adapter) with frozen embeddings
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16,
        fp16=cuda and not bf16,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        log_completions=True,
        num_completions_to_print=1,
        mask_truncated_completions=True,
        seed=args.seed,
        use_vllm=args.use_vllm,
    )
    if args.use_vllm:
        cfg_kwargs.update(vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_gpu_memory)
    if args.no_thinking:
        cfg_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    config = GRPOConfig(**cfg_kwargs)

    grader = ParallelGrader(make_sandbox(args.sandbox), workers=args.workers)
    reward_fn = ExudynControlReward(grader, args.train_episodes, args.n_generated, out / "train_rollouts.jsonl",
                                    train_reward=args.train_reward)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=config,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    if args.init_adapter and args.beta > 0:
        # TRL makes the KL reference a frozen copy ("ref") of the starting adapter. With --kl-ref base we zero its
        # LoRA B matrices: the LoRA update is B @ A, so the "ref" adapter then equals the base model.
        peft_model = trainer.accelerator.unwrap_model(trainer.model)
        ref_b = [p for n, p in peft_model.named_parameters() if ".ref." in n and "lora_B" in n]
        start_b = [p for n, p in peft_model.named_parameters() if ".default." in n and "lora_B" in n]
        if args.kl_ref == "base" and ref_b:
            with torch.no_grad():
                for p in ref_b:
                    p.zero_()
        print(f"[train] KL reference: {args.kl_ref if ref_b else 'base (no ref adapter)'} | "
              f"|B| ref {sum(float(p.abs().sum()) for p in ref_b):.3g}, "
              f"|B| trained adapter {sum(float(p.abs().sum()) for p in start_b):.3g}", flush=True)
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    try:
        trainer.train()
    finally:
        grader.close()
    trainer.save_state()  # trainer_state.json (log history) in output_dir
    trainer.save_model(str(out / "final"))
    tok.save_pretrained(str(out / "final"))
    print(f"[train] done. adapter -> {out / 'final'}")


if __name__ == "__main__":
    main()
