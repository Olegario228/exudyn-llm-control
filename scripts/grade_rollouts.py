#!/usr/bin/env python3
"""Grade pre-generated completions, optionally one shard of them (for Slurm job arrays).

Separating generation (GPU) from grading (CPU) is how this scales: generate thousands of completions
with vLLM on a GPU node, then grade them on CPU nodes in parallel shards.

  # input: JSONL lines with {"task_id": ..., "completion": ...} (extra fields are kept)
  python scripts/grade_rollouts.py completions.jsonl --shard 3 --num-shards 16 --out graded/
  python scripts/grade_rollouts.py --merge graded/ --out runs/merged.jsonl
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exuctrl import ParallelGrader, get_task, make_sandbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", default=None, help="directory of shard files to merge into --out")
    ap.add_argument("--sandbox", default="subprocess")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    ap.add_argument("--episodes", type=int, default=None)
    a = ap.parse_args()

    if a.merge:
        with open(a.out, "w", encoding="utf-8") as out:
            for p in sorted(Path(a.merge).glob("shard_*.jsonl")):
                out.write(p.read_text(encoding="utf-8"))
        print(f"merged -> {a.out}")
        return
    if not a.input:
        ap.error("input is required unless --merge is given")

    rows = [json.loads(x) for x in open(a.input, encoding="utf-8") if x.strip()]
    mine = rows[a.shard::a.num_shards]
    tasks = {tid: get_task(tid) for tid in {r["task_id"] for r in mine}}
    with ParallelGrader(make_sandbox(a.sandbox), workers=a.workers) as g:
        res = g.grade([(tasks[r["task_id"]], r["completion"]) for r in mine], episodes=a.episodes)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"shard_{a.shard:04d}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r, g_ in zip(mine, res):
            t = tasks[r["task_id"]]
            # the row's split wins: eval.py labels unseen generated tasks "train_heldout"
            f.write(json.dumps({"family": t.family, "split": t.split, **r, **g_.to_dict()}) + "\n")
    print(f"shard {a.shard}/{a.num_shards}: {len(mine)} graded -> {path}")


if __name__ == "__main__":
    main()
