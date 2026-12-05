#!/usr/bin/env python3
"""Write prompts (chat messages) for a split to JSONL, e.g. to generate with any external tool.

  python scripts/dump_prompts.py --split test,test_ood --out prompts.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exuctrl import build_messages, load_tasks  # noqa: E402
from exuctrl.prompts import PROMPT_VERSION  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test,test_ood", help="comma list of train,test,test_ood or 'all'")
ap.add_argument("--n-generated", type=int, default=20)
ap.add_argument("--out", required=True)
a = ap.parse_args()
with open(a.out, "w", encoding="utf-8") as f:
    for t in load_tasks(split=None if a.split == "all" else a.split.split(","), n_generated=a.n_generated):
        f.write(json.dumps({"task_id": t.id, "split": t.split, "prompt_version": PROMPT_VERSION,
                            "messages": build_messages(t)}) + "\n")
print(f"prompts -> {a.out}")
