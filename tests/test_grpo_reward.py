"""scripts/train_grpo.py reward function (no torch / TRL needed)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from exuctrl import ParallelGrader, get_task, make_sandbox

spec = importlib.util.spec_from_file_location("train_grpo", Path(__file__).resolve().parent.parent / "scripts" /
                                              "train_grpo.py")
train_grpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_grpo)

A, B = "balance/g0", "track/g0"


def reward_fn(tmp_path, grader):
    return train_grpo.ExudynControlReward(grader, episodes=1, n_generated=10, log_path=tmp_path / "log.jsonl")


def test_group_shares_episodes_and_logs_its_index(tmp_path, monkeypatch):
    ref = f"```python\n{get_task(A).ref_source}```"
    calls = []
    monkeypatch.setattr(train_grpo, "get_task", lambda t, **kw: calls.append(t) or get_task(t, **kw))
    with ParallelGrader(make_sandbox("subprocess"), workers=1) as g:
        fn = reward_fn(tmp_path, g)
        r1 = fn(None, [ref, ref, "no code", "no code"], [A, A, B, B])
        r2 = fn(None, [ref, ref], [A, A])
    assert r1[0] == r1[1] > 0 and r2[0] == r2[1] > 0   # identical controllers, same episodes -> same reward
    assert sorted(calls) == [A, B]                       # tasks resolved once, not per completion and call
    log = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["task_id"], r["sample"]) for r in log] == [(A, 0), (A, 1), (B, 0), (B, 1), (A, 0), (A, 1)]
    assert log[0]["seed"] == log[1]["seed"] != log[4]["seed"] and log[2]["seed"] == log[3]["seed"]


def test_families_without_train_tasks_exit_with_a_message(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", "--families", "swing_up"])
    with pytest.raises(SystemExit, match="no train tasks"):
        train_grpo.main()
