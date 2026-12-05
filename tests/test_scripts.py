"""Command-line scripts: grade_rollouts.py, report.py, dump_prompts.py, eval.py."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def run(script, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True,
                          timeout=300)


def test_grade_rollouts_keeps_the_rows_split(tmp_path):
    rows = [{"task_id": "balance/g250", "split": "train_heldout", "completion": "no code"},
            {"task_id": "balance/t0", "completion": "no code"}]
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = run("grade_rollouts.py", tmp_path / "in.jsonl", "--out", tmp_path / "graded", "--workers", 1)
    assert out.returncode == 0, out.stderr
    lines = (tmp_path / "graded" / "shard_0000.jsonl").read_text(encoding="utf-8").splitlines()
    graded = [json.loads(x) for x in lines]
    assert [(r["split"], r["status"]) for r in graded] == [("train_heldout", "no_code"), ("test", "no_code")]


def test_grade_rollouts_without_input_is_a_usage_error(tmp_path):
    out = run("grade_rollouts.py", "--out", tmp_path / "graded")
    assert out.returncode == 2 and "input is required" in out.stderr, out.stderr


def test_dump_prompts_split_all(tmp_path):
    out = run("dump_prompts.py", "--split", "all", "--n-generated", 1, "--out", tmp_path / "p.jsonl")
    assert out.returncode == 0, out.stderr
    splits = {json.loads(x)["split"] for x in (tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()}
    assert splits == {"train", "test", "test_ood"}


def test_report_closes_code_fences_on_their_own_line():
    spec = importlib.util.spec_from_file_location("report", SCRIPTS / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    long_code = "def make_controller(p):\n" + "    x = 1\n" * 300   # cut at 1500 characters mid-line
    turns = [{"turn": 1, "completion": "no code here", "status": "no_code", "reward": 0.0, "code_from_turn": 1,
              "survived_frac": 0.0, "feedback": "fb"},
             {"turn": 2, "completion": f"```python\n{long_code}```", "status": "pass", "reward": 0.9,
              "code_from_turn": 2, "survived_frac": 1.0, "code_changed": True}]
    md = "\n".join(report.multiturn_section("run", [{"task_id": "balance/t0", "turns": turns}]))
    fences = [line for line in md.splitlines() if "```" in line]
    assert fences and all(line in ("```", "```python", "```text") for line in fences), fences


def test_eval_hf_greedy_with_several_samples(tmp_path):
    for m in ("torch", "transformers", "tokenizers"):
        pytest.importorskip(m)
    assert run("make_tiny_model.py", tmp_path / "tiny").returncode == 0
    out = run("eval.py", "--backend", "hf", "--model", tmp_path / "tiny", "--temperature", 0, "--samples", 3,
              "--hf-batch", 2, "--split", "test", "--families", "balance", "--max-tokens", 4, "--workers", 1,
              "--out-dir", tmp_path, "--name", "greedy")
    assert out.returncode == 0, out.stderr[-2000:]
    rows = [json.loads(x) for x in (tmp_path / "greedy.jsonl").read_text(encoding="utf-8").splitlines()]
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r["completion"])
    assert by_task and all(len(cs) == 3 and len(set(cs)) == 1 for cs in by_task.values())
