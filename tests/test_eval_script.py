"""scripts/eval.py: reproducible grades, duplicate task ids, failed generation requests."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from exuctrl.multiturn import conversation_seed

EVAL = Path(__file__).resolve().parent.parent / "scripts" / "eval.py"
COMMON = ["--split", "test", "--families", "balance", "--samples", "2", "--episodes", "1", "--workers", "4"]


def run_eval(monkeypatch, tmp_path, name, *args):
    spec = importlib.util.spec_from_file_location("eval_script", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # fresh module per run (GEN_FAILURES is per process)
    monkeypatch.setattr(sys, "argv", ["eval.py", *args, "--out-dir", str(tmp_path), "--name", name])
    mod.main()
    rows = [json.loads(x) for x in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((tmp_path / f"{name}.summary.json").read_text(encoding="utf-8"))


def test_seed_reproduces_single_turn_grades_and_matches_multiturn_turn1(monkeypatch, tmp_path):
    # two separate runs with the same --seed: the single-turn grades equal the multi-turn turn-1 grades
    a, _ = run_eval(monkeypatch, tmp_path, "a", "--backend", "ref", "--seed", "19", *COMMON)
    m, _ = run_eval(monkeypatch, tmp_path, "m", "--backend", "ref", "--seed", "19", "--turns", "2", *COMMON)
    assert [r["seed"] for r in a] == [conversation_seed(19, r["task_id"], r["sample"]) for r in a]
    turn1 = {(r["task_id"], r["sample"]): r["turns"][0]["reward"] for r in m}
    assert [r["reward"] for r in a] == [turn1[r["task_id"], r["sample"]] for r in a]


def test_overlapping_heldout_ids_are_rejected(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="heldout"):
        run_eval(monkeypatch, tmp_path, "d", "--backend", "ref", "--split", "train", "--families", "balance",
                 "--n-generated", "3", "--heldout-generated", "2", "--heldout-offset", "1")


@pytest.fixture
def failing_openai(monkeypatch):
    def create(**kw):
        raise ConnectionError("server down")

    class OpenAI:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    monkeypatch.setattr("time.sleep", lambda s: None)


def test_failed_generation_requests_are_counted_and_marked(monkeypatch, tmp_path, failing_openai, capsys):
    rows, summary = run_eval(monkeypatch, tmp_path, "f", "--backend", "openai", "--model", "x", *COMMON)
    assert summary["meta"]["generation_failures"] == len(rows) == 6
    assert all(r["generation_failed"] and r["status"] == "no_code" for r in rows)
    assert "WARNING: 6 generation request(s) failed" in capsys.readouterr().err

    rows, summary = run_eval(monkeypatch, tmp_path, "g", "--backend", "openai", "--model", "x", "--turns", "2", *COMMON)
    assert summary["meta"]["generation_failures"] == 2 * len(rows) == 12
    assert all(r["generation_failed_turns"] == [1, 2] for r in rows)
