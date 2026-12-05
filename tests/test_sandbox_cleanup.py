"""The sandbox must not leave child processes, containers, pipes or temp directories behind."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

import exuctrl.sandbox as sb
from exuctrl import get_task, grade_code, make_sandbox
from exuctrl.grader import run_episodes
from exuctrl.scenario import ControllerError

OK = "def make_controller(p):\n    return lambda o, t: 0.0\n"


@pytest.fixture
def popens(monkeypatch):
    procs = []

    class Recording(subprocess.Popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            procs.append(self)

    monkeypatch.setattr(sb.subprocess, "Popen", Recording)
    return procs


def test_load_error_does_not_leak_the_child(popens):
    r = grade_code(get_task("balance/t0"), "x = 1 / 0\n" + OK, make_sandbox("subprocess"), episodes=1, seed=1)
    assert r.status == "load_error"
    assert popens and all(p.poll() is not None for p in popens), "child still running after load_error"


def test_load_timeout_does_not_leak_the_child(popens):
    with pytest.raises(ControllerError) as e:
        sb.ChildController([sys.executable, "-I", "-B", str(sb.RUNNER)], "while True:\n    pass\n" + OK,
                           load_timeout=1.0)
    assert e.value.kind == "timeout"
    assert popens and popens[0].poll() is not None, "child still running after a load timeout"


def test_close_removes_temp_dir_and_closes_pipes():
    ctrl = make_sandbox("subprocess").open(OK)
    d = ctrl.tmpdir
    ctrl.close()
    assert d and not os.path.exists(d)
    assert ctrl.proc.stdout.closed and ctrl.proc.stdin.closed
    assert not ctrl._thread.is_alive()


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX only")
def test_close_stops_processes_the_child_started(popens):
    # Bypass the AST layer on purpose (as an escape would): the child forks a process that outlives it.
    code = "import os, time\nif os.fork() == 0:\n    while True:\n        time.sleep(1)\n" + OK
    r = run_episodes(get_task("balance/t0"), code, make_sandbox("subprocess"), episodes=1, seed=1)
    assert r.status not in ("load_error", "timeout", "crash"), r.status
    pgid = popens[0].pid
    for _ in range(50):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail("a process started by the child is still running")


def _docker_ready():
    return shutil.which("docker") is not None and subprocess.run(
        ["docker", "image", "inspect", "exuctrl-sandbox"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _docker_ready(), reason="needs docker and the exuctrl-sandbox image")
def test_docker_hung_child_does_not_leave_its_container(monkeypatch):
    names = []

    class Short(sb.ChildController):
        def __init__(self, cmd, code, **kw):
            names.append(cmd[cmd.index("--name") + 1])
            super().__init__(cmd, code, **dict(kw, load_timeout=10.0))

    monkeypatch.setattr(sb, "ChildController", Short)
    with pytest.raises(ControllerError):
        make_sandbox("docker").open("while True:\n    pass\n" + OK)
    out = subprocess.run(["docker", "ps", "-q", "--filter", f"name={names[0]}"], capture_output=True, text=True)
    assert out.stdout.strip() == "", "container still running after its CLI was killed"
