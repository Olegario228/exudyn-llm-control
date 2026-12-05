"""Hosts a submission in its own process. Talks to the grader over stdin/stdout, one JSON per line.

  -> {"cmd": "load", "code": "..."}             <- {"ok": true} | {"error": "load_error", "detail": ...}
  -> {"cmd": "start", "params": {...}}          <- {"ok": true} | {"error": "init_error", ...}
  -> {"cmd": "act", "obs": [...], "t": 0.02}    <- {"u": 1.23, "cpu": s} | {"error": "runtime_error" | ...}

"cpu" is the CPU time the submission used for the call. The grader enforces time limits on CPU time,
not wall-clock time, so a correct controller is not penalised when the machine is busy.

The submission never sees the simulator, the true (randomised) physics, the seeds or the scores:
only nominal parameters and noisy observations. Anything it prints goes to /dev/null, so it cannot
corrupt the protocol by printing. This file must not import anything from the grader package.
"""
import json
import math
import os
import signal
import sys
import time
import traceback


START_CPU = 2.0   # must match the budgets in sandbox.py
ACT_CPU = 0.05

# Bound before any submission code runs, so replacing time.process_time or signal.setitimer on the
# modules afterwards does not change what the child measures or reports.
_process_time = time.process_time
_setitimer = getattr(signal, "setitimer", None)  # POSIX only
_signal = signal.signal
_SIGPROF = getattr(signal, "SIGPROF", None)
_ITIMER_PROF = getattr(signal, "ITIMER_PROF", None)


class _Budget(BaseException):
    pass


def _cpu_limit(seconds):
    """Interrupt the submission once it has used `seconds` of CPU time (POSIX; no-op elsewhere)."""
    if _setitimer is None:
        return
    def handler(signum, frame):
        raise _Budget()
    _signal(_SIGPROF, handler)
    _setitimer(_ITIMER_PROF, seconds)


def _cpu_clear():
    if _setitimer is not None:
        _setitimer(_ITIMER_PROF, 0)


def main() -> None:
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    devnull = open(os.devnull, "w")
    os.dup2(devnull.fileno(), 1)
    sys.stdout = devnull

    def send(obj):
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    def err(kind, exc):
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        send({"error": kind, "detail": tb[:500]})

    import numpy as np  # preloaded so the first control call is not slowed by the import

    ns = None
    ctrl = None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            break
        cmd = msg.get("cmd")
        if cmd == "load":
            ns = {"__name__": "solution"}
            try:
                exec(compile(msg["code"], "solution.py", "exec"), ns)
                if not callable(ns.get("make_controller")):
                    raise NameError("make_controller(p) is not defined")
                send({"ok": True})
            except BaseException as e:  # noqa: BLE001
                err("load_error", e)
        elif cmd == "start":
            try:
                c0 = _process_time()
                _cpu_limit(START_CPU * 1.5)
                try:
                    ctrl = ns["make_controller"](dict(msg["params"]))
                finally:
                    _cpu_clear()
                if not callable(ctrl):
                    raise TypeError("make_controller must return a callable control(obs, t)")
                send({"ok": True, "cpu": _process_time() - c0})
            except _Budget:
                send({"error": "timeout", "detail": f"make_controller exceeded {START_CPU}s CPU"})
            except BaseException as e:  # noqa: BLE001
                err("init_error", e)
        elif cmd == "act":
            try:
                c0 = _process_time()
                _cpu_limit(ACT_CPU * 4)
                try:
                    u = ctrl(np.asarray(msg["obs"], dtype=float), float(msg["t"]))
                finally:
                    _cpu_clear()
                cpu = _process_time() - c0
            except _Budget:
                send({"error": "timeout", "detail": f"control() exceeded {ACT_CPU * 1000:.0f} ms CPU"})
                continue
            except BaseException as e:  # noqa: BLE001
                err("runtime_error", e)
                continue
            try:
                u = float(np.asarray(u, dtype=float).reshape(-1)[0]) if np.size(u) == 1 else None
            except BaseException:  # noqa: BLE001
                u = None
            if u is None or not math.isfinite(u):
                send({"error": "invalid_action", "detail": "control() must return one finite number"})
            else:
                send({"u": u, "cpu": cpu})
        elif cmd == "exit":
            break


if __name__ == "__main__":
    main()
