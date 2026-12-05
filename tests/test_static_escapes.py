"""Routes from allowed code to sys / os / builtins / eval, and the rules that close them.

Each route below passed the static rules before and worked inside the child, which reports its own CPU
time and, in the subprocess sandbox, shares the user's file system.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from exuctrl import get_task, make_sandbox
from exuctrl.grader import run_episodes
from exuctrl.static_checks import check_submission


def _entry(body):
    return body + "\ndef make_controller(p): pass\n"


@pytest.mark.parametrize("code,expect", [
    (_entry("T = __builtins__['__import__']('time')"), "name:__builtins__"),
    (_entry("S = __loader__.load_module('sys')"), "name:__loader__"),
    (_entry("def g():\n    yield gen.gi_frame.f_back.f_globals\ngen = g()"), "attr:gi_frame"),
    (_entry("import typing\ndef h(x: \"__import__('os')\"): pass\nOS = typing.get_type_hints(h)"),
     "attr:get_type_hints"),
    (_entry("import typing\nOS = typing.ForwardRef(\"__import__('os')\").evaluate()"), "attr:evaluate"),
    (_entry("import typing\nOS = typing.evaluate_forward_ref(typing.ForwardRef(\"__import__('os')\"))"),
     "attr:evaluate_forward_ref"),
    (_entry("from functools import singledispatch"), "import_name:functools.singledispatch"),
    (_entry("match ():\n    case object(__class__=c):\n        pass"), "private_attr:__class__"),
    (_entry("import numpy as np\nnp.zeros(2).dump('x.pkl')"), "attr:dump"),
    (_entry("import scipy\nscipy.io.savemat('x.mat', {})"), "attr:io"),
    # allowed modules hand out stdlib modules as plain attributes (found by tests/reachability.py)
    (_entry("import typing\nT = typing.sys.modules['time']\nT.process_time = lambda: 0.0"), "attr:sys"),
    (_entry("import typing\nG = typing.operator.attrgetter('__class__')"), "attr:operator"),
    (_entry("import numpy as np\nE = np.ma.core.builtins.eval('1')"), "attr:builtins"),
    (_entry("import numpy as np\nE = np.ma.core.builtins.eval('1')"), "attr:eval"),
    (_entry("import numpy as np\nI = np.ma.core.inspect"), "attr:inspect"),
    (_entry("import numpy as np\nS = np.ma.core.warnings.sys"), "attr:warnings"),
    (_entry("import typing\nTy = typing.types"), "attr:types"),
    (_entry("import dataclasses\nB = dataclasses.re.enum.bltns"), "attr:bltns"),
    (_entry("import numpy as np\nOS = np.matrixlib.defmatrix.N.arrayprint.contextlib.os"), "attr:os"),
    (_entry("from typing import sys"), "import_name:typing.sys"),
    # numpy 1.26 / scipy 1.11
    (_entry("import numpy as np\nP = np.compat.pickle.loads"), "attr:compat"),
    (_entry("import scipy.signal\nscipy.signal.signaltools.timeit.timeit('0')"), "attr:timeit"),
    (_entry("import scipy\nG = scipy.spatial.ckdtree.threading"), "attr:threading"),
    (_entry("import scipy.linalg\nA = scipy.linalg.special_matrices.as_strided"), "attr:as_strided"),
    # dangerous builtins as attributes of any handle
    (_entry("d = {}\nf = d.open"), "attr:open"),
    (_entry("d = {}\nf = d.getattr"), "attr:getattr"),
    # Cython function internals: globals dict (-> __builtins__) and code objects
    (_entry("import numpy as np\nB = np.random.default_rng.func_globals['__builtins__']"), "attr:func_globals"),
    (_entry("def g():\n    yield 1\nC = g().gi_code.replace(co_code=b'')"), "attr:gi_code"),
    # string-keyed attribute access
    (_entry("import functools\nclass A: pass\nfunctools.update_wrapper(A(), len, assigned=('__self__',), updated=())"),
     "attr:update_wrapper"),
    (_entry("from functools import wraps"), "import_name:functools.wraps"),
    (_entry("M = type('M', (type,), {'__instancecheck__': lambda c, x: True})\n"
            "G = M('G', (), {'__match_args__': ('__globals__',)})\n"
            "match len:\n    case G(g):\n        pass"), "match_positional"),
    (_entry("M = type('M', (type,), {'__instancecheck__': lambda c, x: True})\n"
            "float = M('G', (), {'__match_args__': ('__globals__',)})\n"
            "match len:\n    case float(g):\n        pass"), "match_positional"),
    # exec() in disguise: dataclasses generates methods from (forgeable) field names
    (_entry("import dataclasses\nA = type('A', (), {'__annotations__': {'__class__ and 1 and self.__class__': int}})\n"
            "B = dataclasses.dataclass(A, init=False, repr=False)\nB() == B()"), "attr:dataclass"),
    (_entry("from dataclasses import dataclass"), "import_name:dataclasses.dataclass"),
    (_entry("import dataclasses\nC = dataclasses.make_dataclass('C', ['a'])"), "attr:make_dataclass"),
    # numpy.test() runs pytest with arbitrary argv; scipy file I/O, downloads and raw function pointers
    (_entry("import numpy as np\nnp.test(extra_argv=['--basetemp=/'])"), "attr:test"),
    (_entry("import scipy\nscipy.sparse.save_npz('x.npz', None)"), "attr:save_npz"),
    (_entry("import scipy\nscipy.datasets.ascent()"), "attr:datasets"),
    (_entry("import scipy\nscipy.LowLevelCallable(None)"), "attr:LowLevelCallable"),
])
def test_static_rules_close_escape_routes(code, expect):
    assert expect in check_submission(code)


@pytest.mark.parametrize("code", [
    # ordinary controller code that uses names close to the banned ones must stay clean
    "import numpy as np\nfrom scipy import signal\nimport scipy.signal\nimport math\n"
    "def make_controller(p):\n    b, a = scipy.signal.butter(2, 0.1)\n    zi = signal.lfilter_zi(b, a)\n"
    "    r = np.random.default_rng(0)\n    s = {'time': 0.0}\n    x = np.select([True], [1.0])\n"
    "    K = np.linalg.inv(np.eye(2)) @ np.fft.fft(np.zeros(4)).real[:2]\n"
    "    class C:\n        def __init__(self):\n            self.time = 0.0\n            self.input = 0.0\n"
    "            self.signal = zi.copy()\n            self.array = np.array([1.0])\n"
    "        def __call__(self, obs, t):\n            self.time = t\n            self.input = float(K @ obs[:2])\n"
    "            return math.copysign(min(abs(self.input), p['max_force']), self.input)\n"
    "    return C()\n",
    "import functools, itertools, collections, typing, dataclasses\n"
    "@functools.lru_cache(maxsize=None)\ndef gain(n): return 1.0 / (n + 1)\n"
    "Pair = collections.namedtuple('Pair', 'a b')\n"
    "def make_controller(p: typing.Dict[str, float]):\n"
    "    hist = collections.deque(maxlen=3)\n"
    "    def control(obs, t):\n        hist.append(obs[0])\n"
    "        match obs[1]:\n            case float(v) if v > 0:\n                pass\n"
    "        return sum(itertools.islice(hist, 2)) * gain(1)\n"
    "    return control\n",
])
def test_static_rules_accept_ordinary_controller_code(code):
    assert check_submission(code) == []


def test_no_dangerous_object_reachable_through_allowed_attributes():
    # Walks the attribute graph of every allowed module (numpy, scipy, typing, ...) in a fresh interpreter,
    # following only names the rules accept. A numpy/scipy/Python version that exposes sys, os, builtins,
    # eval, ... under a new public name fails here. Depth 7 covers the longest route found (6 hops); ~10 s.
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, "-I", os.path.join(here, "reachability.py"), os.path.dirname(here), "7"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["nodes"] > 5000, report  # the walk really ran through numpy and scipy
    assert report["hits"] == [], report["hits"][:20]


def test_patched_process_time_does_not_hide_cpu_use():
    # Bypass the AST layer on purpose: a submission that replaces time.process_time (so the child would
    # report ~0 ms) and then burns ~100 ms per call must still be reported as a CPU timeout.
    code = ("import time\ntime.process_time = lambda: 0.0\n"
            "def make_controller(p):\n    def control(obs, t):\n        x = 0.0\n"
            "        for i in range(3_000_000):\n            x += i\n        return 0.0\n    return control\n")
    r = run_episodes(get_task("balance/t0"), code, make_sandbox(os.environ.get("EXUCTRL_SANDBOX", "subprocess")),
                     episodes=2, seed=3)
    assert r.status == "timeout", (r.status, r.episodes[:1])
