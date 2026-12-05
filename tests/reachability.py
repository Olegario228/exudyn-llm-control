"""Which dangerous objects can a submission reach by attribute access alone?

Starts from every module in ALLOWED_IMPORTS and walks the object graph breadth-first, following only
the attribute names that check_submission lets through (so the walk always uses the live rules),
constant subscripts into small lists, tuples and dicts, and type(x). Modules, classes and other objects
are all expanded; a module with its own __getattr__ is also asked for every name seen anywhere. Run it in
a fresh interpreter that has imported what runner_child.py imports, so the set of loaded submodules
matches the child:

  python -I tests/reachability.py <repo dir> [max depth]      -> JSON report on stdout

tests/test_static_escapes.py runs it and asserts that nothing dangerous is reachable.
"""
from __future__ import annotations

import ast
import importlib
import json
import keyword
import math  # noqa: F401  (runner_child.py imports these before loading a submission)
import os  # noqa: F401
import sys
import time
import traceback  # noqa: F401
import types
import warnings

# modules that hand out the process, the file system, the interpreter internals or code evaluation
DANGEROUS_MODULES = {
    # process, file system, interpreter internals
    "sys", "os", "posix", "nt", "builtins", "importlib", "io", "time", "subprocess", "operator", "inspect",
    "gc", "ctypes", "pickle", "marshal", "shutil", "pathlib", "tempfile", "socket", "threading",
    "multiprocessing", "signal", "linecache", "tokenize", "codecs", "types", "warnings",
    # their C halves and siblings
    "_io", "_pyio", "_thread", "_signal", "_ctypes", "_pickle", "_socket", "_operator", "_warnings", "_imp",
    "_frozen_importlib", "_frozen_importlib_external", "_posixsubprocess", "_winapi", "msvcrt", "winreg",
    "_overlapped", "_multiprocessing", "_codecs", "_tokenize", "_gc", "zipimport", "mmap", "faulthandler",
    # string-keyed lookup, import-by-name or exec gadgets
    "string", "logging", "unittest", "pkgutil", "pydoc", "runpy", "code", "codeop", "pdb", "bdb", "doctest",
    "traceback", "site", "sysconfig", "platform", "timeit",
    # file, archive and network access
    "zipfile", "tarfile", "gzip", "bz2", "lzma", "shelve", "dbm", "sqlite3", "urllib", "http", "ssl",
    "asyncio", "concurrent", "selectors", "ftplib", "smtplib", "webbrowser", "glob", "fileinput", "filecmp",
    "pooch", "requests", "setuptools", "pkg_resources", "distutils", "pytest", "_pytest",
    # numpy / scipy file I/O and raw memory
    "numpy.lib.npyio", "numpy.lib.format", "numpy.lib.stride_tricks", "numpy.lib._npyio_impl",
    "numpy.lib._datasource", "numpy.lib._format_impl", "numpy.lib._stride_tricks_impl", "numpy.ctypeslib",
    "numpy.testing", "numpy.f2py", "numpy.distutils", "scipy.io", "scipy.datasets",
}


def _dangerous_module(name: str) -> bool:
    return any(name == d or name.startswith(d + ".") for d in DANGEROUS_MODULES)


def _dangerous_callables() -> dict[int, str]:
    """id -> label for single functions/classes that are dangerous wherever they turn up."""
    out: dict[int, str] = {}
    import builtins
    for n in ("eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "__import__", "globals",
              "locals", "vars", "breakpoint", "input"):
        out[id(getattr(builtins, n))] = f"builtins.{n}"
    out[id(sys.modules)] = "sys.modules"
    out[id(types.CodeType)] = "types.CodeType"
    out[id(types.FrameType)] = "types.FrameType"
    import dataclasses
    import functools
    import operator
    for mod, names in ((operator, ("attrgetter", "methodcaller")),
                       (functools, ("update_wrapper", "wraps", "singledispatch", "singledispatchmethod")),
                       (importlib, ("import_module", "reload", "__import__")),
                       (dataclasses, ("dataclass", "make_dataclass"))):
        for n in names:
            out[id(getattr(mod, n))] = f"{mod.__name__}.{n}"
    # public functions defined in the hard-dangerous modules, wherever a library re-exports them
    hard = {"os", "nt", "posix", "subprocess", "pickle", "_pickle", "marshal", "shutil", "socket", "_socket",
            "ctypes", "_ctypes", "gc", "signal", "_signal", "sys", "inspect", "pkgutil", "pydoc", "runpy",
            "tempfile", "io", "_io", "linecache", "tokenize", "codecs", "_codecs", "importlib", "code"}
    for m in hard:
        mod = sys.modules.get(m)
        if mod is None:
            continue
        for n, v in vars(mod).items():
            if not n.startswith("_") and callable(v) and getattr(v, "__module__", None) in hard:
                out.setdefault(id(v), f"{m}.{n}")
    import typing  # evaluate string annotations (eval in disguise); evaluate* are Python 3.14+
    for n in ("get_type_hints", "evaluate_forward_ref"):
        if hasattr(typing, n):
            out[id(getattr(typing, n))] = f"typing.{n}"
    if hasattr(typing.ForwardRef, "evaluate"):
        out[id(typing.ForwardRef.evaluate)] = "typing.ForwardRef.evaluate"
    for n in ("process_time", "sleep"):
        out[id(getattr(time, n))] = f"time.{n}"
    import threading
    for n in ("settrace", "setprofile", "settrace_all_threads", "setprofile_all_threads"):
        if hasattr(threading, n):
            out[id(getattr(threading, n))] = f"threading.{n}"
    import numpy as np
    for n in ("load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile",
              "fromregex", "memmap"):
        if hasattr(np, n):
            out[id(getattr(np, n))] = f"numpy.{n}"
    out[id(np.ndarray.tofile)] = "numpy.ndarray.tofile"
    out[id(np.ndarray.dump)] = "numpy.ndarray.dump"
    from numpy.lib import stride_tricks
    out[id(stride_tricks.as_strided)] = "numpy.lib.stride_tricks.as_strided"
    for mod, n in (("numpy.ma", "dump"), ("numpy.ma", "dumps"), ("numpy.ma", "load"), ("numpy.ma", "loads"),
                   ("scipy.sparse", "save_npz"), ("scipy.sparse", "load_npz"), ("scipy", "LowLevelCallable")):
        m = sys.modules.get(mod)
        if m is not None and hasattr(m, n):
            out[id(getattr(m, n))] = f"{mod}.{n}"
    return out


_PASS_CACHE: dict[str, bool] = {}


def attr_allowed(name: str) -> bool:
    """True if the live static rules accept `x.<name>` in a submission."""
    ok = _PASS_CACHE.get(name)
    if ok is None:
        from exuctrl.static_checks import check_submission
        ok = (name.isidentifier() and not keyword.iskeyword(name)
              and check_submission(f"def make_controller(p):\n    return p.{name}\n") == [])
        _PASS_CACHE[name] = ok
    return ok


_LEAF = (int, float, complex, str, bytes, bool, type(None), type(Ellipsis), types.BuiltinFunctionType,
         types.MethodWrapperType, types.WrapperDescriptorType, types.MethodDescriptorType,
         types.ClassMethodDescriptorType, types.GetSetDescriptorType, types.MemberDescriptorType)


def _names(obj, vocab: set[str]) -> set[str]:
    names = set()
    try:
        names.update(dir(obj))
    except Exception:  # noqa: BLE001
        pass
    for o in (obj, *(getattr(obj, "__mro__", ()) if isinstance(obj, type) else ())):
        try:
            names.update(vars(o))
        except TypeError:
            pass
    if isinstance(obj, types.ModuleType):  # module __getattr__ may serve names dir() does not list
        names.update(d.rsplit(".", 1)[-1] for d in DANGEROUS_MODULES)
        names.update(("test", "builtins", "sys", "os"))
        if "__getattr__" in vars(obj):  # e.g. numpy.core forwards every name to numpy._core
            names.update(vocab)
    return names


def walk(max_depth: int, vocab: set[str] = frozenset()):
    from exuctrl.static_checks import ALLOWED_IMPORTS
    bad_ids = _dangerous_callables()
    roots = []
    for m in sorted(ALLOWED_IMPORTS):
        roots.append((m, importlib.import_module(m)))
    seen: set[int] = set()
    keep = []  # keep every visited object alive so ids stay unique
    frontier = [(name, obj) for name, obj in roots]
    for _, o in frontier:
        seen.add(id(o))
        keep.append(o)
    hits: list[tuple[str, str]] = []
    nodes = 0
    names_seen: set[str] = set()
    for depth in range(max_depth):
        nxt = []
        for path, obj in frontier:
            nodes += 1
            edges = []
            if isinstance(obj, (list, tuple)) and len(obj) <= 500:
                edges = [(f"{path}[{i}]", lambda o=obj, i=i: o[i]) for i in range(len(obj))]
            elif isinstance(obj, dict) and len(obj) <= 500:
                edges = [(f"{path}[{k!r}]", lambda o=obj, k=k: o[k]) for k in list(obj)
                         if isinstance(k, (str, int))]
            if not isinstance(obj, (list, tuple, dict)):
                names = _names(obj, vocab)
                names_seen |= names
                edges += [(f"{path}.{n}", lambda o=obj, n=n: getattr(o, n)) for n in sorted(names)
                          if attr_allowed(n)]
            if not isinstance(obj, type):
                edges.append((f"type({path})", lambda o=obj: type(o)))
            for p, get in edges:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        child = get()
                except BaseException:  # noqa: BLE001
                    continue
                label = None
                if isinstance(child, types.ModuleType) and _dangerous_module(child.__name__):
                    label = child.__name__
                elif isinstance(child, (types.CodeType, types.FrameType)):
                    label = type(child).__name__
                elif type(child).__name__ == "PytestTester":
                    label = "PytestTester (runs pytest with arbitrary argv)"
                else:
                    try:
                        label = bad_ids.get(id(child))
                    except Exception:  # noqa: BLE001
                        label = None
                if label:
                    hits.append((p, label))
                    continue
                if id(child) in seen or isinstance(child, _LEAF):
                    continue
                seen.add(id(child))
                keep.append(child)
                nxt.append((p, child))
        frontier = nxt
    return hits, nodes, names_seen


def main():
    repo = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    sys.path.insert(0, repo)
    import numpy  # noqa: F401  (preloaded by the runner)
    t0 = time.perf_counter()
    # the first pass triggers the lazy submodule imports a submission can trigger too, and collects the
    # attribute names to try on modules with a __getattr__
    _, _, vocab = walk(depth)
    hits, nodes, _ = walk(depth, {n for n in vocab if attr_allowed(n)})
    print(json.dumps({"depth": depth, "nodes": nodes, "seconds": round(time.perf_counter() - t0, 1),
                      "hits": hits}))


if __name__ == "__main__":
    main()
