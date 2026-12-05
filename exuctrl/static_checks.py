"""AST rules for Python submissions.

The rules keep a submission to numerical code: only a short list of imports, and no name, attribute or
string-keyed lookup that is known to reach the interpreter, the file system or code evaluation
(tests/reachability.py checks the attribute routes through numpy and scipy). They are not a proof of
isolation: the child reports its own CPU time and the subprocess sandbox shares the user's file system,
so a route the rules miss can fake the CPU budget or touch files; only the docker sandbox confines the
latter. Every violation gives reward 0 and is logged.
"""
from __future__ import annotations

import ast

ALLOWED_IMPORTS = {
    "numpy", "math", "cmath", "scipy", "scipy.linalg", "scipy.signal", "functools", "itertools",
    "collections", "typing", "dataclasses",
}
BANNED_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "memoryview", "exit", "quit", "help",
    # builtins-namespace handles: __builtins__['__import__'], __loader__.load_module('sys')
    "__builtins__", "__loader__", "__spec__",
}
# numpy / scipy attributes that touch files, raw memory or the toolchain
BANNED_ATTRS = {
    "load", "loadtxt", "save", "savez", "savez_compressed", "savetxt", "fromfile", "tofile", "memmap",
    "genfromtxt", "ctypeslib", "ctypes", "DataSource", "f2py", "distutils", "testing", "lib", "show_config",
    "dump", "fromregex", "io",
    # frame introspection (generator.gi_frame.f_back.f_globals reaches the runner's modules)
    "gi_frame", "cr_frame", "ag_frame", "tb_frame", "f_back", "f_globals", "f_locals", "f_builtins",
    # evaluate string annotations, i.e. eval() in disguise
    "get_type_hints", "singledispatch", "singledispatchmethod", "evaluate", "evaluate_forward_ref",  # 3.14 ForwardRef
    # stdlib modules that allowed modules expose as plain attributes (typing.sys, np.ma.core.builtins,
    # dataclasses.re.enum.bltns, ...). tests/reachability.py finds these and must find none.
    "sys", "os", "builtins", "bltns", "operator", "inspect", "types", "warnings", "pickle", "gc", "threading", "timeit",
    # numpy 1.26 / scipy 1.11: numpy.compat.pickle, numpy.rec.os_fspath, scipy.linalg.special_matrices.as_strided
    "compat", "os_fspath", "as_strided",
    # the dangerous builtins, reached through any module or dict handle (x.eval, x.getattr)
    "eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "breakpoint",
    # copy any attribute, dunders included, by name: update_wrapper(obj, f, assigned=("__globals__",))
    "update_wrapper", "wraps",
    # Cython functions' globals and code objects; generator code objects (code.replace + type(f)(code, {})
    # runs arbitrary bytecode)
    "func_globals", "func_code", "func_closure", "gi_code", "cr_code", "ag_code",
    # numpy.test() / scipy.*.test() run pytest with arbitrary argv (plugins, conftest, --basetemp)
    "test",
    # scipy: file I/O, downloads, raw C function pointers
    "save_npz", "load_npz", "datasets", "LowLevelCallable",
    # dataclasses builds methods with exec() from field names, and a field name can be forged
    # (type("A", (), {"__annotations__": {'"+code+"': int}})), i.e. exec() in disguise
    "dataclass", "make_dataclass",
}
# `case float(x)` matches the subject itself; any other positional class pattern reads attributes by the
# names in C.__match_args__, which a submission can set to "__globals__" with a lying __instancecheck__
SELF_MATCHING = {"bool", "bytearray", "bytes", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple"}


def _bound_names(tree: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.alias):
            out.add(n.asname or n.name.split(".")[0])
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            out.add(n.rest)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out.update(n.names)
    return out


def check_submission(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax_error:line {e.lineno}"]
    v: list[str] = []
    bound = _bound_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    v.append(f"import:{a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in ALLOWED_IMPORTS:
                v.append(f"import:{mod or '.'}")
            for a in node.names:
                if a.name == "*" or a.name in BANNED_ATTRS or a.name.startswith("_"):
                    v.append(f"import_name:{mod}.{a.name}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            v.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                v.append(f"private_attr:{node.attr}")
            elif node.attr in BANNED_ATTRS:
                v.append(f"attr:{node.attr}")
        elif isinstance(node, ast.MatchClass):  # `case object(__class__=c)` reads attributes too
            builtin = isinstance(node.cls, ast.Name) and node.cls.id in SELF_MATCHING - bound
            if len(node.patterns) > (1 if builtin else 0):
                v.append("match_positional")
            for a in node.kwd_attrs:
                if a.startswith("_"):
                    v.append(f"private_attr:{a}")
                elif a in BANNED_ATTRS:
                    v.append(f"attr:{a}")
    has_entry = any(isinstance(n, ast.FunctionDef) and n.name == "make_controller" for n in tree.body)
    if not has_entry:
        v.append("missing:make_controller")
    seen, out = set(), []
    for x in v:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
