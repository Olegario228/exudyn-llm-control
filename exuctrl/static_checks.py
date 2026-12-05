"""AST rules for Python submissions.

The process split (sandbox.py) already guarantees the submission cannot influence its reward except
through its control actions. These rules are hygiene and DoS protection: during RL training a policy
can emit code that kills processes, forks, opens sockets or fills the disk, and that would hurt the
training job itself, not the reward. Every violation gives reward 0 and is logged.
"""
from __future__ import annotations

import ast

ALLOWED_IMPORTS = {
    "numpy", "numpy.linalg", "math", "cmath", "scipy", "scipy.linalg", "scipy.signal", "functools", "itertools",
    "collections", "typing", "dataclasses",
}
BANNED_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "memoryview", "exit", "quit", "help",
}
# numpy / scipy attributes that touch files, raw memory or the toolchain
BANNED_ATTRS = {
    "load", "loadtxt", "save", "savez", "savez_compressed", "savetxt", "fromfile", "tofile", "memmap",
    "genfromtxt", "ctypeslib", "ctypes", "DataSource", "f2py", "distutils", "testing", "lib", "show_config",
}


def check_submission(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax_error:line {e.lineno}"]
    v: list[str] = []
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
    has_entry = any(isinstance(n, ast.FunctionDef) and n.name == "make_controller" for n in tree.body)
    if not has_entry:
        v.append("missing:make_controller")
    seen, out = set(), []
    for x in v:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
