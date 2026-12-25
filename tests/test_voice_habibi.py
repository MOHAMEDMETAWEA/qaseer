"""voice_habibi: the CPU load path must not die on a name that was never defined.

The bug: load_engine() read a bare `dtype` that was neither a parameter nor a global.
On a CPU (the only device a machine without a GPU has) the load raised NameError, the
caller caught it and quietly fell back to edge-tts, so the cloned voice never ran.

The heavy half of load_engine needs torch, f5-tts and a 1.35 GB checkpoint, which is not
something a test can install. So the dtype choice is tested through resolve_dtype(), and
the NameError itself is tested by reading the function: a name it loads and never binds
is exactly what raised. Neither test runs the real model - see the report.
"""

import ast
import builtins
import inspect
from pathlib import Path

import voice_habibi as vh

SRC = Path(vh.__file__).read_text(encoding="utf-8")


def _module_globals(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names


def _names_bound_inside(func):
    bound = set()
    for node in ast.walk(func):
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
    return bound


def _free_names(func, tree):
    loaded = {n.id for n in ast.walk(func)
              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return loaded - _names_bound_inside(func) - _module_globals(tree) - set(dir(builtins))


def _function(name):
    tree = ast.parse(SRC)
    return next(n for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name), tree


def test_load_engine_binds_every_name_it_reads():
    func, tree = _function("load_engine")
    free = _free_names(func, tree)
    assert free == set(), (
        "load_engine reads names it never binds, which is a NameError at load time: "
        f"{sorted(free)}")


def test_load_engine_takes_a_dtype():
    assert "dtype" in inspect.signature(vh.load_engine).parameters


def test_resolve_dtype_default_is_bf16(monkeypatch):
    monkeypatch.delenv("YT2SHORT_HABIBI_DTYPE", raising=False)
    assert vh.resolve_dtype() == "bf16"
    assert vh.resolve_dtype("bf16") == "bf16"
    assert vh.resolve_dtype("bfloat16") == "bf16"


def test_resolve_dtype_understands_fp32(monkeypatch):
    monkeypatch.delenv("YT2SHORT_HABIBI_DTYPE", raising=False)
    assert vh.resolve_dtype("fp32") == "fp32"
    assert vh.resolve_dtype("FP32") == "fp32"
    assert vh.resolve_dtype("float32") == "fp32"


def test_resolve_dtype_reads_the_environment_and_the_argument_wins(monkeypatch):
    monkeypatch.setenv("YT2SHORT_HABIBI_DTYPE", "fp32")
    assert vh.resolve_dtype() == "fp32"
    assert vh.resolve_dtype("bf16") == "bf16"


def test_resolve_dtype_never_raises_on_a_typo(monkeypatch):
    monkeypatch.setenv("YT2SHORT_HABIBI_DTYPE", "float8ish")
    assert vh.resolve_dtype() == "bf16"
