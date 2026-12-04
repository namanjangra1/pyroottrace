import ast
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

from backend.schemas import CodingProblem, ExecutionReport, TraceStep

INPLACE_MUTATORS = {
    "sort",
    "reverse",
    "append",
    "extend",
    "insert",
    "remove",
    "pop",
    "clear",
    "update",
}

ITER_MUTATORS = {"remove", "pop", "append", "insert", "clear", "extend"}


# ---------------------------------------------------------------------------
# 1. DETERMINISTIC AST MISCONCEPTION SIGNAL DETECTOR
# ---------------------------------------------------------------------------

def _contains_direct_return(stmts: List[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.Return):
            return True
    return False


def _if_returns_on_all_branches(if_node: ast.If) -> bool:
    if not if_node.orelse:
        return False
    if not _contains_direct_return(if_node.body):
        return False
    if len(if_node.orelse) == 1 and isinstance(if_node.orelse[0], ast.If):
        return _if_returns_on_all_branches(if_node.orelse[0])
    return _contains_direct_return(if_node.orelse)


def _is_reset_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value in (0, 0.0, ""):
        return True
    if isinstance(node, (ast.List, ast.Dict, ast.Set)) and len(getattr(node, "elts", getattr(node, "keys", []))) == 0:
        return True
    return False


def _target_var_name(target: ast.AST) -> Optional[str]:
    if isinstance(target, ast.Name):
        return target.id
    return None
def _is_last_element_subscript(node: ast.AST, iter_name: str) -> bool:
    if not (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == iter_name
    ):
        return False
    sl = node.slice
    return (
        isinstance(sl, ast.UnaryOp)
        and isinstance(sl.op, ast.USub)
        and isinstance(sl.operand, ast.Constant)
        and sl.operand.value == 1
    )

def analyze_ast(student_code: str, function_name: str) -> List[str]:
    """Extract high-precision structural signals for M1-M5 without calling an LLM."""
    signals: List[str] = []
    try:
        tree = ast.parse(student_code)
    except SyntaxError:
        return signals

    # Scope analysis to the target function if defined; otherwise inspect whole module
    target_fn: Optional[ast.FunctionDef] = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            target_fn = node
            break

    root = target_fn if target_fn is not None else tree

    # Track aliases (b = a) and mutations for M2
    aliases: Dict[str, tuple[str, int]] = {}
    mutated_vars: Dict[str, int] = {}

    has_print_call = False
    has_value_return = False

    for node in ast.walk(root):
        # --- M1: Premature Loop Return ---
        if isinstance(node, (ast.For, ast.While)):
            for stmt in node.body:
                if isinstance(stmt, ast.Return):
                    signals.append(
                        f"M1_PREMATURE_RETURN: Unconditional return on line {stmt.lineno} inside loop (line {node.lineno})."
                    )
                elif isinstance(stmt, ast.If) and _if_returns_on_all_branches(stmt):
                    signals.append(
                        f"M1_PREMATURE_RETURN: Loop (line {node.lineno}) has if/else on line {stmt.lineno} where every branch returns immediately."
                    )

            # --- M5: Accumulator Reset Inside Loop ---
            reset_vars: Dict[str, int] = {}
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and _is_reset_literal(stmt.value):
                    var = _target_var_name(stmt.targets[0])
                    if var:
                        reset_vars[var] = stmt.lineno
            if reset_vars:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                        var = sub.target.id
                        if var in reset_vars and sub.lineno > reset_vars[var]:
                            signals.append(
                                f"M5_ACCUMULATOR_RESET: Variable '{var}' is reset on line {reset_vars[var]} inside loop before being updated on line {sub.lineno}."
                            )
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if isinstance(sub.func.value, ast.Name) and sub.func.attr in {"append", "extend", "add", "update"}:
                            var = sub.func.value.id
                            if var in reset_vars and sub.lineno > reset_vars[var]:
                                signals.append(
                                    f"M5_ACCUMULATOR_RESET: Collection '{var}' is reset on line {reset_vars[var]} inside loop before .{sub.func.attr}() on line {sub.lineno}."
                                )

        # --- M2: Mutating a List While Iterating Over It ---
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
            iter_name = node.iter.id  # this change <-- MUST be defined first
            if isinstance(node.target, ast.Name):
                loop_var = node.target.id
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare):
                        comp = sub.test
                        if len(comp.ops) == 1 and isinstance(comp.ops[0], ast.Eq):
                            left, right = comp.left, comp.comparators[0]
                            matches_end_val = (
                                isinstance(left, ast.Name)
                                and left.id == loop_var
                                and _is_last_element_subscript(right, iter_name)
                            ) or (
                                isinstance(right, ast.Name)
                                and right.id == loop_var
                                and _is_last_element_subscript(left, iter_name)
                            )
                            if matches_end_val and any(isinstance(s, ast.Return) for s in ast.walk(sub)):
                                signals.append(
                                    f"M1_PREMATURE_RETURN: Line {sub.lineno} checks '{loop_var} == {iter_name}[-1]' "
                                    f"to return early—fails if the last value appears earlier in '{iter_name}'."
                                )
            #iter_name = node.iter.id
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id == iter_name and sub.func.attr in ITER_MUTATORS:
                        signals.append(
                            f"M2_MUTATION_ALIASING: Mutating '{iter_name}' via .{sub.func.attr}() on line {sub.lineno} while iterating over it."
                        )
                elif isinstance(sub, ast.Delete):
                    for del_target in sub.targets:
                        if isinstance(del_target, ast.Subscript) and isinstance(del_target.value, ast.Name) and del_target.value.id == iter_name:
                            signals.append(
                                f"M2_MUTATION_ALIASING: Deleting from '{iter_name}' on line {sub.lineno} while iterating over it."
                            )

        # --- M2: Reference Aliasing Tracking (b = a, then mutate b) ---
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Name):
                aliases[node.targets[0].id] = (node.value.id, node.lineno)
            elif isinstance(node.targets[0], ast.Subscript) and isinstance(node.targets[0].value, ast.Name):
                mutated_vars.setdefault(node.targets[0].value.id, node.lineno)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.attr in INPLACE_MUTATORS:
                mutated_vars.setdefault(node.func.value.id, node.lineno)

        # --- M3: Boundary / range() / Slice Signals ---
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            expr = ast.unparse(node)
            signals.append(
                f"M3_BOUNDARY_CHECK: Uses `{expr}` on line {node.lineno} (check inclusive vs exclusive upper bound)."
            )
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            expr = ast.unparse(node)
            signals.append(
                f"M3_BOUNDARY_CHECK: Uses slice `{expr}` on line {node.lineno} (check exclusive stop index)."
            )

        # --- M4: Assigning or Returning In-Place Mutator (NoneType Trap) ---
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
            if node.value.func.attr in INPLACE_MUTATORS:
                signals.append(
                    f"M4_INPLACE_NONETYPE: Assigning return value of in-place method '.{node.value.func.attr}()' on line {node.lineno} (returns None)."
                )
        elif isinstance(node, ast.Return):
            if node.value is not None:
                has_value_return = True
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                if node.value.func.attr in INPLACE_MUTATORS:
                    signals.append(
                        f"M4_INPLACE_NONETYPE: Returning result of in-place method '.{node.value.func.attr}()' on line {node.lineno} (returns None)."
                    )

        # Track print() vs return for M4
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            has_print_call = True

    for alias_var, (orig_var, assign_line) in aliases.items():
        if alias_var in mutated_vars and mutated_vars[alias_var] >= assign_line:
            signals.append(
                f"M2_MUTATION_ALIASING: '{alias_var}' aliases '{orig_var}' on line {assign_line} without copying, then mutates it on line {mutated_vars[alias_var]}."
            )

    if has_print_call and not has_value_return:
        signals.append(
            "M4_INPLACE_NONETYPE: Function calls print() but has no return statement with a value."
        )

    # Deduplicate while preserving order
    return list(dict.fromkeys(signals))


# ---------------------------------------------------------------------------
# 2. ISOLATED SUBPROCESS SANDBOX + sys.settrace RUNNER
# ---------------------------------------------------------------------------

_SANDBOX_RUNNER_SCRIPT = r"""
import copy
import io
import json
import sys
import traceback

VIRTUAL_FILENAME = "__student_code__.py"
MAX_TRACE_EVENTS = 2000
MAX_KEPT_STEPS = 40
MAX_REPR_LEN = 80

# Save real stdout immediately so student print() calls never corrupt JSON output
REAL_STDOUT = sys.stdout

# Mac-safe OS limits: RLIMIT_CPU works on macOS & Linux; skip RLIMIT_AS on Darwin
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    if sys.platform != "darwin":
        mem_bytes = 256 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
except Exception:
    pass


class TraceLimitExceeded(Exception):
    pass


def safe_repr(val):
    try:
        text = repr(val)
    except Exception:
        text = "<unprintable>"
    if len(text) > MAX_REPR_LEN:
        return text[: MAX_REPR_LEN - 3] + "..."
    return text


def to_json_safe(val):
    try:
        json.dumps(val)
        return val
    except Exception:
        return safe_repr(val)


def strict_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) or isinstance(b, float):
            return abs(a - b) <= 1e-6
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    return a == b


ALLOWED_IMPORTS = {"math", "collections", "itertools", "functools", "heapq", "bisect", "string", "copy"}

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_mod = name.split(".")[0]
    if root_mod not in ALLOWED_IMPORTS:
        raise ImportError(f"Import '{name}' is blocked in the sandbox.")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "ord": ord, "pow": pow,
    "print": print, "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "type": type, "zip": zip, "__import__": restricted_import,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "IndexError": IndexError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
}


def compact_trace(steps):
    if len(steps) <= MAX_KEPT_STEPS:
        return steps
    head = steps[:15]
    tail = steps[-24:]
    marker = {
        "line_no": -1,
        "code_line": f"... ({len(steps) - 39} intermediate steps omitted) ...",
        "locals_snapshot": {},
    }
    return head + [marker] + tail


def main():
    payload = json.loads(sys.stdin.read())
    student_code = payload["student_code"]
    function_name = payload["function_name"]
    test_cases = payload["test_cases"]
    code_lines = student_code.splitlines()

    result = {
        "passed_all": False,
        "syntax_error": None,
        "runtime_error": None,
        "failed_test_index": None,
        "failed_input": None,
        "expected_output": None,
        "actual_output": None,
        "trace_steps": [],
        "runtime_signals": [],
    }

    try:
        compiled = compile(student_code, VIRTUAL_FILENAME, "exec")
    except SyntaxError as exc:
        result["syntax_error"] = f"SyntaxError on line {exc.lineno}: {exc.msg}"
        REAL_STDOUT.write(json.dumps(result))
        return

    namespace = {"__builtins__": SAFE_BUILTINS}
    captured_stdout = io.StringIO()
    sys.stdout = captured_stdout

    try:
        exec(compiled, namespace)
    except Exception as exc:
        sys.stdout = REAL_STDOUT
        result["runtime_error"] = f"{type(exc).__name__}: {exc}"
        REAL_STDOUT.write(json.dumps(result))
        return

    fn = namespace.get(function_name)
    if not callable(fn):
        sys.stdout = REAL_STDOUT
        result["runtime_error"] = f"Function '{function_name}' was not defined."
        REAL_STDOUT.write(json.dumps(result))
        return

    for idx, tc in enumerate(test_cases):
        orig_args = tc["args"]
        run_args = copy.deepcopy(orig_args)
        expected = tc["expected"]

        captured_stdout.truncate(0)
        captured_stdout.seek(0)

        steps = []
        event_count = 0

        def tracer(frame, event, arg):
            nonlocal event_count
            if frame.f_code.co_filename != VIRTUAL_FILENAME:
                return None
            if event == "call":
                return tracer
            event_count += 1
            if event_count > MAX_TRACE_EVENTS:
                raise TraceLimitExceeded(f"Exceeded {MAX_TRACE_EVENTS} execution steps (possible infinite loop).")
            if event in ("line", "return"):
                lineno = frame.f_lineno
                src_line = code_lines[lineno - 1].strip() if 1 <= lineno <= len(code_lines) else ""
                snap = {
                    k: safe_repr(v)
                    for k, v in frame.f_locals.items()
                    if not k.startswith("__")
                }
                if event == "return":
                    snap["__return__"] = safe_repr(arg)
                steps.append({
                    "line_no": lineno,
                    "code_line": src_line,
                    "locals_snapshot": snap,
                })
            return tracer

        try:
            sys.settrace(tracer)
            actual = fn(*run_args)
        except TraceLimitExceeded as exc:
            sys.settrace(None)
            result["runtime_error"] = str(exc)
            result["failed_test_index"] = idx
            result["failed_input"] = to_json_safe(orig_args)
            result["expected_output"] = to_json_safe(expected)
            result["trace_steps"] = compact_trace(steps)
            sys.stdout = REAL_STDOUT
            REAL_STDOUT.write(json.dumps(result))
            return
        except Exception as exc:
            sys.settrace(None)
            result["runtime_error"] = f"{type(exc).__name__}: {exc}"
            result["failed_test_index"] = idx
            result["failed_input"] = to_json_safe(orig_args)
            result["expected_output"] = to_json_safe(expected)
            result["trace_steps"] = compact_trace(steps)
            sys.stdout = REAL_STDOUT
            REAL_STDOUT.write(json.dumps(result))
            return
        finally:
            sys.settrace(None)

        printed_text = captured_stdout.getvalue().strip()

        if not strict_equal(actual, expected):
            if actual is None and expected is not None and printed_text:
                result["runtime_signals"].append(
                    f"RUNTIME_M4_PRINT_INSTEAD_OF_RETURN: Returned None while printing {safe_repr(printed_text)}."
                )
            if run_args != orig_args:
                result["runtime_signals"].append(
                    f"RUNTIME_M2_INPUT_MUTATED: Input mutated in-place from {safe_repr(orig_args)} to {safe_repr(run_args)}."
                )
            result["failed_test_index"] = idx
            result["failed_input"] = to_json_safe(orig_args)
            result["expected_output"] = to_json_safe(expected)
            result["actual_output"] = to_json_safe(actual)
            result["trace_steps"] = compact_trace(steps)
            sys.stdout = REAL_STDOUT
            REAL_STDOUT.write(json.dumps(result))
            return

    result["passed_all"] = True
    sys.stdout = REAL_STDOUT
    REAL_STDOUT.write(json.dumps(result))


if __name__ == "__main__":
    main()
"""


def run_and_trace(
    student_code: str,
    problem: CodingProblem,
    timeout_sec: float = 2.0,
) -> ExecutionReport:
    """Run static AST analysis + isolated subprocess execution trace on student code."""
    ast_signals = analyze_ast(student_code, problem.function_name)

    payload = {
        "student_code": student_code,
        "function_name": problem.function_name,
        "test_cases": [tc.model_dump() for tc in problem.test_cases],
    }

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return ExecutionReport(
            passed_all=False,
            timed_out=True,
            runtime_error=f"Execution timed out after {timeout_sec}s (possible infinite loop).",
            ast_signals=ast_signals,
        )

    if proc.returncode != 0 and not proc.stdout.strip():
        return ExecutionReport(
            passed_all=False,
            runtime_error=f"Sandbox crashed (exit {proc.returncode}): {proc.stderr.strip()[:200]}",
            ast_signals=ast_signals,
        )

    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return ExecutionReport(
            passed_all=False,
            runtime_error=f"Invalid sandbox output: {proc.stdout[:200]}",
            ast_signals=ast_signals,
        )

    combined_signals = list(dict.fromkeys(ast_signals + raw.get("runtime_signals", [])))
    trace_steps = [TraceStep(**s) for s in raw.get("trace_steps", [])]

    return ExecutionReport(
        passed_all=raw["passed_all"],
        syntax_error=raw.get("syntax_error"),
        runtime_error=raw.get("runtime_error"),
        timed_out=False,
        failed_test_index=raw.get("failed_test_index"),
        failed_input=raw.get("failed_input"),
        expected_output=raw.get("expected_output"),
        actual_output=raw.get("actual_output"),
        ast_signals=combined_signals,
        trace_steps=trace_steps,
    )