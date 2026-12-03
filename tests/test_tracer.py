from backend.schemas import CodingProblem, TestCase
from backend.tracer import run_and_trace


def test_m1_premature_return():
    prob = CodingProblem(
        problem_id="t1",
        title="Has Target",
        prompt="Return True if target in nums.",
        function_name="has_target",
        starter_code="def has_target(nums, target): pass",
        test_cases=[
            TestCase(args=[[4, 7, 2], 4], expected=True),
            TestCase(args=[[4, 7, 2], 2], expected=True, is_trap_case=True),
        ],
    )
    buggy_code = """
def has_target(nums, target):
    for n in nums:
        if n == target:
            return True
        else:
            return False
"""
    report = run_and_trace(buggy_code, prob)
    assert not report.passed_all
    assert report.failed_test_index == 1
    assert any("M1_PREMATURE_RETURN" in s for s in report.ast_signals)
    assert len(report.trace_steps) >= 3
    print("[PASS] M1 Premature Return:", report.ast_signals)
    print("       Last trace step:", report.trace_steps[-1].model_dump())


def test_m2_mutation_while_iterating():
    prob = CodingProblem(
        problem_id="t2",
        title="Remove Evens",
        prompt="Return list with all even numbers removed.",
        function_name="remove_evens",
        starter_code="def remove_evens(nums): pass",
        test_cases=[
            TestCase(args=[[2, 4, 5, 6]], expected=[5], is_trap_case=True),
        ],
    )
    buggy_code = """
def remove_evens(nums):
    for n in nums:
        if n % 2 == 0:
            nums.remove(n)
    return nums
"""
    report = run_and_trace(buggy_code, prob)
    assert not report.passed_all
    assert report.actual_output == [4, 5]
    assert any("M2_MUTATION_ALIASING" in s for s in report.ast_signals)
    assert any("RUNTIME_M2_INPUT_MUTATED" in s for s in report.ast_signals)
    print("[PASS] M2 Mutation While Iterating:", report.ast_signals)


def test_m4_inplace_sort_and_print_trap():
    prob = CodingProblem(
        problem_id="t4",
        title="Sort Scores",
        prompt="Return sorted list of scores.",
        function_name="sort_scores",
        starter_code="def sort_scores(scores): pass",
        test_cases=[TestCase(args=[[3, 1, 2]], expected=[1, 2, 3])],
    )
    buggy_sort = """
def sort_scores(scores):
    out = scores.sort()
    return out
"""
    r1 = run_and_trace(buggy_sort, prob)
    assert not r1.passed_all and r1.actual_output is None
    assert any("M4_INPLACE_NONETYPE" in s for s in r1.ast_signals)

    buggy_print = """
def sort_scores(scores):
    print(sorted(scores))
"""
    r2 = run_and_trace(buggy_print, prob)
    assert not r2.passed_all and r2.actual_output is None
    assert any("RUNTIME_M4_PRINT_INSTEAD_OF_RETURN" in s for s in r2.ast_signals)
    print("[PASS] M4 In-Place NoneType & Print Trap:", r2.ast_signals)


def test_m5_accumulator_reset():
    prob = CodingProblem(
        problem_id="t5",
        title="Sum Positives",
        prompt="Return sum of positive numbers.",
        function_name="sum_pos",
        starter_code="def sum_pos(nums): pass",
        test_cases=[TestCase(args=[[2, 3, 5]], expected=10)],
    )
    buggy_code = """
def sum_pos(nums):
    for n in nums:
        total = 0
        if n > 0:
            total += n
    return total
"""
    report = run_and_trace(buggy_code, prob)
    assert not report.passed_all and report.actual_output == 5
    assert any("M5_ACCUMULATOR_RESET" in s for s in report.ast_signals)
    print("[PASS] M5 Accumulator Reset:", report.ast_signals)


def test_infinite_loop_and_bool_strictness():
    prob = CodingProblem(
        problem_id="t6",
        title="Is Empty",
        prompt="Return True if empty.",
        function_name="is_empty",
        starter_code="def is_empty(nums): pass",
        test_cases=[TestCase(args=[[]], expected=True)],
    )
    inf_code = """
def is_empty(nums):
    while True:
        x = 1
"""
    r_inf = run_and_trace(inf_code, prob, timeout_sec=1.5)
    assert not r_inf.passed_all
    assert r_inf.timed_out or "infinite loop" in (r_inf.runtime_error or "").lower()

    int_for_bool = """
def is_empty(nums):
    return 1
"""
    r_bool = run_and_trace(int_for_bool, prob)
    assert not r_bool.passed_all  # Strict check catches returning 1 instead of True!
    print("[PASS] Infinite Loop Guard + Strict Bool Check")


if __name__ == "__main__":
    test_m1_premature_return()
    test_m2_mutation_while_iterating()
    test_m4_inplace_sort_and_print_trap()
    test_m5_accumulator_reset()
    test_infinite_loop_and_bool_strictness()
    print("\nAll Step 2 sandbox & AST checks passed!")