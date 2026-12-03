from backend.classifier import MisconceptionClassifier, _enforce_anti_spoiler
from backend.schemas import CodingProblem, MisconceptionID, TestCase
from backend.tracer import run_and_trace


def test_anti_spoiler_blocks_code_leaks():
    leaked = "Move `return False` outside the loop so it checks every item."
    cleaned = _enforce_anti_spoiler(leaked, MisconceptionID.M1_PREMATURE_RETURN)
    assert "return" not in cleaned.lower()
    assert "outside the loop" not in cleaned.lower()
    print("[PASS] Anti-spoiler blocked leaked hint ->", cleaned)


def test_hybrid_diagnosis_m1_premature_return():
    prob = CodingProblem(
        problem_id="seed_01",
        title="Contains Target Number",
        prompt="Return True if target appears anywhere in nums, else False.",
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

    # Works whether Ollama is running or offline (graceful fallback)
    clf = MisconceptionClassifier(use_llm=True)
    diag = clf.diagnose(prob, buggy_code, report)

    assert diag.primary_misconception == MisconceptionID.M1_PREMATURE_RETURN
    assert abs(sum(diag.probabilities.values()) - 1.0) <= 0.002
    assert "return" not in diag.socratic_nudge.lower()
    print("[PASS] M1 Diagnosis:", diag.primary_misconception.value, f"conf={diag.confidence}")
    print("       Probabilities:", {k.value: v for k, v in diag.probabilities.items()})
    print("       Socratic nudge:", diag.socratic_nudge)


def test_hybrid_diagnosis_m3_off_by_one():
    prob = CodingProblem(
        problem_id="seed_03",
        title="Sum 1 to N Inclusive",
        prompt="Return the sum of all integers from 1 to n inclusive.",
        function_name="sum_to_n",
        starter_code="def sum_to_n(n): pass",
        test_cases=[
            TestCase(args=[5], expected=15, is_trap_case=True),
            TestCase(args=[1], expected=1),
        ],
    )
    buggy_code = """
def sum_to_n(n):
    total = 0
    for i in range(1, n):
        total += i
    return total
"""
    report = run_and_trace(buggy_code, prob)
    clf = MisconceptionClassifier(use_llm=True)
    diag = clf.diagnose(prob, buggy_code, report)

    assert diag.primary_misconception == MisconceptionID.M3_BOUNDARY_OFF_BY_ONE
    assert abs(sum(diag.probabilities.values()) - 1.0) <= 0.002
    print("[PASS] M3 Diagnosis:", diag.primary_misconception.value, f"conf={diag.confidence}")
    print("       Socratic nudge:", diag.socratic_nudge)


if __name__ == "__main__":
    test_anti_spoiler_blocks_code_leaks()
    test_hybrid_diagnosis_m1_premature_return()
    test_hybrid_diagnosis_m3_off_by_one()
    print("\nAll Step 3 classifier checks passed!")