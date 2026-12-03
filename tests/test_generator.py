import json
from pathlib import Path

from backend.generator import (
    CounterfactualProblemGenerator,
    verify_counterfactual_problem,
)
from backend.schemas import CodingProblem, MisconceptionID, TestCase


def test_all_cached_problems_pass_dual_solver_gate():
    cache_path = Path("data/verified_cache.json")
    bank = json.loads(cache_path.read_text(encoding="utf-8"))

    for misc_key, items in bank.items():
        for raw in items:
            prob = CodingProblem(**raw)
            verif, verified = verify_counterfactual_problem(prob)
            assert verif.is_valid, f"{prob.problem_id} failed: {verif.reason}"
            assert verif.buggy_ast_matched, f"{prob.problem_id} buggy solver missed AST signature"
            assert len(verif.trap_case_indices) >= 1
            print(
                f"[PASS] Cache {misc_key} ({prob.title}): "
                f"traps={verif.trap_case_indices}, ast_matched={verif.buggy_ast_matched}"
            )


def test_gate_rejects_non_discriminative_problem():
    # Buggy premature-return solver accidentally passes if target is always at index 0!
    weak_problem = CodingProblem(
        problem_id="weak_01",
        title="Weak Trap",
        prompt="Return True if target is in nums.",
        function_name="has_x",
        starter_code="def has_x(nums, target): pass",
        target_misconception=MisconceptionID.M1_PREMATURE_RETURN,
        canonical_solution="def has_x(nums, target):\n    return target in nums",
        buggy_simulation=(
            "def has_x(nums, target):\n"
            "    for n in nums:\n"
            "        if n == target:\n"
            "            return True\n"
            "        else:\n"
            "            return False\n"
            "    return False"
        ),
        test_cases=[
            TestCase(args=[[5, 2, 9], 5], expected=True),
            TestCase(args=[[1, 2, 3], 9], expected=False),
        ],
    )
    verif, _ = verify_counterfactual_problem(weak_problem)
    assert not verif.is_valid
    assert "no trap isolation" in verif.reason.lower()
    print("[PASS] Gate rejected weak problem ->", verif.reason)


def test_live_llm_counterfactual_generation():
    gen = CounterfactualProblemGenerator(use_llm=True)
    outcome = gen.generate_targeted_problem(
        target=MisconceptionID.M1_PREMATURE_RETURN,
        exclude_titles=["Contains Target Number", "All Sensors Positive"],
        max_retries=2,
    )
    assert outcome.verified_by_sandbox
    assert outcome.trap_case_count >= 1
    print(
        f"[PASS] Generated '{outcome.problem.title}' | "
        f"used_cache={outcome.used_cache} | attempts={outcome.attempts} | "
        f"traps={outcome.trap_case_count}"
    )
    print("       Prompt:", outcome.problem.prompt)
    if outcome.rejection_log:
        print("       Rejection log:", outcome.rejection_log)


if __name__ == "__main__":
    test_all_cached_problems_pass_dual_solver_gate()
    test_gate_rejects_non_discriminative_problem()
    test_live_llm_counterfactual_generation()