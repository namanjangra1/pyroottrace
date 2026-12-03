import ast
import json
import os
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from backend.schemas import (
    CodingProblem,
    MISCONCEPTION_DESCRIPTIONS,
    MisconceptionID,
    TestCase,
)
from backend.tracer import analyze_ast, run_and_trace

load_dotenv()

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "verified_cache.json"

MISCONCEPTION_TRAP_GUIDES = {
    MisconceptionID.M1_PREMATURE_RETURN: (
        "Design a list-scanning predicate (e.g., checking if any/all items satisfy a rule). "
        "buggy_simulation MUST return inside an if/else on the first loop iteration. "
        "Include a test case where the deciding element appears AFTER index 0."
    ),
    MisconceptionID.M2_MUTATION_ALIASING: (
        "Design a list-filtering or list-cleaning task. "
        "buggy_simulation MUST mutate the input list using .remove() while iterating directly over it "
        "(or alias b = a and mutate b). Include a test with TWO CONSECUTIVE elements to remove."
    ),
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE: (
        "Design an inclusive integer range or slice task. "
        "buggy_simulation MUST use range(start, end) instead of range(start, end + 1) "
        "(or miss the last slice element). Include a test where the final endpoint changes the answer."
    ),
    MisconceptionID.M4_INPLACE_NONETYPE: (
        "Design a list sorting, reversing, or appending task that returns a list. "
        "buggy_simulation MUST assign the result of an in-place method (e.g., out = arr.sort() or arr.reverse()) "
        "and return out (which is None)."
    ),
    MisconceptionID.M5_ACCUMULATOR_RESET: (
        "Design a counting, summing, or collecting loop task. "
        "buggy_simulation MUST initialize the accumulator (e.g., total = 0 or res = []) INSIDE the for loop body. "
        "Include a test with at least 3 elements so resetting produces a clearly wrong output."
    ),
}

# Maps misconception -> expected AST/runtime prefix in buggy_simulation
EXPECTED_AST_TAG = {
    MisconceptionID.M1_PREMATURE_RETURN: "M1_PREMATURE_RETURN",
    MisconceptionID.M2_MUTATION_ALIASING: "M2_MUTATION_ALIASING",
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE: "M3_BOUNDARY_CHECK",
    MisconceptionID.M4_INPLACE_NONETYPE: "M4_INPLACE_NONETYPE",
    MisconceptionID.M5_ACCUMULATOR_RESET: "M5_ACCUMULATOR_RESET",
}


class _RawTestCase(BaseModel):
    args_json: str = Field(..., description="Valid JSON array of positional arguments, e.g. '[[1, 2, 3], 2]'")
    expected_json: str = Field(..., description="Valid JSON literal for expected return value, e.g. 'true' or '[1, 3]'")


class _LLMGeneratedProblem(BaseModel):
    """Flat schema safe for strict json_schema decoding in local Ollama & OpenAI."""

    title: str
    prompt: str
    function_name: str
    starter_code: str
    canonical_solution: str
    buggy_simulation: str
    test_cases: List[_RawTestCase] = Field(..., min_length=3, max_length=6)


class VerificationResult(BaseModel):
    is_valid: bool
    reason: str
    trap_case_indices: List[int] = Field(default_factory=list)
    buggy_ast_matched: bool = False


class GenerationOutcome(BaseModel):
    problem: CodingProblem
    verified_by_sandbox: bool
    used_cache: bool
    attempts: int
    trap_case_count: int
    rejection_log: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. DETERMINISTIC DUAL-SOLVER COUNTERFACTUAL VERIFICATION GATE
# ---------------------------------------------------------------------------

def verify_counterfactual_problem(problem: CodingProblem) -> Tuple[VerificationResult, CodingProblem]:
    """
    Mathematical sandbox gate:
      1. canonical_solution MUST pass 100% of test cases cleanly.
      2. buggy_simulation MUST parse cleanly (no SyntaxError/NameError/timeout)
         and FAIL on at least one test case.
      3. Marks every test case where canonical passes and buggy fails as is_trap_case=True.
    """
    if not problem.canonical_solution or not problem.buggy_simulation:
        return VerificationResult(is_valid=False, reason="Missing canonical or buggy solver."), problem

    if len(problem.test_cases) < 2:
        return VerificationResult(is_valid=False, reason="Need at least 2 test cases."), problem

    # Check function signature exists in both scripts
    for label, code in [("canonical", problem.canonical_solution), ("buggy", problem.buggy_simulation)]:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return VerificationResult(is_valid=False, reason=f"{label} SyntaxError: {exc.msg}"), problem
        fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        if problem.function_name not in fn_names:
            return VerificationResult(
                is_valid=False,
                reason=f"{label} does not define function '{problem.function_name}'.",
            ), problem

    # Gate A: Canonical solver must pass ALL test cases
    canon_report = run_and_trace(problem.canonical_solution, problem)
    if not canon_report.passed_all:
        err = canon_report.syntax_error or canon_report.runtime_error or (
            f"test #{canon_report.failed_test_index} got {canon_report.actual_output} != {canon_report.expected_output}"
        )
        return VerificationResult(is_valid=False, reason=f"Canonical solver failed: {err}"), problem

    # Gate B: Evaluate buggy_simulation on EACH test case individually to tag all trap inputs
    trap_indices: List[int] = []
    for idx, tc in enumerate(problem.test_cases):
        single_prob = problem.model_copy(update={"test_cases": [tc]})
        bug_report = run_and_trace(problem.buggy_simulation, single_prob)

        if bug_report.syntax_error or bug_report.timed_out:
            return VerificationResult(
                is_valid=False,
                reason=f"Buggy simulation had syntax error or timeout: {bug_report.syntax_error or bug_report.runtime_error}",
            ), problem

        if bug_report.runtime_error:
            # Reject broken code (NameError, undefined function); allow legitimate IndexError/TypeError bugs
            if any(bad in bug_report.runtime_error for bad in ("NameError", "was not defined", "ImportError")):
                return VerificationResult(
                    is_valid=False,
                    reason=f"Buggy simulation crashed with invalid error: {bug_report.runtime_error}",
                ), problem

        if not bug_report.passed_all:
            trap_indices.append(idx)

    if not trap_indices:
        return VerificationResult(
            is_valid=False,
            reason="Counterfactual failure: buggy_simulation passed all test cases (no trap isolation).",
        ), problem

    # Gate C: Verify structural alignment of buggy_simulation with target misconception
    buggy_ast_signals = analyze_ast(problem.buggy_simulation, problem.function_name)
    expected_tag = EXPECTED_AST_TAG.get(problem.target_misconception) if problem.target_misconception else None
    ast_matched = bool(expected_tag and any(expected_tag in s for s in buggy_ast_signals))

    # Update is_trap_case flags cleanly on returned problem
    updated_tcs = [
        tc.model_copy(update={"is_trap_case": (i in trap_indices)})
        for i, tc in enumerate(problem.test_cases)
    ]
    verified_problem = problem.model_copy(update={"test_cases": updated_tcs})

    return VerificationResult(
        is_valid=True,
        reason=f"Verified: canonical passed {len(updated_tcs)}/{len(updated_tcs)}; buggy trapped on {len(trap_indices)} case(s).",
        trap_case_indices=trap_indices,
        buggy_ast_matched=ast_matched,
    ), verified_problem


# ---------------------------------------------------------------------------
# 2. COUNTERFACTUAL TRAP GENERATOR WITH REJECTION SAMPLING + CACHE FALLBACK
# ---------------------------------------------------------------------------

class CounterfactualProblemGenerator:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: float = 45.0,
        use_llm: bool = True,
        cache_path: Path = DEFAULT_CACHE_PATH,
    ):
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "ollama")
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
        self.timeout_sec = timeout_sec
        self.use_llm = use_llm
        self.cache_path = cache_path
        self._client = (
            OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_sec)
            if use_llm
            else None
        )

    def _load_cached_fallback(
        self,
        target: MisconceptionID,
        exclude_titles: Optional[List[str]] = None,
    ) -> CodingProblem:
        excluded = {t.lower() for t in (exclude_titles or [])}
        with open(self.cache_path, "r", encoding="utf-8") as f:
            bank = json.load(f)

        candidates = bank.get(target.value, [])
        if not candidates:
            # Fallback to first available category if somehow empty
            candidates = next(iter(bank.values()))

        chosen = candidates[0]
        for item in candidates:
            if item["title"].lower() not in excluded:
                chosen = item
                break

        prob = CodingProblem(**chosen)
        res, verified_prob = verify_counterfactual_problem(prob)
        if not res.is_valid:
            raise RuntimeError(f"Cached problem {prob.problem_id} failed verification: {res.reason}")
        return verified_prob

    def _parse_llm_payload(
        self,
        raw: _LLMGeneratedProblem,
        target: MisconceptionID,
    ) -> Optional[CodingProblem]:
        parsed_tcs: List[TestCase] = []
        for rtc in raw.test_cases:
            try:
                args = json.loads(rtc.args_json)
                expected = json.loads(rtc.expected_json)
            except json.JSONDecodeError:
                return None
            if not isinstance(args, list):
                return None
            parsed_tcs.append(TestCase(args=args, expected=expected, is_trap_case=False))

        return CodingProblem(
            problem_id=f"gen_{target.value.lower()[:2]}_{uuid.uuid4().hex[:6]}",
            title=raw.title.strip(),
            prompt=raw.prompt.strip(),
            function_name=raw.function_name.strip(),
            starter_code=raw.starter_code.strip() + "\n",
            test_cases=parsed_tcs,
            target_misconception=target,
            canonical_solution=raw.canonical_solution.strip(),
            buggy_simulation=raw.buggy_simulation.strip(),
        )

    def _call_llm(self, system_prompt: str, user_prompt: str) -> Optional[_LLMGeneratedProblem]:
        if not self._client:
            return None

        schema = _LLMGeneratedProblem.model_json_schema()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Attempt 1: Grammar-constrained json_schema (Ollama & OpenAI)
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.4,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "counterfactual_problem",
                        "schema": schema,
                        "strict": True,
                    },
                },
            )
            content = resp.choices[0].message.content
            if content:
                return _LLMGeneratedProblem.model_validate_json(content)
        except Exception:
            pass

        # Attempt 2: json_object fallback
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.4,
                messages=messages,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            if content:
                return _LLMGeneratedProblem.model_validate_json(content)
        except Exception:
            return None

        return None

    def generate_targeted_problem(
        self,
        target: MisconceptionID,
        exclude_titles: Optional[List[str]] = None,
        max_retries: int = 2,
    ) -> GenerationOutcome:
        if target == MisconceptionID.NONE_CORRECT:
            target = MisconceptionID.M1_PREMATURE_RETURN

        rejection_log: List[str] = []

        if not self.use_llm:
            cached = self._load_cached_fallback(target, exclude_titles)
            return GenerationOutcome(
                problem=cached,
                verified_by_sandbox=True,
                used_cache=True,
                attempts=0,
                trap_case_count=sum(1 for tc in cached.test_cases if tc.is_trap_case),
                rejection_log=["LLM disabled; served verified cache."],
            )

        avoid_str = ", ".join(exclude_titles) if exclude_titles else "None"
        system_prompt = (
            "You are a Python curriculum engineer creating targeted diagnostic coding problems.\n"
            "Generate ONE small, pure-Python single-function problem (no input(), no imports) that isolates "
            "a specific student misconception.\n\n"
            "STRICT RULES:\n"
            "1. canonical_solution MUST pass ALL test_cases.\n"
            "2. buggy_simulation MUST be syntactically valid Python defining the exact same function_name, "
            "implementing ONLY the target misconception so it FAILS on at least one trap test case.\n"
            "3. Each test case's args_json MUST be a JSON array of positional arguments (e.g. '[[2, 4, 6], 4]' for 2 args, "
            "or '[[1, 2, 3]]' for 1 list arg). expected_json MUST be valid JSON.\n"
            "4. Never reuse these previous titles: " + avoid_str
        )

        last_feedback = ""
        for attempt in range(1, max_retries + 1):
            user_prompt = (
                f"TARGET MISCONCEPTION: {target.value}\n"
                f"DEFINITION: {MISCONCEPTION_DESCRIPTIONS[target]}\n"
                f"DESIGN RULE: {MISCONCEPTION_TRAP_GUIDES[target]}\n\n"
                "Create a fresh real-world theme (e.g., library books, cafe orders, temperatures, game scores) "
                "with 4 test cases (including at least 1 clear trap test case).\n"
                + (f"\nPREVIOUS ATTEMPT REJECTED BECAUSE: {last_feedback}\nFix that exact issue." if last_feedback else "")
            )

            raw = self._call_llm(system_prompt, user_prompt)
            if raw is None:
                reason = f"Attempt {attempt}: LLM call failed or returned invalid JSON."
                rejection_log.append(reason)
                last_feedback = reason
                continue

            candidate = self._parse_llm_payload(raw, target)
            if candidate is None:
                reason = f"Attempt {attempt}: test_cases args_json/expected_json was not valid JSON."
                rejection_log.append(reason)
                last_feedback = reason
                continue

            verif, verified_prob = verify_counterfactual_problem(candidate)
            if verif.is_valid:
                return GenerationOutcome(
                    problem=verified_prob,
                    verified_by_sandbox=True,
                    used_cache=False,
                    attempts=attempt,
                    trap_case_count=len(verif.trap_case_indices),
                    rejection_log=rejection_log,
                )

            reason = f"Attempt {attempt} rejected by sandbox: {verif.reason}"
            rejection_log.append(reason)
            last_feedback = verif.reason

        # All live retries failed verification -> seamlessly serve sandbox-verified cache
        cached = self._load_cached_fallback(target, exclude_titles)
        return GenerationOutcome(
            problem=cached,
            verified_by_sandbox=True,
            used_cache=True,
            attempts=max_retries,
            trap_case_count=sum(1 for tc in cached.test_cases if tc.is_trap_case),
            rejection_log=rejection_log,
        )