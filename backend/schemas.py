from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MisconceptionID(str, Enum):
    M1_PREMATURE_RETURN = "M1_PREMATURE_RETURN"
    M2_MUTATION_ALIASING = "M2_MUTATION_ALIASING"
    M3_BOUNDARY_OFF_BY_ONE = "M3_BOUNDARY_OFF_BY_ONE"
    M4_INPLACE_NONETYPE = "M4_INPLACE_NONETYPE"
    M5_ACCUMULATOR_RESET = "M5_ACCUMULATOR_RESET"
    NONE_CORRECT = "NONE_CORRECT"


MISCONCEPTION_DESCRIPTIONS: Dict[MisconceptionID, str] = {
    MisconceptionID.M1_PREMATURE_RETURN: (
        "Returning inside a loop during the first iteration instead of "
        "completing the full traversal before deciding the final result."
    ),
    MisconceptionID.M2_MUTATION_ALIASING: (
        "Modifying a list while iterating over it (skipping elements) or "
        "assigning b = a assuming it creates an independent copy."
    ),
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE: (
        "Misunderstanding exclusive upper bounds in range(start, stop) "
        "or list slicing arr[start:stop]."
    ),
    MisconceptionID.M4_INPLACE_NONETYPE: (
        "Assigning the return value of in-place mutating methods like "
        "list.sort()/append() (which return None), or printing instead of returning."
    ),
    MisconceptionID.M5_ACCUMULATOR_RESET: (
        "Initializing a counter, sum, or result list inside the loop body, "
        "resetting its accumulated state on every iteration."
    ),
    MisconceptionID.NONE_CORRECT: "No active misconception detected; solution passed.",
}

#here i added it
class TestCase(BaseModel):
    __test__ = False
    args: List[Any] = Field(..., description="Positional arguments passed to function")
    expected: Any = Field(..., description="Expected return value")
    is_trap_case: bool = Field(
        default=False,
        description="True if this input specifically exposes the target misconception",
    )


class CodingProblem(BaseModel):
    problem_id: str
    title: str
    prompt: str
    function_name: str
    starter_code: str
    test_cases: List[TestCase]
    target_misconception: Optional[MisconceptionID] = None
    canonical_solution: Optional[str] = None
    buggy_simulation: Optional[str] = None


class TraceStep(BaseModel):
    line_no: int
    code_line: str
    locals_snapshot: Dict[str, str]


class ExecutionReport(BaseModel):
    passed_all: bool
    syntax_error: Optional[str] = None
    runtime_error: Optional[str] = None
    timed_out: bool = False
    failed_test_index: Optional[int] = None
    failed_input: Optional[List[Any]] = None
    expected_output: Optional[Any] = None
    actual_output: Optional[Any] = None
    ast_signals: List[str] = Field(
        default_factory=list,
        description="Deterministic AST red flags extracted before calling LLM",
    )
    trace_steps: List[TraceStep] = Field(
        default_factory=list,
        description="Line-by-line local variable states on the first failing test",
    )


class DiagnosisResult(BaseModel):
    primary_misconception: MisconceptionID
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[MisconceptionID, float]
    evidence_line: Optional[int] = None
    socratic_nudge: str = Field(
        ...,
        description="Short conceptual question guiding the learner WITHOUT giving code",
    )


class SubmissionRequest(BaseModel):
    user_id: str
    problem_id: str
    student_code: str


class SubmissionResponse(BaseModel):
    execution: ExecutionReport
    diagnosis: DiagnosisResult
    updated_mbkt_beliefs: Dict[MisconceptionID, float]
    next_problem: Optional[CodingProblem] = None