import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.classifier import MisconceptionClassifier
from backend.generator import CounterfactualProblemGenerator
from backend.mbkt import (
    DEFAULT_DB_PATH,
    MBKTConfig,
    StateStore,
    classify_belief_statuses,
    compute_mbkt_update,
)
from backend.schemas import (
    CodingProblem,
    MisconceptionID,
    SubmissionRequest,
    SubmissionResponse,
)
from backend.tracer import run_and_trace

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED_PATH = DATA_DIR / "seed_problems.json"
CACHE_PATH = DATA_DIR / "verified_cache.json"
#from this
import uuid
from backend.schemas import TestCase

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class CustomAnalyzeRequest(BaseModel):
    user_id: str = "manual_tester"
    title: str = "Custom Sandbox Test"
    prompt: str = "Custom user-supplied Python function."
    function_name: str
    student_code: str
    test_cases: List[TestCase] = Field(..., min_length=1)
    generate_followup: bool = True
#first to this
class GenerationXRay(BaseModel):
    verified_by_sandbox: bool
    used_cache: bool
    attempts: int
    trap_case_count: int
    rejection_log: List[str] = Field(default_factory=list)


class DetailedSubmissionResponse(SubmissionResponse):
    """Extends SubmissionResponse with remediation status + Judge X-Ray telemetry."""

    active_misconceptions: List[MisconceptionID] = Field(default_factory=list)
    remediated_misconceptions: List[MisconceptionID] = Field(default_factory=list)
    generation_xray: Optional[GenerationXRay] = None


class UserProfileResponse(BaseModel):
    user_id: str
    beliefs: Dict[MisconceptionID, float]
    active_misconceptions: List[MisconceptionID]
    remediated_misconceptions: List[MisconceptionID]
    remediation_threshold: float = MBKTConfig.REMEDIATION_THRESHOLD
    total_attempts: int
    history: List[dict]


def _seed_initial_problems(store: StateStore) -> None:
    if SEED_PATH.exists():
        raw_seeds = json.loads(SEED_PATH.read_text(encoding="utf-8"))
        for item in raw_seeds:
            store.save_problem(CodingProblem(**item), is_seed=True)

    # Also register the 5 pre-verified cache problems so users can practice any M1-M5 directly
    if CACHE_PATH.exists():
        bank = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        for items in bank.values():
            for item in items:
                store.save_problem(CodingProblem(**item), is_seed=True)


def create_app(
    db_path: Path = DEFAULT_DB_PATH,
    use_llm: Optional[bool] = None,
) -> FastAPI:
    if use_llm is None:
        use_llm = os.getenv("PYROOTTRACE_USE_LLM", "true").lower() != "false"

    store = StateStore(db_path=db_path)
    classifier = MisconceptionClassifier(use_llm=use_llm)
    generator = CounterfactualProblemGenerator(use_llm=use_llm, cache_path=CACHE_PATH)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _seed_initial_problems(store)
        yield

    app = FastAPI(
        title="PyRootTrace API",
        description="Neuro-Symbolic Python Misconception Tutor with Counterfactual Trap Verification",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "llm_enabled": use_llm,
            "llm_model": classifier.model,
            "db_path": str(db_path),
        }

    @app.get("/problems", response_model=List[CodingProblem])
    def list_problems(include_solutions: bool = False):
        problems = store.list_problems(seeds_only=True)
        if include_solutions:
            return problems
        return [
            p.model_copy(update={"canonical_solution": None, "buggy_simulation": None})
            for p in problems
        ]

    @app.get("/problems/{problem_id}", response_model=CodingProblem)
    def get_problem(problem_id: str, include_solutions: bool = False):
        prob = store.get_problem(problem_id)
        if not prob:
            raise HTTPException(status_code=404, detail=f"Problem '{problem_id}' not found.")
        if include_solutions:
            return prob
        return prob.model_copy(update={"canonical_solution": None, "buggy_simulation": None})

    @app.post("/submit", response_model=DetailedSubmissionResponse)
    def submit_solution(req: SubmissionRequest):
        problem = store.get_problem(req.problem_id)
        if not problem:
            raise HTTPException(status_code=404, detail=f"Problem '{req.problem_id}' not found.")

        # 1. Execute student code inside AST + sys.settrace isolated sandbox
        exec_report = run_and_trace(req.student_code, problem)

        # 2. Diagnose root misconception (neuro-symbolic fusion + anti-spoiler guardrail)
        diagnosis = classifier.diagnose(problem, req.student_code, exec_report)

        # 3. Update cross-session M-BKT posterior beliefs in SQLite
        prior_beliefs = store.get_beliefs(req.user_id)
        updated_beliefs = compute_mbkt_update(
            prior_beliefs=prior_beliefs,
            passed_all=exec_report.passed_all,
            target_misconception=problem.target_misconception,
            diagnosis=diagnosis,
            had_syntax_error=bool(exec_report.syntax_error),
        )
        store.save_beliefs(req.user_id, updated_beliefs)
        store.log_submission(
            user_id=req.user_id,
            problem=problem,
            passed_all=exec_report.passed_all,
            diagnosis=diagnosis,
            beliefs_after=updated_beliefs,
        )

        active_list, remediated_list = classify_belief_statuses(updated_beliefs)

        # 4. Decide whether to generate a targeted Counterfactual Trap Problem
        next_target: Optional[MisconceptionID] = None
        if not exec_report.passed_all and not exec_report.syntax_error:
            # Failed logic test -> immediately target the diagnosed misconception (no direct answer!)
            next_target = diagnosis.primary_misconception
        elif exec_report.passed_all and problem.target_misconception:
            # Passed a targeted trap problem -> check if belief is still above 0.15 threshold
            target_m = problem.target_misconception
            if updated_beliefs.get(target_m, 0.0) > MBKTConfig.REMEDIATION_THRESHOLD:
                next_target = target_m

        next_problem: Optional[CodingProblem] = None
        gen_xray: Optional[GenerationXRay] = None

        if next_target and next_target != MisconceptionID.NONE_CORRECT:
            seen_titles = store.get_seen_titles(req.user_id)
            outcome = generator.generate_targeted_problem(
                target=next_target,
                exclude_titles=seen_titles,
                max_retries=2,
            )
            # Persist generated problem so the student can immediately submit to it next turn
            store.save_problem(outcome.problem, is_seed=False)
            next_problem = outcome.problem
            gen_xray = GenerationXRay(
                verified_by_sandbox=outcome.verified_by_sandbox,
                used_cache=outcome.used_cache,
                attempts=outcome.attempts,
                trap_case_count=outcome.trap_case_count,
                rejection_log=outcome.rejection_log,
            )

        return DetailedSubmissionResponse(
            execution=exec_report,
            diagnosis=diagnosis,
            updated_mbkt_beliefs=updated_beliefs,
            next_problem=next_problem,
            active_misconceptions=active_list,
            remediated_misconceptions=remediated_list,
            generation_xray=gen_xray,
        )

    @app.get("/profile/{user_id}", response_model=UserProfileResponse)
    def get_profile(user_id: str):
        beliefs = store.get_beliefs(user_id)
        active_list, remediated_list = classify_belief_statuses(beliefs)
        history = store.get_user_history(user_id)
        return UserProfileResponse(
            user_id=user_id,
            beliefs=beliefs,
            active_misconceptions=active_list,
            remediated_misconceptions=remediated_list,
            total_attempts=len(history),
            history=history,
        )

    @app.post("/profile/{user_id}/reset")
    def reset_profile(user_id: str):
        store.reset_user(user_id)
        return {"status": "reset", "user_id": user_id}
    #this from here
    @app.post("/analyze-custom", response_model=DetailedSubmissionResponse)
    def analyze_custom_code(req: CustomAnalyzeRequest):
        """Test ANY arbitrary Python function + custom test inputs without pre-registering."""
        custom_prob = CodingProblem(
            problem_id=f"custom_{uuid.uuid4().hex[:6]}",
            title=req.title,
            prompt=req.prompt,
            function_name=req.function_name,
            starter_code=f"def {req.function_name}(*args):\n    pass\n",
            test_cases=req.test_cases,
            target_misconception=None,
        )

        exec_report = run_and_trace(req.student_code, custom_prob)
        diagnosis = classifier.diagnose(custom_prob, req.student_code, exec_report)

        prior_beliefs = store.get_beliefs(req.user_id)
        updated_beliefs = compute_mbkt_update(
            prior_beliefs=prior_beliefs,
            passed_all=exec_report.passed_all,
            target_misconception=None,
            diagnosis=diagnosis,
            had_syntax_error=bool(exec_report.syntax_error),
        )
        store.save_beliefs(req.user_id, updated_beliefs)
        store.log_submission(req.user_id, custom_prob, exec_report.passed_all, diagnosis, updated_beliefs)

        active_list, remediated_list = classify_belief_statuses(updated_beliefs)
        next_problem: Optional[CodingProblem] = None
        gen_xray: Optional[GenerationXRay] = None

        if (
            req.generate_followup
            and not exec_report.passed_all
            and not exec_report.syntax_error
            and diagnosis.primary_misconception != MisconceptionID.NONE_CORRECT
        ):
            outcome = generator.generate_targeted_problem(
                target=diagnosis.primary_misconception,
                exclude_titles=store.get_seen_titles(req.user_id),
                max_retries=2,
            )
            store.save_problem(outcome.problem, is_seed=False)
            next_problem = outcome.problem
            gen_xray = GenerationXRay(
                verified_by_sandbox=outcome.verified_by_sandbox,
                used_cache=outcome.used_cache,
                attempts=outcome.attempts,
                trap_case_count=outcome.trap_case_count,
                rejection_log=outcome.rejection_log,
            )

        return DetailedSubmissionResponse(
            execution=exec_report,
            diagnosis=diagnosis,
            updated_mbkt_beliefs=updated_beliefs,
            next_problem=next_problem,
            active_misconceptions=active_list,
            remediated_misconceptions=remediated_list,
            generation_xray=gen_xray,
        )

    if FRONTEND_DIR.exists():
        app.frontend("/", directory=str(FRONTEND_DIR), fallback="index.html")

    return app
    return app


app = create_app()