import json
import os
import re
from typing import Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from backend.schemas import (
    CodingProblem,
    DiagnosisResult,
    ExecutionReport,
    MISCONCEPTION_DESCRIPTIONS,
    MisconceptionID,
)

load_dotenv()

ACTIVE_MISCONCEPTIONS: List[MisconceptionID] = [
    MisconceptionID.M1_PREMATURE_RETURN,
    MisconceptionID.M2_MUTATION_ALIASING,
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE,
    MisconceptionID.M4_INPLACE_NONETYPE,
    MisconceptionID.M5_ACCUMULATOR_RESET,
]

# Vetted conceptual questions used if the LLM leaks code or is offline
SAFE_SOCRATIC_NUDGES: Dict[MisconceptionID, str] = {
    MisconceptionID.M1_PREMATURE_RETURN: (
        "Trace your loop on the first element of the failing input: "
        "how many items did your function actually inspect before stopping?"
    ),
    MisconceptionID.M2_MUTATION_ALIASING: (
        "Look closely at what happens to the list positions or shared variable "
        "names while your code runs—does changing one change what the loop sees next?"
    ),
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE: (
        "Check the very first and very last index your code visits on the failing "
        "test—is the stopping boundary included or excluded?"
    ),
    MisconceptionID.M4_INPLACE_NONETYPE: (
        "Check what value your function actually sends back to its caller—does "
        "the operation you called hand back a new value, or change data in place?"
    ),
    MisconceptionID.M5_ACCUMULATOR_RESET: (
        "Watch your tracking variable across consecutive loop iterations in the "
        "trace—is its previous value being kept or wiped out each step?"
    ),
}

# Patterns that indicate the LLM tried to give away Python syntax or the direct fix
SPOILER_PATTERNS = [
    r"```",
    r"`[^`]+`",
    r"\b(def |return |for |while |range\(|sorted\(|\.copy\(\)|\.sort\(\)|\.append\(\)|\[\:\]|print\()",
    r"\b(outside the loop|before the loop|move .* outside|replace .* with|change .* to|instead of)\b",
]


class _LLMDiagnosisPayload(BaseModel):
    """Flat schema compatible with strict json_schema decoding in Ollama & OpenAI."""

    primary_misconception: str = Field(
        ...,
        description=(
            "One of: M1_PREMATURE_RETURN, M2_MUTATION_ALIASING, "
            "M3_BOUNDARY_OFF_BY_ONE, M4_INPLACE_NONETYPE, M5_ACCUMULATOR_RESET"
        ),
    )
    p_m1_premature_return: float = Field(..., ge=0.0, le=1.0)
    p_m2_mutation_aliasing: float = Field(..., ge=0.0, le=1.0)
    p_m3_boundary_off_by_one: float = Field(..., ge=0.0, le=1.0)
    p_m4_inplace_nonetype: float = Field(..., ge=0.0, le=1.0)
    p_m5_accumulator_reset: float = Field(..., ge=0.0, le=1.0)
    evidence_line: Optional[int] = Field(
        default=None, description="1-indexed line number in student code causing the bug"
    )
    socratic_nudge: str = Field(
        ...,
        description="One short conceptual question (<28 words) with ZERO code or fix instructions.",
    )


def _normalize_probs(raw: Dict[MisconceptionID, float]) -> Dict[MisconceptionID, float]:
    cleaned = {m: max(0.0, float(raw.get(m, 0.0))) for m in ACTIVE_MISCONCEPTIONS}
    total = sum(cleaned.values())
    if total <= 1e-9:
        uniform = round(1.0 / len(ACTIVE_MISCONCEPTIONS), 4)
        return {m: uniform for m in ACTIVE_MISCONCEPTIONS}
    normalized = {m: round(v / total, 4) for m, v in cleaned.items()}
    # Fix tiny rounding drift so sum == 1.0 exactly
    drift = round(1.0 - sum(normalized.values()), 4)
    top_key = max(normalized, key=normalized.get)
    normalized[top_key] = round(max(0.0, normalized[top_key] + drift), 4)
    return normalized


def _extract_ast_priors(report: ExecutionReport) -> Dict[MisconceptionID, float]:
    """Convert deterministic AST & runtime trace signals into soft evidence weights."""
    scores: Dict[MisconceptionID, float] = {m: 0.05 for m in ACTIVE_MISCONCEPTIONS}
    for sig in report.ast_signals:
        if "M1_PREMATURE_RETURN" in sig:
            scores[MisconceptionID.M1_PREMATURE_RETURN] += 0.85
        if "M2_MUTATION_ALIASING" in sig or "RUNTIME_M2_INPUT_MUTATED" in sig:
            scores[MisconceptionID.M2_MUTATION_ALIASING] += 0.85
        if "M3_BOUNDARY_CHECK" in sig:
            # Weak signal alone (many valid solutions use range/slice); stronger with IndexError
            scores[MisconceptionID.M3_BOUNDARY_OFF_BY_ONE] += 0.30
        if "M4_INPLACE_NONETYPE" in sig or "RUNTIME_M4_PRINT_INSTEAD_OF_RETURN" in sig:
            scores[MisconceptionID.M4_INPLACE_NONETYPE] += 0.90
        if "M5_ACCUMULATOR_RESET" in sig:
            scores[MisconceptionID.M5_ACCUMULATOR_RESET] += 0.85

    if report.runtime_error and "IndexError" in report.runtime_error:
        scores[MisconceptionID.M3_BOUNDARY_OFF_BY_ONE] += 0.70

    if report.actual_output is None and report.expected_output is not None and not report.runtime_error:
        scores[MisconceptionID.M4_INPLACE_NONETYPE] += 0.45

    return _normalize_probs(scores)


def _extract_first_signal_line(report: ExecutionReport) -> Optional[int]:
    for sig in report.ast_signals:
        match = re.search(r"line (\d+)", sig)
        if match:
            return int(match.group(1))
    if report.trace_steps:
        last_line = report.trace_steps[-1].line_no
        return last_line if last_line > 0 else None
    return None


def _enforce_anti_spoiler(nudge: str, misconception: MisconceptionID) -> str:
    """Block any LLM hint that leaks Python syntax, code tokens, or direct fix steps."""
    text = (nudge or "").strip()
    if not text or len(text.split()) > 35:
        return SAFE_SOCRATIC_NUDGES[misconception]
    for pattern in SPOILER_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return SAFE_SOCRATIC_NUDGES[misconception]
    return text


def _build_numbered_code(code: str) -> str:
    return "\n".join(f"{i:2d} | {line}" for i, line in enumerate(code.splitlines(), start=1))


def _format_trace_summary(report: ExecutionReport) -> str:
    if not report.trace_steps:
        return "(no execution trace captured)"
    lines = []
    for step in report.trace_steps[:25]:
        if step.line_no == -1:
            lines.append(f"    {step.code_line}")
        else:
            lines.append(
                f"Line {step.line_no}: `{step.code_line}` -> locals={step.locals_snapshot}"
            )
    return "\n".join(lines)


class MisconceptionClassifier:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: float = 15.0,
        use_llm: bool = True,
    ):
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "ollama")
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
        self.timeout_sec = timeout_sec
        self.use_llm = use_llm
        self._client = (
            OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_sec)
            if use_llm
            else None
        )

    def _call_llm(self, system_prompt: str, user_prompt: str) -> Optional[_LLMDiagnosisPayload]:
        if not self._client:
            return None

        schema = _LLMDiagnosisPayload.model_json_schema()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Attempt 1: Grammar-constrained json_schema (supported by local Ollama & OpenAI)
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "misconception_diagnosis",
                        "schema": schema,
                        "strict": True,
                    },
                },
            )
            content = resp.choices[0].message.content
            if content:
                return _LLMDiagnosisPayload.model_validate_json(content)
        except Exception:
            pass

        # Attempt 2: Broadly supported json_object fallback (works on Groq / OpenRouter / Cloud)
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=messages,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            if content:
                return _LLMDiagnosisPayload.model_validate_json(content)
        except Exception:
            return None

        return None

    def diagnose(
        self,
        problem: CodingProblem,
        student_code: str,
        report: ExecutionReport,
    ) -> DiagnosisResult:
        # Short-circuit 1: Student passed all tests
        if report.passed_all:
            probs = {m: 0.0 for m in ACTIVE_MISCONCEPTIONS}
            probs[MisconceptionID.NONE_CORRECT] = 1.0
            return DiagnosisResult(
                primary_misconception=MisconceptionID.NONE_CORRECT,
                confidence=1.0,
                probabilities=probs,
                evidence_line=None,
                socratic_nudge="All tests passed cleanly. Nice work tracing the logic all the way through.",
            )

        # Short-circuit 2: Syntax error (not a conceptual runtime bug yet)
        if report.syntax_error:
            uniform = _normalize_probs({m: 1.0 for m in ACTIVE_MISCONCEPTIONS})
            top = MisconceptionID.M3_BOUNDARY_OFF_BY_ONE
            return DiagnosisResult(
                primary_misconception=top,
                confidence=0.2,
                probabilities=uniform,
                evidence_line=_extract_first_signal_line(report),
                socratic_nudge=(
                    f"Python could not parse your code yet ({report.syntax_error}). "
                    "Fix the syntax punctuation or indentation first so we can trace your logic."
                ),
            )

        ast_priors = _extract_ast_priors(report)
        has_strong_ast_signal = max(ast_priors.values()) >= 0.55

        taxonomy_text = "\n".join(
            f"- {m.value}: {MISCONCEPTION_DESCRIPTIONS[m]}" for m in ACTIVE_MISCONCEPTIONS
        )

        system_prompt = (
            "You are a Python pedagogy researcher diagnosing a student's root cognitive misconception.\n"
            "Classify the bug into the 5 categories below using the AST signals and runtime variable trace.\n"
            f"{taxonomy_text}\n\n"
            "STRICT RULES:\n"
            "1. Return ONLY valid JSON matching the requested schema.\n"
            "2. Assign probabilities p_m1..p_m5 between 0.0 and 1.0 reflecting likelihood.\n"
            "3. In socratic_nudge, write ONE short conceptual question (<25 words) pointing the student "
            "to inspect their logic on the failing input. NEVER write code, variable fixes, or say "
            "'move X outside the loop' or 'use sorted()'."
        )

        user_prompt = (
            f"PROBLEM: {problem.title}\n{problem.prompt}\n\n"
            f"STUDENT CODE (with line numbers):\n{_build_numbered_code(student_code)}\n\n"
            f"FAILED TEST INPUT: {report.failed_input}\n"
            f"EXPECTED OUTPUT: {report.expected_output}\n"
            f"ACTUAL OUTPUT: {report.actual_output}\n"
            f"RUNTIME ERROR: {report.runtime_error}\n\n"
            f"DETERMINISTIC AST & RUNTIME SIGNALS:\n"
            f"{json.dumps(report.ast_signals, indent=2)}\n\n"
            f"EXECUTION TRACE:\n{_format_trace_summary(report)}\n\n"
            "Respond strictly as JSON."
        )

        llm_out = self._call_llm(system_prompt, user_prompt)

        if llm_out is None:
            # Graceful fallback: deterministic AST + trace diagnosis (never crashes demo)
            primary = max(ast_priors, key=ast_priors.get)
            return DiagnosisResult(
                primary_misconception=primary,
                confidence=ast_priors[primary],
                probabilities=ast_priors,
                evidence_line=_extract_first_signal_line(report),
                socratic_nudge=SAFE_SOCRATIC_NUDGES[primary],
            )

        llm_probs = _normalize_probs(
            {
                MisconceptionID.M1_PREMATURE_RETURN: llm_out.p_m1_premature_return,
                MisconceptionID.M2_MUTATION_ALIASING: llm_out.p_m2_mutation_aliasing,
                MisconceptionID.M3_BOUNDARY_OFF_BY_ONE: llm_out.p_m3_boundary_off_by_one,
                MisconceptionID.M4_INPLACE_NONETYPE: llm_out.p_m4_inplace_nonetype,
                MisconceptionID.M5_ACCUMULATOR_RESET: llm_out.p_m5_accumulator_reset,
            }
        )

        # Hybrid Neuro-Symbolic Fusion: weight AST priors higher when structural proof is strong
        ast_weight = 0.45 if has_strong_ast_signal else 0.15
        llm_weight = 1.0 - ast_weight

        fused_probs = _normalize_probs(
            {
                m: (llm_weight * llm_probs[m]) + (ast_weight * ast_priors[m])
                for m in ACTIVE_MISCONCEPTIONS
            }
        )

        primary = max(fused_probs, key=fused_probs.get)
        safe_nudge = _enforce_anti_spoiler(llm_out.socratic_nudge, primary)
        evidence_line = llm_out.evidence_line or _extract_first_signal_line(report)

        return DiagnosisResult(
            primary_misconception=primary,
            confidence=fused_probs[primary],
            probabilities=fused_probs,
            evidence_line=evidence_line,
            socratic_nudge=safe_nudge,
        )