import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.schemas import CodingProblem, DiagnosisResult, MisconceptionID

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "pyroottrace.db"

ACTIVE_MISCONCEPTIONS: List[MisconceptionID] = [
    MisconceptionID.M1_PREMATURE_RETURN,
    MisconceptionID.M2_MUTATION_ALIASING,
    MisconceptionID.M3_BOUNDARY_OFF_BY_ONE,
    MisconceptionID.M4_INPLACE_NONETYPE,
    MisconceptionID.M5_ACCUMULATOR_RESET,
]


class MBKTConfig:
    """Interpretable parameters for inverted Misconception Bayesian Knowledge Tracing."""

    P_INIT = 0.30          # Initial prior belief that a misconception is active
    P_DETECT_GIVEN_BUG = 0.85   # P(observe bug signature | misconception active)
    P_SLIP_NO_BUG = 0.12        # P(observe bug signature by slip | misconception inactive)
    P_PASS_TRAP_GIVEN_BUG = 0.15  # P(pass trap-verified problem | misconception still active)
    P_PASS_NO_BUG = 0.92          # P(pass problem | misconception inactive)
    P_REMEDIATE_ON_PASS = 0.25    # Chance passing a targeted trap consolidates the fix
    MIN_BELIEF = 0.02             # Floor prevents permanent Bayesian lock-in
    MAX_BELIEF = 0.98             # Ceiling prevents permanent Bayesian lock-in
    REMEDIATION_THRESHOLD = 0.15  # Belief below this = misconception resolved
    ACTIVE_THRESHOLD = 0.45       # Belief above this = active misconception needing practice


def _clamp(val: float) -> float:
    return round(max(MBKTConfig.MIN_BELIEF, min(MBKTConfig.MAX_BELIEF, val)), 4)


def compute_mbkt_update(
    prior_beliefs: Dict[MisconceptionID, float],
    passed_all: bool,
    target_misconception: Optional[MisconceptionID],
    diagnosis: DiagnosisResult,
    had_syntax_error: bool = False,
) -> Dict[MisconceptionID, float]:
    """
    Pure functional Bayesian update over latent misconception states P(B_m).
      - Syntax error: no conceptual evidence -> beliefs unchanged.
      - Passed trap problem targeting m*: Bayes decrease + remediation transition.
      - Failed problem: Jeffrey's soft-evidence update weighted by classifier probability q_m.
    """
    updated = {m: _clamp(prior_beliefs.get(m, MBKTConfig.P_INIT)) for m in ACTIVE_MISCONCEPTIONS}

    if had_syntax_error:
        return updated

    if passed_all:
        if target_misconception and target_misconception in updated:
            p_b = updated[target_misconception]
            num = p_b * MBKTConfig.P_PASS_TRAP_GIVEN_BUG
            den = num + (1.0 - p_b) * MBKTConfig.P_PASS_NO_BUG
            posterior = num / den if den > 1e-9 else p_b
            # Apply learning/remediation transition after succeeding on a trap problem
            after_learn = posterior * (1.0 - MBKTConfig.P_REMEDIATE_ON_PASS)
            updated[target_misconception] = _clamp(after_learn)
        return updated

    # Failed submission -> soft Bayesian update weighted by classifier probability q_m
    for m in ACTIVE_MISCONCEPTIONS:
        q_m = float(diagnosis.probabilities.get(m, 0.0))
        if q_m < 0.25:
            continue
        p_b = updated[m]
        num = p_b * MBKTConfig.P_DETECT_GIVEN_BUG
        den = num + (1.0 - p_b) * MBKTConfig.P_SLIP_NO_BUG
        post_if_bug = num / den if den > 1e-9 else p_b
        # Jeffrey's conditioning: interpolate proportionally to diagnostic certainty q_m
        blended = (q_m * post_if_bug) + ((1.0 - q_m) * p_b)
        updated[m] = _clamp(blended)

    return updated


class StateStore:
    """Thread-safe SQLite store for M-BKT beliefs, problems, and submission history."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS problems (
                    problem_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    is_seed INTEGER NOT NULL DEFAULT 0,
                    target_misconception TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_beliefs (
                    user_id TEXT NOT NULL,
                    misconception_id TEXT NOT NULL,
                    belief REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, misconception_id)
                );

                CREATE TABLE IF NOT EXISTS submission_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    problem_id TEXT NOT NULL,
                    problem_title TEXT NOT NULL,
                    target_misconception TEXT,
                    passed_all INTEGER NOT NULL,
                    diagnosed_misconception TEXT NOT NULL,
                    diagnosis_confidence REAL NOT NULL,
                    beliefs_after_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # --- Problem Persistence ---

    def save_problem(self, problem: CodingProblem, is_seed: bool = False) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO problems
                (problem_id, title, is_seed, target_misconception, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    problem.problem_id,
                    problem.title,
                    1 if is_seed else 0,
                    problem.target_misconception.value if problem.target_misconception else None,
                    problem.model_dump_json(),
                    self._now_iso(),
                ),
            )

    def get_problem(self, problem_id: str) -> Optional[CodingProblem]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload_json FROM problems WHERE problem_id = ?", (problem_id,)
            ).fetchone()
        if not row:
            return None
        return CodingProblem.model_validate_json(row["payload_json"])

    def list_problems(self, seeds_only: bool = True) -> List[CodingProblem]:
        query = "SELECT payload_json FROM problems"
        if seeds_only:
            query += " WHERE is_seed = 1"
        query += " ORDER BY problem_id ASC"
        with self._conn() as conn:
            rows = conn.execute(query).fetchall()
        return [CodingProblem.model_validate_json(r["payload_json"]) for r in rows]

    # --- M-BKT User Belief Persistence ---

    def get_beliefs(self, user_id: str) -> Dict[MisconceptionID, float]:
        beliefs = {m: MBKTConfig.P_INIT for m in ACTIVE_MISCONCEPTIONS}
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT misconception_id, belief FROM user_beliefs WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        for r in rows:
            try:
                m = MisconceptionID(r["misconception_id"])
                if m in beliefs:
                    beliefs[m] = float(r["belief"])
            except ValueError:
                continue
        return beliefs

    def save_beliefs(self, user_id: str, beliefs: Dict[MisconceptionID, float]) -> None:
        now = self._now_iso()
        with self._conn() as conn:
            for m, val in beliefs.items():
                if m not in ACTIVE_MISCONCEPTIONS:
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO user_beliefs
                    (user_id, misconception_id, belief, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, m.value, _clamp(val), now),
                )

    def log_submission(
        self,
        user_id: str,
        problem: CodingProblem,
        passed_all: bool,
        diagnosis: DiagnosisResult,
        beliefs_after: Dict[MisconceptionID, float],
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO submission_logs (
                    user_id, problem_id, problem_title, target_misconception,
                    passed_all, diagnosed_misconception, diagnosis_confidence,
                    beliefs_after_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    problem.problem_id,
                    problem.title,
                    problem.target_misconception.value if problem.target_misconception else None,
                    1 if passed_all else 0,
                    diagnosis.primary_misconception.value,
                    float(diagnosis.confidence),
                    json.dumps({k.value: v for k, v in beliefs_after.items()}),
                    self._now_iso(),
                ),
            )

    def get_seen_titles(self, user_id: str) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT problem_title FROM submission_logs WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        return [r["problem_title"] for r in rows]

    def get_user_history(self, user_id: str, limit: int = 50) -> List[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, problem_id, problem_title, target_misconception,
                       passed_all, diagnosed_misconception, diagnosis_confidence,
                       beliefs_after_json, created_at
                FROM submission_logs
                WHERE user_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        history = []
        for r in rows:
            history.append(
                {
                    "attempt_id": r["id"],
                    "problem_id": r["problem_id"],
                    "problem_title": r["problem_title"],
                    "target_misconception": r["target_misconception"],
                    "passed_all": bool(r["passed_all"]),
                    "diagnosed_misconception": r["diagnosed_misconception"],
                    "diagnosis_confidence": r["diagnosis_confidence"],
                    "beliefs_after": json.loads(r["beliefs_after_json"]),
                    "created_at": r["created_at"],
                }
            )
        return history

    def reset_user(self, user_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM user_beliefs WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM submission_logs WHERE user_id = ?", (user_id,))


def classify_belief_statuses(
    beliefs: Dict[MisconceptionID, float],
) -> Tuple[List[MisconceptionID], List[MisconceptionID]]:
    """Split misconceptions into (active_needs_practice, remediated_mastered)."""
    active = [
        m for m, p in beliefs.items()
        if m in ACTIVE_MISCONCEPTIONS and p >= MBKTConfig.ACTIVE_THRESHOLD
    ]
    remediated = [
        m for m, p in beliefs.items()
        if m in ACTIVE_MISCONCEPTIONS and p <= MBKTConfig.REMEDIATION_THRESHOLD
    ]
    return active, remediated