from fastapi.testclient import TestClient

from backend.main import create_app


def test_full_multiturn_remediation_journey(tmp_path):
    app = create_app(db_path=tmp_path / "test_pyroottrace.db", use_llm=False)

    with TestClient(app) as client:
        # 1. Health & seeded problems check
        health = client.get("/health")
        assert health.status_code == 200
        problems = client.get("/problems").json()
        assert len(problems) >= 6  # seed_01 + 5 cached problems
        assert problems[0]["canonical_solution"] is None  # Solutions hidden from student list

        # 2. Attempt 1: Student submits buggy M1_PREMATURE_RETURN code on seed_01
        buggy_m1 = """
def has_target(nums, target):
    for n in nums:
        if n == target:
            return True
        else:
            return False
"""
        r1 = client.post(
            "/submit",
            json={"user_id": "student_demo", "problem_id": "seed_01", "student_code": buggy_m1},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["execution"]["passed_all"] is False
        assert d1["diagnosis"]["primary_misconception"] == "M1_PREMATURE_RETURN"
        m1_after_fail = d1["updated_mbkt_beliefs"]["M1_PREMATURE_RETURN"]
        assert m1_after_fail > 0.60
        assert d1["next_problem"] is not None
        assert d1["generation_xray"]["verified_by_sandbox"] is True
        print(
            f"[PASS] Attempt 1 (Buggy M1): P(M1) jumped 0.30 -> {m1_after_fail} | "
            f"Served trap: '{d1['next_problem']['title']}'"
        )

        # 3. Attempt 2: Student solves the dynamically served trap problem correctly!
        trap1 = d1["next_problem"]
        r2 = client.post(
            "/submit",
            json={
                "user_id": "student_demo",
                "problem_id": trap1["problem_id"],
                "student_code": trap1["canonical_solution"],
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["execution"]["passed_all"] is True
        m1_after_pass1 = d2["updated_mbkt_beliefs"]["M1_PREMATURE_RETURN"]
        assert 0.15 < m1_after_pass1 < m1_after_fail
        assert d2["next_problem"] is not None  # One pass isn't enough -> serves 2nd verification trap!
        print(
            f"[PASS] Attempt 2 (Passed Trap 1): P(M1) dropped {m1_after_fail} -> {m1_after_pass1} "
            f"(still > 0.15, verifying mastery)"
        )

        # 4. Attempt 3: Student passes the 2nd verification trap -> M1 Remediated!
        trap2 = d2["next_problem"]
        r3 = client.post(
            "/submit",
            json={
                "user_id": "student_demo",
                "problem_id": trap2["problem_id"],
                "student_code": trap2["canonical_solution"],
            },
        )
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["execution"]["passed_all"] is True
        m1_after_pass2 = d3["updated_mbkt_beliefs"]["M1_PREMATURE_RETURN"]
        assert m1_after_pass2 <= 0.15
        assert "M1_PREMATURE_RETURN" in d3["remediated_misconceptions"]
        assert d3["next_problem"] is None  # Fully remediated!
        print(
            f"[PASS] Attempt 3 (Passed Trap 2): P(M1) dropped {m1_after_pass1} -> {m1_after_pass2} "
            f"(<= 0.15 REMEDIATED!)"
        )

        # 5. Profile endpoint persists full 3-step trajectory across sessions
        prof = client.get("/profile/student_demo").json()
        assert prof["total_attempts"] == 3
        assert len(prof["history"]) == 3
        print("[PASS] SQLite profile persisted full 3-turn trajectory.")