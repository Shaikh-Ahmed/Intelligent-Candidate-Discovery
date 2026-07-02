"""Tests for honeypot detection logic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.honeypot_detector import detect_honeypot


def _make_candidate(**overrides):
    """Create a base candidate dict with optional overrides."""
    base = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Test User",
            "headline": "Software Engineer",
            "summary": "Experienced developer.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 7.0,
            "current_title": "Software Engineer",
            "current_company": "TechCo",
            "current_company_size": "201-500",
            "current_industry": "Software",
        },
        "career_history": [
            {
                "company": "TechCo",
                "title": "Software Engineer",
                "start_date": "2021-01-01",
                "end_date": None,
                "duration_months": 66,
                "is_current": True,
                "industry": "Software",
                "company_size": "201-500",
                "description": "Building backend systems.",
            },
            {
                "company": "StartupCo",
                "title": "Junior Developer",
                "start_date": "2019-01-01",
                "end_date": "2020-12-31",
                "duration_months": 24,
                "is_current": False,
                "industry": "Software",
                "company_size": "11-50",
                "description": "Full-stack development.",
            },
        ],
        "education": [
            {
                "institution": "IIT Bombay",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2015,
                "end_year": 2019,
                "grade": "8.5 CGPA",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "Python", "proficiency": "advanced", "endorsements": 15, "duration_months": 60},
            {"name": "ML", "proficiency": "intermediate", "endorsements": 8, "duration_months": 36},
        ],
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 85,
            "signup_date": "2025-06-01",
            "last_active_date": "2026-06-10",
            "open_to_work_flag": True,
            "profile_views_received_30d": 10,
            "applications_submitted_30d": 3,
            "recruiter_response_rate": 0.7,
            "avg_response_time_hours": 24,
            "skill_assessment_scores": {"Python": 78, "ML": 65},
            "connection_count": 200,
            "endorsements_received": 23,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 15, "max": 25},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 45,
            "search_appearance_30d": 50,
            "saved_by_recruiters_30d": 3,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.8,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }
    # Apply overrides
    for key, value in overrides.items():
        keys = key.split(".")
        obj = base
        for k in keys[:-1]:
            obj = obj[k]
        obj[keys[-1]] = value
    return base


class TestHoneypotDetector:
    """Tests for honeypot detection rules."""

    def test_normal_candidate_not_flagged(self):
        """A normal candidate should not be flagged as a honeypot."""
        candidate = _make_candidate()
        result = detect_honeypot(candidate)
        assert not result["is_honeypot"], f"Normal candidate flagged: {result['flags']}"

    def test_expert_zero_duration_flagged(self):
        """Candidate with expert proficiency on 0-month skills should be flagged."""
        candidate = _make_candidate()
        candidate["skills"] = [
            {"name": "Python", "proficiency": "expert", "endorsements": 50, "duration_months": 0},
            {"name": "ML", "proficiency": "expert", "endorsements": 30, "duration_months": 0},
            {"name": "NLP", "proficiency": "expert", "endorsements": 40, "duration_months": 0},
            {"name": "Deep Learning", "proficiency": "expert", "endorsements": 20, "duration_months": 0},
        ]
        result = detect_honeypot(candidate)
        assert result["is_honeypot"], f"Expert-zero-duration not flagged. Score: {result['anomaly_score']}"
        assert any("expert" in f.lower() or "skill" in f.lower() for f in result["flags"])

    def test_experience_math_mismatch(self):
        """Stated experience far exceeding career history should flag."""
        candidate = _make_candidate()
        candidate["profile"]["years_of_experience"] = 20.0  # But career is only ~7.5 years
        result = detect_honeypot(candidate)
        assert result["anomaly_score"] > 0, "Experience math mismatch not detected"

    def test_career_date_error(self):
        """End date before start date should flag."""
        candidate = _make_candidate()
        candidate["career_history"][1]["start_date"] = "2022-01-01"
        candidate["career_history"][1]["end_date"] = "2020-01-01"
        result = detect_honeypot(candidate)
        assert any("date" in f.lower() for f in result["flags"]), "Date error not detected"

    def test_duration_mismatch(self):
        """Stated duration wildly different from date math should flag."""
        candidate = _make_candidate()
        candidate["career_history"][1]["duration_months"] = 120  # 10 years, but dates span 2 years
        result = detect_honeypot(candidate)
        assert result["anomaly_score"] > 0, "Duration mismatch not detected"


def run_tests():
    """Simple test runner."""
    test = TestHoneypotDetector()
    tests = [m for m in dir(test) if m.startswith("test_")]

    passed = 0
    failed = 0
    for test_name in tests:
        try:
            getattr(test, test_name)()
            print(f"  PASS {test_name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL {test_name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  FAIL {test_name}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    print("Running honeypot detection tests...")
    success = run_tests()
    sys.exit(0 if success else 1)
