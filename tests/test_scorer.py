"""Tests for the scoring engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scorer import score_candidate, _compute_skill_fit_score, _compute_behavioral_modifier


def _make_features(**overrides):
    """Create base features dict with overrides."""
    base = {
        "candidate_id": "CAND_0000001",
        "years_of_experience": 7.0,
        "career_count": 3,
        "avg_tenure_months": 28,
        "max_tenure_months": 48,
        "has_product_company_exp": True,
        "consulting_only": False,
        "must_have_skill_count": 4,
        "must_have_skill_total": 5,
        "nice_to_have_skill_count": 2,
        "total_skill_endorsements": 45,
        "avg_skill_proficiency": 0.65,
        "skill_count": 8,
        "is_keyword_stuffer": False,
        "is_non_relevant_primary": False,
        "has_ai_ml_title": True,
        "current_title_relevance": 1.0,
        "career_ai_title_count": 2,
        "has_production_ml": True,
        "career_progression": 0.8,
        "is_title_chaser": False,
        "highest_degree_score": 0.6,
        "cs_related_field": True,
        "institution_tier_score": 0.75,
        "is_india": True,
        "is_preferred_city": True,
        "willing_to_relocate": True,
        "profile_completeness": 0.85,
        "open_to_work": True,
        "response_rate": 0.7,
        "response_time_score": 0.8,
        "recency_score": 0.9,
        "notice_period_days": 30,
        "notice_period_score": 1.0,
        "github_score": 0.6,
        "interview_completion": 0.9,
        "verification_score": 1.0,
        "work_mode_compatible": True,
    }
    base.update(overrides)
    return base


class TestScorer:

    def test_ideal_candidate_scores_high(self):
        """An ideal candidate should score well above 0.5."""
        features = _make_features()
        result = score_candidate(features, semantic_similarity=0.85)
        assert result["final_score"] > 0.5, f"Ideal candidate score too low: {result['final_score']}"

    def test_honeypot_scores_zero(self):
        """A honeypot should score exactly 0."""
        features = _make_features()
        result = score_candidate(features, semantic_similarity=0.9, is_honeypot=True)
        assert result["final_score"] == 0.0, f"Honeypot score not zero: {result['final_score']}"
        assert result["is_honeypot"] is True

    def test_keyword_stuffer_penalized(self):
        """A keyword stuffer should score significantly lower than a genuine candidate."""
        genuine = _make_features()
        stuffer = _make_features(is_keyword_stuffer=True, has_ai_ml_title=False)

        r_genuine = score_candidate(genuine, semantic_similarity=0.8)
        r_stuffer = score_candidate(stuffer, semantic_similarity=0.8)

        assert r_genuine["final_score"] > r_stuffer["final_score"], \
            f"Stuffer not penalized: genuine={r_genuine['final_score']}, stuffer={r_stuffer['final_score']}"

    def test_consulting_only_penalized(self):
        """Consulting-only career should get a penalty."""
        normal = _make_features()
        consulting = _make_features(consulting_only=True)

        r_normal = score_candidate(normal, semantic_similarity=0.8)
        r_consulting = score_candidate(consulting, semantic_similarity=0.8)

        assert r_normal["final_score"] > r_consulting["final_score"], \
            "Consulting-only not penalized"

    def test_low_response_rate_reduces_score(self):
        """Low response rate should reduce behavioral modifier."""
        active = _make_features(response_rate=0.9)
        inactive = _make_features(response_rate=0.05)

        r_active = score_candidate(active, semantic_similarity=0.8)
        r_inactive = score_candidate(inactive, semantic_similarity=0.8)

        assert r_active["final_score"] > r_inactive["final_score"], \
            "Low response rate not reducing score"

    def test_experience_out_of_range(self):
        """Experience far outside 5-9yr band should score lower."""
        in_range = _make_features(years_of_experience=7.0)
        out_range = _make_features(years_of_experience=25.0)

        r_in = score_candidate(in_range, semantic_similarity=0.8)
        r_out = score_candidate(out_range, semantic_similarity=0.8)

        assert r_in["final_score"] > r_out["final_score"], \
            "Out-of-range experience not penalized"

    def test_score_components_present(self):
        """Score result should include all component scores."""
        features = _make_features()
        result = score_candidate(features, semantic_similarity=0.8)

        assert "components" in result
        expected_components = [
            "semantic_similarity", "skill_fit", "career_quality",
            "experience_fit", "location", "education",
        ]
        for comp in expected_components:
            assert comp in result["components"], f"Missing component: {comp}"

    def test_score_deterministic(self):
        """Same inputs should produce same score."""
        features = _make_features()
        r1 = score_candidate(features, semantic_similarity=0.75)
        r2 = score_candidate(features, semantic_similarity=0.75)
        assert r1["final_score"] == r2["final_score"], "Non-deterministic scoring"


def run_tests():
    """Simple test runner."""
    test = TestScorer()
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
    print("Running scorer tests...")
    success = run_tests()
    sys.exit(0 if success else 1)
