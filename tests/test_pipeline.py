"""End-to-end pipeline test using sample data."""
import sys
import json
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.candidate_loader import load_all_candidates
from src.feature_engineer import extract_features
from src.honeypot_detector import detect_honeypot
from src.text_builder import build_candidate_text
from src.jd_parser import JDRequirements


class TestPipeline:

    def setup(self):
        """Load sample data."""
        sample_path = config.SAMPLE_CANDIDATES_JSON
        if sample_path.exists():
            self.candidates = load_all_candidates(sample_path)
        else:
            self.candidates = []

    def test_sample_data_loads(self):
        """Sample candidates should load successfully."""
        assert len(self.candidates) > 0, "No sample candidates loaded"
        assert len(self.candidates) == 50, f"Expected 50, got {len(self.candidates)}"

    def test_candidate_has_required_fields(self):
        """Each candidate should have all required fields."""
        required = ["candidate_id", "profile", "career_history", "education", "skills", "redrob_signals"]
        for c in self.candidates[:5]:
            for field in required:
                assert field in c, f"Missing field '{field}' in {c.get('candidate_id', 'unknown')}"

    def test_feature_extraction_works(self):
        """Feature extraction should produce valid output for each candidate."""
        for c in self.candidates[:5]:
            features = extract_features.__wrapped__(c)
            assert "candidate_id" in features
            assert "years_of_experience" in features
            assert "must_have_skill_count" in features
            assert "response_rate" in features

    def test_honeypot_detection_runs(self):
        """Honeypot detection should run without errors."""
        for c in self.candidates[:10]:
            result = detect_honeypot(c)
            assert "candidate_id" in result
            assert "is_honeypot" in result
            assert "anomaly_score" in result
            assert isinstance(result["flags"], list)

    def test_text_building_produces_content(self):
        """Text builder should produce non-empty text for each candidate."""
        for c in self.candidates[:5]:
            text = build_candidate_text(c)
            assert len(text) > 50, f"Text too short for {c['candidate_id']}: {len(text)} chars"

    def test_jd_requirements_structure(self):
        """JD requirements should have valid structure."""
        jd = JDRequirements()
        assert len(jd.must_have_skills) > 0
        assert len(jd.disqualifiers) > 0
        assert jd.experience_range[0] < jd.experience_range[1]
        assert len(jd.key_phrases_for_embedding) > 0

    def test_candidate_ids_unique(self):
        """All candidate IDs should be unique."""
        ids = [c["candidate_id"] for c in self.candidates]
        assert len(ids) == len(set(ids)), "Duplicate candidate IDs found"

    def test_candidate_id_format(self):
        """Candidate IDs should match CAND_XXXXXXX format."""
        import re
        pattern = re.compile(r"^CAND_\d{7}$")
        for c in self.candidates:
            assert pattern.match(c["candidate_id"]), f"Bad ID format: {c['candidate_id']}"


def run_tests():
    """Simple test runner."""
    test = TestPipeline()
    test.setup()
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
    print("Running pipeline tests...")
    success = run_tests()
    sys.exit(0 if success else 1)
