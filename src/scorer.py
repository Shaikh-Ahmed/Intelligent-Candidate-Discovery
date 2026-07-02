"""
Multi-Signal Scorer — The core ranking engine.
Combines semantic similarity with structured features and behavioral signals.
"""
import logging
import math
from typing import Any

from src import config
from src.utils import clamp, gaussian_score, timer

logger = logging.getLogger("redrob_ranker")


def _compute_skill_fit_score(features: dict) -> float:
    """
    Score based on skill match quality.
    Must-have skills weighted 3x, nice-to-have 1x.
    Keyword stuffers are penalized.
    """
    must_have = features.get("must_have_skill_count", 0)
    must_have_total = features.get("must_have_skill_total", 5)
    nice_to_have = features.get("nice_to_have_skill_count", 0)

    # Must-have ratio (0-1)
    must_ratio = must_have / max(must_have_total, 1)

    # Nice-to-have ratio (0-1, capped at 1)
    nice_ratio = min(nice_to_have / 3.0, 1.0)

    # Combined: must-have weighted 3x
    score = (must_ratio * 3.0 + nice_ratio * 1.0) / 4.0

    # Bonus for AI/ML title (confirms skills are real, not just listed)
    if features.get("has_ai_ml_title", False):
        score = min(score * 1.15, 1.0)

    # Penalty for keyword stuffer
    if features.get("is_keyword_stuffer", False):
        score *= 0.3  # Heavy penalty

    # Endorsement and proficiency boost
    endorsements = features.get("total_skill_endorsements", 0)
    avg_prof = features.get("avg_skill_proficiency", 0)

    # Small boost for high endorsements (social proof)
    endorsement_boost = min(endorsements / 200.0, 0.1)
    score = min(score + endorsement_boost, 1.0)

    return clamp(score)


def _compute_career_quality_score(features: dict) -> float:
    """
    Score based on career quality: title relevance, product-company
    experience, production ML, and career progression.
    """
    components = []

    # Current title relevance (biggest signal)
    title_score = 1.0 if features.get("has_ai_ml_title", False) else 0.2
    components.append(("title", title_score, 0.35))

    # Career history AI titles
    career_ai_count = features.get("career_ai_title_count", 0)
    career_ai_score = min(career_ai_count / 3.0, 1.0)
    components.append(("career_ai", career_ai_score, 0.20))

    # Product company experience
    product_score = 1.0 if features.get("has_product_company_exp", False) else 0.3
    components.append(("product_co", product_score, 0.20))

    # Production ML experience
    prod_ml_score = 1.0 if features.get("has_production_ml", False) else 0.1
    components.append(("prod_ml", prod_ml_score, 0.15))

    # Career progression
    progression = features.get("career_progression", 0.5)
    components.append(("progression", progression, 0.10))

    # Weighted sum
    total = sum(score * weight for _, score, weight in components)
    return clamp(total)


def _compute_experience_fit_score(features: dict) -> float:
    """
    Score based on years of experience fit.
    Uses Gaussian centered on the ideal range (5-9 years).
    """
    yoe = features.get("years_of_experience", 0)
    score = gaussian_score(
        yoe,
        config.EXPERIENCE_IDEAL_MIN,
        config.EXPERIENCE_IDEAL_MAX,
        sigma=3.0,
    )

    # Hard cutoffs
    if yoe < config.EXPERIENCE_HARD_MIN or yoe > config.EXPERIENCE_HARD_MAX:
        score *= 0.5

    # Career count reasonableness
    career_count = features.get("career_count", 0)
    if career_count == 0:
        score *= 0.3

    return clamp(score)


def _compute_location_score(features: dict) -> float:
    """
    Score based on location fit.
    Preferred: India, Tier-1 cities (Pune/Noida especially), willing to relocate.
    """
    is_india = features.get("is_india", False)
    is_preferred_city = features.get("is_preferred_city", False)
    willing_relocate = features.get("willing_to_relocate", False)

    if is_india and is_preferred_city:
        return 1.0
    elif is_india and willing_relocate:
        return 0.85
    elif is_india:
        return 0.7
    elif willing_relocate:
        return 0.4
    else:
        return 0.2


def _compute_education_score(features: dict) -> float:
    """
    Score based on education quality.
    CS-related field preferred, tier-1 institutions bonus.
    """
    degree = features.get("highest_degree_score", 0.3)
    cs_related = 1.0 if features.get("cs_related_field", False) else 0.5
    tier = features.get("institution_tier_score", 0.4)

    return clamp(degree * 0.4 + cs_related * 0.3 + tier * 0.3)


def _compute_behavioral_modifier(features: dict) -> float:
    """
    Compute the behavioral signal modifier (multiplicative).
    Range: BEH_MODIFIER_MIN to BEH_MODIFIER_MAX.
    """
    components = []

    # Recruiter response rate (critical signal)
    response_rate = features.get("response_rate", 0)
    components.append(response_rate * config.BEH_WEIGHT_RESPONSE_RATE)

    # Recency
    recency = features.get("recency_score", 0.5)
    components.append(recency * config.BEH_WEIGHT_RECENCY)

    # Open to work
    open_to_work = 1.0 if features.get("open_to_work", False) else 0.5
    components.append(open_to_work * config.BEH_WEIGHT_OPEN_TO_WORK)

    # Notice period
    notice = features.get("notice_period_score", 0.6)
    components.append(notice * config.BEH_WEIGHT_NOTICE_PERIOD)

    # Interview completion
    interview = features.get("interview_completion", 0.5)
    components.append(interview * config.BEH_WEIGHT_INTERVIEW_COMPLETION)

    # GitHub activity
    github = features.get("github_score", 0.3)
    components.append(github * config.BEH_WEIGHT_GITHUB)

    # Profile completeness
    completeness = features.get("profile_completeness", 0.5)
    components.append(completeness * config.BEH_WEIGHT_PROFILE_COMPLETENESS)

    # Verification
    verification = features.get("verification_score", 0.33)
    components.append(verification * config.BEH_WEIGHT_VERIFICATION)

    # Raw behavioral score (0-1)
    raw = sum(components)

    # Map to modifier range
    modifier = config.BEH_MODIFIER_MIN + raw * (config.BEH_MODIFIER_MAX - config.BEH_MODIFIER_MIN)
    return clamp(modifier, config.BEH_MODIFIER_MIN, config.BEH_MODIFIER_MAX)


def _compute_disqualifier_penalty(features: dict) -> float:
    """
    Compute penalty multiplier for JD disqualifiers.
    Returns 1.0 (no penalty) to 0.0 (complete disqualification).
    Multiple penalties stack multiplicatively.
    """
    penalty = 1.0

    # Consulting-only career
    if features.get("consulting_only", False):
        penalty *= config.PENALTY_CONSULTING_ONLY

    # Non-relevant primary expertise (CV/speech/robotics without NLP)
    if features.get("is_non_relevant_primary", False):
        penalty *= config.PENALTY_CV_SPEECH_ROBOTICS

    # Title chaser
    if features.get("is_title_chaser", False):
        penalty *= config.PENALTY_TITLE_CHASER

    # Keyword stuffer (already penalized in skill score, but additional global penalty)
    if features.get("is_keyword_stuffer", False):
        penalty *= 0.5

    return clamp(penalty)


def score_candidate(features: dict, semantic_similarity: float,
                    is_honeypot: bool = False) -> dict[str, Any]:
    """
    Score a single candidate using all signals.
    
    Args:
        features: Dict of extracted features for this candidate.
        semantic_similarity: FAISS cosine similarity score (0-1).
        is_honeypot: Whether this candidate was flagged as a honeypot.
    
    Returns:
        Dict with final_score, component scores, and breakdown.
    """
    if is_honeypot:
        return {
            "candidate_id": features.get("candidate_id", ""),
            "final_score": 0.0,
            "is_honeypot": True,
            "components": {},
            "disqualifier_penalty": 0.0,
            "behavioral_modifier": 0.0,
        }

    # Compute component scores
    skill_fit = _compute_skill_fit_score(features)
    career_quality = _compute_career_quality_score(features)
    experience_fit = _compute_experience_fit_score(features)
    location = _compute_location_score(features)
    education = _compute_education_score(features)
    behavioral = _compute_behavioral_modifier(features)
    disqualifier = _compute_disqualifier_penalty(features)

    # Normalize semantic similarity to 0-1 range
    sem_sim = clamp(semantic_similarity)

    # Weighted combination
    raw_score = (
        config.WEIGHT_SEMANTIC * sem_sim
        + config.WEIGHT_SKILL_FIT * skill_fit
        + config.WEIGHT_CAREER_QUALITY * career_quality
        + config.WEIGHT_EXPERIENCE_FIT * experience_fit
        + config.WEIGHT_LOCATION * location
        + config.WEIGHT_EDUCATION * education
        + config.WEIGHT_BEHAVIORAL * behavioral
    )

    # Apply behavioral modifier (multiplicative) and disqualifier penalty
    final_score = raw_score * behavioral * disqualifier

    # Clamp to reasonable range
    final_score = clamp(final_score, 0.0, 1.0)

    return {
        "candidate_id": features.get("candidate_id", ""),
        "final_score": round(final_score, 6),
        "is_honeypot": False,
        "components": {
            "semantic_similarity": round(sem_sim, 4),
            "skill_fit": round(skill_fit, 4),
            "career_quality": round(career_quality, 4),
            "experience_fit": round(experience_fit, 4),
            "location": round(location, 4),
            "education": round(education, 4),
        },
        "behavioral_modifier": round(behavioral, 4),
        "disqualifier_penalty": round(disqualifier, 4),
    }


@timer
def score_all_candidates(features_list: list[dict],
                         semantic_scores: dict[str, float],
                         honeypot_ids: set[str]) -> list[dict]:
    """
    Score all candidates and return sorted results.
    
    Args:
        features_list: List of feature dicts (one per candidate).
        semantic_scores: Dict of candidate_id -> semantic similarity score.
        honeypot_ids: Set of candidate_ids flagged as honeypots.
    
    Returns:
        List of score dicts sorted by final_score descending.
    """
    results = []

    for features in features_list:
        cid = features.get("candidate_id", "")
        sem_score = semantic_scores.get(cid, 0.0)
        is_hp = cid in honeypot_ids

        result = score_candidate(features, sem_score, is_hp)
        results.append(result)

    # Sort by final_score (exactly as it will appear in CSV) descending, then candidate_id ascending
    results.sort(key=lambda x: (-float(f"{x['final_score']:.4f}"), x["candidate_id"]))

    logger.info(
        f"Scoring complete: {len(results)} candidates. "
        f"Top score: {results[0]['final_score']:.4f}, "
        f"Bottom score: {results[-1]['final_score']:.4f}"
    )

    return results
