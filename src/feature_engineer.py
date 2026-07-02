"""
Feature Engineer — Extract numerical features from candidate profiles.
Produces a structured feature set per candidate for the scoring engine.
"""
import logging
import math
from datetime import date, datetime
from typing import Any

from src import config
from src.utils import (
    normalize_text, parse_date, days_between, safe_div, clamp, timer,
)

logger = logging.getLogger("redrob_ranker")

# Reference date for recency calculations
REFERENCE_DATE = date(2026, 6, 15)


def _proficiency_to_score(proficiency: str) -> float:
    """Convert proficiency level to numeric score."""
    mapping = {"beginner": 0.25, "intermediate": 0.50, "advanced": 0.75, "expert": 1.0}
    return mapping.get(normalize_text(proficiency), 0.0)


def _degree_to_score(degree: str) -> float:
    """Convert degree level to numeric score."""
    d = normalize_text(degree)
    if any(k in d for k in ["phd", "ph.d", "doctorate"]):
        return 1.0
    if any(k in d for k in ["m.tech", "mtech", "m.s", "ms", "m.e", "master", "mba"]):
        return 0.8
    if any(k in d for k in ["b.tech", "btech", "b.e", "b.s", "bachelor", "bca", "bsc"]):
        return 0.6
    if any(k in d for k in ["diploma", "associate"]):
        return 0.4
    return 0.3


def _tier_to_score(tier: str) -> float:
    """Convert institution tier to numeric score."""
    mapping = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.5, "tier_4": 0.3, "unknown": 0.4}
    return mapping.get(normalize_text(tier), 0.4)


def _is_cs_related(field_of_study: str) -> bool:
    """Check if field of study is CS/IT/data related."""
    f = normalize_text(field_of_study)
    keywords = [
        "computer", "software", "information technology", "it",
        "data science", "artificial intelligence", "machine learning",
        "electrical", "electronics", "ece", "eee", "mathematics",
        "statistics", "computational",
    ]
    return any(k in f for k in keywords)


def _is_consulting_company(company: str) -> bool:
    """Check if a company is a consulting/services firm (JD disqualifier)."""
    c = normalize_text(company)
    return any(cons in c for cons in config.CONSULTING_COMPANIES)


def _is_product_company(company: str, industry: str) -> bool:
    """Heuristic: check if likely a product company."""
    c = normalize_text(company)
    i = normalize_text(industry)
    # Known non-product indicators
    if _is_consulting_company(company):
        return False
    if i in ["it services", "consulting", "staffing", "outsourcing"]:
        return False
    # Product company indicators
    product_industries = [
        "saas", "software", "fintech", "edtech", "healthtech",
        "e-commerce", "ecommerce", "gaming", "social media",
        "ai", "machine learning", "data analytics", "product",
    ]
    return any(p in i for p in product_industries) or any(p in c for p in product_industries)


def _has_ai_ml_title(title: str) -> bool:
    """Check if a job title is AI/ML relevant."""
    t = normalize_text(title)
    return any(ai_title in t for ai_title in config.AI_ML_TITLES)


def _has_production_ml_in_description(description: str) -> bool:
    """Check if career description mentions production ML work."""
    d = normalize_text(description)
    production_keywords = [
        "production", "deployed", "shipped", "launched", "served",
        "real-time", "realtime", "inference", "model serving",
        "api", "endpoint", "microservice", "pipeline",
        "a/b test", "ab test", "evaluation", "metrics",
        "ranking", "recommendation", "search", "retrieval",
        "embeddings", "vector", "mlops", "ci/cd",
    ]
    ml_keywords = [
        "machine learning", "ml", "deep learning", "neural",
        "transformer", "bert", "gpt", "llm", "nlp",
        "model", "training", "fine-tun", "embedding",
    ]
    has_production = any(k in d for k in production_keywords)
    has_ml = any(k in d for k in ml_keywords)
    return has_production and has_ml


def _match_skills(candidate_skills: list[dict],
                  skill_groups: dict[str, list[str]]) -> dict[str, bool]:
    """Match candidate skills against skill group definitions."""
    candidate_skill_names = {normalize_text(s["name"]) for s in candidate_skills}
    # Also check profile text (headline, summary) via the skill names
    matches = {}
    for group_name, keywords in skill_groups.items():
        matched = any(
            any(kw in cs for kw in keywords)
            for cs in candidate_skill_names
        )
        matches[group_name] = matched
    return matches


def _check_keyword_stuffer(candidate: dict) -> bool:
    """
    Detect keyword-stuffer candidates.
    Red flags: many AI keywords in skills but non-AI title and career.
    """
    skills = candidate.get("skills", [])
    title = normalize_text(candidate.get("profile", {}).get("current_title", ""))
    career = candidate.get("career_history", [])

    # Count AI-related skills
    ai_skill_keywords = set()
    for group_keywords in config.MUST_HAVE_SKILL_GROUPS.values():
        ai_skill_keywords.update(group_keywords)

    ai_skill_count = 0
    for s in skills:
        s_name = normalize_text(s["name"])
        if any(kw in s_name for kw in ai_skill_keywords):
            ai_skill_count += 1

    # Check if title is AI/ML related
    title_is_ai = _has_ai_ml_title(title)

    # Check if any career description mentions AI/ML production work
    career_has_ml = any(
        _has_production_ml_in_description(role.get("description", ""))
        for role in career
    )

    # Keyword stuffer: many AI skills but no AI title and no ML in career
    if ai_skill_count >= 6 and not title_is_ai and not career_has_ml:
        return True

    return False


def _check_non_relevant_primary(candidate: dict) -> bool:
    """Check if candidate's primary expertise is CV/speech/robotics without NLP."""
    title = normalize_text(candidate.get("profile", {}).get("current_title", ""))
    headline = normalize_text(candidate.get("profile", {}).get("headline", ""))
    skills = candidate.get("skills", [])

    # Check if primary domain is non-relevant
    is_non_relevant = any(
        nr in title or nr in headline
        for nr in config.NON_RELEVANT_PRIMARY
    )

    if not is_non_relevant:
        return False

    # Check if they also have NLP/IR skills
    nlp_keywords = ["nlp", "natural language", "text", "information retrieval",
                     "search", "retrieval", "ranking", "recommendation"]
    has_nlp = any(
        any(kw in normalize_text(s["name"]) for kw in nlp_keywords)
        for s in skills
    )

    return not has_nlp  # Non-relevant only if they DON'T also have NLP


@timer
def extract_features(candidate: dict) -> dict[str, Any]:
    """
    Extract all numerical features from a single candidate profile.
    Returns a flat dictionary of feature_name -> value.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    education = candidate.get("education", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    features = {"candidate_id": candidate["candidate_id"]}

    # ---- Experience Features ----
    yoe = profile.get("years_of_experience", 0)
    features["years_of_experience"] = yoe
    features["career_count"] = len(career)

    tenures = [r.get("duration_months", 0) for r in career]
    features["avg_tenure_months"] = safe_div(sum(tenures), len(tenures)) if tenures else 0
    features["max_tenure_months"] = max(tenures) if tenures else 0
    features["min_tenure_months"] = min(tenures) if tenures else 0

    # Product company experience
    features["has_product_company_exp"] = any(
        _is_product_company(r.get("company", ""), r.get("industry", ""))
        for r in career
    )

    # Consulting-only career
    features["consulting_only"] = (
        len(career) > 0
        and all(_is_consulting_company(r.get("company", "")) for r in career)
    )

    # ---- Skills Match Features ----
    must_have_matches = _match_skills(skills, config.MUST_HAVE_SKILL_GROUPS)
    nice_to_have_matches = _match_skills(skills, config.NICE_TO_HAVE_SKILL_GROUPS)

    features["must_have_skill_count"] = sum(must_have_matches.values())
    features["must_have_skill_total"] = len(config.MUST_HAVE_SKILL_GROUPS)
    features["nice_to_have_skill_count"] = sum(nice_to_have_matches.values())

    # Skill detail features
    total_endorsements = sum(s.get("endorsements", 0) for s in skills)
    features["total_skill_endorsements"] = total_endorsements
    avg_prof = safe_div(
        sum(_proficiency_to_score(s.get("proficiency", "")) for s in skills),
        len(skills)
    ) if skills else 0
    features["avg_skill_proficiency"] = avg_prof
    features["skill_count"] = len(skills)

    # Keyword stuffer detection
    features["is_keyword_stuffer"] = _check_keyword_stuffer(candidate)

    # Non-relevant primary expertise
    features["is_non_relevant_primary"] = _check_non_relevant_primary(candidate)

    # ---- Career Quality Features ----
    current_title = profile.get("current_title", "")
    features["has_ai_ml_title"] = _has_ai_ml_title(current_title)
    features["current_title_relevance"] = 1.0 if _has_ai_ml_title(current_title) else 0.0

    # Check career history for AI/ML titles
    features["career_ai_title_count"] = sum(
        1 for r in career if _has_ai_ml_title(r.get("title", ""))
    )

    # Production ML in descriptions
    features["has_production_ml"] = any(
        _has_production_ml_in_description(r.get("description", ""))
        for r in career
    )

    # Career progression (do they show growth?)
    if len(career) >= 2:
        # Simple heuristic: seniority keywords in recent vs older roles
        senior_keywords = ["senior", "lead", "principal", "staff", "head", "director", "vp"]
        recent_title = normalize_text(career[0].get("title", ""))
        oldest_title = normalize_text(career[-1].get("title", ""))
        recent_senior = any(k in recent_title for k in senior_keywords)
        oldest_senior = any(k in oldest_title for k in senior_keywords)
        features["career_progression"] = 1.0 if recent_senior and not oldest_senior else 0.5
    else:
        features["career_progression"] = 0.5

    # Title chaser detection (avg tenure < 18 months across 3+ roles)
    features["is_title_chaser"] = (
        len(career) >= 3
        and features["avg_tenure_months"] < 18
    )

    # ---- Education Features ----
    if education:
        best_degree = max(education, key=lambda e: _degree_to_score(e.get("degree", "")))
        features["highest_degree_score"] = _degree_to_score(best_degree.get("degree", ""))
        features["cs_related_field"] = any(
            _is_cs_related(e.get("field_of_study", "")) for e in education
        )
        best_tier = min(
            (_tier_to_score(e.get("tier", "unknown")) for e in education),
            default=0.4
        )
        # Actually we want the highest tier score
        best_tier = max(
            (_tier_to_score(e.get("tier", "unknown")) for e in education),
            default=0.4
        )
        features["institution_tier_score"] = best_tier
    else:
        features["highest_degree_score"] = 0.3
        features["cs_related_field"] = False
        features["institution_tier_score"] = 0.4

    # ---- Location Features ----
    location = normalize_text(profile.get("location", ""))
    country = normalize_text(profile.get("country", ""))
    features["is_india"] = "india" in country
    features["is_preferred_city"] = any(
        city in location for city in config.PREFERRED_CITIES
    )
    features["willing_to_relocate"] = signals.get("willing_to_relocate", False)

    # ---- Behavioral Features (Redrob Signals) ----
    features["profile_completeness"] = signals.get("profile_completeness_score", 0) / 100.0
    features["open_to_work"] = signals.get("open_to_work_flag", False)
    features["response_rate"] = signals.get("recruiter_response_rate", 0)

    # Response time (lower is better)
    avg_resp_hours = signals.get("avg_response_time_hours", 999)
    features["response_time_score"] = clamp(1.0 - (avg_resp_hours / 168.0))  # 168h = 1 week

    # Recency
    last_active = parse_date(signals.get("last_active_date"))
    if last_active:
        days_inactive = (REFERENCE_DATE - last_active).days
        features["days_since_active"] = max(0, days_inactive)
        if days_inactive <= 7:
            features["recency_score"] = 1.0
        elif days_inactive <= 30:
            features["recency_score"] = 0.9
        elif days_inactive <= 90:
            features["recency_score"] = 0.7
        elif days_inactive <= 180:
            features["recency_score"] = 0.4
        else:
            features["recency_score"] = 0.2
    else:
        features["days_since_active"] = 999
        features["recency_score"] = 0.1

    # Notice period
    notice_days = signals.get("notice_period_days", 90)
    features["notice_period_days"] = notice_days
    if notice_days <= 30:
        features["notice_period_score"] = 1.0
    elif notice_days <= 60:
        features["notice_period_score"] = 0.8
    elif notice_days <= 90:
        features["notice_period_score"] = 0.6
    else:
        features["notice_period_score"] = 0.4

    # GitHub activity
    github_score = signals.get("github_activity_score", -1)
    features["github_score"] = clamp(github_score / 100.0) if github_score >= 0 else 0.3

    # Interview completion
    features["interview_completion"] = signals.get("interview_completion_rate", 0.5)

    # Offer acceptance
    offer_rate = signals.get("offer_acceptance_rate", -1)
    features["offer_acceptance"] = offer_rate if offer_rate >= 0 else 0.5

    # Verification
    verified = sum([
        signals.get("verified_email", False),
        signals.get("verified_phone", False),
        signals.get("linkedin_connected", False),
    ])
    features["verification_score"] = verified / 3.0

    # Engagement signals
    features["profile_views_30d"] = signals.get("profile_views_received_30d", 0)
    features["applications_30d"] = signals.get("applications_submitted_30d", 0)
    features["saved_by_recruiters_30d"] = signals.get("saved_by_recruiters_30d", 0)
    features["search_appearances_30d"] = signals.get("search_appearance_30d", 0)

    # Work mode preference
    pref_mode = normalize_text(signals.get("preferred_work_mode", ""))
    features["work_mode_compatible"] = pref_mode in ["hybrid", "flexible", "onsite"]

    # Salary range
    salary = signals.get("expected_salary_range_inr_lpa", {})
    features["salary_min_lpa"] = salary.get("min", 0)
    features["salary_max_lpa"] = salary.get("max", 0)

    return features


@timer
def extract_all_features(candidates: list[dict]) -> list[dict]:
    """Extract features for all candidates. Returns list of feature dicts."""
    extract_features.is_timed = False  # Disable per-candidate timing
    features_list = []
    for i, candidate in enumerate(candidates):
        try:
            feats = extract_features.__wrapped__(candidate)  # Call without timer
            features_list.append(feats)
        except Exception as e:
            logger.warning(
                f"Feature extraction failed for {candidate.get('candidate_id', 'unknown')}: {e}"
            )
            features_list.append({"candidate_id": candidate.get("candidate_id", "unknown")})

        if (i + 1) % 10000 == 0:
            logger.info(f"Features extracted: {i + 1}/{len(candidates)}")

    logger.info(f"Feature extraction complete: {len(features_list)} candidates")
    return features_list
