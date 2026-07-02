"""
Honeypot Detector — Rule-based detection of impossible candidate profiles.
The dataset contains ~80 honeypots with subtly impossible data.
"""
import logging
from datetime import date
from typing import Any

from src.utils import normalize_text, parse_date, timer

logger = logging.getLogger("redrob_ranker")

# Reference date for calculations
REFERENCE_DATE = date(2026, 6, 15)


def _check_experience_math(candidate: dict) -> list[str]:
    """
    Check if years_of_experience is consistent with career history.
    Honeypot signal: stated experience wildly mismatches actual career duration.
    """
    flags = []
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    yoe = profile.get("years_of_experience", 0)

    if not career:
        return flags

    # Sum of career durations
    total_career_months = sum(r.get("duration_months", 0) for r in career)
    total_career_years = total_career_months / 12.0

    # Allow some overlap (parallel roles) and gaps, but flag extreme mismatches
    # Stated experience far exceeds total career history
    if yoe > 0 and total_career_years > 0:
        ratio = yoe / total_career_years
        if ratio > 2.5:
            flags.append(
                f"Experience math: stated {yoe:.1f}yr but career sums to "
                f"{total_career_years:.1f}yr (ratio {ratio:.1f}x)"
            )

    # Check if earliest career start date makes sense with stated experience
    earliest_start = None
    for role in career:
        start = parse_date(role.get("start_date"))
        if start and (earliest_start is None or start < earliest_start):
            earliest_start = start

    if earliest_start:
        max_possible_years = (REFERENCE_DATE - earliest_start).days / 365.25
        if yoe > max_possible_years + 1:  # +1 year tolerance
            flags.append(
                f"Experience exceeds timeline: stated {yoe:.1f}yr but earliest role "
                f"started {earliest_start} ({max_possible_years:.1f}yr ago)"
            )

    return flags


def _check_skill_impossibilities(candidate: dict) -> list[str]:
    """
    Check for impossible skill claims.
    Honeypot signal: expert proficiency with 0 duration, many skills with 0 endorsements.
    """
    flags = []
    skills = candidate.get("skills", [])

    expert_zero_duration = 0
    high_endorsement_zero_duration = 0

    for s in skills:
        name = s.get("name", "")
        proficiency = normalize_text(s.get("proficiency", ""))
        duration = s.get("duration_months", 0)
        endorsements = s.get("endorsements", 0)

        # Expert with 0 or very low duration
        if proficiency == "expert" and duration == 0:
            expert_zero_duration += 1

        # High endorsements but 0 duration
        if endorsements > 20 and duration == 0:
            high_endorsement_zero_duration += 1

    if expert_zero_duration >= 3:
        flags.append(
            f"Skill impossibility: {expert_zero_duration} skills claimed as 'expert' "
            f"with 0 months duration"
        )

    if high_endorsement_zero_duration >= 2:
        flags.append(
            f"Endorsement anomaly: {high_endorsement_zero_duration} skills with "
            f"20+ endorsements but 0 months usage"
        )

    return flags


def _check_career_date_impossibilities(candidate: dict) -> list[str]:
    """
    Check for impossible career date patterns.
    Honeypot signal: overlapping roles that can't coexist, date math errors.
    """
    flags = []
    career = candidate.get("career_history", [])

    for role in career:
        start = parse_date(role.get("start_date"))
        end = parse_date(role.get("end_date"))
        duration = role.get("duration_months", 0)
        is_current = role.get("is_current", False)

        if start and end:
            # End before start
            if end < start:
                flags.append(
                    f"Career date error: {role.get('title', '')} at {role.get('company', '')} "
                    f"end_date ({end}) before start_date ({start})"
                )

            # Duration wildly mismatches date difference
            actual_months = ((end.year - start.year) * 12 + (end.month - start.month))
            if duration > 0 and abs(actual_months - duration) > 12:
                flags.append(
                    f"Duration mismatch: {role.get('title', '')} at {role.get('company', '')} "
                    f"states {duration}mo but dates span {actual_months}mo"
                )

        # Current role with end_date set
        if is_current and end is not None:
            # This is a minor inconsistency, only flag if other signals present
            pass

        # Role starting in the future
        if start and start > REFERENCE_DATE:
            flags.append(
                f"Future start date: {role.get('title', '')} starts {start}"
            )

    return flags


def _check_company_tenure_impossibility(candidate: dict) -> list[str]:
    """
    Check for impossible company tenures.
    Honeypot signal: 8 years at a company that was founded 3 years ago.
    """
    flags = []
    career = candidate.get("career_history", [])

    for role in career:
        start = parse_date(role.get("start_date"))
        duration = role.get("duration_months", 0)

        if start and duration > 0:
            # Calculate expected end date from start + duration
            expected_years = duration / 12.0
            actual_years = (REFERENCE_DATE - start).days / 365.25

            # Duration claims far more time than actually elapsed since start
            if duration > 0 and actual_years > 0:
                if duration / 12.0 > actual_years + 1:  # +1 year tolerance
                    flags.append(
                        f"Tenure impossibility: {role.get('title', '')} at "
                        f"{role.get('company', '')} claims {duration}mo "
                        f"({duration/12:.1f}yr) but only {actual_years:.1f}yr since start"
                    )

    return flags


def _check_assessment_contradictions(candidate: dict) -> list[str]:
    """
    Check for assessment score contradictions.
    Honeypot signal: assessment scores for skills not in skills array.
    """
    flags = []
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})
    assessments = signals.get("skill_assessment_scores", {})

    if not assessments:
        return flags

    skill_names = {normalize_text(s["name"]) for s in skills}

    # Check if assessed skills exist in skills list
    phantom_assessments = 0
    for assessed_skill in assessments:
        assessed_norm = normalize_text(assessed_skill)
        # Check if any skill name is a substring match
        found = any(
            assessed_norm in sn or sn in assessed_norm
            for sn in skill_names
        )
        if not found:
            phantom_assessments += 1

    if phantom_assessments >= 3:
        flags.append(
            f"Assessment contradiction: {phantom_assessments} assessed skills "
            f"not found in skills list"
        )

    return flags


def _compute_anomaly_score(flags: list[str]) -> float:
    """
    Compute a composite anomaly score from individual flags.
    Higher = more suspicious.
    """
    if not flags:
        return 0.0

    # Weight different types of flags
    score = 0.0
    for flag in flags:
        if "Experience math" in flag or "Experience exceeds" in flag:
            score += 0.3
        elif "Skill impossibility" in flag:
            score += 0.4
        elif "Career date error" in flag or "Duration mismatch" in flag:
            score += 0.35
        elif "Tenure impossibility" in flag:
            score += 0.35
        elif "Assessment contradiction" in flag:
            score += 0.25
        elif "Endorsement anomaly" in flag:
            score += 0.25
        elif "Future start date" in flag:
            score += 0.3
        else:
            score += 0.15

    return min(score, 1.0)


def detect_honeypot(candidate: dict) -> dict[str, Any]:
    """
    Analyze a single candidate for honeypot signals.
    
    Returns:
        dict with:
            - candidate_id: str
            - is_honeypot: bool (True if anomaly score >= threshold)
            - anomaly_score: float (0.0 - 1.0)
            - flags: list[str] (specific impossibilities found)
    """
    all_flags = []

    all_flags.extend(_check_experience_math(candidate))
    all_flags.extend(_check_skill_impossibilities(candidate))
    all_flags.extend(_check_career_date_impossibilities(candidate))
    all_flags.extend(_check_company_tenure_impossibility(candidate))
    all_flags.extend(_check_assessment_contradictions(candidate))

    anomaly_score = _compute_anomaly_score(all_flags)

    # Threshold for honeypot classification
    # Conservative: require strong signal to flag (avoid false positives)
    is_honeypot = anomaly_score >= 0.5

    return {
        "candidate_id": candidate["candidate_id"],
        "is_honeypot": is_honeypot,
        "anomaly_score": anomaly_score,
        "flags": all_flags,
    }


@timer
def detect_all_honeypots(candidates: list[dict]) -> dict[str, dict]:
    """
    Run honeypot detection on all candidates.
    
    Returns:
        dict mapping candidate_id -> honeypot detection result
    """
    results = {}
    honeypot_count = 0

    for i, candidate in enumerate(candidates):
        result = detect_honeypot(candidate)
        results[candidate["candidate_id"]] = result
        if result["is_honeypot"]:
            honeypot_count += 1

        if (i + 1) % 10000 == 0:
            logger.info(f"Honeypot detection: {i + 1}/{len(candidates)}")

    logger.info(
        f"Honeypot detection complete: {honeypot_count} honeypots found "
        f"out of {len(candidates)} candidates"
    )

    return results
