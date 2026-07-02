"""
Text Builder — Constructs semantic text documents from candidate profiles.
These documents are embedded for FAISS-based semantic retrieval.
"""
import logging
from typing import Optional

from src.utils import timer

logger = logging.getLogger("redrob_ranker")


def build_candidate_text(candidate: dict) -> str:
    """
    Build a rich text document from a candidate profile for embedding.
    
    Combines headline, summary, career history, and skills into a coherent
    text representation that captures the candidate's professional identity.
    """
    parts = []
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    certifications = candidate.get("certifications", [])

    # Professional identity
    headline = profile.get("headline", "").strip()
    if headline:
        parts.append(headline)

    summary = profile.get("summary", "").strip()
    if summary:
        parts.append(summary)

    # Current position
    current_title = profile.get("current_title", "").strip()
    current_company = profile.get("current_company", "").strip()
    yoe = profile.get("years_of_experience", 0)
    industry = profile.get("current_industry", "").strip()
    if current_title:
        pos = f"Currently: {current_title} at {current_company}"
        if industry:
            pos += f" ({industry})"
        pos += f". {yoe:.0f} years of experience."
        parts.append(pos)

    # Career history (most recent first, limited to 5)
    for i, role in enumerate(career[:5]):
        title = role.get("title", "").strip()
        company = role.get("company", "").strip()
        desc = role.get("description", "").strip()
        duration = role.get("duration_months", 0)
        role_industry = role.get("industry", "").strip()

        if title and desc:
            role_text = f"{title} at {company}"
            if duration:
                years = duration / 12.0
                role_text += f" ({years:.1f} years"
                if role_industry:
                    role_text += f", {role_industry}"
                role_text += ")"
            role_text += f": {desc}"
            parts.append(role_text)

    # Skills (top skills by proficiency and endorsements)
    if skills:
        # Sort by proficiency score then endorsements
        prof_order = {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}
        sorted_skills = sorted(
            skills,
            key=lambda s: (prof_order.get(s.get("proficiency", ""), 0),
                          s.get("endorsements", 0)),
            reverse=True,
        )
        # Take top 15 skills to keep text manageable
        top_skills = sorted_skills[:15]
        skill_strs = []
        for s in top_skills:
            name = s.get("name", "")
            prof = s.get("proficiency", "")
            duration = s.get("duration_months", 0)
            skill_str = f"{name} ({prof}"
            if duration:
                skill_str += f", {duration} months"
            skill_str += ")"
            skill_strs.append(skill_str)
        parts.append("Skills: " + ", ".join(skill_strs))

    # Education
    for edu in education[:3]:
        degree = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        institution = edu.get("institution", "")
        if degree and institution:
            edu_text = f"{degree} in {field} from {institution}"
            parts.append(edu_text)

    # Certifications
    if certifications:
        cert_strs = [
            f"{c.get('name', '')} ({c.get('issuer', '')})"
            for c in certifications[:5]
        ]
        parts.append("Certifications: " + ", ".join(cert_strs))

    return " . ".join(parts)


@timer
def build_all_candidate_texts(candidates: list[dict]) -> list[str]:
    """
    Build text documents for all candidates.
    Returns list of strings aligned with candidate indices.
    """
    texts = []
    for i, candidate in enumerate(candidates):
        text = build_candidate_text(candidate)
        texts.append(text)

        if (i + 1) % 10000 == 0:
            logger.info(f"Text building: {i + 1}/{len(candidates)}")

    logger.info(f"Text building complete: {len(texts)} documents")
    return texts
