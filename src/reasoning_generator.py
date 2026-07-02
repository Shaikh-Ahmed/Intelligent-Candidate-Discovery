"""
Reasoning Generator — Per-candidate reasoning for the submission CSV.
Primary: OpenAI API via LangChain. Fallback: Local LLM. Last resort: Rule-based.
"""
import json
import logging
import time
from typing import Any, Optional

from src import config
from src.utils import save_json, load_json, timer, clamp

logger = logging.getLogger("redrob_ranker")


def _build_reasoning_prompt(candidate: dict, score_result: dict,
                            jd_title: str = "Senior AI Engineer") -> str:
    """Build a prompt for LLM-based reasoning generation."""
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    # Current position info
    title = profile.get("current_title", "Unknown")
    company = profile.get("current_company", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")
    country = profile.get("country", "Unknown")

    # Key skills
    top_skills = sorted(
        skills,
        key=lambda s: (
            {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}.get(
                s.get("proficiency", ""), 0
            ),
            s.get("endorsements", 0),
        ),
        reverse=True,
    )[:8]
    skill_names = [s["name"] for s in top_skills]

    # Career summary
    career_summary = []
    for role in career[:3]:
        r_title = role.get("title", "")
        r_company = role.get("company", "")
        r_duration = role.get("duration_months", 0)
        career_summary.append(f"{r_title} at {r_company} ({r_duration}mo)")

    # Score components
    components = score_result.get("components", {})
    rank = score_result.get("rank", 0)
    final_score = score_result.get("final_score", 0)

    # Behavioral signals
    response_rate = signals.get("recruiter_response_rate", 0)
    notice_days = signals.get("notice_period_days", 0)
    open_to_work = signals.get("open_to_work_flag", False)
    github_score = signals.get("github_activity_score", -1)

    prompt = f"""Write a 1-2 sentence ranking justification for this candidate being ranked #{rank} for the role of {jd_title}.

Candidate Profile:
- Current: {title} at {company}, {yoe:.1f} years experience
- Location: {location}, {country}
- Career: {'; '.join(career_summary)}
- Top Skills: {', '.join(skill_names)}
- Response Rate: {response_rate:.0%}, Notice Period: {notice_days} days
- Open to Work: {open_to_work}, GitHub Score: {github_score}
- Final Score: {final_score:.4f}

Score Breakdown:
- Semantic Match: {components.get('semantic_similarity', 0):.2f}
- Skill Fit: {components.get('skill_fit', 0):.2f}
- Career Quality: {components.get('career_quality', 0):.2f}
- Experience Fit: {components.get('experience_fit', 0):.2f}

Rules:
1. Reference SPECIFIC facts from the profile (title, years, named skills, companies)
2. Connect to JD requirements (production ML, embeddings, ranking systems, Python)
3. Acknowledge honest concerns where they exist (gaps, notice period, location)
4. Tone should match rank (enthusiastic for top-10, balanced for mid-range, cautious for 80+)
5. Do NOT mention skills or experience not in the profile
6. Keep it to 1-2 sentences maximum
7. Do NOT start with "Ranked at #X" or similar"""

    return prompt


def _generate_reasoning_openai(candidates: list[dict],
                               score_results: list[dict],
                               jd_title: str = "Senior AI Engineer") -> dict[str, str]:
    """Generate reasoning using OpenAI API via LangChain."""
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage
    except ImportError:
        logger.warning("LangChain/OpenAI not available for reasoning generation")
        return {}

    if not config.OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set for reasoning generation")
        return {}

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL_REASONING,
        api_key=config.OPENAI_API_KEY,
        temperature=config.OPENAI_TEMPERATURE_REASONING,
        max_tokens=config.OPENAI_MAX_TOKENS_REASONING,
    )

    # Build candidate lookup
    cand_map = {c["candidate_id"]: c for c in candidates}
    reasoning_cache = {}

    batch_size = config.REASONING_BATCH_SIZE
    total = len(score_results)

    for i in range(0, total, batch_size):
        batch = score_results[i:i + batch_size]
        logger.info(f"Generating reasoning: batch {i // batch_size + 1} "
                     f"({i + 1}-{min(i + batch_size, total)}/{total})")

        for result in batch:
            cid = result["candidate_id"]
            candidate = cand_map.get(cid)
            if not candidate:
                continue

            prompt = _build_reasoning_prompt(candidate, result, jd_title)

            try:
                response = llm.invoke([HumanMessage(content=prompt)])
                reasoning = response.content.strip()
                # Clean up
                reasoning = reasoning.replace('"', "'").replace("\n", " ").strip()
                if len(reasoning) > 300:
                    reasoning = reasoning[:297] + "..."
                reasoning_cache[cid] = reasoning
            except Exception as e:
                logger.warning(f"Reasoning generation failed for {cid}: {e}")
                # Fall back to rule-based for this candidate
                reasoning_cache[cid] = _generate_rule_based_reasoning(
                    candidate, result, jd_title
                )

            # Rate limiting
            time.sleep(0.1)

    logger.info(f"OpenAI reasoning generated: {len(reasoning_cache)} entries")
    return reasoning_cache


def _generate_rule_based_reasoning(candidate: dict, score_result: dict,
                                   jd_title: str = "Senior AI Engineer") -> str:
    """Generate reasoning using rule-based templates (last resort fallback)."""
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])

    title = profile.get("current_title", "Professional")
    company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "")
    country = profile.get("country", "")

    rank = score_result.get("rank", 0)
    components = score_result.get("components", {})

    # Get top relevant skills
    ai_keywords = set()
    for group in config.MUST_HAVE_SKILL_GROUPS.values():
        ai_keywords.update(group)

    relevant_skills = [
        s["name"] for s in skills
        if any(kw in s["name"].lower() for kw in ai_keywords)
    ][:4]

    # Response rate
    response_rate = signals.get("recruiter_response_rate", 0)
    notice_days = signals.get("notice_period_days", 0)

    # Build reasoning parts
    parts = []

    # Identity
    parts.append(f"{title} with {yoe:.1f}yr experience at {company}")

    # Skill fit
    skill_fit = components.get("skill_fit", 0)
    if skill_fit >= 0.7 and relevant_skills:
        parts.append(f"strong match with skills in {', '.join(relevant_skills[:3])}")
    elif relevant_skills:
        parts.append(f"relevant skills: {', '.join(relevant_skills[:3])}")

    # Career quality
    career_q = components.get("career_quality", 0)
    if career_q >= 0.7:
        parts.append("solid production ML/AI career trajectory")
    elif career_q >= 0.4:
        parts.append("some relevant career experience")

    # Concerns (for honest assessment)
    concerns = []
    if response_rate < 0.3:
        concerns.append(f"low response rate ({response_rate:.0%})")
    if notice_days > 60:
        concerns.append(f"notice period {notice_days} days")
    if country and "india" not in country.lower():
        concerns.append(f"based in {country}")

    # Combine
    strength = "; ".join(parts[:3])
    if concerns and rank > 20:
        concern_text = "; ".join(concerns[:2])
        reasoning = f"{strength}. Concerns: {concern_text}."
    else:
        reasoning = f"{strength}."

    return reasoning


@timer
def generate_all_reasoning(candidates: list[dict],
                           score_results: list[dict],
                           jd_title: str = "Senior AI Engineer",
                           use_openai: bool = True,
                           max_candidates: int = None) -> dict[str, str]:
    """
    Generate reasoning for top candidates.
    
    Args:
        candidates: Full candidate list.
        score_results: Scored and ranked results.
        jd_title: Job title from JD.
        use_openai: Whether to try OpenAI first.
        max_candidates: Max number to generate reasoning for.
    
    Returns:
        Dict of candidate_id -> reasoning string.
    """
    max_candidates = max_candidates or config.REASONING_TOP_N
    top_results = score_results[:max_candidates]

    if use_openai:
        reasoning = _generate_reasoning_openai(candidates, top_results, jd_title)
        if len(reasoning) >= len(top_results) * 0.8:
            return reasoning
        logger.warning(
            f"OpenAI generated {len(reasoning)}/{len(top_results)} reasonings. "
            f"Filling gaps with rule-based."
        )
    else:
        reasoning = {}

    # Fill gaps with rule-based
    cand_map = {c["candidate_id"]: c for c in candidates}
    for result in top_results:
        cid = result["candidate_id"]
        if cid not in reasoning:
            candidate = cand_map.get(cid, {})
            reasoning[cid] = _generate_rule_based_reasoning(
                candidate, result, jd_title
            )

    logger.info(f"Total reasoning generated: {len(reasoning)} entries")
    return reasoning
