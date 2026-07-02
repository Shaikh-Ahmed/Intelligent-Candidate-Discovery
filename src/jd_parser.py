"""
JD Parser — Deep Job Description Understanding using LangChain + OpenAI.
Extracts structured requirements from the nuanced job description.
"""
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

from src import config
from src.utils import read_docx_text, save_json, load_json, timer

logger = logging.getLogger("redrob_ranker")


@dataclass
class JDRequirements:
    """Structured representation of job description requirements."""
    title: str = "Senior AI Engineer"
    company: str = "Redrob AI"
    must_have_skills: list[str] = field(default_factory=lambda: [
        "embeddings-based retrieval systems",
        "vector databases or hybrid search (Pinecone, Weaviate, Qdrant, Milvus, FAISS, Elasticsearch)",
        "strong Python with code quality",
        "evaluation frameworks for ranking (NDCG, MRR, MAP, A/B testing)",
        "production ML deployment experience",
    ])
    nice_to_have_skills: list[str] = field(default_factory=lambda: [
        "LLM fine-tuning (LoRA, QLoRA, PEFT)",
        "learning-to-rank models (XGBoost-based or neural)",
        "HR-tech or recruiting tech experience",
        "distributed systems or large-scale inference",
        "open-source contributions in AI/ML",
    ])
    disqualifiers: list[str] = field(default_factory=lambda: [
        "pure research career with no production deployment",
        "AI experience only recent (<12mo) LangChain-wrapper projects",
        "senior engineer who hasn't written production code in 18+ months",
        "title-chaser switching companies every 1.5 years",
        "framework enthusiast without systems thinking",
        "entire career at consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini)",
        "primary expertise in computer vision, speech, or robotics without NLP/IR",
        "closed-source proprietary work for 5+ years without external validation",
    ])
    experience_range: tuple[float, float] = (5.0, 9.0)
    preferred_locations: list[str] = field(default_factory=lambda: [
        "Pune", "Noida", "Hyderabad", "Mumbai", "Delhi NCR", "Bangalore",
    ])
    preferred_country: str = "India"
    work_mode: str = "hybrid"
    notice_period_preference_days: int = 30
    cultural_signals: list[str] = field(default_factory=lambda: [
        "product-company background preferred over services",
        "shipper mindset over researcher archetype",
        "async-first communication",
        "3+ year commitment expectation",
        "writes code actively, not just architecture",
    ])
    key_phrases_for_embedding: list[str] = field(default_factory=lambda: [
        "Senior AI Engineer building ranking retrieval matching systems for talent intelligence platform",
        "Production experience with embeddings vector databases hybrid search for candidate-job matching",
        "Applied ML engineer shipping end-to-end search ranking recommendation systems at product companies",
        "NLP information retrieval engineer with evaluation frameworks NDCG MRR MAP and A/B testing experience",
        "AI engineer at startup building candidate ranking systems with LLM integration and fine-tuning",
    ])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["experience_range"] = list(d["experience_range"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "JDRequirements":
        d["experience_range"] = tuple(d["experience_range"])
        return cls(**d)


def _parse_with_openai(jd_text: str) -> JDRequirements:
    """Use LangChain + OpenAI to extract structured JD requirements."""
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError:
        logger.warning("LangChain/OpenAI not available, using hardcoded JD requirements")
        return JDRequirements()

    if not config.OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set, using hardcoded JD requirements")
        return JDRequirements()

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL_JD_PARSE,
        api_key=config.OPENAI_API_KEY,
        temperature=0.1,
        max_tokens=2000,
    )

    system_prompt = """You are an expert technical recruiter AI. Analyze the following job description 
and extract structured requirements. Pay special attention to:
1. What the JD says vs what it MEANS (read between the lines)
2. Explicit disqualifiers the JD calls out
3. The cultural and behavioral signals it values
4. The "ideal candidate" profile described at the end

Return ONLY a valid JSON object with these keys:
- title (string)
- company (string)  
- must_have_skills (list of strings - what they ABSOLUTELY need)
- nice_to_have_skills (list of strings - preferred but not required)
- disqualifiers (list of strings - explicit deal-breakers)
- experience_range (list of 2 numbers [min, max])
- preferred_locations (list of strings)
- preferred_country (string)
- work_mode (string)
- notice_period_preference_days (integer)
- cultural_signals (list of strings - what kind of person they want)
- key_phrases_for_embedding (list of 5 search queries that would find the ideal candidate)"""

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Job Description:\n\n{jd_text}"),
        ])

        # Parse the JSON from the response
        content = response.content.strip()
        # Handle markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        parsed = json.loads(content)
        parsed["experience_range"] = tuple(parsed.get("experience_range", [5.0, 9.0]))
        return JDRequirements(**{k: v for k, v in parsed.items()
                                 if k in JDRequirements.__dataclass_fields__})
    except Exception as e:
        logger.error(f"OpenAI JD parsing failed: {e}. Using hardcoded requirements.")
        return JDRequirements()


def _hardcoded_requirements() -> JDRequirements:
    """Fallback: manually crafted requirements from reading the JD carefully."""
    return JDRequirements()


@timer
def parse_jd(jd_path: str | Path | None = None,
             use_llm: bool = True,
             force_reparse: bool = False) -> JDRequirements:
    """
    Parse the job description and return structured requirements.
    
    Args:
        jd_path: Path to job_description.docx. If None, uses default.
        use_llm: Whether to use OpenAI for parsing (True) or hardcoded (False).
        force_reparse: If True, re-parse even if cached results exist.
    
    Returns:
        JDRequirements dataclass with all structured requirements.
    """
    # Check cache first
    if not force_reparse and config.JD_REQUIREMENTS_PATH.exists():
        logger.info("Loading cached JD requirements")
        data = load_json(config.JD_REQUIREMENTS_PATH)
        return JDRequirements.from_dict(data)

    jd_path = Path(jd_path) if jd_path else config.JOB_DESCRIPTION_DOCX

    if jd_path.exists():
        jd_text = read_docx_text(jd_path)
        logger.info(f"Read JD text: {len(jd_text)} chars from {jd_path.name}")
    else:
        logger.warning(f"JD file not found: {jd_path}. Using hardcoded requirements.")
        requirements = _hardcoded_requirements()
        save_json(requirements.to_dict(), config.JD_REQUIREMENTS_PATH)
        return requirements

    if use_llm:
        requirements = _parse_with_openai(jd_text)
    else:
        requirements = _hardcoded_requirements()

    # Save to cache
    save_json(requirements.to_dict(), config.JD_REQUIREMENTS_PATH)
    logger.info(f"JD requirements saved to {config.JD_REQUIREMENTS_PATH}")

    return requirements
