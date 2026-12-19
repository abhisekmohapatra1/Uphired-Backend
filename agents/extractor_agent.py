"""Normalize observed source fields without inventing requirements."""
from loguru import logger
from graph.state import AgentState, JobListing
from agents.matching import canonical_url

# Kept for the optional historical prompt evaluation suite, not runtime extraction.
ENRICHMENT_PROMPT = "Return a JSON list of skills explicitly stated in the supplied job title or description. Do not infer requirements."


def text(value, limit=500):
    return str(value).strip()[:limit] if value is not None else ""


async def extractor_node(state: AgentState) -> dict:
    jobs = []
    for raw in state.get("scraped_jobs", []):
        if not isinstance(raw, dict):
            continue
        url = canonical_url(text(raw.get("url"), 2000))
        title = text(raw.get("title"), 255)
        if not url or not title:
            continue
        raw_skills = raw.get("skills")
        skills = list(dict.fromkeys(s.strip()[:100] for s in raw_skills if isinstance(s, str) and s.strip()))[:50] if isinstance(raw_skills, list) else []
        jobs.append(JobListing(
            title=title, company=text(raw.get("company"), 255),
            location=text(raw.get("location"), 255), salary=text(raw.get("salary"), 100),
            skills=skills, description=text(raw.get("description"), 2000),
            url=url, source=text(raw.get("source"), 100),
        ))
    message = f"[Extractor] Normalized {len(jobs)} source listings without inferred requirements"
    logger.info(message)
    return {"extracted_jobs": jobs, "current_step": "ranker", "execution_log": state.get("execution_log", []) + [message]}
