from agents.matching import canonical_url, skill_key, title_relevance, terms
from graph.state import AgentState
import re

# Historical prompt eval compatibility. Runtime ranking does not use LLM scores.
RELEVANCE_PROMPT = "Return a JSON array of indices whose titles match the requested role. Do not accept unrelated roles merely because they share a generic word such as engineer."
SCORE_PROMPT = 'Return JSON with score, matched_skills and missing_skills using only requirements explicitly present in the posting. Do not infer skills.'


def _semantic_skill_score(job_skills, user_skills):
    required = {skill_key(s) for s in job_skills}
    candidate = {skill_key(s) for s in user_skills}
    return len(required & candidate) / len(required) if required else 0.0


def _title_similarity(title, user_query):
    return title_relevance(title, user_query)


async def ranker_node(state: AgentState) -> dict:
    candidates = state.get("extracted_jobs", [])
    user_skills = {skill_key(s) for s in state.get("user_skills", [])}
    strict = state.get("relevance_mode", "balanced") == "strict"
    ranked = []
    rejected = 0
    for job in candidates:
        job.url = canonical_url(job.url)
        relevance = title_relevance(job.title, state["user_query"])
        if not job.url or relevance < (1.0 if strict else 0.5):
            rejected += 1
            continue
        location = state.get("location", "").strip().lower()
        if location and not set(re.findall(r"\w+", location)).issubset(set(re.findall(r"\w+", job.location.lower()))):
            rejected += 1
            continue
        if state.get("remote_only") and not re.search(r"\bremote\b", job.location, re.I):
            rejected += 1
            continue
        required = {skill_key(s) for s in job.skills}
        job.matched_skills = sorted(required & user_skills)
        job.missing_skills = sorted(required - user_skills) if user_skills else []
        coverage = len(job.matched_skills) / len(required) if required else 0.0
        job.match_score = round(0.7 * relevance + 0.3 * coverage, 3)
        job.match_reasons = [f"Role keyword coverage: {round(relevance * 100)}%"]
        job.match_reasons.append(f"{len(job.matched_skills)} of {len(required)} listed skills matched" if required else "No explicit skills available; verify requirements in the listing")
        if job.inferred_skills:
            job.match_reasons.append("Suggested skills are not used to calculate this score")
        if re.search(r"\b(senior|lead|staff|principal)\b", job.title, re.I) and state.get("experience_years", 0) < 3:
            job.match_reasons.append("Seniority may exceed your experience; verify before applying")
        if not job.location:
            job.match_reasons.append("Location not provided by source")
        if job.match_score >= state.get("min_score", 0):
            ranked.append(job)
        else:
            rejected += 1
    seen_urls, seen_roles, unique = set(), set(), []
    for job in sorted(ranked, key=lambda j: (-j.match_score, j.title.lower(), j.company.lower())):
        role = (job.title.lower().strip(), job.company.lower().strip(), job.location.lower().strip())
        if job.url in seen_urls or (job.company and role in seen_roles):
            continue
        seen_urls.add(job.url)
        seen_roles.add(role)
        unique.append(job)
    return {"ranked_jobs": unique, "current_step": "summary", "quality": {"candidates": len(candidates), "filtered": rejected, "duplicates": len(ranked) - len(unique), "returned": len(unique)}, "execution_log": state.get("execution_log", []) + [f"[Ranker] {len(candidates)} candidates; {rejected} filtered; {len(unique)} relevant, unique results"]}
