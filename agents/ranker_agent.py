from agents.matching import canonical_url, skill_key, title_relevance, terms, location_matches, conflicts_with_ai_role
from graph.state import AgentState
import re
from agents.dates import recency_key, expired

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
    excluded = {"expired": 0, "role": 0, "location": 0, "remote": 0, "score": 0, "experience": 0}
    intent = terms(state["user_query"])
    alternatives = state.get("proposed_queries", []) if state.get("search_broadened") else []
    for job in candidates:
        if expired(job.valid_through):
            excluded["expired"] += 1
            rejected += 1
            continue
        job.url = canonical_url(job.url)
        relevance = title_relevance(job.title, state["user_query"])
        reason = ""
        # A generic software title can carry its specialization in the description.
        title_terms = terms(job.title)
        generic_software = title_terms <= {"software", "engineer", "application", "applications", "fullstack"}
        if not strict and "engineer" in title_terms and generic_software and relevance < 0.5:
            requested = intent - {"software", "engineer"}
            evidence_terms = terms(job.description + " " + " ".join(job.skills))
            if requested and requested <= evidence_terms:
                relevance = 0.8
                reason = "The posting explicitly mentions the requested specialization."
        if (not strict and intent == {"llm", "engineer"} and "engineer" in title_terms
                and title_terms & {"ai", "machinelearning", "generative", "rag"}
                and not conflicts_with_ai_role(intent, title_terms) and relevance < 1
                and "llm" in terms(job.description + " " + " ".join(job.skills))):
            relevance = 0.8
            reason = "This AI engineering posting explicitly mentions large language models."
        if "agentic" in intent and "engineer" in terms(job.title) and relevance < 1:
            evidence = terms(" ".join([job.title, job.description, *job.skills]))
            if not strict and not conflicts_with_ai_role(intent, terms(job.title)) and evidence & {"agentic", "langgraph", "crewai", "autogen"}:
                relevance = 0.85
                reason = "The posting mentions AI agents or an agent framework."
            else:
                relevance = 0
        if alternatives and not strict and relevance < 1 and not reason:
            for role in alternatives:
                if title_relevance(job.title, role) == 1:
                    relevance = max(relevance, 0.65)
                    reason = f"Related role: {role}. Verify the specialization in the listing."
                    break
        if not job.url or relevance < (1.0 if strict else 0.5):
            excluded["role"] += 1
            rejected += 1
            continue
        location = state.get("location", "").strip().lower()
        if location and not location_matches(location, job.location):
            excluded["location"] += 1
            rejected += 1
            continue
        if state.get("remote_only") and not re.search(r"\bremote\b", job.location, re.I):
            excluded["remote"] += 1
            rejected += 1
            continue
        if job.experience_min is not None and job.experience_min > state.get("experience_years", 0):
            excluded["experience"] += 1
            rejected += 1
            continue
        seniority_review = bool(re.search(r"\b(senior|sr|lead|staff|principal)\b", job.title, re.I)
                                and state.get("experience_years", 0) < 3)
        job.experience_status = "meets_requirement" if job.experience_min is not None and not seniority_review else "unknown"
        required = {skill_key(s) for s in job.skills}
        job.matched_skills = [s for s in job.skills if skill_key(s) in user_skills]
        job.missing_skills = [s for s in job.skills if skill_key(s) not in user_skills] if user_skills else []
        coverage = len(job.matched_skills) / len(required) if required else 0.0
        job.match_score = round(0.7 * relevance + 0.3 * coverage, 3)
        job.match_reasons = [reason or f"Role keyword coverage: {round(relevance * 100)}%"]
        job.match_reasons.append(f"{len(job.matched_skills)} of {len(required)} listed skills matched" if required else "No explicit skills available; verify requirements in the listing")
        job.match_reasons.append(f"Minimum experience: {job.experience_min:g} years" if job.experience_min is not None else "Experience requirement unknown; verify before applying")
        if job.inferred_skills:
            job.match_reasons.append("Suggested skills are not used to calculate this score")
        if seniority_review:
            job.match_reasons.append("Seniority may exceed your experience; verify before applying")
        if not job.location:
            job.match_reasons.append("Location not provided by source")
        if job.match_score >= state.get("min_score", 0):
            ranked.append(job)
        else:
            excluded["score"] += 1
            rejected += 1
    seen_urls, seen_roles, unique = set(), set(), []
    ranked.sort(key=lambda j: (-j.match_score, j.title.lower(), j.company.lower()))
    ranked.sort(key=recency_key, reverse=True)
    for job in ranked:
        role = (job.title.lower().strip(), job.company.lower().strip(), job.location.lower().strip())
        if job.url in seen_urls or (job.company and role in seen_roles):
            continue
        seen_urls.add(job.url)
        seen_roles.add(role)
        unique.append(job)
    return {"ranked_jobs": unique, "current_step": "summary", "quality": {"excluded": excluded, "candidates": len(candidates), "filtered": rejected, "duplicates": len(ranked) - len(unique), "returned": len(unique)}, "execution_log": state.get("execution_log", []) + [f"[Ranker] {len(candidates)} candidates; {rejected} filtered; {len(unique)} relevant, unique results"]}
