from graph.state import AgentState
from agents.matching import broadening_queries

PLANNER_SYSTEM_PROMPT = 'Return JSON {"queries": [{"query": "...", "reasoning": "..."}]} preserving the exact role, location and seniority requested. Do not substitute adjacent professions.'
BROADEN_SYSTEM_PROMPT = 'Return JSON {"queries": [{"query": "...", "reasoning": "..."}]} using synonyms of the original role. Preserve its domain and hard constraints.'


async def planner_node(state: AgentState) -> dict:
    broadening = state.get("search_broadened", False)
    queries = state.get("proposed_queries", []) if broadening else [state["user_query"]]
    queries = queries or [state["user_query"]]
    sites = state.get("preferred_sites") or ["linkedin", "remoteok", "indeed"]
    plan = [{"site": site, "query": query, "filters": {}} for query in queries for site in dict.fromkeys(sites)]
    return {"search_plan": plan, "retry_count": 0, "current_step": "browser", "execution_log": state.get("execution_log", []) + [f"[Planner] {'Broadened' if broadening else 'Exact'} queries: {' | '.join(queries)} on {', '.join(sites)}"]}


async def review_node(state: AgentState) -> dict:
    proposals = broadening_queries(state["user_query"], state.get("user_skills", []))
    approved = state.get("broadening_mode", "review") == "auto" and bool(proposals)
    return {"proposed_queries": proposals, "review_required": bool(proposals) and not approved, "search_broadened": approved, "execution_log": state.get("execution_log", []) + ["[Review] Broadening approved automatically" if approved else "[Review] No relevant results. Review suggested queries before widening the search."]}
