from graph.state import AgentState

SUMMARY_PROMPT = "Summarize only supplied jobs and explicitly listed requirements. Never invent vacancies, skills, salaries, or a probability of hiring."


async def summary_node(state: AgentState) -> dict:
    jobs = state.get("ranked_jobs", [])
    if not jobs:
        report = ("No readable listings came back from the selected sources."
                  if not state.get("extracted_jobs") else "No listings passed all filters.")
        if state.get("review_required"):
            report += " Review the suggested roles to widen the search."
        else:
            report += " Try a role title, fewer location constraints, or another source."
    else:
        known = sum(job.experience_status == "meets_requirement" for job in jobs)
        report = (f"{known} of {len(jobs)} listings have a stated minimum within your experience. "
                  f"{len(jobs) - known} need a manual experience check. "
                  "Review the employer's posting for other qualifications and current availability.")
    if state.get("errors"):
        report += "\n\nSome sources returned no data or failed. See source warnings; this is not a complete view of the job market."
    return {"final_report": report, "current_step": "done", "execution_log": state.get("execution_log", []) + ["[Summary] Evidence-based report generated"]}
