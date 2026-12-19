from graph.state import AgentState

SUMMARY_PROMPT = "Summarize only supplied jobs and explicitly listed requirements. Never invent vacancies, skills, salaries, or a probability of hiring."


async def summary_node(state: AgentState) -> dict:
    jobs = state.get("ranked_jobs", [])
    if not jobs:
        report = "No listings met your relevance and location filters."
        if state.get("review_required"):
            report += " Review the proposed broader queries below. Your original ranking criteria will remain in effect."
        else:
            report += " Try a role title, fewer location constraints, or another source."
    else:
        report = f"Found {len(jobs)} relevant listings. Scores combine role keyword coverage (70%) with explicitly listed skill coverage (30%); they are not hiring probabilities.\n\n"
        report += "\n".join(f"{i + 1}. {job.title} at {job.company or 'company not listed'} — {round(job.match_score * 100)}% evidence score" for i, job in enumerate(jobs[:5]))
        report += "\n\nConfirm eligibility, experience requirements, and vacancy availability on the original listing before applying."
    if state.get("errors"):
        report += "\n\nSome sources returned no data or failed. See source warnings; this is not a complete view of the job market."
    return {"final_report": report, "current_step": "done", "execution_log": state.get("execution_log", []) + ["[Summary] Evidence-based report generated"]}
