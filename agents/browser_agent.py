import asyncio
from loguru import logger
from tools.browser_tools import BrowserTools
from graph.state import AgentState

SITE_HANDLERS = {
    "remoteok":         "search_remoteok",
    "linkedin":         "search_linkedin",
    "indeed":           "search_indeed",
    "naukri":           "search_naukri",
    "wellfound":        "search_wellfound",
    "ycombinator_jobs": "search_ycombinator",
    "ycombinator":      "search_ycombinator",
}


async def search_source(browser, site, queries):
    """Run a board's queries sequentially so a slow board cannot block others."""
    jobs, warnings, logs = [], [], []
    handler = getattr(browser, SITE_HANDLERS[site])
    for query in queries:
        try:
            async with asyncio.timeout(32):
                listings = await handler(query)
        except Exception as error:
            logger.warning("Source {} unavailable: {}", site, type(error).__name__)
            warnings.append(f"{site} was unavailable for '{query}'.")
            break
        jobs.extend(listings)
        logs.append(f"[Browser] {site}: {len(listings)} listings for '{query}'")
    if not jobs and not warnings:
        warnings.append(f"{site} returned no readable listings.")
    return jobs, warnings, logs


async def browser_node(state: AgentState, browser_tools=None) -> dict:
    tools = browser_tools if browser_tools is not None else BrowserTools(state.get("location", ""))
    sources = {}
    for task in state.get("search_plan", []):
        site = task["site"].lower()
        if site in SITE_HANDLERS:
            sources.setdefault(site, []).append(task["query"])

    async with tools as browser:
        results = await asyncio.gather(*(
            search_source(browser, site, queries) for site, queries in sources.items()
        ))

    jobs = list(state.get("scraped_jobs", [])) if state.get("search_broadened") else []
    errors = list(state.get("errors", []))
    logs = list(state.get("execution_log", []))
    for listings, warnings, entries in results:
        jobs.extend(listings)
        errors.extend(warnings)
        logs.extend(entries)
    if browser_tools is None:
        from tools.job_details import enrich_jobs
        jobs = await enrich_jobs(jobs)
        incomplete = sum(job.get("details_status") != "complete" for job in jobs)
        if incomplete:
            errors.append(f"Full descriptions unavailable for {incomplete} listings. Experience may be unknown. Up to 36 descriptions are retrieved per pass.")
    return {
        "scraped_jobs": jobs,
        "raw_html_pages": ["__structured__"] if jobs else [],
        "retry_count": state.get("retry_count", 0) + int(not jobs),
        "current_step": "extractor",
        "errors": list(dict.fromkeys(errors)),
        "execution_log": logs,
    }
