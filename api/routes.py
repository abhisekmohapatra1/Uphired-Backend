"""Authenticated searches with durable results and explicit broadening approval."""
import asyncio
import uuid
from dataclasses import asdict
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from api.auth_routes import get_current_user
from db.database import AsyncSessionLocal, get_db
from db.models import Application, SearchSession, User
from graph.workflow import get_graph
from loguru import logger

router = APIRouter()
active_workflows: dict[str, dict] = {}
tasks: dict[str, asyncio.Task] = {}
MAX_ACTIVE = 4
admission_lock = asyncio.Lock()


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=2, max_length=200)
    skills: list[str] = Field(default_factory=list, max_length=50)
    experience_years: float = Field(default=0, ge=0, le=50)
    sites: list[Literal["linkedin", "remoteok", "indeed", "naukri", "wellfound", "ycombinator"]] = Field(default_factory=lambda: ["linkedin", "remoteok", "indeed"], min_length=1, max_length=6)
    market: Literal["global", "india", "us", "uk"] = "global"
    broadening_mode: Literal["review", "auto", "off"] = "review"
    relevance_mode: Literal["balanced", "strict"] = "balanced"
    location: str = Field(default="", max_length=100)
    remote_only: bool = False
    min_score: float = Field(default=0, ge=0, le=1)


class ReviewRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


async def persist(workflow_id):
    # JSON column reassignment keeps SQLAlchemy change tracking reliable.
    import copy
    async with AsyncSessionLocal() as db:
        row = await db.get(SearchSession, workflow_id)
        if row:
            row.payload = copy.deepcopy(active_workflows[workflow_id])
            await db.commit()


async def owned_run(workflow_id, user_id, db):
    row = await db.scalar(select(SearchSession).where(SearchSession.id == workflow_id, SearchSession.user_id == user_id))
    if not row:
        raise HTTPException(404, "Search not found")
    return row


async def launch(request, user, db, approved_queries=None, review=None):
    async with admission_lock:
        return await _launch(request, user, db, approved_queries, review)


async def _launch(request, user, db, approved_queries=None, review=None):
    if len(tasks) >= MAX_ACTIVE or any(value["user_id"] == user.id and value["status"] == "running" for value in active_workflows.values()):
        raise HTTPException(429, "A search is already running or the server is busy. Try again shortly.")
    workflow_id = str(uuid.uuid4())
    payload = {"status": "running", "logs": [], "result": None, "user_id": user.id}
    db.add(SearchSession(id=workflow_id, user_id=user.id, request=request.model_dump(), payload=payload))
    await db.commit()
    active_workflows[workflow_id] = payload
    task = asyncio.create_task(run_workflow(workflow_id, request, approved_queries, review))
    tasks[workflow_id] = task
    task.add_done_callback(lambda _: tasks.pop(workflow_id, None))
    return {"workflow_id": workflow_id, "status": "started"}


@router.post("/search-jobs")
async def search_jobs(request: SearchRequest, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    return await launch(request, user, db)


async def run_workflow(workflow_id, request, approved_queries=None, review=None):
    data = request.model_dump()
    state = {
        "user_query": data.pop("query"), "user_skills": data.pop("skills"),
        "preferred_sites": data.pop("sites"), **data,
        "messages": [], "current_step": "planner", "retry_count": 0, "max_retries": 1,
        "search_broadened": bool(approved_queries), "proposed_queries": approved_queries or [],
        "review_required": False, "search_plan": [], "raw_html_pages": [], "scraped_jobs": (review or {}).get("candidates", []),
        "extracted_jobs": [], "ranked_jobs": [], "final_report": "", "errors": [], "execution_log": [], "quality": {},
    }
    config = {"configurable": {"thread_id": workflow_id}, "recursion_limit": 35}
    try:
        async with asyncio.timeout(240):
            graph = await get_graph()
            async for chunk in graph.astream(state, config=config):
                for node_name, output in chunk.items():
                    active_workflows[workflow_id]["logs"] = output.get("execution_log", active_workflows[workflow_id]["logs"])
                    active_workflows[workflow_id]["current_node"] = node_name
                    await persist(workflow_id)
            final = (await graph.aget_state(config)).values
            # Keep the first pass available if a board rate-limits the follow-up.
            if review and not final.get("ranked_jobs"):
                remaining = [q for q in review["queries"] if q not in approved_queries]
                final.update(review_required=bool(remaining), proposed_queries=remaining)
            if final.get("review_required"):
                active_workflows[workflow_id]["_review"] = {
                    "queries": final["proposed_queries"],
                    "candidates": [asdict(job) for job in final.get("extracted_jobs", [])[:150]],
                }
            active_workflows[workflow_id].update(status="done", result={
                "report": final.get("final_report", ""),
                "jobs": [{**asdict(job), "score": job.match_score} for job in final.get("ranked_jobs", [])],
                "review_required": final.get("review_required", False),
                "proposed_queries": final.get("proposed_queries", []),
                "broadened": final.get("search_broadened", False),
                "quality": final.get("quality", {}),
                "warnings": final.get("errors", []),
            })
    except asyncio.CancelledError:
        active_workflows[workflow_id].update(status="cancelled")
    except TimeoutError:
        active_workflows[workflow_id].update(status="error", error="Search timed out. Try fewer platforms or a more specific query.")
    except Exception:
        logger.exception("Search {} failed", workflow_id)
        active_workflows[workflow_id].update(status="error", error="Search could not complete. Please try again.")
    finally:
        try:
            await persist(workflow_id)
        finally:
            active_workflows.pop(workflow_id, None)
            # Each run owns a checkpointer, released when this coroutine finishes.


@router.get("/job-results/{workflow_id}")
async def get_results(workflow_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    row = await owned_run(workflow_id, user.id, db)
    payload = {key: value for key, value in row.payload.items() if key not in {"user_id", "_review"}}
    result = payload.get("result") or {}
    jobs = result.get("jobs", [])
    if jobs:
        # Keep the search snapshot immutable, but show the owner's current stage.
        statuses = dict((await db.execute(
            select(Application.url, Application.status).where(
                Application.user_id == user.id, Application.url.in_([job["url"] for job in jobs])
            )
        )).all())
        payload["result"] = {**result, "jobs": [
            {**job, "application_status": statuses.get(job["url"])} for job in jobs
        ]}
    return payload


@router.post("/job-results/{workflow_id}/review")
async def approve_broadening(workflow_id: str, req: ReviewRequest, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    row = await owned_run(workflow_id, user.id, db)
    result = row.payload.get("result") or {}
    if not result.get("review_required"):
        raise HTTPException(409, "This search is not awaiting broadening approval")
    if not all(query in result.get("proposed_queries", []) for query in req.queries):
        raise HTTPException(422, "Select a proposed query. Start a new search to change the role.")
    return await launch(SearchRequest(**row.request), user, db, list(dict.fromkeys(req.queries)), row.payload.get("_review"))


@router.post("/job-results/{workflow_id}/cancel")
async def cancel(workflow_id: str, db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    await owned_run(workflow_id, user.id, db)
    if workflow_id in tasks:
        task = tasks[workflow_id]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if workflow_id in active_workflows:
            active_workflows[workflow_id]["status"] = "cancelled"
            await persist(workflow_id)
            active_workflows.pop(workflow_id, None)
    return {"message": "Cancellation requested"}


@router.get("/search-history")
async def history(db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    rows = (await db.scalars(select(SearchSession).where(SearchSession.user_id == user.id).order_by(SearchSession.created_at.desc()).limit(30))).all()
    return [{"id": row.id, "query": row.request["query"], "status": row.payload["status"], "created_at": row.created_at, "count": len((row.payload.get("result") or {}).get("jobs", []))} for row in rows]
