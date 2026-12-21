"""Hermetic regressions: no live boards, LLM requests, or existing database writes."""
import asyncio
import pymupdf
import os
import unittest
from unittest.mock import patch

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["OPENROUTER_API_KEY"] = "test-placeholder"
os.environ["AUTH_SECRET_KEY"] = "test-only-secret-not-for-deployment-123456"

from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy import select
from fastapi import FastAPI
from db.models import Base, User, ApplicationEvent, SearchSession
from db.database import get_db
from api.auth_routes import router as auth_router, create_token
from api.application_routes import router as application_router
from api import profile_routes
from db.models import UserProfile
from tempfile import TemporaryDirectory
from pathlib import Path
from api import routes
from agents.matching import canonical_url, broadening_queries, title_relevance
from agents.ranker_agent import ranker_node, _semantic_skill_score
from agents import resume_parser_agent
from langchain_core.messages import AIMessage
from graph.state import JobListing
from graph.workflow import build_graph, make_checkpointer



class FakeBrowser:
    def __init__(self, response=None):
        self.calls = []
        self.response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def search_remoteok(self, query):
        self.calls.append(query)
        return self.response(query) if self.response else []


def state(**updates):
    return {"user_query": "Python developer", "user_skills": ["Python"], "experience_years": 2,
            "preferred_sites": ["remoteok"], "market": "global", "messages": [], "current_step": "planner",
            "retry_count": 0, "max_retries": 1, "search_broadened": False, "search_plan": [],
            "raw_html_pages": [], "scraped_jobs": [], "extracted_jobs": [], "ranked_jobs": [],
            "final_report": "", "errors": [], "execution_log": [], "broadening_mode": "review",
            "relevance_mode": "balanced", "location": "", "remote_only": False, "min_score": 0,
            "proposed_queries": [], "review_required": False, "quality": {}, **updates}


class MatchingTests(unittest.IsolatedAsyncioTestCase):
    async def test_agentic_search_broadens_across_titles_and_respects_city(self):
        def listings(query):
            return [
                {"title": "AI Engineer", "location": "Bangalore", "url": "https://example.com/ai"},
                {"title": "LLM Engineer", "location": "Bengaluru", "url": "https://example.com/llm"},
                {"title": "AI Agents Engineer", "location": "Delhi", "url": "https://example.com/delhi"},
                {"title": "AI Sales Engineer", "location": "Bangalore", "url": "https://example.com/sales"},
                {"title": "Civil Engineer", "location": "Bangalore", "url": "https://example.com/civil"},
            ]
        browser = FakeBrowser(listings)
        graph = build_graph(browser_tools=browser)
        request = state(user_query="Agentic AI Engineer", user_skills=["LangGraph"], location="Bengaluru")
        reviewed = await graph.ainvoke(request)
        self.assertTrue(reviewed["review_required"])
        self.assertEqual(reviewed["proposed_queries"], ["LLM Engineer", "Generative AI Engineer", "AI Engineer"])
        result = await graph.ainvoke({**request, "broadening_mode": "auto"})
        self.assertEqual({job.title for job in result["ranked_jobs"]}, {"AI Engineer", "LLM Engineer"})
        self.assertEqual(result["quality"]["excluded"]["location"], 4)
        self.assertTrue(all(job.match_reasons[0].startswith("Related role:") for job in result["ranked_jobs"]))
        strict = await graph.ainvoke({**request, "broadening_mode": "auto", "relevance_mode": "strict"})
        self.assertEqual(strict["ranked_jobs"], [])

    async def test_remoteok_reuses_feed_for_approved_titles(self):
        from tools.browser_tools import BrowserTools
        jobs = [{"title": "LLM Engineer"}, {"title": "Generative AI Developer"}]
        async with BrowserTools() as browser:
            with patch("tools.browser_tools._remoteok_feed_sync", return_value=jobs) as fetch:
                self.assertEqual(await browser.search_remoteok("LLM Engineer"), jobs[:1])
                self.assertEqual(await browser.search_remoteok("Generative AI Engineer"), jobs[1:])
                fetch.assert_called_once()

    async def test_agent_framework_evidence_and_direct_titles(self):
        jobs = [
            JobListing(title="Software Engineer", skills=["LangGraph"], url="https://example.com/1"),
            JobListing(title="AI Agents Engineer", url="https://example.com/2"),
            JobListing(title="Recruiter", skills=["LangGraph"], url="https://example.com/3"),
        ]
        ranked = await ranker_node(state(user_query="Agentic AI Engineer", extracted_jobs=jobs))
        self.assertEqual([job.title for job in ranked["ranked_jobs"]], ["AI Agents Engineer", "Software Engineer"])

    async def test_resume_parser_accepts_fenced_json_and_rejects_non_objects(self):
        async def fenced(_):
            return AIMessage(content='\x60\x60\x60json\n{"skills":["Python"]}\n\x60\x60\x60')
        async def array(_):
            return AIMessage(content='["Python"]')
        with patch.object(resume_parser_agent.llm, "ainvoke", fenced):
            self.assertEqual(await resume_parser_agent.parse_resume("Candidate"), {"skills": ["Python"]})
        with patch.object(resume_parser_agent.llm, "ainvoke", array):
            with self.assertRaises(ValueError):
                await resume_parser_agent.parse_resume("Candidate")

    def test_related_frameworks_are_not_equivalent_skills(self):
        self.assertEqual(_semantic_skill_score(["Django", "Flask", "FastAPI"], ["Python"]), 0)
        self.assertEqual(_semantic_skill_score(["React.js", "K8s"], ["React", "Kubernetes"]), 1)

    def test_role_boundaries_and_synonyms(self):
        self.assertEqual(title_relevance("Civil Engineer", "Python engineer"), 0)
        self.assertEqual(title_relevance("JavaScript developer", "Java developer"), 0)
        self.assertEqual(title_relevance("Python Engineer", "Python developer"), 1)
        self.assertEqual(title_relevance("Staff Front End Engineer", "frontend developer"), 1)

    def test_url_identity_and_unsafe_schemes(self):
        self.assertEqual(canonical_url("https://EXAMPLE.com/job?id=1&utm_source=x#apply"), "https://example.com/job?id=1")
        self.assertEqual(canonical_url("javascript:alert(1)"), "")
        self.assertEqual(canonical_url("https://user:password@example.com/job"), "")

    def test_broadening_preserves_domain(self):
        queries = broadening_queries("Senior Python developer")
        self.assertEqual(queries, ["Python developer", "Python engineer"])

    async def test_scores_explain_and_deduplicate(self):
        jobs = [JobListing(title="Python Developer", company="A", url="https://example.com/1?utm_source=x", skills=["python", "django"]),
                JobListing(title="Python Developer", company="A", url="https://example.com/1", skills=["python", "django"]),
                JobListing(title="Civil Engineer", company="B", url="https://example.com/2", skills=["python"])]
        result = await ranker_node(state(extracted_jobs=jobs))
        self.assertEqual(len(result["ranked_jobs"]), 1)
        job = result["ranked_jobs"][0]
        self.assertEqual(job.match_score, .85)
        self.assertEqual(job.matched_skills, ["python"])
        self.assertEqual(job.missing_skills, ["django"])
        self.assertEqual(result["quality"]["filtered"], 1)
        self.assertEqual(result["quality"]["duplicates"], 1)
        self.assertTrue(job.match_reasons)

    async def test_strict_filters_and_missing_evidence(self):
        job = JobListing(title="Python Engineer", url="https://example.com/a", location="Bengaluru")
        balanced = await ranker_node(state(user_query="Python backend developer", extracted_jobs=[job]))
        strict = await ranker_node(state(user_query="Python backend developer", relevance_mode="strict", extracted_jobs=[job]))
        self.assertEqual(len(balanced["ranked_jobs"]), 1)
        self.assertFalse(strict["ranked_jobs"])
        self.assertFalse((await ranker_node(state(remote_only=True, extracted_jobs=[job])))["ranked_jobs"])
        self.assertFalse((await ranker_node(state(location="Delhi", extracted_jobs=[job])))["ranked_jobs"])
        self.assertEqual((await ranker_node(state(extracted_jobs=[job])))["ranked_jobs"][0].match_score, .7)

    async def test_review_does_not_search_unapproved_queries(self):
        browser = FakeBrowser()
        graph = build_graph(checkpointer=make_checkpointer(), browser_tools=browser)
        result = await graph.ainvoke(state(), config={"configurable": {"thread_id": "review"}})
        self.assertEqual(browser.calls, ["Python developer"])
        self.assertTrue(result["review_required"])
        self.assertEqual(result["proposed_queries"], ["Python engineer"])

    async def test_auto_broadens_once_after_irrelevant_results(self):
        browser = FakeBrowser(lambda query: [{"title": "Civil Engineer", "url": "https://example.com/civil"}])
        graph = build_graph(checkpointer=make_checkpointer(), browser_tools=browser)
        result = await graph.ainvoke(state(broadening_mode="auto"), config={"configurable": {"thread_id": "auto"}})
        self.assertEqual(browser.calls, ["Python developer", "Python engineer"])
        self.assertTrue(result["search_broadened"])
        self.assertFalse(result["ranked_jobs"])

    async def test_auto_broadening_finds_synonym_without_changing_intent(self):
        browser = FakeBrowser(lambda query: [{"title": "Python Engineer", "url": "https://example.com/python", "skills": ["Python"]}] if query == "Python engineer" else [])
        graph = build_graph(checkpointer=make_checkpointer(), browser_tools=browser)
        result = await graph.ainvoke(state(broadening_mode="auto"), config={"configurable": {"thread_id": "found"}})
        self.assertEqual(len(result["ranked_jobs"]), 1)
        self.assertEqual(result["user_query"], "Python developer")
        self.assertFalse(result["review_required"])

    async def test_broadening_can_be_disabled(self):
        browser = FakeBrowser()
        result = await build_graph(browser_tools=browser).ainvoke(state(broadening_mode="off"))
        self.assertFalse(result["review_required"])
        self.assertEqual(len(browser.calls), 1)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with self.sessions() as db:
            db.add_all([User(id=1, email="one@example.com", hashed_password="unused"), User(id=2, email="two@example.com", hashed_password="unused")])
            await db.commit()
        async def test_db():
            async with self.sessions() as db:
                yield db
        self.app = FastAPI()
        self.app.include_router(auth_router, prefix="/api")
        self.app.include_router(application_router, prefix="/api")
        self.app.include_router(routes.router, prefix="/api")
        self.app.include_router(profile_routes.router, prefix="/api")
        self.app.dependency_overrides[get_db] = test_db
        self.client = AsyncClient(transport=ASGITransport(app=self.app), base_url="http://test")
        self.auth = {"Authorization": f"Bearer {create_token(1)}"}
        self.other = {"Authorization": f"Bearer {create_token(2)}"}
        self.session_patch = patch.object(routes, "AsyncSessionLocal", self.sessions)
        self.session_patch.start()

    async def asyncTearDown(self):
        pending = list(routes.tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        routes.tasks.clear()
        routes.active_workflows.clear()
        self.session_patch.stop()
        await self.client.aclose()
        await self.engine.dispose()

    async def create(self, **values):
        return await self.client.post("/api/applications", headers=self.auth, json={"title": "Python Developer", "company": "Example", "url": "https://example.com/job", **values})

    async def test_authentication_required(self):
        self.assertEqual((await self.client.get("/api/applications")).status_code, 401)
        self.assertEqual((await self.client.post("/api/search-jobs", json={"query": "Python"})).status_code, 401)

    async def test_application_lifecycle_and_optimistic_conflict(self):
        created = await self.create()
        self.assertEqual(created.status_code, 201, created.text)
        item = created.json()
        updated = await self.client.patch(f"/api/applications/{item['id']}", headers=self.auth, json={"version": 1, "status": "applied", "notes": "Sent resume", "follow_up": "2020-01-01"})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["version"], 2)
        conflict = await self.client.patch(f"/api/applications/{item['id']}", headers=self.auth, json={"version": 1, "status": "offer"})
        self.assertEqual(conflict.status_code, 409)
        events = await self.client.get(f"/api/applications/{item['id']}/events", headers=self.auth)
        self.assertEqual(len(events.json()), 2)
        stats = (await self.client.get("/api/applications/summary", headers=self.auth)).json()
        self.assertEqual(stats["follow_ups_due"], 1)
        self.assertEqual(stats["counts"]["applied"], 1)
        cleared = await self.client.patch(f"/api/applications/{item['id']}", headers=self.auth, json={"version": 2, "follow_up": None})
        self.assertIsNone(cleared.json()["follow_up"])
        self.assertEqual((await self.client.delete(f"/api/applications/{item['id']}", headers=self.auth)).status_code, 204)
        async with self.sessions() as db:
            self.assertIsNone(await db.scalar(select(ApplicationEvent)))

    async def test_user_isolation_for_every_operation(self):
        item = (await self.create()).json()
        path = f"/api/applications/{item['id']}"
        self.assertEqual((await self.client.get("/api/applications", headers=self.other)).json()["total"], 0)
        self.assertEqual((await self.client.get(path + "/events", headers=self.other)).status_code, 404)
        self.assertEqual((await self.client.patch(path, headers=self.other, json={"version": 1, "notes": "bad"})).status_code, 404)
        self.assertEqual((await self.client.delete(path, headers=self.other)).status_code, 404)
        self.assertEqual((await self.client.get("/api/applications/summary", headers=self.other)).json()["total"], 0)
        self.assertNotIn("Python", (await self.client.get("/api/applications/export", headers=self.other)).text)

    async def test_duplicate_and_input_validation(self):
        await self.create()
        self.assertEqual((await self.create()).status_code, 409)
        self.assertEqual((await self.create(url="javascript:alert(1)")).status_code, 422)
        self.assertEqual((await self.create(title="   ")).status_code, 422)
        self.assertEqual((await self.client.patch("/api/applications/1", headers=self.auth, json={"version": 1, "status": "fake"})).status_code, 422)
        self.assertEqual((await self.client.patch("/api/applications/1", headers=self.auth, json={"version": 1, "notes": None})).status_code, 422)
        self.assertEqual((await self.client.get("/api/applications?limit=101", headers=self.auth)).status_code, 422)

    async def test_filters_pagination_and_csv_formula_protection(self):
        await self.create(title="=HYPERLINK(1)", company="50% Labs")
        await self.create(url="https://example.com/second", title="Analyst", company="Other")
        listed = (await self.client.get("/api/applications?q=50%25&limit=1", headers=self.auth)).json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(len(listed["items"]), 1)
        self.assertEqual((await self.client.get("/api/applications?offset=1&limit=1", headers=self.auth)).json()["total"], 2)
        exported = await self.client.get("/api/applications/export", headers=self.auth)
        self.assertIn("'=HYPERLINK", exported.text)

    async def test_registration_and_password_validation(self):
        bad = await self.client.post("/api/auth/register", json={"email": "bad", "password": "123"})
        self.assertEqual(bad.status_code, 422)
        created = await self.client.post("/api/auth/register", json={"email": " New@Example.com ", "password": "valid-password"})
        self.assertEqual(created.status_code, 200, created.text)
        login = await self.client.post("/api/auth/login", data={"username": "NEW@EXAMPLE.COM", "password": "valid-password"})
        self.assertEqual(login.status_code, 200)
        self.assertEqual((await self.client.post("/api/auth/register", json={"email": "new@example.com", "password": "valid-password"})).status_code, 400)

    async def test_review_reuses_candidates_when_board_becomes_unavailable(self):
        def listings(query):
            if query == "Agentic AI Engineer":
                return [{"title": "LLM Engineer", "location": "Bangalore", "url": "https://example.com/llm"}]
            raise RuntimeError("board unavailable")

        async def graph():
            return build_graph(checkpointer=make_checkpointer(), browser_tools=FakeBrowser(listings))

        async def finish(response):
            await asyncio.gather(*list(routes.tasks.values()))
            path = "/api/job-results/" + response.json()["workflow_id"]
            payload = (await self.client.get(path, headers=self.auth)).json()
            self.assertNotIn("_review", payload)
            return path, payload["result"]

        with patch.object(routes, "get_graph", graph):
            path, result = await finish(await self.client.post("/api/search-jobs", headers=self.auth,
                json={"query": "Agentic AI Engineer", "location": "Bengaluru", "sites": ["remoteok"]}))
            self.assertFalse(result["jobs"])
            path, result = await finish(await self.client.post(path + "/review", headers=self.auth,
                json={"queries": ["Generative AI Engineer"]}))
            self.assertTrue(result["review_required"])
            self.assertNotIn("Generative AI Engineer", result["proposed_queries"])
            _, result = await finish(await self.client.post(path + "/review", headers=self.auth,
                json={"queries": ["LLM Engineer"]}))
            self.assertEqual([job["title"] for job in result["jobs"]], ["LLM Engineer"])
            self.assertTrue(result["warnings"])

    async def test_search_history_and_approved_resume_are_owned(self):
        browser = FakeBrowser()
        async def graph():
            return build_graph(checkpointer=make_checkpointer(), browser_tools=browser)
        with patch.object(routes, "get_graph", graph):
            response = await self.client.post("/api/search-jobs", headers=self.auth, json={"query": "Python developer", "sites": ["remoteok"]})
            self.assertEqual(response.status_code, 200, response.text)
            wid = response.json()["workflow_id"]
            await asyncio.gather(*list(routes.tasks.values()))
            result = (await self.client.get(f"/api/job-results/{wid}", headers=self.auth)).json()
            self.assertTrue(result["result"]["review_required"])
            self.assertEqual((await self.client.get(f"/api/job-results/{wid}", headers=self.other)).status_code, 404)
            self.assertEqual((await self.client.get("/api/search-history", headers=self.other)).json(), [])
            bad = await self.client.post(f"/api/job-results/{wid}/review", headers=self.auth, json={"queries": ["nurse"]})
            self.assertEqual(bad.status_code, 422)
            approved = await self.client.post(f"/api/job-results/{wid}/review", headers=self.auth, json={"queries": ["Python engineer"]})
            self.assertEqual(approved.status_code, 200, approved.text)
            await asyncio.gather(*list(routes.tasks.values()))
            self.assertEqual(browser.calls, ["Python developer", "Python engineer"])
            result2 = (await self.client.get(f"/api/job-results/{approved.json()['workflow_id']}", headers=self.auth)).json()
            self.assertFalse(result2["result"]["review_required"])
            self.assertEqual(len((await self.client.get("/api/search-history", headers=self.auth)).json()), 2)

    async def test_graph_initialization_failure_is_persisted(self):
        async def broken():
            raise RuntimeError("private implementation detail")
        with patch.object(routes, "get_graph", broken):
            response = await self.client.post("/api/search-jobs", headers=self.auth, json={"query": "Python", "sites": ["remoteok"]})
            await asyncio.gather(*list(routes.tasks.values()))
            result = (await self.client.get(f"/api/job-results/{response.json()['workflow_id']}", headers=self.auth)).json()
            self.assertEqual(result["status"], "error")
            self.assertNotIn("private", result["error"])

    async def test_manual_profile_and_resume_ownership(self):
        response = await self.client.patch("/api/profile/me", headers=self.auth, json={"full_name": "Owner", "skills": ["Python"], "experience_years": 2})
        self.assertEqual(response.status_code, 200, response.text)
        profile = (await self.client.get("/api/profile/me", headers=self.auth)).json()
        self.assertEqual(profile["skills"], ["Python"])
        self.assertEqual((await self.client.get("/api/profile/me", headers=self.other)).status_code, 404)
        with TemporaryDirectory() as temp:
            pdf = Path(temp) / "owner.pdf"
            pdf.write_bytes(b"%PDF-1.4\nfixture")
            async with self.sessions() as db:
                row = await db.scalar(select(UserProfile).where(UserProfile.user_id == 1))
                row.resume_path = str(pdf)
                await db.commit()
            with patch.object(profile_routes, "UPLOAD_DIR", temp):
                self.assertEqual((await self.client.get("/api/profile/resume", headers=self.auth)).content, pdf.read_bytes())
                self.assertEqual((await self.client.get("/api/profile/resume", headers=self.other)).status_code, 404)

    async def test_upload_limits_and_parser_cannot_change_owner(self):
        bad = await self.client.post("/api/profile/upload-resume", headers=self.auth, files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
        self.assertEqual(bad.status_code, 400)
        huge = await self.client.post("/api/profile/upload-resume", headers=self.auth, files={"file": ("large.pdf", b"%PDF-" + b"x" * (5 * 1024 * 1024), "application/pdf")})
        self.assertEqual(huge.status_code, 413)
        async def parse(_):
            return {"full_name": "Parsed Owner", "user_id": 2, "skills": "wrong shape"}
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), "Fixture resume: Python engineer")
            pdf = document.tobytes()
        with TemporaryDirectory() as temp, patch.object(profile_routes, "UPLOAD_DIR", temp), patch.object(profile_routes, "parse_resume", parse):
            upload = await self.client.post("/api/profile/upload-resume", headers=self.auth, data={"parse_with_ai": "true"}, files={"file": ("../../unsafe.pdf", pdf, "application/pdf")})
            self.assertEqual(upload.status_code, 200, upload.text)
            profile = (await self.client.get("/api/profile/me", headers=self.auth)).json()
            self.assertEqual(profile["user_id"], 1)
            self.assertEqual(profile["full_name"], "Parsed Owner")
            self.assertEqual(profile["skills"], [])
            self.assertTrue(Path(profile["resume_path"]).resolve().is_relative_to(Path(temp).resolve()))
            previous = Path(profile["resume_path"])
            with patch.object(profile_routes, "parse_resume", side_effect=RuntimeError("provider down")):
                replacement = await self.client.post("/api/profile/upload-resume", headers=self.auth, data={"parse_with_ai": "true"}, files={"file": ("resume.pdf", pdf, "application/pdf")})
            self.assertEqual(replacement.status_code, 200, replacement.text)
            self.assertIn("temporarily unavailable", replacement.json()["message"])
            self.assertFalse(previous.exists())
            self.assertEqual((await self.client.get("/api/profile/resume", headers=self.auth)).content, pdf)
            broken = await self.client.post("/api/profile/upload-resume", headers=self.auth, files={"file": ("broken.pdf", b"%PDF-1.4\ncorrupt")})
            self.assertEqual(broken.status_code, 422)
            self.assertEqual((await self.client.get("/api/profile/resume", headers=self.auth)).content, pdf)

    async def test_cancellation_and_per_user_admission(self):
        entered = asyncio.Event()
        class SlowGraph:
            async def astream(self, *args, **kwargs):
                entered.set()
                await asyncio.sleep(60)
                yield {}
        async def graph():
            return SlowGraph()
        with patch.object(routes, "get_graph", graph):
            started = await self.client.post("/api/search-jobs", headers=self.auth, json={"query": "Python developer"})
            wid = started.json()["workflow_id"]
            await asyncio.wait_for(entered.wait(), 3)
            blocked = await self.client.post("/api/search-jobs", headers=self.auth, json={"query": "Python developer"})
            self.assertEqual(blocked.status_code, 429)
            self.assertEqual((await self.client.post(f"/api/job-results/{wid}/cancel", headers=self.other)).status_code, 404)
            self.assertEqual((await self.client.post(f"/api/job-results/{wid}/cancel", headers=self.auth)).status_code, 200)
            result = (await self.client.get(f"/api/job-results/{wid}", headers=self.auth)).json()
            self.assertEqual(result["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
