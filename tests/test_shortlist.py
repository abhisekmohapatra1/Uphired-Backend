import unittest
from agents.requirements import experience, explicit_skills, plain_text
from agents.ranker_agent import ranker_node
from graph.state import JobListing
from tools.job_details import posting_details, merge_listings, pending_details


class ShortlistTests(unittest.IsolatedAsyncioTestCase):
    def test_mixed_requirements_and_fractions(self):
        self.assertEqual(experience("Minimum 2.5 years of experience")[0], 2.5)
        self.assertEqual(experience("30 months of experience")[0], 2.5)
        self.assertEqual(experience("8 years of experience required, Python preferred.")[0], 8)
        self.assertEqual(experience("8+ years building production systems")[0], 8)
        self.assertIsNone(experience("Up to 5 years of experience")[0])
        self.assertFalse(explicit_skills("Go to the application link.", ["go"]))
        self.assertIn("Pinecone", explicit_skills("Use pinecone", ["Pinecone"]))
        self.assertEqual(experience(plain_text("<p>Minimum <strong>8</strong> years</p><p>Python preferred</p>"))[0], 8)
        self.assertIn("Go", explicit_skills("Skills: Go, SQL"))

    def test_budget_for_unread_descriptions_and_duplicate_evidence(self):
        complete = [{"url": f"https://example.com/{i}", "details_status": "complete", "description": "8 years required"} for i in range(36)]
        pending = [{"url": f"https://example.com/a{i}", "source": "a"} for i in range(40)]
        late = {"url": "https://example.com/b", "source": "b"}
        merged = merge_listings(complete + pending + [late, {"url":"https://example.com/0?utm_source=foo"}])
        self.assertEqual(merged[0]["description"], "8 years required")
        self.assertEqual(len(pending_details(merged)), 36)
        self.assertIn(late, pending_details(merged))

    async def test_llm_evidence_in_ai_role_without_relaxing_experience(self):
        jobs = [JobListing(title=title, url="https://example.com/" + str(i), description="Deploy LLMs", experience_min=minimum)
                for i, (title, minimum) in enumerate([("AI Engineer", 2), ("ML Engineer", 5), ("AI Sales Engineer", 2)])]
        state = {"user_query": "LLM Engineer", "experience_years": 2, "extracted_jobs": jobs}
        result = await ranker_node(state)
        self.assertEqual([j.title for j in result["ranked_jobs"]], ["AI Engineer"])
        self.assertEqual(result["quality"]["excluded"]["experience"], 1)
        self.assertFalse((await ranker_node({**state, "relevance_mode":"strict"}))["ranked_jobs"])

    async def test_senior_title_with_specialist_minimum_needs_review(self):
        job = JobListing(title="Lead AI Engineer", url="https://example.com/lead",
                         experience_min=2, experience_evidence="2 years of Python experience")
        result = await ranker_node({"user_query":"AI Engineer", "experience_years":2, "extracted_jobs":[job]})
        self.assertEqual(result["ranked_jobs"][0].experience_status, "unknown")

    async def test_expiration_and_reposts(self):
        data = posting_details('<script type="application/ld+json">{"@type":"JobPosting","validThrough":"2020-01-01","description":"Python"}</script>')
        def listing(key, date, **fields):
            return JobListing(title="Python Engineer", company="Acme", url="https://example.com/"+key, posted_at=date, **fields)
        result = await ranker_node({"user_query": "Python Engineer", "user_skills":["Python"], "extracted_jobs":[
            listing("closed","2020-01-01", **data), listing("old","2025-01-01",skills=["Python"]), listing("new","2025-03-01")]})
        self.assertEqual(result["quality"]["excluded"]["expired"], 1)
        self.assertEqual([j.url for j in result["ranked_jobs"]], ["https://example.com/new"])
