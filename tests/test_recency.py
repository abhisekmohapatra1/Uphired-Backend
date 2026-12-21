import unittest
from datetime import datetime, timezone
from agents.dates import posted_date
from agents.extractor_agent import extractor_node
from agents.ranker_agent import ranker_node
from tests.test_system import state
from tools.job_details import date_from_html

class RecencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_case_deduplication_and_newest_first(self):
        raw = [{"title":"Python Engineer", "skills":["Python", "python", "PYTHON"], "url":"https://example.com/"+key, "posted_at":date}
               for key,date in [("old","2025-01-01"),("new","2026-01-01"),("unknown","")]]
        request = state(user_skills=[" python "], scraped_jobs=raw)
        extracted = await extractor_node(request)
        result = await ranker_node({**request, **extracted})
        self.assertEqual([j.url.rsplit("/",1)[-1] for j in result["ranked_jobs"]], ["new","old","unknown"])
        for job in result["ranked_jobs"]:
            self.assertEqual(len(job.skills),1)
            self.assertEqual(job.matched_skills, job.skills)
            self.assertFalse(job.missing_skills)
            self.assertEqual(job.match_score,1)
    def test_dates(self):
        now=datetime(2026,12,21,tzinfo=timezone.utc)
        self.assertTrue(posted_date("2 days ago",now).startswith("2026-12-19"))
        self.assertEqual(posted_date("not provided",now),"")
        self.assertEqual(posted_date("2099-01-01",now),"")
        self.assertEqual(date_from_html('<script type="application/ld+json">{"@type":"JobPosting","datePosted":"2026-12-20"}</script>'),"2026-12-20")
