import unittest
from agents.requirements import experience
from agents.extractor_agent import extractor_node
from agents.ranker_agent import ranker_node
from tools.job_details import description_from_html


class RequirementTests(unittest.IsolatedAsyncioTestCase):
    def test_explicit_and_ambiguous_requirements(self):
        for text in ['Experience: 8+ years', 'Minimum eight years experience', 'Engineer (8-12 years)', '8 to 10 years of experience required']:
            self.assertEqual(experience(text)[0], 8)
        for text in ['8 years preferred', 'Our company has 20 years experience', '5 years with bachelors or masters with 2 years experience']:
            self.assertIsNone(experience(text)[0])

    async def test_generic_software_title_with_explicit_python_requirement(self):
        state = {'user_query': 'Python developer', 'experience_years': 2, 'user_skills': ['Python'], 'scraped_jobs': [
            {'title': 'Software Engineer', 'description': 'Python required. 2 years of experience required.', 'url': 'https://example.com/python'},
            {'title': 'Civil Engineer', 'description': 'Python required. 2 years of experience required.', 'url': 'https://example.com/civil'},
            {'title': 'Software Engineer', 'description': 'Python required. 8 years of experience required.', 'url': 'https://example.com/senior'},
        ]}
        state.update(await extractor_node(state))
        result = await ranker_node(state)
        self.assertEqual([j.url for j in result['ranked_jobs']], ['https://example.com/python'])

    def test_structured_description(self):
        html = '<script type="application/ld+json">{"@type":"JobPosting","description":"<p>Minimum 8 years experience</p>"}</script>'
        self.assertIn('8 years', description_from_html(html))

    async def test_experience_filter_and_skills_from_full_description(self):
        state = {'user_query': 'Python Engineer', 'experience_years': 2, 'user_skills': ['Python', 'LangGraph'], 'scraped_jobs': [
            {'title': 'Python Engineer', 'description': '8 years of experience required. Python LangGraph', 'url': 'https://example.com/senior'},
            {'title': 'Python Engineer', 'description': 'Minimum 2 years experience. Python LangGraph', 'url': 'https://example.com/junior'},
            {'title': 'Python Engineer', 'description': 'Python Java', 'url': 'https://example.com/unknown'},
        ]}
        state.update(await extractor_node(state))
        result = await ranker_node(state)
        self.assertEqual(result['quality']['excluded']['experience'], 1)
        self.assertEqual(result['ranked_jobs'][0].url, 'https://example.com/junior')
        self.assertEqual(result['ranked_jobs'][0].matched_skills, ['LangGraph', 'Python'])
        self.assertEqual(result['ranked_jobs'][1].experience_status, 'unknown')
