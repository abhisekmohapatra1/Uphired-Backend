"""Small hand-labelled regression set, not a claim about live-board accuracy."""
import unittest
from agents.matching import title_relevance

CASES = [
    ("Python developer", "Senior Python Engineer", True),
    ("Python developer", "Civil Engineer", False),
    ("Python developer", "Python Sales Manager", False),
    ("Python developer", "Python Backend Developer", True),
    ("Java developer", "JavaScript Developer", False),
    ("Java developer", "Senior Java Engineer", True),
    ("frontend developer", "Front End Engineer", True),
    ("frontend developer", "Frontend Designer", False),
    ("frontend developer", "Backend Engineer", False),
    ("backend engineer", "Back-end Developer", True),
    ("data scientist", "Senior Data Scientist", True),
    ("data scientist", "Data Engineer", False),
    ("data analyst", "Data Scientist", False),
    ("data analyst", "Senior Data Analyst", True),
    ("software engineer", "Civil Engineer", False),
    ("software engineer", "Backend Developer", True),
    ("software engineer", "Full Stack Engineer", True),
    ("software engineer", "Software Sales Manager", False),
    ("devops engineer", "Senior DevOps Engineer", True),
    ("devops engineer", "Data Engineer", False),
    ("machine learning engineer", "Machine Learning Engineer", True),
    ("machine learning engineer", "Mechanical Engineer", False),
    ("registered nurse", "Registered Nurse ICU", True),
    ("registered nurse", "Software Engineer", False),
    ("React developer", "React.js Engineer", True),
    ("React developer", "React Product Designer", False),
    ("Python backend developer", "Python Data Engineer", False),
    ("ML engineer", "Machine Learning Engineer", True),
]


class AccuracyRegressionTests(unittest.TestCase):
    def test_labelled_role_pairs(self):
        for query, title, expected in CASES:
            with self.subTest(query=query, title=title):
                self.assertEqual(title_relevance(title, query) >= .5, expected)


if __name__ == "__main__":
    unittest.main()
