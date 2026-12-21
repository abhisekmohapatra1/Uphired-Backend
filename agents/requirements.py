"""Extract explicit experience evidence without assuming eligibility."""
import re
from bs4 import BeautifulSoup


def plain_text(value):
    return BeautifulSoup(value or "", "html.parser").get_text("\n", strip=True)


def experience(text):
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
             "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    normalized = text.lower()
    for word, number in words.items():
        normalized = re.sub(rf"\b{word}\b", str(number), normalized)
    requirements = []
    for sentence in re.split(r"[\n.;]", normalized):
        if re.search(r"\b(company|our history|serving clients|we have)\b", sentence):
            continue
        if re.search(r"\b(preferred|desirable|nice to have|or equivalent|or a|or masters?|or bachelors?|or phd)\b", sentence):
            continue
        if not re.search(r"experience|exp\b|\brequired\b|\bminimum\b|\bat least\b|\(.*years", sentence):
            continue
        for match in re.finditer(r"\b(\d{1,2})(?:\s*(?:-|–|to)\s*(\d{1,2}))?\s*\+?\s*(?:years?|yrs?)\b", sentence):
            low, high = int(match[1]), int(match[2]) if match[2] else None
            if low <= 40 and (high is None or low <= high <= 40):
                requirements.append((low, high, sentence.strip()[:500]))
    return max(requirements, key=lambda item: item[0]) if requirements else (None, None, "")


def explicit_skills(text, candidate_skills=()):
    vocabulary = ['Python', 'Java', 'JavaScript', 'TypeScript', 'SQL', 'React', 'Docker',
                  'Kubernetes', 'AWS', 'Azure', 'GCP', 'LangChain', 'LangGraph', 'CrewAI',
                  'AutoGen', 'RAG', 'LLM', 'PyTorch', 'TensorFlow', 'FastAPI', 'Django',
                  'PostgreSQL', 'MongoDB', 'Redis', 'Git', 'Go', 'Rust', 'C++', 'C#']
    vocabulary = list(dict.fromkeys(vocabulary + list(candidate_skills)))
    return [skill for skill in vocabulary if re.search(r'(?<!\w)' + re.escape(skill) + r'(?!\w)', text, re.I)]
