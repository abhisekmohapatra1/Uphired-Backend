"""Extract explicit experience evidence without assuming eligibility."""
import re
from bs4 import BeautifulSoup


def plain_text(value):
    soup = BeautifulSoup(value or "", "html.parser")
    for tag in soup.find_all(["li", "p", "div", "br", "h2", "h3", "h4"]):
        tag.insert_after("\n")
    return "\n".join(" ".join(line.split()) for line in soup.get_text(" ").splitlines() if line.strip())


_NUM = r"\d{1,3}(?:\.\d+)?"
_DURATION = re.compile(
    rf"(?<![\d.])({_NUM})(?:\s*(?:-|\u2013|\u2014|to)\s*({_NUM}))?"
    r"\s*\+?\s*(years?|yrs?|months?|mos?)\b", re.I)
_OPTIONAL = re.compile(r"\b(preferred|desirable|nice to have|optional|a plus|ideally)\b", re.I)
_WORDS = dict(zip("zero one two three four five six seven eight nine ten".split(), range(11)))


def experience(text):
    """Keep the strongest mandatory minimum and its original supporting clause."""
    requirements = []
    for sentence in re.split(r"[\n;!?]|\.(?!\d)", text):
        if re.search(r"\bor (?:an? |equivalent|masters?|bachelors?|phd)|\b(?:masters?|bachelors?)\b.*\bor\b", sentence, re.I):
            continue
        for clause in re.split(r",|\b(?:but|however)\b", sentence, flags=re.I):
            if _OPTIONAL.search(clause) or re.search(
                r"\b(our company|our history|serving clients|we have|founded|up to|no more than|not required)\b", clause, re.I
            ):
                continue
            normalized = re.sub(r"\b(" + "|".join(_WORDS) + r")\b",
                                lambda m: str(_WORDS[m[0]]), clause.lower())
            if not re.search(r"experience|\bexp\b|required|minimum|at least|\(.*(?:yrs?|years?)|\byears? (?:building|developing|working|in|with)\b", normalized):
                continue
            for match in _DURATION.finditer(normalized):
                scale = 12 if match[3].startswith("m") else 1
                low = float(match[1]) / scale
                high = float(match[2]) / scale if match[2] else None
                if low <= 50 and (high is None or low <= high <= 50):
                    requirements.append((low, high, clause.strip()[:500]))
    return max(requirements, key=lambda item: item[0]) if requirements else (None, None, "")


def explicit_skills(text, candidate_skills=()):
    vocabulary = ['Python', 'Java', 'JavaScript', 'TypeScript', 'SQL', 'React', 'Docker',
                  'Kubernetes', 'AWS', 'Azure', 'GCP', 'LangChain', 'LangGraph', 'CrewAI',
                  'AutoGen', 'RAG', 'LLM', 'PyTorch', 'TensorFlow', 'FastAPI', 'Django',
                  'PostgreSQL', 'MongoDB', 'Redis', 'Git', 'Go', 'Rust', 'C++', 'C#']
    vocabulary += ["Spring Boot", "Scala", "Kafka", "Hadoop", "Spark", "Pandas", "NumPy",
                   "Node.js", "Next.js", "Vue", "Angular", "Flask", "GraphQL", "Terraform",
                   "Power BI", "Tableau", "Excel", "Snowflake", "Databricks", "Airflow",
                   "Salesforce", "Figma", "Kotlin", "Swift", "Ruby", "PHP", "Linux"]
    # Preserve specialist tools outside the built-in vocabulary.
    known = {name.casefold() for name in vocabulary}
    for name in candidate_skills:
        name = name.strip()
        if 2 <= len(name) <= 100 and name.casefold() not in known:
            vocabulary.append(name)
            known.add(name.casefold())
    found = []
    for skill in vocabulary:
        if skill == "Go":
            if re.search(r"\bgolang\b|\bGo (?:developer|engineer|programming|language|services)\b|(?:Python|Java|Rust|C\+\+|skills|languages)[:,/ ]+Go\b|\bGo[,/]", text, re.I):
                found.append(skill)
        elif re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", text, re.I):
            found.append(skill)
    return found
