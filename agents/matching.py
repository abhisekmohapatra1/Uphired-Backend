"""Deterministic, auditable relevance rules; scores are not probabilities."""
import re
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

ALIASES = {"js": "javascript", "reactjs": "react", "react.js": "react", "nodejs": "node.js", "node": "node.js", "postgres": "postgresql", "k8s": "kubernetes", "golang": "go", "python3": "python", "ts": "typescript", "nextjs": "next.js", "ml": "machinelearning"}
ROLE_ALIASES = {"developer": "engineer", "development": "engineer", "engineering": "engineer", "programmer": "engineer"}
FILLER = {"a", "an", "the", "for", "and", "or", "with", "in", "at", "of", "to", "job", "jobs", "role", "roles", "looking", "find", "me", "hiring", "wanted"}
MODIFIERS = {"junior", "senior", "sr", "jr", "lead", "principal", "staff", "remote", "entry", "level", "intern", "internship"}
GENERIC = {"engineer", "specialist", "manager", "consultant", "associate"}
OCCUPATIONS = {"engineer", "scientist", "analyst", "designer", "nurse", "accountant", "recruiter", "manager"}
SPECIALIZATIONS = {"frontend", "backend", "devops", "data", "security", "mobile", "machinelearning", "qa"}


def skill_key(value):
    value = value.lower().strip()
    return ALIASES.get(value, value)


def terms(value):
    value = re.sub(r"\bgen[\s-]?ai\b", "generative ai", value, flags=re.I)
    value = re.sub(r"\b(?:ai agents?|agentic ai|ai agentic|multi-agent ai)\b", "agentic ai", value, flags=re.I)
    value = re.sub(r"\b(?:large language models?|llms)\b", "llm", value, flags=re.I)
    value = re.sub(r"\b(front|back)[ -]end\b", r"\1end", value.lower())
    value = re.sub(r"\bfull[ -]stack\b", "fullstack", value)
    value = value.replace("machine learning", "machinelearning").replace("artificial intelligence", "ai")
    return {ROLE_ALIASES.get(skill_key(t), skill_key(t)) for t in re.findall(r"[a-z0-9]+(?:[.+#][a-z0-9+#]*)*", value)} - FILLER - MODIFIERS


def conflicts_with_ai_role(wanted, found):
    return bool("engineer" in wanted and wanted & {"ai", "llm", "agentic"}
                and (found - wanted) & {"sales", "presales", "recruiter", "marketing"})


def title_relevance(title, query):
    wanted, found = terms(query), terms(title)
    if not wanted:
        return 0.0
    specific = wanted - GENERIC
    occupations = wanted & OCCUPATIONS
    if occupations and not occupations & found:
        return 0.0
    if conflicts_with_ai_role(wanted, found):
        return 0.0
    requested_specialty = wanted & SPECIALIZATIONS
    found_specialty = found & SPECIALIZATIONS
    if requested_specialty and found_specialty and not requested_specialty & found_specialty:
        return 0.0
    # A broad software query can include software specializations, not civil/mechanical roles.
    if "software" in wanted and "engineer" in found and found & {"backend", "frontend", "fullstack", "web", "mobile"}:
        found = found | {"software"}
    if specific and not specific & found:
        return 0.0
    return len(wanted & found) / len(wanted)


def canonical_url(value):
    try:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
            return ""
        query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_") and k.lower() not in {"ref", "trk", "trackingid"}])
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), query, ""))
    except ValueError:
        return ""


def location_matches(requested, observed):
    def words(value):
        aliases = {"bangalore": "bengaluru", "bombay": "mumbai", "gurgaon": "gurugram"}
        return {aliases.get(word, word) for word in re.findall(r"\w+", value.casefold())}
    return words(requested) <= words(observed)


def broadening_queries(query, skills=()):
    """Keep role intent; drop seniority and exchange established role synonyms."""
    intent = terms(query)
    if "engineer" in intent and intent & {"agentic", "llm", "ai"} and not intent & SPECIALIZATIONS:
        variants = ["Generative AI Engineer", "LLM Engineer", "AI Engineer"]
        if "agentic" not in intent:
            variants.append("AI Agent Engineer")
        if {skill_key(s) for s in skills} & {"llm", "llms", "langchain", "langgraph", "rag"}:
            variants[:2] = reversed(variants[:2])
        return [role for role in variants if terms(role) != intent][:3]
    cleaned = " ".join(word for word in query.split() if word.lower() not in MODIFIERS)
    variants = [cleaned]
    for source, target in [("developer", "engineer"), ("engineer", "developer"), ("frontend", "front end"), ("backend", "back end")]:
        variants.append(re.sub(rf"\b{source}\b", target, cleaned, flags=re.I))
    return list(dict.fromkeys(v for v in variants if v.strip() and v.lower() != query.lower()))[:2]
