import json
import re
from threading import Lock

import pymupdf
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_client import OpenRouterLLM
from config import settings

llm = OpenRouterLLM(model=settings.EXTRACTOR_MODEL, temperature=0)
pdf_lock = Lock()

PARSER_PROMPT = """
Extract ALL information from this resume text and return ONLY valid JSON.
No markdown, no explanation.

{
  "full_name": "",
  "email": "",
  "phone": "",
  "address": "",
  "city": "",
  "state": "",
  "country": "",
  "pincode": "",
  "linkedin_url": "",
  "github_url": "",
  "portfolio_url": "",
  "summary": "2-3 sentence professional summary",
  "experience_years": 0,
  "skills": ["Python", "FastAPI"],
  "work_history": [
    {
      "company": "",
      "role": "",
      "duration": "Jan 2022 - Present",
      "description": "What they did"
    }
  ],
  "education": [
    {
      "degree": "B.Tech Computer Science",
      "institution": "IIT Delhi",
      "year": "2022"
    }
  ],
  "certifications": ["AWS SAA"],
  "desired_roles": ["AI Engineer", "ML Engineer"],
  "notice_period": "Immediate"
}

Rules:
- If a field is not found, use empty string or empty array
- For experience_years: calculate from work history dates
- For desired_roles: infer from job titles and skills
- Extract every skill mentioned anywhere in the resume
"""


def extract_resume_text(content: bytes, include_text: bool) -> str:
    """Validate the PDF and extract a bounded text sample."""
    with pdf_lock, pymupdf.open(stream=content, filetype="pdf") as document:
        if not document.is_pdf or document.needs_pass or not len(document):
            raise ValueError("Use an unlocked PDF with at least one page.")
        if not include_text:
            return ""
        lines = []
        remaining = 8000
        for index in range(min(len(document), 20)):
            page_text = document[index].get_text()[:remaining]
            lines.append(page_text)
            remaining -= len(page_text)
            if not remaining:
                break
        return "\n".join(lines).strip()


async def parse_resume(resume_text: str) -> dict:
    response = await llm.ainvoke([
        SystemMessage(content=PARSER_PROMPT),
        HumanMessage(content=f"Resume text:\n\n{resume_text}"),
    ])
    content = response.text.strip()
    content = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content, flags=re.IGNORECASE)
    profile = json.loads(content)
    if not isinstance(profile, dict):
        raise ValueError("Expected a JSON object")
    return profile
