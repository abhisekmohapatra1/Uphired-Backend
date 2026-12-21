"""Local-only E2E fixture server. Never use as a deployment entry point."""
import os
from tempfile import TemporaryDirectory
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["AUTH_SECRET_KEY"] = "local-smoke-test-secret-only-123456789"
os.environ["OPENROUTER_API_KEY"] = "unused-test-key"
os.environ["LANGSMITH_TRACING"] = "false"
from main import app
from api import routes
from api import profile_routes
from graph.workflow import build_graph, make_checkpointer

from evals.fixtures import FakeBrowser

fixture_uploads = TemporaryDirectory(prefix="uphired-smoke-")
profile_routes.UPLOAD_DIR = fixture_uploads.name


class SmokeBrowser(FakeBrowser):
    async def search_remoteok(self, query):
        if query.lower() == "llm engineer":
            return [{"title": "LLM Engineer", "company": "Fixture Company", "url": "https://example.com/llm", "location": "Bangalore", "source": "remoteok"}]
        if query.lower() in {"agentic ai engineer", "generative ai engineer", "ai engineer"}:
            return []
        if query.lower().startswith("rust"):
            if query.lower() == "rust developer":
                return []
            return [{"title": "Rust Engineer", "company": "Fixture Company", "url": "https://example.com/rust", "skills": ["rust"], "location": "Remote", "source": "remoteok"}]
        return await super().search_remoteok(query)


async def fixture_graph():
    return build_graph(checkpointer=make_checkpointer(), browser_tools=SmokeBrowser([]))

routes.get_graph = fixture_graph
