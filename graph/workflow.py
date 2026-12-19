from langgraph.graph import StateGraph
from langgraph.constants import END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from graph.state import AgentState
from agents.planner_agent import planner_node, review_node
from agents.browser_agent import browser_node
from agents.extractor_agent import extractor_node
from agents.ranker_agent import ranker_node
from agents.summary_agent import summary_node
from loguru import logger


def should_retry_browser(state: AgentState) -> str:
    if not state["raw_html_pages"] and state["retry_count"] < state["max_retries"]:
        return "retry_browser"
    return "extractor"


def should_broaden_search(state: AgentState) -> str:
    if not state.get("ranked_jobs") and not state.get("search_broadened") and state.get("broadening_mode", "review") != "off":
        return "review"
    return "summary"


def after_review(state: AgentState) -> str:
    return "planner" if state.get("search_broadened") else "summary"


def make_browser_node(browser_tools=None):
    """LangGraph node factory with injectable tool implementation (real or fake)."""
    async def _node(state: AgentState) -> dict:
        return await browser_node(state, browser_tools=browser_tools)
    return _node


def build_graph(checkpointer=None, browser_tools=None):
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("browser", make_browser_node(browser_tools))
    graph.add_node("extractor", extractor_node)
    graph.add_node("ranker", ranker_node)
    graph.add_node("summary", summary_node)
    graph.add_node("review", review_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "browser")

    graph.add_conditional_edges(
        "browser",
        should_retry_browser,
        {
            "retry_browser": "browser",
            "extractor": "extractor",
        }
    )

    graph.add_edge("extractor", "ranker")
    graph.add_conditional_edges("ranker", should_broaden_search, {"review": "review", "summary": "summary"})
    graph.add_conditional_edges("review", after_review, {"planner": "planner", "summary": "summary"})
    graph.add_edge("summary", END)

    return graph.compile(checkpointer=checkpointer)


def make_checkpointer():
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=[("graph.state", "JobListing")]))


async def get_graph():
    """A per-run checkpoint; progress/results are persisted by the API layer."""
    return build_graph(checkpointer=make_checkpointer())
