"""
DataPilot Phase 6/7/8: LangGraph multi-agent orchestration with memory and cost-optimized routing.
Entry: Router (gpt-4o-mini) -> simple -> Analyst | complex -> Data Engineer (gpt-4o) <-> ToolNode -> Analyst -> END.
"""
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel
from typing_extensions import NotRequired, TypedDict

from logic.langchain_tools import get_langchain_tools

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    router_decision: NotRequired[str]


# ---------------------------------------------------------------------------
# Router structured output
# ---------------------------------------------------------------------------

class QueryClassification(BaseModel):
    """Classification of user query: simple (conversational/greeting) or complex (needs DB/RAG)."""
    classification: Literal["simple", "complex"]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = """Classify the user's latest message into exactly one category:
- "simple": Greeting, small talk, or basic question that does NOT require querying a database or searching documentation (e.g. "Hi", "What can you do?", "Thanks").
- "complex": Question that requires data extraction, SQL, or looking up schema/business definitions (e.g. "Who is the top selling artist?", "What was revenue last year?").
Respond with the category only."""

DATA_ENGINEER_SYSTEM = """You are a Data Engineer. Your only job is to use tools to extract raw data answering the user's query. Do not format it nicely. Once you have successfully retrieved the data, output the raw data and nothing else."""

ANALYST_SYSTEM = """You are an expert Data Analyst. You have access to the ongoing conversation history. Use previous context if the user asks follow-up questions (e.g. "what about last year?", "break that down by region"). You will receive a conversation containing raw data pulled by a Data Engineer. Take this raw data and write a clear, concise, user-friendly response. Do not mention the tools or the database.

If the Data Engineer provides tabular data that compares categories, revenues, or counts, you MUST include a JSON block in your response to render a chart. You must determine the best way to visualize the data. Set the `chart_type` field to exactly one of the following:
- `bar` (for comparing categories, like top artists or genres)
- `line` (for trends over time)
- `area` (for volume over time)
- `scatter` (for distribution or correlation)

Format the chart block EXACTLY like this inside markdown backticks:

```json_chart
{
  "chart_type": "bar",
  "data": [{"name": "Item 1", "value": 100}, {"name": "Item 2", "value": 200}],
  "x_axis": "name",
  "y_axis": "value"
}
```

The "data" array must be a list of objects; set "x_axis" and "y_axis" to the keys used for the horizontal axis (e.g. category name or date) and the numeric value."""


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def _route_query_node(state: AgentState) -> dict:
    """Classify the latest user message as simple or complex; set router_decision, no new messages."""
    messages = state.get("messages") or []
    last_content = ""
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            last_content = m.content if isinstance(m.content, str) else str(m.content or "")
            break
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = model.with_structured_output(QueryClassification)
    result = chain.invoke(
        [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=last_content or "Hello")]
    )
    return {"router_decision": result.classification}


def _data_engineer_node(state: AgentState) -> dict:
    """Invoke the Data Engineer LLM (gpt-4o) with tools; returns new messages (AIMessage possibly with tool_calls)."""
    tools = get_langchain_tools()
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    bound = model.bind_tools(tools)
    response = bound.invoke(
        [SystemMessage(content=DATA_ENGINEER_SYSTEM)] + state["messages"]
    )
    return {"messages": [response]}


def _analyst_node(state: AgentState) -> dict:
    """Invoke the Analyst LLM (no tools) to turn raw data into a user-friendly response."""
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    response = model.invoke(
        [SystemMessage(content=ANALYST_SYSTEM)] + state["messages"]
    )
    return {"messages": [response]}


def _route_engineer(state: AgentState) -> str:
    """From Data Engineer: if last message has tool_calls go to tools, else to analyst."""
    messages = state["messages"]
    if not messages:
        return "analyst"
    last = messages[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None) and len(last.tool_calls) > 0:
        return "tools"
    return "analyst"


# ---------------------------------------------------------------------------
# Graph build and compile
# ---------------------------------------------------------------------------

def _route_from_router(state: AgentState) -> str:
    """From Router: route to analyst (simple) or data_engineer (complex)."""
    return state.get("router_decision") or "complex"


def _build_graph() -> StateGraph:
    tools = get_langchain_tools()
    tool_node = ToolNode(tools)

    builder = StateGraph(AgentState)
    builder.add_node("route_query", _route_query_node)
    builder.add_node("data_engineer", _data_engineer_node)
    builder.add_node("tools", tool_node)
    builder.add_node("analyst", _analyst_node)

    builder.set_entry_point("route_query")
    builder.add_conditional_edges("route_query", _route_from_router, {"simple": "analyst", "complex": "data_engineer"})
    builder.add_conditional_edges("data_engineer", _route_engineer, {"tools": "tools", "analyst": "analyst"})
    builder.add_edge("tools", "data_engineer")
    builder.add_edge("analyst", END)

    return builder


_memory = MemorySaver()
_compiled_app = _build_graph().compile(checkpointer=_memory)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run_multi_agent(question: str, thread_id: str) -> dict:
    """
    Run the multi-agent graph with the user question and thread-scoped memory.
    Returns the final state dict with "messages" and optionally "router_decision" (Phase 8).
    """
    config = {"configurable": {"thread_id": thread_id}}
    initial = {"messages": [HumanMessage(content=question)]}
    final_state = await _compiled_app.ainvoke(initial, config=config)
    return dict(final_state)
