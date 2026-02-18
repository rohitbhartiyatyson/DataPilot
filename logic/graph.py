"""
DataPilot Phase 6: LangGraph multi-agent orchestration.
StateGraph with Data Engineer (tools) -> ToolNode -> Data Engineer, or Data Engineer -> Analyst -> END.
"""
from typing import Annotated

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from logic.langchain_tools import get_langchain_tools

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

DATA_ENGINEER_SYSTEM = """You are a Data Engineer. Your only job is to use tools to extract raw data answering the user's query. Do not format it nicely. Once you have successfully retrieved the data, output the raw data and nothing else."""

ANALYST_SYSTEM = """You are an expert Data Analyst. You will receive a conversation containing raw data pulled by a Data Engineer. Take this raw data and write a clear, concise, user-friendly response. Do not mention the tools or the database."""


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def _data_engineer_node(state: AgentState) -> dict:
    """Invoke the Data Engineer LLM with tools; returns new messages (AIMessage possibly with tool_calls)."""
    tools = get_langchain_tools()
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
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

def _build_graph() -> StateGraph:
    tools = get_langchain_tools()
    tool_node = ToolNode(tools)

    builder = StateGraph(AgentState)
    builder.add_node("data_engineer", _data_engineer_node)
    builder.add_node("tools", tool_node)
    builder.add_node("analyst", _analyst_node)

    builder.set_entry_point("data_engineer")
    builder.add_conditional_edges("data_engineer", _route_engineer, {"tools": "tools", "analyst": "analyst"})
    builder.add_edge("tools", "data_engineer")
    builder.add_edge("analyst", END)

    return builder


_compiled_app = _build_graph().compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run_multi_agent(question: str):
    """
    Run the multi-agent graph with the user question.
    Returns the final state's messages (list of BaseMessage).
    """
    initial = {"messages": [HumanMessage(content=question)]}
    final_state = await _compiled_app.ainvoke(initial)
    return final_state.get("messages", [])
