"""
LangChain tool wrappers for LangGraph ToolNode.
RAG (search_knowledge_base) and MCP SQL (execute_sql_query) exposed as @tool for the Data Engineer node.
"""
from langchain_core.tools import tool

from logic.mcp_client import call_mcp_tool
from logic.tools import search_knowledge_base as _search_knowledge_base


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the DataPilot knowledge base for business definitions and schema information.
    Use when you need definitions (e.g. revenue, top markets), table relationships, or schema notes.
    Returns relevant text chunks. Call this first if the question involves business logic or unclear table/column names.
    """
    return _search_knowledge_base(query)


@tool
def execute_sql_query(sql: str) -> str:
    """
    Run a read-only SQLite SELECT against the Chinook database.
    Table/column names use double quotes (e.g. "Artist", "Invoice"). Only SELECT is allowed.
    """
    return call_mcp_tool("execute_sql_query", {"sql": sql})


def get_langchain_tools():
    """Return the list of LangChain tools for binding to the Data Engineer model."""
    return [search_knowledge_base, execute_sql_query]
