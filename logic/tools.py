"""
DataPilot agent tools: local RAG search only.
SQL execution is provided via MCP (logic/mcp_client.py); execute_sql_query is no longer here.
"""
from logic.rag import retrieve_context

LOCAL_TOOL_NAME = "search_knowledge_base"


def search_knowledge_base(query: str) -> str:
    """
    Search the DataPilot knowledge base (business glossary and schema notes) for
    context relevant to the given query. Returns retrieved text chunks as a single string.
    Use this when you need definitions (e.g. revenue, top markets), table relationships,
    or schema notes before writing SQL.
    """
    return retrieve_context(query, n_results=3)


# OpenAI schema for the single local tool (RAG). MCP tools are added dynamically.
SEARCH_KNOWLEDGE_BASE_TOOL = {
    "type": "function",
    "function": {
        "name": LOCAL_TOOL_NAME,
        "description": "Search the DataPilot knowledge base for business definitions and schema information. Use this when you need to understand how terms are defined (e.g. revenue, top markets), how tables relate (e.g. Artist to Track via Album), or schema notes (e.g. Employee ReportsTo self-join) before writing SQL. Returns relevant text chunks. Call this first if the user's question involves business logic or unclear table/column names.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query (e.g. 'revenue definition', 'Artist Track relationship').",
                },
            },
            "required": ["query"],
        },
    },
}
