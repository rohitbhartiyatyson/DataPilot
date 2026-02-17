"""
DataPilot agent tools: SQL execution and knowledge-base search.
Used by the agentic loop in logic/agent.py.
"""
import json
import sqlite3

from logic.guardrails import UnsafeSQLError, validate_sql_safety
from logic.rag import retrieve_context
from utils.db import get_chinook_path, get_connection


def execute_sql_query(sql: str) -> str:
    """
    Validate the SQL (read-only), run it against the Chinook database, and return
    the result as a formatted string. Any validation or execution error is returned
    as plain text so the agent can read and correct.
    """
    if not sql or not sql.strip():
        return "Error: Empty SQL is not allowed."
    try:
        validate_sql_safety(sql)
    except UnsafeSQLError as e:
        return f"Error (validation): {e!s}"
    try:
        path = get_chinook_path()
        conn = get_connection(path)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        if not rows:
            return "Query returned no rows."
        return json.dumps(rows, default=str)
    except sqlite3.Error as e:
        return f"Error (SQL execution): {e!s}"


def search_knowledge_base(query: str) -> str:
    """
    Search the DataPilot knowledge base (business glossary and schema notes) for
    context relevant to the given query. Returns retrieved text chunks as a single string.
    Use this when you need definitions (e.g. revenue, top markets), table relationships,
    or schema notes before writing SQL.
    """
    return retrieve_context(query, n_results=3)


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_sql_query",
            "description": "Execute a read-only SQLite SELECT query against the Chinook database. Use this to answer questions that require data from the database (counts, lists, aggregations, joins). The SQL must be read-only (SELECT only); DROP, INSERT, UPDATE, DELETE, ALTER, GRANT, REVOKE are forbidden. Table and column names use double quotes (e.g. \"Artist\", \"AlbumId\"). Returns the result as JSON array of rows, or an error message string if validation or execution fails.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "The SQLite SELECT query to execute.",
                    },
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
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
    },
]
