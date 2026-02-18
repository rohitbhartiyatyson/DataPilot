"""
MCP server exposing read-only SQL execution against Chinook (chinook.db in project root).
Used by DataPilot agent via MCP client; validates SQL with guardrails before execution.
"""
import json
import os
import sqlite3
import sys

# Resolve project root from this file (mcp_server/sqlite_server.py) so we never create a blank DB in cwd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "chinook.db")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from mcp.server.fastmcp import FastMCP
from logic.guardrails import UnsafeSQLError, validate_sql_safety

mcp = FastMCP("DataPilot SQLite", json_response=True)


@mcp.tool()
def execute_sql_query(sql: str) -> str:
    """
    Execute a read-only SQLite SELECT query against the Chinook database.
    Use this to answer questions that require data (counts, lists, aggregations, joins).
    SQL must be read-only (SELECT only); DROP, INSERT, UPDATE, DELETE, ALTER, GRANT, REVOKE are forbidden.
    Table and column names use double quotes (e.g. "Artist", "AlbumId").
    Returns JSON array of rows, or an error message string if validation or execution fails.
    """
    if not sql or not sql.strip():
        return "Error: Empty SQL is not allowed."
    try:
        validate_sql_safety(sql)
    except UnsafeSQLError as e:
        return f"Error (validation): {e!s}"
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        if not rows:
            return "Query returned no rows."
        return json.dumps(rows, default=str)
    except sqlite3.Error as e:
        return f"Error (SQL execution): {e!s}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
