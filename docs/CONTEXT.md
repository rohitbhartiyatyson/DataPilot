# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 5 - Model Context Protocol (MCP) — **implemented**
* **Next Milestone:** Optional follow-ups (e.g. more MCP tools, docs).

## Project Structure Updates
* `app.py` - Main UI.
* `logic/agent.py` - ReAct loop; tools = local RAG (`search_knowledge_base`) + MCP tools (e.g. `execute_sql_query`).
* `logic/rag.py` - Knowledge base retrieval.
* `logic/guardrails.py` - SQL safety checks (used by MCP server).
* `mcp_server/sqlite_server.py` - MCP server (FastMCP) exposing `execute_sql_query` on `chinook.db`; runs as subprocess via stdio.
* `logic/mcp_client.py` - Connects to the server via stdio; `get_mcp_tools()` and `call_mcp_tool()` (sync API using anyio).
* `logic/tools.py` - Only `search_knowledge_base` and its OpenAI schema; SQL execution is discovered and run via MCP.

## MCP Architecture (Phase 5)
* **Server:** `mcp_server/sqlite_server.py` is started as a subprocess by the client. It uses `validate_sql_safety` from `logic.guardrails` and executes allowed queries on `chinook.db` in the project root.
* **Client:** `logic/mcp_client.py` uses `StdioServerParameters` to run the server; it lists tools and calls them, converting MCP tool schema to OpenAI tools format.
* **Agent:** `logic/agent.py` builds the tool list as `[SEARCH_KNOWLEDGE_BASE_TOOL] + get_mcp_tools()`. Tool calls are routed: `search_knowledge_base` → local RAG; any other name → `call_mcp_tool()`.

## Notes for Cursor
* Strictly adhere to `.cursorrules`.
* We use the official `mcp` Python package (`pip install mcp`).
* Streamlit is synchronous; the MCP client exposes sync wrappers (`get_mcp_tools`, `call_mcp_tool`) that run async code via `anyio.run(..., backend="asyncio")`.