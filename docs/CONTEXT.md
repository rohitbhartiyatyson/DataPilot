# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 6 - LangGraph Multi-Agent Orchestration (implemented)
* **Next Milestone:** Optional follow-ups (e.g. streaming, checkpointing).

## Project Structure Updates
* `app.py` - Main UI; calls `asyncio.run(run_multi_agent(prompt))`, renders LangChain messages (ToolMessage in expanders, final AIMessage as markdown).
* `logic/graph.py` - LangGraph StateGraph: Data Engineer (tools) <-> ToolNode, or Data Engineer -> Analyst -> END. Entry: `run_multi_agent(question)` (async).
* `logic/langchain_tools.py` - LangChain `@tool` wrappers for `search_knowledge_base` (RAG) and `execute_sql_query` (MCP); used by ToolNode and Data Engineer node.
* `logic/mcp_client.py` - MCP tool discovery and execution.
* `logic/rag.py` - Knowledge base retrieval.
* **REMOVED:** `logic/agent.py` - Replaced by `logic/graph.py`.

## Notes for Cursor
* Strictly adhere to `.cursorrules`.
* Phase 6 uses `langgraph`, `langchain-openai`, and `langchain-core` (explicitly instructed).
* Streamlit is synchronous; graph is async. Use `asyncio.run(run_multi_agent(prompt))` in `app.py`.