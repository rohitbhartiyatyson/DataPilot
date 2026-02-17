"""
DataPilot Phase 5: Agentic loop with MCP-discovered SQL tools and local RAG.
Tools = local search_knowledge_base + dynamic tools from MCP server (execute_sql_query).
"""
import json

from openai import OpenAI

from logic.mcp_client import call_mcp_tool, get_mcp_tools
from logic.tools import LOCAL_TOOL_NAME, SEARCH_KNOWLEDGE_BASE_TOOL, search_knowledge_base

MODEL_ID = "gpt-4o-mini"
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are DataPilot, an autonomous data analyst for the Chinook database (a SQLite database for a digital media store).

Your job is to answer the user's question accurately using the tools available to you.

Tools (discovered at runtime):
- search_knowledge_base(query): Search business definitions and schema notes. Use when the question involves terms or relationships to clarify (e.g. revenue, top markets, table relationships).
- execute_sql_query(sql): Run a read-only SQLite SELECT against Chinook. Table/column names use double quotes (e.g. "Artist", "Invoice"). Only SELECT is allowed.

Workflow:
1. If the question needs business or schema context, call search_knowledge_base first.
2. When you have enough context, write and execute SQL with execute_sql_query. If the query fails, use the error message to fix the SQL and try again.
3. Once you have the data (or know the answer), respond in clear natural language.

Do not make up data. If a tool returns an error or no rows, say so. Keep your final answer concise and user-facing."""


def _build_tools() -> list[dict]:
    """Combine local RAG tool with MCP-discovered tools (e.g. execute_sql_query)."""
    try:
        mcp_tools = get_mcp_tools()
    except Exception:
        mcp_tools = []
    return [SEARCH_KNOWLEDGE_BASE_TOOL] + mcp_tools


def run_agent(user_question: str) -> list:
    """
    Run the DataPilot agent loop with dynamic tools (local RAG + MCP SQL).
    Returns the full message history for the UI.
    """
    client = OpenAI()
    tools = _build_tools()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_question},
    ]
    iteration = 0
    while iteration < MAX_ITERATIONS:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message
        if not msg:
            break
        if getattr(msg, "tool_calls", None) and len(msg.tool_calls) > 0:
            assistant_message = {"role": "assistant", "content": msg.content or ""}
            assistant_message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            messages.append(assistant_message)
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    tool_result = "Error: Invalid JSON in tool arguments."
                else:
                    if name == LOCAL_TOOL_NAME:
                        tool_result = search_knowledge_base(args.get("query", ""))
                    else:
                        tool_result = call_mcp_tool(name, args)
                messages.append(
                    {
                        "role": "tool",
                        "content": tool_result,
                        "tool_call_id": tc.id,
                    }
                )
            iteration += 1
            continue
        messages.append({"role": "assistant", "content": msg.content or ""})
        break
    return messages
