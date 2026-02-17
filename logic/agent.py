"""
DataPilot Phase 4: Agentic loop with native OpenAI tool use.
Replaces the linear JSON flow with a while loop; agent decides when to call tools and when to answer.
"""
import json

from openai import OpenAI

from logic.tools import AGENT_TOOLS, execute_sql_query, search_knowledge_base

MODEL_ID = "gpt-4o-mini"
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are DataPilot, an autonomous data analyst for the Chinook database (a SQLite database for a digital media store).

Your job is to answer the user's question accurately using the tools available to you.

Tools:
- search_knowledge_base(query): Use this to look up business definitions (e.g. revenue, top markets) and schema/table relationship notes before writing SQL. Call it when the question involves terms or relationships you need to clarify.
- execute_sql_query(sql): Use this to run a read-only SQLite SELECT query against Chinook. Write valid SQL; table/column names use double quotes (e.g. "Artist", "Invoice"). Only SELECT is allowed.

Workflow:
1. If the question needs business or schema context, call search_knowledge_base first.
2. When you have enough context, write and execute SQL with execute_sql_query. If the query fails, use the error message to fix the SQL and try again.
3. Once you have the data (or know the answer), respond in clear natural language. Summarize the result for the user; you may cite numbers or rows from the tool results.

Do not make up data. If a tool returns an error or no rows, say so. Keep your final answer concise and user-facing."""


def run_agent(user_question: str) -> list:
    """
    Run the DataPilot agent loop: pass the user question to the model with tools,
    handle tool calls by executing the corresponding functions, and repeat until
    the model returns a final answer or the iteration limit is reached.
    Returns the full message history (list of dicts) for the UI to render.
    """
    client = OpenAI()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_question},
    ]
    iteration = 0
    while iteration < MAX_ITERATIONS:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            tools=AGENT_TOOLS,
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
                    if name == "execute_sql_query":
                        tool_result = execute_sql_query(args.get("sql", ""))
                    elif name == "search_knowledge_base":
                        tool_result = search_knowledge_base(args.get("query", ""))
                    else:
                        tool_result = f"Error: Unknown tool {name!r}."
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
