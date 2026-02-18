"""
DataPilot Phase 6/7: LangGraph multi-agent chat with memory (thread-scoped).
Generative UI: intercept ```json_chart``` blocks and render with st.bar_chart / line_chart / area_chart / scatter_chart by chart_type.
"""
import asyncio
import json
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv

# Load .env.local first so OPENAI_API_KEY is available
load_dotenv(Path(__file__).resolve().parent / ".env.local")

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from logic.graph import run_multi_agent
from logic.rag import ingest_knowledge_base

# Regex for ```json_chart ... ``` block (non-greedy, allows newlines)
_JSON_CHART_PATTERN = re.compile(r"```json_chart\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_and_remove_json_chart(text: str) -> tuple[str, dict | None]:
    """Find a ```json_chart ... ``` block, parse JSON, and return (text with block removed, parsed dict or None)."""
    if not text or not isinstance(text, str):
        return (text or "", None)
    match = _JSON_CHART_PATTERN.search(text)
    if not match:
        return (text, None)
    try:
        chart = json.loads(match.group(1).strip())
        if not isinstance(chart, dict):
            return (text, None)
    except (json.JSONDecodeError, TypeError):
        return (text, None)
    clean = text[: match.start()].strip() + "\n\n" + text[match.end() :].strip()
    clean = clean.strip()
    return (clean, chart)


def _render_analyst_content(content: str) -> None:
    """Render Analyst text; if a json_chart block is present, hide it and render the chart by chart_type."""
    if not content:
        return
    text = content if isinstance(content, str) else str(content)
    clean_text, chart = _extract_and_remove_json_chart(text)
    st.markdown(clean_text)
    if chart and isinstance(chart.get("data"), list) and chart.get("data"):
        try:
            df = pd.DataFrame(chart["data"])
            chart_type = (chart.get("chart_type") or "bar").strip().lower()
            x_col = chart.get("x_axis")
            y_col = chart.get("y_axis")
            if x_col not in df.columns or y_col not in df.columns:
                x_col = df.columns[0] if len(df.columns) > 0 else None
                y_col = df.columns[1] if len(df.columns) > 1 else None
            chart_df = df.set_index(x_col)[[y_col]] if x_col and y_col else df
            if chart_type == "bar":
                st.bar_chart(chart_df)
            elif chart_type == "line":
                st.line_chart(chart_df)
            elif chart_type == "area":
                st.area_chart(chart_df)
            elif chart_type == "scatter":
                st.scatter_chart(df, x=x_col, y=y_col)
            else:
                st.bar_chart(chart_df)
        except Exception:
            pass


def _render_graph_messages(graph_messages: list[BaseMessage]) -> None:
    """Render LangGraph result: ToolMessage in expanders, last AIMessage as main markdown."""
    if not graph_messages:
        return
    last_ai_content = ""
    for msg in graph_messages:
        if isinstance(msg, ToolMessage):
            name = getattr(msg, "name", "tool")
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            with st.expander(f"Tool: {name}"):
                st.text(content[:2000] + ("..." if len(content) > 2000 else ""))
        elif isinstance(msg, AIMessage):
            last_ai_content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
    if last_ai_content:
        _render_analyst_content(last_ai_content)


def main():
    st.set_page_config(page_title="DataPilot", layout="centered")
    st.title("DataPilot")

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                if "graph_messages" in msg:
                    _render_graph_messages(msg["graph_messages"])
                else:
                    if msg.get("content"):
                        _render_analyst_content(msg["content"])

    with st.sidebar:
        st.header("Knowledge Base")
        if st.button("Rebuild Knowledge Base"):
            try:
                ingest_knowledge_base()
                st.success("Knowledge base rebuilt successfully.")
            except Exception as e:
                st.error(f"Failed to rebuild: {e}")
        st.header("Memory")
        if st.button("Clear Memory"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()

    if prompt := st.chat_input("Ask DataPilot..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Agents are working..."):
            try:
                final_state = asyncio.run(run_multi_agent(prompt, st.session_state.thread_id))
            except Exception as e:
                err_msg = str(e)
                if "api_key" in err_msg.lower() or "authentication" in err_msg.lower():
                    err_msg = f"{err_msg} Ensure OPENAI_API_KEY is set in your environment."
                st.error(f"Agent error: {err_msg}")
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
                return

            graph_messages = final_state.get("messages", [])

            # OPENING THE BLACK BOX: View the exact agent handoff (including Router decision)
            with st.expander("🔍 View Internal Agent State (The Handoff)"):
                router_decision = final_state.get("router_decision")
                if router_decision:
                    st.markdown(f"**Router:** Classified query as `{router_decision}` (simple = no DB/RAG, complex = data extraction).")
                for i, msg in enumerate(graph_messages):
                    # Data Engineer decided to use a tool
                    if getattr(msg, "type", "") == "ai" and getattr(msg, "tool_calls", None) and msg.tool_calls:
                        name = msg.tool_calls[0].get("name", "tool") if isinstance(msg.tool_calls[0], dict) else getattr(msg.tool_calls[0], "name", "tool")
                        st.markdown(f"**Data Engineer (Thinking):** Decided to use tool `{name}`")

                    # Data Engineer outputting raw data (AI message, no tool calls, not last)
                    elif getattr(msg, "type", "") == "ai" and not (getattr(msg, "tool_calls", None) and msg.tool_calls) and i < len(graph_messages) - 1:
                        content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
                        st.markdown(f"**Data Engineer (Raw Output):** `{content[:200]}{'...' if len(content) > 200 else ''}`")

                    # Tool responses
                    elif getattr(msg, "type", "") == "tool":
                        content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
                        st.markdown(f"**Database Result:** `{content[:150]}...` (truncated)")

                    # Final message (Analyst)
                    elif i == len(graph_messages) - 1:
                        content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
                        st.markdown(f"**Analyst (Final Polish):** `{content}`")

            # Display the final polished answer in the main chat
            final_answer = graph_messages[-1].content if graph_messages else ""
            if not isinstance(final_answer, str):
                final_answer = str(final_answer or "")
            st.session_state.messages.append({"role": "assistant", "graph_messages": graph_messages})
            with st.chat_message("assistant"):
                _render_analyst_content(final_answer)


if __name__ == "__main__":
    main()
