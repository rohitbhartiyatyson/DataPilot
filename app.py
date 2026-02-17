"""
DataPilot Phase 4: Agentic chat with native tool use.
User question -> run_agent (while loop with execute_sql_query / search_knowledge_base) -> display tool calls and final answer.
"""
from pathlib import Path

from dotenv import load_dotenv

# Load .env.local first so OPENAI_API_KEY is available
load_dotenv(Path(__file__).resolve().parent / ".env.local")

import streamlit as st

from logic.agent import run_agent
from logic.rag import ingest_knowledge_base


def _build_assistant_block(history: list) -> dict:
    """From agent message history, build a single assistant block with all tool calls + results and final content."""
    all_tool_calls = []
    all_tool_results = []
    final_content = ""
    i = 0
    while i < len(history):
        msg = history[i]
        role = msg.get("role")
        if role == "assistant":
            if msg.get("tool_calls"):
                all_tool_calls.extend(msg["tool_calls"])
                for _ in msg["tool_calls"]:
                    i += 1
                    if i < len(history) and history[i].get("role") == "tool":
                        all_tool_results.append(history[i].get("content", ""))
                    else:
                        all_tool_results.append("")
            else:
                final_content = msg.get("content") or ""
        i += 1
    return {
        "role": "assistant",
        "content": final_content,
        "tool_calls": all_tool_calls,
        "_tool_results": all_tool_results,
    }


def main():
    st.set_page_config(page_title="DataPilot", layout="centered")
    st.title("DataPilot")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                if msg.get("tool_calls"):
                    for j, tc in enumerate(msg["tool_calls"]):
                        tool_name = tc["function"]["name"]
                        tool_args = tc["function"].get("arguments", "{}")
                        _results = msg.get("_tool_results") or []
                        tool_content = _results[j] if j < len(_results) else ""
                        with st.expander(f"Agent Tool Call: {tool_name}"):
                            st.caption("Arguments")
                            st.code(tool_args, language="json")
                            st.caption("Result")
                            st.text(tool_content) if len(tool_content) <= 800 else st.text(tool_content[:800] + "\n... (truncated)")
                if msg.get("content"):
                    st.markdown(msg["content"])

    with st.sidebar:
        st.header("Knowledge Base")
        if st.button("Rebuild Knowledge Base"):
            try:
                ingest_knowledge_base()
                st.success("Knowledge base rebuilt successfully.")
            except Exception as e:
                st.error(f"Failed to rebuild: {e}")

    prompt = st.chat_input("Ask a question about the Chinook database")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        try:
            history = run_agent(prompt)
        except Exception as e:
            err_msg = str(e)
            if "api_key" in err_msg.lower() or "authentication" in err_msg.lower():
                err_msg = f"{err_msg} Ensure OPENAI_API_KEY is set in your environment."
            st.error(f"Agent error: {err_msg}")
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
            return

        block = _build_assistant_block(history)
        st.session_state.messages.append(block)

        if block.get("tool_calls"):
            for j, tc in enumerate(block["tool_calls"]):
                tool_name = tc["function"]["name"]
                tool_args = tc["function"].get("arguments", "{}")
                _results = block.get("_tool_results") or []
                tool_content = _results[j] if j < len(_results) else ""
                with st.expander(f"Agent Tool Call: {tool_name}"):
                    st.caption("Arguments")
                    st.code(tool_args, language="json")
                    st.caption("Result")
                    if len(tool_content) <= 800:
                        st.text(tool_content)
                    else:
                        st.text(tool_content[:800] + "\n... (truncated)")
        if block.get("content"):
            st.markdown(block["content"])


if __name__ == "__main__":
    main()
