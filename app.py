"""
DataPilot Phase 6/7/8/9: LangGraph multi-agent chat with memory and human-in-the-loop.
On tool execution, graph pauses (interrupt_before tools); user can Approve or Reject.
"""
import asyncio
import uuid
from pathlib import Path

from dotenv import load_dotenv

# Load .env.local first so OPENAI_API_KEY is available
load_dotenv(Path(__file__).resolve().parent / ".env.local")

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from logic.graph import get_compiled_app, get_state, run_multi_agent
from logic.rag import ingest_knowledge_base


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
        st.markdown(last_ai_content)


def main():
    st.set_page_config(page_title="DataPilot", layout="centered")
    st.title("DataPilot")

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_approval" not in st.session_state:
        st.session_state.pending_approval = False
    if "pending_config" not in st.session_state:
        st.session_state.pending_config = None

    # Human-in-the-loop: show Approve/Reject when graph is paused before a tool run
    if st.session_state.pending_approval and st.session_state.pending_config:
        config = st.session_state.pending_config
        snapshot = get_state(config)
        values = getattr(snapshot, "values", {}) or {}
        messages = values.get("messages", [])
        last_msg = messages[-1] if messages else None
        tool_name = ""
        tool_args = ""
        if last_msg and getattr(last_msg, "type", "") == "ai" and getattr(last_msg, "tool_calls", None) and last_msg.tool_calls:
            tc = last_msg.tool_calls[0]
            tool_name = tc.get("name", "tool") if isinstance(tc, dict) else getattr(tc, "name", "tool")
            args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
            tool_args = str(args) if args else ""

        st.warning("The agent wants to execute a database query. Do you approve?")
        st.info("Approve or Reject before sending a new message.")
        st.markdown(f"**Tool:** `{tool_name}`")
        st.markdown("**Arguments:**")
        st.code(tool_args, language="json")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Approve"):
                try:
                    app = get_compiled_app()
                    result = asyncio.run(app.ainvoke(None, config))
                    graph_messages = result.get("messages", [])
                    st.session_state.pending_approval = False
                    st.session_state.pending_config = None
                    st.session_state.messages.append({"role": "assistant", "graph_messages": graph_messages})
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        with col2:
            if st.button("Reject"):
                st.session_state.pending_approval = False
                st.session_state.pending_config = None
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.messages.append({"role": "assistant", "content": "Query execution was rejected."})
                st.rerun()
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                if "graph_messages" in msg:
                    _render_graph_messages(msg["graph_messages"])
                else:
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
        st.header("Memory")
        if st.button("Clear Memory"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()

    if prompt := st.chat_input("Ask DataPilot..."):
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        # If the graph is already paused (e.g. before tools), show approval UI instead of accepting new input.
        # Otherwise we'd load a checkpoint with AIMessage+tool_calls but no ToolMessages and hit an API error.
        try:
            snapshot = get_state(config)
            next_nodes = getattr(snapshot, "next", ()) or ()
            if next_nodes:
                st.session_state.pending_approval = True
                st.session_state.pending_config = config
                st.rerun()
                return
        except Exception:
            pass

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

            snapshot = get_state(config)
            next_nodes = getattr(snapshot, "next", ()) or ()
            if next_nodes:
                st.session_state.pending_approval = True
                st.session_state.pending_config = config
                st.rerun()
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
                st.markdown(final_answer)


if __name__ == "__main__":
    main()
