# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 7 - Memory & Personalization (implemented)
* **Next Milestone:** Optional (e.g. durable checkpointer, streaming).

## Project Structure Updates
* `app.py` - Main UI; initializes `st.session_state.thread_id` (uuid4), passes it to `run_multi_agent(question, thread_id)`; sidebar has "Clear Memory" (new thread_id + clear messages).
* `logic/graph.py` - LangGraph with `MemorySaver()` checkpointer; `run_multi_agent(question, thread_id)` uses `config={"configurable": {"thread_id": thread_id}}` on `ainvoke`. Analyst prompt updated to use conversation history for follow-ups.
* `logic/mcp_client.py` - Unchanged.
* `logic/rag.py` - Unchanged.

## Notes for Cursor
* Strictly adhere to `.cursorrules`.
* Memory is per-thread via `langgraph.checkpoint.memory.MemorySaver`; thread_id is session-based unless user clicks "Clear Memory".