# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 9 - Human-in-the-Loop (implemented)
* **Next Milestone:** Optional (e.g. inject ToolMessage on Reject and resume).

## Project Structure Updates
* `app.py` - After each graph run, calls `get_state(config)`; if `state.next` is not empty (paused before tools), sets `pending_approval` and shows warning + tool name/args + Approve/Reject. Approve: `ainvoke(None, config)` then append result. Reject: clear pending, new thread_id, append "Query execution was rejected."
* `logic/graph.py` - Compiled with `interrupt_before=["tools"]`. Exposes `get_compiled_app()`, `get_state(config)` for UI to inspect and resume.