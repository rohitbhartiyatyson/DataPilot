# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 8 - Evals & Cost-Optimized Routing (implemented)
* **Next Milestone:** Optional (streaming, durable checkpointer).

## Project Structure Updates
* `app.py` - Main UI; "View Internal Agent State" expander shows Router decision (simple/complex) when present.
* `logic/graph.py` - Entry is Router (gpt-4o-mini, structured output); routes "simple" -> Analyst, "complex" -> Data Engineer (gpt-4o). State includes optional `router_decision`. `run_multi_agent` returns full state dict (messages + router_decision).
* `tests/eval_suite.py` - Eval cases (question + expected_concept); async run_evals() with unique thread_id per case, [PASS]/[FAIL], time, accuracy. Run: `python tests/eval_suite.py` from project root.
* `logic/mcp_client.py`, `logic/rag.py` - Unchanged.

## Notes for Cursor
* Strictly adhere to `.cursorrules`.
* Router uses `with_structured_output(QueryClassification)` (Literal["simple", "complex"]). Data Engineer uses gpt-4o for heavy tasks.