# DataPilot: Active State Context

## Current Status
* **Active Phase:** Phase 4 - Agentic AI (Tool Use & Multi-Step Reasoning)
* **Next Milestone:** Refactor the linear AI logic into a ReAct agent loop using OpenAI's native function calling.

## Project Structure Updates
* `app.py` - Main UI.
* `logic/guardrails.py` - SQL validation.
* `logic/rag.py` - ChromaDB ingestion and retrieval.
* **NEW:** `logic/tools.py` - Python functions formatted as OpenAI tools.
* **NEW:** `logic/agent.py` - The `while` loop orchestrating the ReAct pattern (replaces `ai_client.py`).

## Notes for Cursor
* Strictly adhere to `.cursorrules`.
* We are using pure Python `while` loops and the `openai` SDK's native `tools` parameter for this phase. Do not introduce LangChain or LangGraph yet.