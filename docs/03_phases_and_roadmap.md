# Development Roadmap: The 8 Phases

## Phase 1: Foundation — Single LLM Call
* **Goal:** User types a question → LLM converts to SQL → runs against SQLite → returns answer.
* **Core Concepts:** Basic API integration, prompt templates, forcing JSON structured output.
* **Task:** Build a Streamlit app that takes input, injects the Chinook schema into a system prompt, asks the LLM (OpenAI gpt-4o) for SQL, executes it, and displays the dataframe.

## Phase 2: Prompt Engineering & Guardrails
* **Goal:** Make the query generation reliable and safe.
* **Core Concepts:** Few-shot prompting, Chain-of-Thought (CoT), output validation.
* **Task:** Add 5 example queries to the system prompt. Implement a validation layer that blocks `DROP`, `UPDATE`, or `DELETE` statements. Add a retry loop: if the SQL execution fails, send the error back to Claude to fix its own query (max 2 retries).

## Phase 3: RAG (Retrieval-Augmented Generation)
* **Goal:** Stop cramming the whole schema into the prompt. Give the AI a knowledge base.
* **Core Concepts:** Vector embeddings, chunking, semantic search.
* **Task:** Create a local ChromaDB instance. Embed a "Business Glossary" (e.g., text files explaining what tables mean). When a user asks a question, embed the question, retrieve the top 3 glossary chunks, and inject them into the Claude prompt before generating SQL.

## Phase 4: Agentic AI — Tool Use & Multi-Step Reasoning
* **Goal:** Transform the single-call app into an autonomous agent loop.
* **Core Concepts:** Tool calling, ReAct pattern, exit conditions.
* 
* **Task:** Give Claude explicitly defined "Tools" (`execute_sql`, `run_python_calc`). Write a `while` loop that allows Claude to reason, call a tool, observe the output, and decide if it needs to call another tool before answering the user.

## Phase 5: MCP (Model Context Protocol)
* **Goal:** Standardize how the agent connects to data.
* **Core Concepts:** MCP Client/Server architecture, dynamic tool discovery.
* **Task:** Remove the hardcoded SQLite connection. Wrap the SQLite database in an MCP server. Have the DataPilot agent dynamically discover the `run_query` tool from the MCP server.

## Phase 6: Multi-Agent System (A2A)
* **Goal:** Split the workload among specialized agents.
* **Core Concepts:** Orchestration, delegation, parallel execution.
* **Task:** Implement LangGraph. Create a `CoordinatorAgent` that routes tasks. Create a `SQLAgent` (only writes queries) and an `AnalystAgent` (only writes natural language summaries). The Coordinator passes data between them.

## Phase 7: Memory & Personalization
* **Goal:** Remember the user across messages and sessions.
* **Core Concepts:** Context windows, semantic caching.
* **Task:** Implement Streamlit session state for rolling chat history. Add a summarization function to compress old messages so the token limit isn't breached. 

## Phase 8: Observability & Evals
* **Goal:** Measure success and optimize costs.
* **Core Concepts:** Evaluation frameworks, request tracing, model routing.
* **Task:** Build a test suite of 20 questions. Measure how often the SQL succeeds. Implement a router: send simple questions to `claude-3-haiku` and complex ones to `claude-3-5-sonnet` to save money.