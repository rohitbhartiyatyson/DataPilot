# DataPilot: Project Vision & Specifications

## The Concept
**DataPilot** is an AI-powered analytics assistant that connects to a database, answers natural language questions, validates its own work, remembers context, and orchestrates specialized sub-agents. 

This project is strictly educational. The primary objective is not to build a production-ready SaaS, but to construct an architectural sandbox where each phase teaches a specific, foundational AI engineering concept (from single API calls to Multi-Agent orchestration and MCP).

## Core Philosophy: "SDK First"
To maximize learning, we avoid premature abstractions. We will not use massive frameworks like LangChain until absolutely necessary. 
* **Phases 1-3:** Built entirely using the raw Anthropic Python SDK. This ensures a deep understanding of token limits, JSON structured output, and manual context window management.
* **Phases 4-6:** Introduction of LangGraph for stateful multi-agent orchestration, as building complex loops manually becomes an anti-pattern.

## The Dataset
We are using the **Chinook Database** (a sample SQLite database representing a digital media store). It provides the perfect balance of complexity:
* Contains multiple related tables (Artists, Albums, Tracks, Invoices, Customers).
* Requires `JOIN` statements for meaningful queries.
* Small enough to easily fit schemas into the LLM context window.
* Requires zero complex infrastructure to run (just a `.db` file).