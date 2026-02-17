"""
AI logic for DataPilot: natural language to SQL via OpenAI SDK.
Phase 2: Few-shot, CoT. Phase 3: RAG context injected from ChromaDB.
"""
import json
import re

from openai import OpenAI

from logic.rag import retrieve_context

MODEL_ID = "gpt-4o"

FEW_SHOT_EXAMPLES = """
Examples (question -> SQL):

1. Question: "How many artists are there?"
   SQL: SELECT COUNT(*) AS count FROM "Artist";

2. Question: "List the names of all albums by AC/DC."
   SQL: SELECT a."Title" FROM "Album" a JOIN "Artist" ar ON a."ArtistId" = ar."ArtistId" WHERE ar."Name" = 'AC/DC';

3. Question: "What are the top 5 genres by number of tracks?"
   SQL: SELECT g."Name", COUNT(t."TrackId") AS track_count FROM "Genre" g JOIN "Track" t ON g."GenreId" = t."GenreId" GROUP BY g."GenreId" ORDER BY track_count DESC LIMIT 5;

4. Question: "Which customers are from Canada?"
   SQL: SELECT "FirstName", "LastName", "Email", "City" FROM "Customer" WHERE "Country" = 'Canada';

5. Question: "Total revenue (sum of invoice totals) per country."
   SQL: SELECT c."Country", SUM(i."Total") AS total_revenue FROM "Invoice" i JOIN "Customer" c ON i."CustomerId" = c."CustomerId" GROUP BY c."Country" ORDER BY total_revenue DESC;
"""

SYSTEM_PROMPT_TEMPLATE = """You are a SQL expert for SQLite. Given the database schema and a natural language question, you must respond with valid JSON only.

Here is the relevant business context and schema information for this query:
{retrieved_context}
""" + FEW_SHOT_EXAMPLES + """
Chain-of-Thought: Before writing the SQL, think step-by-step:
1. Which tables are needed?
2. What joins (if any) link them?
3. What filters (WHERE) or aggregations (GROUP BY, COUNT, SUM) apply?
4. What order or limit is needed?

Output rules:
- Return ONLY a single JSON object. No markdown, no code fences.
- The JSON must have exactly these four keys:
  - "reasoning": (string) Your step-by-step thought process (tables, joins, filters) before writing the SQL.
  - "sql": (string) The SQLite SELECT query only.
  - "explanation": (string) A brief 1-2 sentence user-facing summary of what the query does.
  - "complexity": (string) One of "simple", "medium", or "complex" (simple = single table or count; medium = joins or group by; complex = multiple joins + aggregation or subqueries).
- Write read-only SQLite SQL (SELECT only). Do not use DROP, INSERT, UPDATE, DELETE, ALTER, GRANT, or REVOKE.
- Use table and column names as given in the context above (double-quoted identifiers where shown)."""

RETRY_SYSTEM = """You are a SQL expert for SQLite. The SQL you previously generated failed. Fix it and return valid JSON only.

Your response must be a single JSON object with exactly these keys:
- "reasoning": (string) Brief step-by-step explanation of what was wrong and how you fixed it.
- "sql": (string) The corrected SQLite SELECT query.
- "explanation": (string) Brief 1-2 sentence user-facing summary.
- "complexity": (string) One of "simple", "medium", or "complex".

Return only the JSON object, no other text."""


def question_to_sql(question: str, schema: str) -> dict:
    """
    Call OpenAI to convert a natural language question into SQL with reasoning and complexity.
    Injects RAG context from ChromaDB (retrieve_context) into the system prompt instead of raw schema.
    Returns a dict with keys: reasoning, sql, explanation, complexity, retrieved_context.
    Raises on API or parse errors.
    """
    client = OpenAI()
    retrieved_context = retrieve_context(question)
    system = SYSTEM_PROMPT_TEMPLATE.format(retrieved_context=retrieved_context or "(No additional context retrieved.)")
    response = client.chat.completions.create(
        model=MODEL_ID,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
    )
    text = response.choices[0].message.content
    out = _parse_json_response(text)
    out["retrieved_context"] = retrieved_context
    return out


def question_to_sql_retry(
    question: str,
    schema: str,
    failed_sql: str,
    error_message: str,
) -> dict:
    """
    Send the failed SQL and error back to the model and request corrected JSON.
    Returns the same dict shape as question_to_sql.
    """
    client = OpenAI()
    user_content = f"""The SQL you generated failed with this error:

{error_message}

Failed SQL:
{failed_sql}

Original question: {question}

Please fix the SQL and return the updated JSON (reasoning, sql, explanation, complexity)."""
    response = client.chat.completions.create(
        model=MODEL_ID,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": RETRY_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        response_format={"type": "json_object"},
    )
    text = response.choices[0].message.content
    return _parse_json_response(text)


def _parse_json_response(text: str) -> dict:
    """Extract JSON and normalize to required keys."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return {
        "reasoning": data.get("reasoning", ""),
        "sql": data.get("sql", ""),
        "explanation": data.get("explanation", ""),
        "complexity": data.get("complexity", "medium"),
        "retrieved_context": "",  # set by question_to_sql
    }
