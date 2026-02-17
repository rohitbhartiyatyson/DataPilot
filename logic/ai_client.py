"""
AI logic for DataPilot: natural language to SQL via OpenAI SDK.
Returns structured JSON with "sql" and "explanation" only.
"""
import json
import re

from openai import OpenAI

MODEL_ID = "gpt-4o"

SYSTEM_PROMPT_TEMPLATE = """You are a SQL expert for SQLite. Given the database schema and a natural language question, you must respond with valid JSON only.

Database schema (SQLite):
{schema}

Rules:
- Return ONLY a single JSON object. No markdown, no code fences, no text outside the JSON.
- The JSON must have exactly two keys: "sql" (string, the SQLite query) and "explanation" (string, 1-2 sentences describing the query).
- Write read-only SQLite SQL (SELECT only). Do not use DROP, INSERT, UPDATE, DELETE, or schema changes.
- Use table and column names exactly as in the schema (respect quotes if present)."""


def question_to_sql(question: str, schema: str) -> dict:
    """
    Call OpenAI to convert a natural language question into SQL and an explanation.
    Returns a dict with keys "sql" and "explanation". Raises on API or parse errors.
    Requires OPENAI_API_KEY in the environment.
    """
    client = OpenAI()
    system = SYSTEM_PROMPT_TEMPLATE.format(schema=schema)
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
    return _parse_json_response(text)


def _parse_json_response(text: str) -> dict:
    """Extract a JSON object from model text; normalize to get only sql and explanation."""
    text = text.strip()
    # Remove optional markdown code fence if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return {"sql": data.get("sql", ""), "explanation": data.get("explanation", "")}
