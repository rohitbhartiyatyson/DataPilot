"""
DataPilot Phase 3: Streamlit chat with RAG, guardrails, retry loop, and CoT display.
User question -> RAG context -> AI (reasoning, SQL, explanation, complexity) -> validate -> execute -> show results.
"""
from pathlib import Path

from dotenv import load_dotenv

# Load .env.local first so OPENAI_API_KEY is available before any OpenAI client is used
load_dotenv(Path(__file__).resolve().parent / ".env.local")

import sqlite3

import streamlit as st

from logic.ai_client import question_to_sql, question_to_sql_retry
from logic.guardrails import UnsafeSQLError, validate_sql_safety
from logic.rag import ingest_knowledge_base
from utils.db import get_chinook_path, get_schema

MAX_SQL_RETRIES = 2  # 2 retries = 3 total attempts


def _ensure_db_and_schema():
    """Ensure Chinook exists and return (db_path, schema). Cached to avoid re-run on every interaction."""
    path = get_chinook_path()
    schema = get_schema(path)
    return str(path), schema


@st.cache_data
def _cached_schema():
    """Cached schema and DB path for the session."""
    return _ensure_db_and_schema()


def _run_query(db_path: str, sql: str):
    """Execute read-only SQL and return rows as list of dicts. Raises on error."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.execute(sql)
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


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
                if msg.get("retrieved_context"):
                    with st.expander("View Retrieved Context"):
                        st.markdown(msg["retrieved_context"])
                if msg.get("reasoning"):
                    with st.expander("View AI Thought Process"):
                        st.markdown(msg["reasoning"])
                if msg.get("complexity"):
                    st.caption(f"Complexity: **{msg['complexity']}**")
                if msg.get("explanation"):
                    st.caption(msg["explanation"])
                if msg.get("data") is not None:
                    st.dataframe(msg["data"])
                if msg.get("error"):
                    st.error(msg["error"])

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
            db_path, schema = _cached_schema()
        except Exception as e:
            st.error(f"Database setup failed: {e}")
            st.session_state.messages.append({"role": "assistant", "error": str(e)})
            return

        try:
            result = question_to_sql(prompt, schema)
        except Exception as e:
            err_msg = str(e)
            if "api_key" in err_msg.lower() or "authentication" in err_msg.lower():
                err_msg = f"{err_msg} Ensure OPENAI_API_KEY is set in your environment."
            st.error(f"Could not get SQL from the model: {err_msg}")
            st.session_state.messages.append({"role": "assistant", "error": err_msg})
            return

        retrieved_context = result.get("retrieved_context", "")
        last_sql = result.get("sql", "").strip()
        last_error = None
        rows = None

        for attempt in range(MAX_SQL_RETRIES + 1):
            if attempt > 0:
                try:
                    result = question_to_sql_retry(prompt, schema, last_sql, last_error)
                except Exception as e:
                    last_error = str(e)
                    if attempt == MAX_SQL_RETRIES:
                        st.error(f"Could not get valid SQL after {MAX_SQL_RETRIES + 1} attempts. Last error: {last_error}")
                        st.session_state.messages.append(
                            {"role": "assistant", "error": last_error}
                        )
                        return
                    continue
                last_sql = result.get("sql", "").strip()

            try:
                validate_sql_safety(last_sql)
                rows = _run_query(db_path, last_sql)
                break
            except (UnsafeSQLError, sqlite3.OperationalError, sqlite3.Error) as e:
                last_error = str(e)
                if attempt == MAX_SQL_RETRIES:
                    st.error(f"Query failed after {MAX_SQL_RETRIES + 1} attempts. Last error: {last_error}")
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "retrieved_context": retrieved_context,
                            "reasoning": result.get("reasoning", ""),
                            "explanation": result.get("explanation", ""),
                            "complexity": result.get("complexity", ""),
                            "error": last_error,
                        }
                    )
                    return
                continue

        if rows is not None:
            reasoning = result.get("reasoning", "")
            explanation = result.get("explanation", "")
            complexity = result.get("complexity", "medium")

            if retrieved_context:
                with st.expander("View Retrieved Context"):
                    st.markdown(retrieved_context)
            if reasoning:
                with st.expander("View AI Thought Process"):
                    st.markdown(reasoning)
            if complexity:
                st.caption(f"Complexity: **{complexity}**")
            if explanation:
                st.caption(explanation)
            if last_sql:
                st.code(last_sql, language="sql")
            st.dataframe(rows)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "retrieved_context": retrieved_context,
                    "reasoning": reasoning,
                    "explanation": explanation,
                    "complexity": complexity,
                    "data": rows,
                }
            )


if __name__ == "__main__":
    main()
