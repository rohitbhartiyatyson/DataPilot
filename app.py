"""
DataPilot Phase 1: Streamlit chat interface.
User question -> AI (SQL + explanation) -> execute on Chinook -> show results.

Requires OPENAI_API_KEY in the environment or in .env.local for the LLM (OpenAI gpt-4o).
"""
from pathlib import Path

from dotenv import load_dotenv

# Load .env.local first so OPENAI_API_KEY is available before any OpenAI client is used
load_dotenv(Path(__file__).resolve().parent / ".env.local")

import sqlite3

import streamlit as st

from logic.ai_client import question_to_sql
from utils.db import get_chinook_path, get_schema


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
                if msg.get("explanation"):
                    st.caption(msg["explanation"])
                if msg.get("data") is not None:
                    st.dataframe(msg["data"])
                if msg.get("error"):
                    st.error(msg["error"])

    prompt = st.chat_input("Ask a question about the Chinook database")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        db_path = None
        schema = None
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

        sql = result.get("sql", "").strip()
        explanation = result.get("explanation", "")

        if explanation:
            st.caption(explanation)
        if sql:
            st.code(sql, language="sql")

        try:
            rows = _run_query(db_path, sql)
            st.dataframe(rows)
            st.session_state.messages.append(
                {"role": "assistant", "explanation": explanation, "data": rows}
            )
        except sqlite3.Error as e:
            st.error(f"SQL execution failed: {e}")
            st.session_state.messages.append(
                {"role": "assistant", "explanation": explanation, "error": str(e)}
            )


if __name__ == "__main__":
    main()
