"""
Database utilities for DataPilot.
Downloads Chinook sample DB if missing and provides schema extraction.
"""
import re
import sqlite3
import urllib.request
from pathlib import Path

CHINOOK_SQL_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master"
    "/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHINOOK_DB_PATH = PROJECT_ROOT / "chinook.db"


def get_chinook_path() -> Path:
    """Return path to chinook.db, downloading and creating it if it does not exist."""
    if CHINOOK_DB_PATH.exists():
        return CHINOOK_DB_PATH
    _download_and_create_chinook()
    return CHINOOK_DB_PATH


def _download_and_create_chinook() -> None:
    """Download Chinook SQL script and create chinook.db via sqlite3."""
    sql_path = PROJECT_ROOT / "_chinook_temp.sql"
    try:
        with urllib.request.urlopen(CHINOOK_SQL_URL, timeout=30) as resp:
            sql_content = resp.read().decode("utf-8", errors="replace")
        # Chinook uses [Identifier] (SQL Server style); SQLite accepts double quotes.
        sql_content = re.sub(r"\[([^\]]+)\]", r'"\1"', sql_content)
        sql_path.write_text(sql_content, encoding="utf-8")
        conn = sqlite3.connect(str(CHINOOK_DB_PATH))
        conn.executescript(sql_content)
        conn.close()
    finally:
        if sql_path.exists():
            sql_path.unlink(missing_ok=True)


def get_connection(db_path: Path | None = None):
    """Open and return a read-only sqlite3 connection to the Chinook database."""
    path = db_path or get_chinook_path()
    return sqlite3.connect(str(path))


def get_schema(db_path: Path | None = None) -> str:
    """
    Extract CREATE TABLE–style schema summary from the database.
    Returns a string suitable for inclusion in LLM prompts.
    """
    path = db_path or get_chinook_path()
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    tables = [row[0] for row in cursor.fetchall()]
    lines = []
    for table in tables:
        cursor = conn.execute(f'PRAGMA table_info("{table}")')
        cols = cursor.fetchall()
        col_desc = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
        lines.append(f'Table "{table}": {col_desc}')
    conn.close()
    return "\n".join(lines)
