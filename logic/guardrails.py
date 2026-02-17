"""
SQL guardrails: enforce read-only queries for DataPilot.
"""
import re

# Case-insensitive whole-word match for dangerous SQL keywords
_DANGEROUS_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(Exception):
    """Raised when SQL fails the read-only safety check."""

    def __init__(self, message: str, matched_keyword: str | None = None):
        self.matched_keyword = matched_keyword
        super().__init__(message)


def validate_sql_safety(sql: str) -> bool:
    """
    Ensure the SQL string is read-only. Raises UnsafeSQLError if it contains
    DROP, DELETE, UPDATE, INSERT, ALTER, GRANT, or REVOKE.
    Returns True if the SQL is considered safe.
    """
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty or whitespace-only SQL is not allowed.")
    match = _DANGEROUS_PATTERN.search(sql)
    if match:
        keyword = match.group(1)
        raise UnsafeSQLError(
            f"Read-only queries only. The query contains a forbidden keyword: {keyword}.",
            matched_keyword=keyword,
        )
    return True
