"""
DataPilot Phase 8: Evaluation suite for the multi-agent graph.
Runs test cases with unique thread_id per case, checks expected_concept in final Analyst output.
Run from project root: python tests/eval_suite.py
"""
import asyncio
import sys
import time
import uuid
from pathlib import Path

# Ensure project root is on path when running as script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env.local")

from logic.graph import run_multi_agent

# At least 5 test cases: simple (greeting, basic) and complex (DB/RAG)
EVAL_CASES = [
    {"question": "Hi there!", "expected_concept": "hello"},
    {"question": "What can you do?", "expected_concept": "data"},
    {"question": "Who is the top selling artist?", "expected_concept": "Artist"},
    {"question": "How many tracks are in the database?", "expected_concept": "track"},
    {"question": "Which country has the most customers? Just give me the country name.", "expected_concept": "USA"},
    {"question": "What is total revenue from invoices?", "expected_concept": "revenue"},
]


async def run_evals() -> None:
    """Run all eval cases with unique thread_id; print [PASS]/[FAIL], time, and accuracy."""
    passed = 0
    total = len(EVAL_CASES)
    for case in EVAL_CASES:
        question = case["question"]
        expected = case["expected_concept"]
        thread_id = str(uuid.uuid4())
        start = time.perf_counter()
        try:
            final_state = await run_multi_agent(question, thread_id)
            elapsed = time.perf_counter() - start
            messages = final_state.get("messages", [])
            final_answer = ""
            if messages:
                last = messages[-1]
                final_answer = last.content if isinstance(last.content, str) else str(last.content or "")
            if expected.lower() in final_answer.lower():
                passed += 1
                print(f"[PASS] ({elapsed:.1f}s) {question!r} -> expected {expected!r} found in response")
            else:
                print(f"[FAIL] ({elapsed:.1f}s) {question!r} -> expected {expected!r} not in: {final_answer[:120]}...")
        except Exception as e:
            elapsed = time.perf_counter() - start
            print(f"[FAIL] ({elapsed:.1f}s) {question!r} -> error: {e}")
    pct = (passed / total * 100) if total else 0
    print(f"\nAccuracy: {passed}/{total} ({pct:.0f}%)")


if __name__ == "__main__":
    asyncio.run(run_evals())
