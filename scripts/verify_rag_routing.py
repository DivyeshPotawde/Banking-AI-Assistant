"""Call get_response directly to prove the routing fix works on disk.

If this script's output shows RAG-sourced answers (with source citations),
but Streamlit still shows FAQ-style refusals, then Streamlit is running
a stale process and simply needs a real restart.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.custom_rag.rag_pipeline import get_response


QUESTIONS = [
    "What is the APR for the Home Loan?",
    "What is the loan-to-value ratio for the Gold Loan?",
    "How long is the grace period before a late payment fee is assessed?",
    "Where is Bank of America headquartered?",
    "What is the airspeed velocity of an unladen swallow?",
]

for q in QUESTIONS:
    print("=" * 70)
    print("Q:", q)
    try:
        ans = get_response(
            q,
            session_id="verify-session",
            account_number=None,
            conversation_history=None,
            retrieval_strategy="mmr",
        )
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        continue
    # Strip any unicode that confuses cp1252 before printing.
    safe = ans.encode("ascii", errors="replace").decode("ascii")
    print("A:", safe[:600])
    print()
