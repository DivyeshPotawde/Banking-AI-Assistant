"""Probe retrieval scores for the ambiguous-phrasing questions.

Confirms the fix will work: top retrieval scores should be comfortably
above the 0.35 faq→rag threshold on the loan rate PDF, which means the
new routing will override the "faq" intent and answer from the doc.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.custom_rag.retriever import CustomRetriever

QUERIES = [
    "What is the APR for the Home Loan?",
    "What is the loan-to-value ratio for the Gold Loan?",
    "What minimum credit score is required for the Vehicle Loan?",
    "How long is the grace period before a late payment fee is assessed?",
    "What is the origination fee for the Home Loan?",
    "Is this rate sheet a real Bank of America product offering?",
    "Where is Bank of America headquartered?",
    "Who is the current CEO of Bank of America?",
    "What is the airspeed velocity of an unladen swallow?",
]

retriever = CustomRetriever(
    strategy="mmr", k=5, score_threshold=0.1, fetch_k=20, lambda_mult=0.5
)

for q in QUERIES:
    docs = retriever.retrieve(q)
    if not docs:
        print(f"{'NO HITS':>12}  {q}")
        continue
    top = max(float(d.metadata.get("relevance_score", 0.0) or 0.0) for d in docs)
    best = max(docs, key=lambda d: float(d.metadata.get("relevance_score", 0) or 0))
    verdict = "rag"
    if top < 0.35:
        verdict = "fallback→faq"
    if top < 0.20:
        verdict = "no match"
    print(
        f"{top:>6.3f}  [{verdict:>12}]  {q}\n"
        f"           top-src: {best.metadata.get('source')} "
        f"(page {best.metadata.get('page')})"
    )
