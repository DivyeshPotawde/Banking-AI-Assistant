"""Generate a 4-page test PDF with distinctive known content.

Used so we can verify custom-RAG retrieval unambiguously: every question
has a specific answer written in the PDF, with values that aren't
plausible from the LLM's training data.
"""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, PageBreak


OUT = (
    Path(__file__).resolve().parent.parent
    / "test_assets"
    / "project_lighthouse_summary.pdf"
)


PAGES = [
    (
        "Page 1 — Project Lighthouse Overview",
        [
            "Project Lighthouse is an internal modernization initiative run "
            "by Meridian Tech Labs to rebuild the core authentication "
            "platform used across all customer-facing products.",
            "The project lead is Dr. Aruna Krishnamurthy, reporting to the "
            "CTO. The engineering team has 23 members split into four pods: "
            "identity, session, policy, and observability.",
            "The planned public launch date is 18 March 2027. The approved "
            "budget is ₹4.7 crore, including a ₹55 lakh contingency reserve "
            "that must be approved by the steering committee before use.",
            "The primary datacenter is in Bangalore, with the hot-standby "
            "datacenter in Pune. Both sites run the same stack; failover is "
            "automated using a quorum of three control-plane nodes.",
        ],
    ),
    (
        "Page 2 — Technical Architecture",
        [
            "The platform uses a hexagonal architecture. The domain core is "
            "written in Rust 1.82, and the outer adapters are a mix of Go "
            "1.23 (HTTP edge) and Python 3.13 (admin tools).",
            "The persistent store is PostgreSQL 17 with logical replication "
            "to a read replica fleet. Session state lives in Redis 7 "
            "sharded across four nodes using the CRC16 hash-slot scheme.",
            "The HTTP edge terminates mTLS at the ingress and forwards "
            "requests to the identity pod over gRPC. Average end-to-end "
            "latency measured in the Q4 load test was 42 milliseconds at "
            "the 95th percentile.",
            "Secrets rotate every 36 hours via a HashiCorp Vault cluster "
            "running in AppRole mode. The rotation is coordinated by a "
            "custom operator written specifically for Project Lighthouse.",
        ],
    ),
    (
        "Page 3 — Performance and Capacity",
        [
            "The target peak throughput is 12,400 requests per second with "
            "a target availability of 99.95 percent, measured monthly over "
            "a rolling 30-day window.",
            "Each identity pod replica can sustain 2,800 requests per "
            "second at 60 percent CPU utilisation. The production fleet "
            "runs five replicas by default, scaling to eight during peak "
            "windows between 09:00 and 11:00 IST on weekdays.",
            "Load tests are run every alternate Tuesday against the staging "
            "environment. The Q3 result was a sustained 11,100 requests per "
            "second for 45 minutes with zero error responses.",
            "The current P99 latency budget is 110 milliseconds. Any "
            "sustained breach above 125 milliseconds for ten consecutive "
            "minutes triggers an automatic paging incident.",
        ],
    ),
    (
        "Page 4 — Top Three Risks and Mitigations",
        [
            "Risk one: the Rust domain core depends on an internal fork of "
            "the ring crypto crate. Mitigation: the dependency is "
            "vendored, and a security review of the fork is scheduled for "
            "the second week of February 2027.",
            "Risk two: the Redis session store has no cross-region "
            "replication. Mitigation: a session rehydration path from "
            "Postgres has been implemented, adding at most 90 milliseconds "
            "to first-hit cold requests after a regional failover.",
            "Risk three: the operator responsible for Vault rotation is a "
            "single-maintainer component. Mitigation: two engineers from "
            "the policy pod are completing a knowledge-transfer program by "
            "end of January 2027.",
            "A full dress-rehearsal of the failover procedure is scheduled "
            "for 05 February 2027 at 02:00 IST, with rollback criteria "
            "approved by the steering committee on 20 January 2027.",
        ],
    ),
]


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
    )
    flowables = []
    for idx, (title, paragraphs) in enumerate(PAGES):
        flowables.append(Paragraph(title, styles["Heading1"]))
        flowables.append(Spacer(1, 0.2 * inch))
        for p in paragraphs:
            flowables.append(Paragraph(p, styles["BodyText"]))
            flowables.append(Spacer(1, 0.12 * inch))
        if idx < len(PAGES) - 1:
            flowables.append(PageBreak())
    doc.build(flowables)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
