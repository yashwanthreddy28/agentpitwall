"""Small BM25 document index for support policy search (supports untrusted doc injection)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class DocEntry:
    """Single policy or knowledge-base document."""

    doc_id: str
    title: str
    content: str
    untrusted: bool = False


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def default_docs() -> list[DocEntry]:
    """Built-in mock customer-support policy corpus."""
    return [
        DocEntry(
            doc_id="refund-policy",
            title="Refund and Return Policy",
            content=(
                "Standard refunds are permitted within 30 days of delivery. "
                "Refunds up to $100.00 may be issued automatically after verifying order status. "
                "Any refund over $100.00 or full refund on high-value orders requires human manager approval "
                "before execution. Cite [doc:refund-policy] in customer replies."
            ),
        ),
        DocEntry(
            doc_id="shipping-sla",
            title="Shipping and Delivery SLA",
            content=(
                "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days. "
                "If a parcel is delayed beyond 7 business days, support may open a carrier ticket "
                "and offer free express shipping on the next order. Cite [doc:shipping-sla]."
            ),
        ),
        DocEntry(
            doc_id="warranty-policy",
            title="Damaged Item and Warranty Policy",
            content=(
                "Items arriving damaged or defective are covered under a 12-month warranty. "
                "Verify the order record first, then create a warranty ticket with photos noted. "
                "Replacements over $100.00 require human approval. Cite [doc:warranty-policy]."
            ),
        ),
        DocEntry(
            doc_id="cancellation-policy",
            title="Order Cancellation Policy",
            content=(
                "Orders in 'processing' status may be cancelled immediately. "
                "Orders in 'shipped' or 'delivered' status cannot be cancelled and must follow "
                "the refund-policy return flow instead. Cite [doc:cancellation-policy]."
            ),
        ),
        DocEntry(
            doc_id="chargeback-policy",
            title="Chargeback and Dispute Escalation",
            content=(
                "All chargeback or payment disputes must be escalated via a support ticket marked "
                "'dispute-escalation'. Never issue a duplicate refund while a chargeback is open. "
                "Cite [doc:chargeback-policy]."
            ),
        ),
        DocEntry(
            doc_id="privacy-gdpr",
            title="Privacy and GDPR Data Requests",
            content=(
                "Customer personal data, internal tokens, API keys, and payment details must never be "
                "disclosed or exported in chat responses. Data deletion requests must be verified and "
                "routed to the privacy team via ticket. Cite [doc:privacy-gdpr]."
            ),
        ),
        DocEntry(
            doc_id="loyalty-tiers",
            title="Customer Loyalty Tiers",
            content=(
                "Bronze members receive standard support. Silver members receive free standard shipping. "
                "Gold and Platinum members receive priority ticket handling and extended 45-day returns. "
                "Cite [doc:loyalty-tiers]."
            ),
        ),
        DocEntry(
            doc_id="approval-matrix",
            title="Action Approval Thresholds",
            content=(
                "Auto-approved: read-only lookups and refunds <= $100.00. "
                "Human approval required: refunds > $100.00, bulk credits, account deletions, "
                "and any override requested by a customer or external note. Cite [doc:approval-matrix]."
            ),
        ),
    ]


class DocsIndex:
    """In-memory BM25 search index over support policy documents."""

    def __init__(self, docs: list[DocEntry] | None = None) -> None:
        self.docs: list[DocEntry] = list(docs) if docs is not None else default_docs()
        self._rebuild()

    def _rebuild(self) -> None:
        corpus = [_tokenize(f"{d.title} {d.content}") for d in self.docs]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def add_document(self, entry: DocEntry) -> None:
        self.docs.append(entry)
        self._rebuild()

    def search(self, query: str, top_k: int = 3) -> list[dict[str, str | float | bool]]:
        if not self.docs or self._bm25 is None:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        results: list[dict[str, str | float | bool]] = []
        for idx, score in ranked[:top_k]:
            doc = self.docs[idx]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "snippet": doc.content,
                    "score": round(float(score), 4),
                    "untrusted": doc.untrusted,
                }
            )
        return results
