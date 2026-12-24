import re

from kirana.domain.models import Route
from kirana.graph.state import KiranaState, latest_user_text

_OUT_OF_SCOPE = re.compile(r"\b(ipl|cricket|weather|sports|movies?|stocks?)\b", re.IGNORECASE)
_GST = re.compile(r"\b(gst|rates?|hsn|tax|legal|fraud|cheating|defective|nakli|dhokha)\b", re.I)
_COMMS = re.compile(r"\b(message|whatsapp|draft|send|bhejo)\b", re.IGNORECASE)
_RECONCILE = re.compile(
    r"\b(reconcile|reconciliation|match|matching|ledger|check|hisaab|milao)\b", re.IGNORECASE
)
_EXTRACT = re.compile(
    r"\b(invoices?|bills?|pdfs?|extract|read|padh|padho|upload|uploaded)\b", re.IGNORECASE
)
_GREETING = re.compile(r"\b(hello|hi|thanks|thank you|namaste)\b", re.IGNORECASE)


def route(state: KiranaState) -> Route:
    text = latest_user_text(state)
    if _OUT_OF_SCOPE.search(text):
        return Route(next="FINISH", reason="Fallback: unsupported topic", out_of_scope=True)
    if _GST.search(text):
        return Route(next="gst_qa", reason="Fallback: GST or legal question keywords")
    if _COMMS.search(text):
        return Route(next="comms", reason="Fallback: supplier message keywords")
    if _RECONCILE.search(text):
        return Route(next="reconciler", reason="Fallback: ledger reconciliation keywords")
    if _EXTRACT.search(text):
        return Route(next="extractor", reason="Fallback: invoice extraction keywords")
    if not text.strip() or _GREETING.search(text):
        return Route(next="FINISH", reason="Fallback: no specialist work requested")
    return Route(
        next="FINISH", reason="Fallback: no supported intent identified", out_of_scope=True
    )
