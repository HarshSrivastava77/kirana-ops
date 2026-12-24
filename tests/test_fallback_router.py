import pytest
from langchain_core.messages import HumanMessage

from kirana.agents.fallback_router import route
from kirana.graph.state import KiranaState


@pytest.mark.parametrize(
    "message,expected",
    [
        ("What GST applies to this invoice?", "gst_qa"),
        ("detergent rate batao", "gst_qa"),
        ("ledger se match karo", "reconciler"),
        ("Reconcile these invoices", "reconciler"),
        ("supplier ko message bhejo", "comms"),
        ("Read the uploaded invoices", "extractor"),
        ("jo bill daale hain unko padh lo", "extractor"),
    ],
)
def test_keyword_routes(message: str, expected: str) -> None:
    state = KiranaState(messages=[HumanMessage(content=message)])
    result = route(state)
    assert result.next == expected and result.out_of_scope is False


@pytest.mark.parametrize(
    "message", ["multiple invoices", "dispatch invoices", "corporate invoice", "integrate invoices"]
)
def test_keyword_substrings_do_not_match(message: str) -> None:
    result = route(KiranaState(messages=[HumanMessage(content=message)]))
    assert result.next == "extractor" and result.out_of_scope is False


@pytest.mark.parametrize("message", ["IPL score batao", "weather forecast", "movie reviews"])
def test_out_of_scope_keywords(message: str) -> None:
    result = route(KiranaState(messages=[HumanMessage(content=message)]))
    assert result.next == "FINISH" and result.out_of_scope is True


@pytest.mark.parametrize("message", ["messageboard", "ledgered", "corporate"])
def test_unknown_keywords_do_not_select_a_specialist(message: str) -> None:
    result = route(KiranaState(messages=[HumanMessage(content=message)]))
    assert result.next == "FINISH"


def test_greeting_finishes_without_out_of_scope_flag() -> None:
    result = route(KiranaState(messages=[HumanMessage(content="Thank you")]))
    assert result.next == "FINISH" and result.out_of_scope is False
