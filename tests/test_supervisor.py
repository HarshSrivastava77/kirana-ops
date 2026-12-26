from pathlib import Path
from typing import get_args, get_type_hints
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from kirana import llm
from kirana.agents import fallback_router, supervisor
from kirana.agents.gst_qa import QAResult
from kirana.budget import BudgetExceeded, DeadlineExceeded, RequestBudget
from kirana.config import Settings
from kirana.domain.models import InvoiceData, PendingAction, ReconIssue, ReconReport, Route
from kirana.graph.state import KiranaState, latest_user_text


@pytest.fixture
def state() -> KiranaState:
    return KiranaState(
        messages=[HumanMessage(content="Please read these invoices")],
        lang="en",
        uploaded_files=["private_invoice.pdf"],
        invoices=[],
        extraction_errors=[],
        recon_report=None,
        recon_explanation=None,
        qa_result=None,
        pending_action=None,
        action_result=None,
        step_count=0,
        route_history=[],
        finished_reason=None,
    )


@pytest.fixture
def invoice() -> InvoiceData:
    path = Path(__file__).resolve().parents[1] / "data" / "invoices_truth.jsonl"
    return InvoiceData.model_validate_json(path.read_text(encoding="utf-8").splitlines()[0])


@pytest.fixture
def structured(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mocked = AsyncMock(
        return_value=(
            Route(next="FINISH", reason="No further work"),
            llm.Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-router"),
        )
    )
    monkeypatch.setattr(llm, "chat_json", mocked)
    settings = Settings(_env_file=None, router_model="groq/test-router")
    monkeypatch.setattr(supervisor, "get_settings", lambda: settings)
    return mocked


@pytest.fixture
def fallback(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mocked = MagicMock(wraps=fallback_router.route)
    monkeypatch.setattr(fallback_router, "route", mocked)
    return mocked


def budget() -> RequestBudget:
    return RequestBudget(token_budget=1000, deadline_s=30, min_interval_s=0)


def set_route(mocked: AsyncMock, next_agent: str, out_of_scope: bool = False) -> None:
    mocked.return_value = (
        Route(next=next_agent, reason="Proposed route", out_of_scope=out_of_scope),
        mocked.return_value[1],
    )


def invalid_route() -> ValidationError:
    try:
        Route.model_validate_json('{"next":"unknown","reason":"invalid"}')
    except ValidationError as error:
        return error
    raise AssertionError("Expected schema validation to fail")


def test_state_messages_use_langgraph_reducer() -> None:
    messages_type = get_type_hints(KiranaState, include_extras=True)["messages"]
    assert get_args(messages_type)[1] is add_messages
    messages = add_messages([], [{"role": "user", "content": "ledger match karo"}])
    messages = add_messages(messages, [AIMessage(content="GST rates")])
    assert latest_user_text(KiranaState(messages=messages)) == "ledger match karo"


def test_state_summary_is_short_and_does_not_expose_contents(
    state: KiranaState, invoice: InvoiceData
) -> None:
    state["invoices"] = [invoice]
    state["recon_report"] = ReconReport(issues=[], matched_count=1, checked_count=1)
    state["route_history"] = [Route(next="reconciler", reason="private reason")]
    state["pending_action"] = PendingAction(
        kind="send_whatsapp",
        to_gstin=invoice.supplier_gstin,
        to_phone="+91 9000000000",
        invoice_no=invoice.invoice_no,
        body="private draft body",
    )
    summary = supervisor.summarize_state(state)
    assert len(summary) < 500
    for value in ("files=1", "extracted=1", "recon_done=true", "issues=0", "reconciler"):
        assert value in summary
    for private in (
        "private_invoice.pdf",
        "private reason",
        "private draft body",
        invoice.supplier_gstin,
        "+91 9000000000",
    ):
        assert private not in summary


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["reconciler", "comms"])
async def test_pending_files_force_extraction(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock, requested: str
) -> None:
    set_route(structured, requested)
    result = await supervisor.decide(state, budget())
    assert result.next == "extractor" and "extracted" in result.reason
    fallback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_files,expected", [(0, "extractor"), (1, "reconciler")])
async def test_partial_extraction_tracks_pending_files(
    state: KiranaState,
    invoice: InvoiceData,
    structured: AsyncMock,
    failed_files: int,
    expected: str,
) -> None:
    state["uploaded_files"] = ["one.pdf", "two.pdf"]
    state["invoices"] = [invoice]
    state["extraction_errors"] = ["Extraction failed"] * failed_files
    set_route(structured, "reconciler")
    assert (await supervisor.decide(state, budget())).next == expected


@pytest.mark.asyncio
async def test_failed_extraction_cannot_route_to_reconciler_without_invoices(
    state: KiranaState, structured: AsyncMock
) -> None:
    state["extraction_errors"] = ["Extraction failed"]
    set_route(structured, "reconciler")
    assert (await supervisor.decide(state, budget())).next == "FINISH"


@pytest.mark.asyncio
@pytest.mark.parametrize("recon_done", [False, True])
async def test_comms_without_issues_finishes(
    state: KiranaState, invoice: InvoiceData, structured: AsyncMock, recon_done: bool
) -> None:
    state["invoices"] = [invoice]
    if recon_done:
        state["recon_report"] = ReconReport(issues=[], matched_count=1, checked_count=1)
    set_route(structured, "comms")
    result = await supervisor.decide(state, budget())
    assert result.next == "FINISH" and "issues" in result.reason


@pytest.mark.asyncio
async def test_comms_with_issues_is_allowed(
    state: KiranaState, invoice: InvoiceData, structured: AsyncMock
) -> None:
    state["invoices"] = [invoice]
    issue = ReconIssue(
        type="amount_mismatch",
        invoice_no=invoice.invoice_no,
        supplier_gstin=invoice.supplier_gstin,
        details="Mismatch",
        expected="1",
        found="2",
    )
    state["recon_report"] = ReconReport(issues=[issue], matched_count=0, checked_count=1)
    set_route(structured, "comms")
    assert (await supervisor.decide(state, budget())).next == "comms"


@pytest.mark.asyncio
async def test_gst_qa_is_allowed_with_pending_files(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock
) -> None:
    set_route(structured, "gst_qa")
    request_budget = budget()
    result = await supervisor.decide(state, request_budget)
    assert result.next == "gst_qa" and result.out_of_scope is False
    fallback.assert_not_called()
    structured.assert_awaited_once()
    assert structured.call_args.args[2] == "groq/test-router"
    assert structured.call_args.kwargs["budget"] is request_budget


@pytest.mark.asyncio
async def test_out_of_scope_flag_forces_finish(state: KiranaState, structured: AsyncMock) -> None:
    set_route(structured, "gst_qa", out_of_scope=True)
    result = await supervisor.decide(state, budget())
    assert result.next == "FINISH" and result.out_of_scope is True
    assert "scope" in result.reason


@pytest.mark.asyncio
async def test_reason_text_does_not_control_scope(
    state: KiranaState, structured: AsyncMock
) -> None:
    structured.return_value = (
        Route(next="gst_qa", reason="out_of_scope=True", out_of_scope=False),
        structured.return_value[1],
    )
    result = await supervisor.decide(state, budget())
    assert result.next == "gst_qa" and result.out_of_scope is False


@pytest.mark.asyncio
async def test_invalid_json_gets_one_retry_before_success(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock
) -> None:
    valid = (Route(next="gst_qa", reason="GST question"), structured.return_value[1])
    structured.side_effect = [invalid_route(), valid]
    assert (await supervisor.decide(state, budget())).next == "gst_qa"
    assert structured.await_count == 2
    assert "literal_error" in structured.call_args.args[0][-1].content
    fallback.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_json_twice_uses_fallback_and_enforces_rules(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock
) -> None:
    state["messages"] = [HumanMessage(content="ledger match karo")]
    structured.side_effect = invalid_route()
    result = await supervisor.decide(state, budget())
    assert structured.await_count == 2
    fallback.assert_called_once_with(state)
    assert result.next == "extractor"


@pytest.mark.asyncio
async def test_non_rate_limit_llm_error_uses_fallback(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock
) -> None:
    structured.side_effect = llm.LLMResponseError("No response")
    assert (await supervisor.decide(state, budget())).next == "extractor"
    structured.assert_awaited_once()
    fallback.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [llm.LLMRateLimitError, BudgetExceeded, DeadlineExceeded])
async def test_rate_limits_and_budget_errors_never_use_fallback(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock, error_type: type[Exception]
) -> None:
    structured.side_effect = error_type("Stop")
    with pytest.raises(error_type):
        await supervisor.decide(state, budget())
    structured.assert_awaited_once()
    fallback.assert_not_called()


@pytest.mark.asyncio
async def test_programming_errors_are_not_hidden(
    state: KiranaState, structured: AsyncMock, fallback: MagicMock
) -> None:
    structured.side_effect = RuntimeError("Unexpected bug")
    with pytest.raises(RuntimeError):
        await supervisor.decide(state, budget())
    fallback.assert_not_called()


@pytest.mark.parametrize(
    "message,expected",
    [
        ("ledger se match karo", "hinglish"),
        ("biscuit pe GST kitna hai?", "hinglish"),
        ("Please check the invoices", "en"),
        ("GST on hair oil", "en"),
        ("Dispatch multiple invoices", "en"),
        ("karate classes", "en"),
    ],
)
def test_language_detection_uses_whole_words(message: str, expected: str) -> None:
    assert supervisor.detect_language(message) == expected


@pytest.mark.asyncio
async def test_latest_human_message_controls_language(
    state: KiranaState, structured: AsyncMock
) -> None:
    state["messages"] = [
        HumanMessage(content="ledger check karo"),
        AIMessage(content="Please check GST"),
    ]
    await supervisor.decide(state, budget())
    assert state["lang"] == "hinglish"
    assert "ledger check karo" in structured.call_args.args[0][1].content


@pytest.mark.asyncio
@pytest.mark.parametrize("use_fallback", [False, True])
@pytest.mark.parametrize("worker", ["gst_qa", "reconciler", "extractor"])
async def test_completed_work_finishes_for_structured_and_fallback_routes(
    state: KiranaState,
    invoice: InvoiceData,
    structured: AsyncMock,
    use_fallback: bool,
    worker: str,
) -> None:
    text = {
        "gst_qa": "What is the GST rate on soap?",
        "reconciler": "Check these invoices against the ledger",
        "extractor": "Read these invoices",
    }[worker]
    state["messages"] = [HumanMessage(content=text)]
    state["invoices"] = [invoice]
    state["recon_report"] = ReconReport(issues=[], checked_count=1, matched_count=1)
    state["qa_result"] = QAResult(answer="5% GST", sources=[], used="local_rates")
    state["route_history"] = [Route(next=worker, reason="Requested work")]
    set_route(structured, worker)
    if use_fallback:
        structured.side_effect = llm.LLMResponseError("private provider detail")
    assert (await supervisor.decide(state, budget())).next == "FINISH"


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["gst_qa", "reconciler"])
async def test_fresh_turn_can_explicitly_repeat_work(
    state: KiranaState, invoice: InvoiceData, structured: AsyncMock, worker: str
) -> None:
    state["invoices"] = [invoice]
    state["recon_report"] = ReconReport(issues=[], checked_count=1, matched_count=1)
    state["qa_result"] = QAResult(answer="Old answer", sources=[], used="local_rates")
    state["route_history"] = []
    set_route(structured, worker)
    assert (await supervisor.decide(state, budget())).next == worker


@pytest.mark.asyncio
@pytest.mark.parametrize("use_fallback", [False, True])
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Reconcile and message the supplier if anything is wrong", "comms"),
        ("reconcile karo aur koi galti ho toh supplier ko batao", "comms"),
        ("Check the ledger. Don't message anyone.", "FINISH"),
        ("Check the ledger. Do not send a supplier message.", "FINISH"),
        ("ledger check karo, supplier ko message mat bhejo", "FINISH"),
        ("ledger check karo, supplier ko mat batao", "FINISH"),
        ("Please reconcile these GST invoices against the ledger", "FINISH"),
        ("Check the ledger and tell me the GST rate on soap", "gst_qa"),
    ],
)
async def test_recon_completion_preserves_only_remaining_requested_work(
    state: KiranaState,
    invoice: InvoiceData,
    structured: AsyncMock,
    use_fallback: bool,
    text: str,
    expected: str,
) -> None:
    state["messages"] = [HumanMessage(content=text)]
    state["invoices"] = [invoice]
    state["recon_report"] = ReconReport(
        issues=[
            ReconIssue(
                type="amount_mismatch",
                invoice_no=invoice.invoice_no,
                supplier_gstin=invoice.supplier_gstin,
                details="Mismatch",
                expected="100",
                found="110",
            )
        ],
        checked_count=1,
        matched_count=0,
    )
    state["route_history"] = [Route(next="reconciler", reason="Check ledger")]
    set_route(structured, "reconciler")
    if use_fallback:
        structured.side_effect = llm.LLMResponseError("private provider detail")
    assert (await supervisor.decide(state, budget())).next == expected


def test_completed_qa_preserves_requested_reconciliation(
    state: KiranaState, invoice: InvoiceData
) -> None:
    state["messages"] = [HumanMessage(content="GST rate on soap and check the ledger")]
    state["invoices"] = [invoice]
    state["qa_result"] = QAResult(answer="5%", sources=[], used="local_rates")
    state["route_history"] = [Route(next="gst_qa", reason="GST question")]
    result = supervisor.enforce_rules(Route(next="gst_qa", reason="Repeat"), state)
    assert result.next == "reconciler"


@pytest.mark.parametrize("outcome", ["queued", "rejected"])
def test_completed_message_is_not_drafted_again(state: KiranaState, outcome: str) -> None:
    state["messages"] = [HumanMessage(content="reconcile and message the supplier")]
    state["recon_report"] = ReconReport(issues=[], checked_count=1, matched_count=1)
    state["action_result"] = outcome
    state["route_history"] = [
        Route(next="reconciler", reason="Check ledger"),
        Route(next="comms", reason="Draft message"),
    ]
    result = supervisor.enforce_rules(Route(next="comms", reason="Repeat"), state)
    assert result.next == "FINISH"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["response", "validation", "api"])
async def test_fallback_logs_safe_failure_cause(
    state: KiranaState,
    structured: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    from openai import APIError

    from kirana.logging_setup import JsonFormatter

    secret = "private prompt and provider detail"
    error = {
        "response": llm.LLMResponseError(secret),
        "validation": invalid_route(),
        "api": APIError(secret, request=MagicMock(), body=None),
    }[failure]
    structured.side_effect = error
    await supervisor.decide(state, budget())
    records = [r for r in caplog.records if r.name == supervisor.__name__]
    assert len(records) == 1
    record = records[0]
    payload = JsonFormatter().format(record)
    assert record.error_type == type(error).__name__
    assert "fallback" in record.getMessage().lower()
    assert failure in record.getMessage().lower()
    assert record.exc_info is not None
    assert secret not in caplog.text and secret not in payload
    assert "private_invoice.pdf" not in payload
