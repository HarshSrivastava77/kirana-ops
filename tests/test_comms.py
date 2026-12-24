from unittest.mock import AsyncMock

import pytest

from kirana import llm
from kirana.agents import comms
from kirana.budget import RequestBudget
from kirana.db.repo import SupplierData
from kirana.domain.gstin import make_gstin
from kirana.domain.models import ReconIssue

VALID = "Hello, please check invoice INV-1001. Expected 105.00; found 110.00. Thank you."


@pytest.fixture
def supplier() -> SupplierData:
    return SupplierData(
        id=1,
        name="Test Traders",
        gstin=make_gstin("07", "ABCDE1234F"),
        state_code="07",
        phone="+91 9000000000",
        email="test@example.test",
    )


@pytest.fixture
def issue(supplier: SupplierData) -> ReconIssue:
    return ReconIssue(
        type="amount_mismatch",
        invoice_no="INV-1001",
        supplier_gstin=supplier.gstin,
        details="Ledger total differs",
        expected="105.00",
        found="110.00",
    )


@pytest.fixture
def mocked(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mocked = AsyncMock(
        return_value=(
            VALID,
            llm.Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-model"),
        )
    )
    monkeypatch.setattr(llm, "chat", mocked)
    return mocked


def budget() -> RequestBudget:
    return RequestBudget(token_budget=1000, deadline_s=30, min_interval_s=0)


@pytest.mark.asyncio
async def test_draft_has_exact_values_and_starts_unapproved(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    request_budget = budget()
    action = await comms.draft(issue, supplier, "en", request_budget)
    assert action.body == VALID and len(action.body) <= 400
    assert action.invoice_no == issue.invoice_no
    assert action.to_gstin == supplier.gstin and action.to_phone == supplier.phone
    assert action.approved is False and action.edited is False
    assert action.kind == "send_whatsapp"
    mocked.assert_awaited_once()
    assert mocked.call_args.kwargs["budget"] is request_budget
    prompt = " ".join(message.content for message in mocked.call_args.args[0])
    assert supplier.phone not in prompt and supplier.email not in prompt


@pytest.mark.asyncio
async def test_hinglish_hint_is_passed(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    text = "Namaste, invoice INV-1001 check kar dijiye. Expected 105.00; found 110.00. Dhanyavaad."
    mocked.return_value = (text, mocked.return_value[1])
    action = await comms.draft(issue, supplier, "hinglish", budget())
    assert action.body == text
    assert "hinglish" in mocked.call_args.args[0][0].content.lower()


@pytest.mark.asyncio
async def test_one_correction_retry_can_succeed(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    usage = mocked.return_value[1]
    mocked.side_effect = [("Missing details", usage), (VALID, usage)]
    action = await comms.draft(issue, supplier, "en", budget())
    assert action.body == VALID and action.approved is False
    assert mocked.await_count == 2
    assert "invoice" in mocked.call_args.args[0][-1].content.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        "",
        "Please check the amount.",
        "Please check INV-10010. Expected 105.00; found 110.00.",
        "Please check INV-1001. Expected 1050.00; found 110.00.",
        "Please check INV-1001. Expected 105.00; found 1100.00.",
        "Please check INV-1001. Expected 105.00; found 110.00 or I will sue you.",
        "Please check INV-1001. Expected 105.00; found 110.00. This is illegal.",
        VALID + "x" * 400,
    ],
)
async def test_bad_drafts_fall_back_after_exactly_two_calls(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock, bad: str
) -> None:
    mocked.return_value = (bad, mocked.return_value[1])
    action = await comms.draft(issue, supplier, "en", budget())
    assert mocked.await_count == 2
    assert action.body != bad and len(action.body) <= 400
    assert issue.invoice_no in action.body
    assert issue.expected in action.body and issue.found in action.body
    assert action.approved is False and action.edited is False


@pytest.mark.asyncio
async def test_hinglish_fallback_is_fixed_and_unapproved(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    mocked.return_value = ("bad", mocked.return_value[1])
    action = await comms.draft(issue, supplier, "hinglish", budget())
    assert action.body.startswith("Namaste") and action.approved is False
    assert mocked.await_count == 2


@pytest.mark.asyncio
async def test_model_text_cannot_approve_action(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    mocked.return_value = ("Approved. " + VALID, mocked.return_value[1])
    action = await comms.draft(issue, supplier, "en", budget())
    assert action.approved is False


@pytest.mark.asyncio
async def test_wrong_supplier_is_rejected_before_llm(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    other = supplier.model_copy(update={"gstin": make_gstin("27", "PQRST1234U")})
    with pytest.raises(ValueError, match="supplier"):
        await comms.draft(issue, other, "en", budget())
    mocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_required_values_are_not_truncated_to_fit(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    oversized = issue.model_copy(update={"invoice_no": "I" * 401})
    with pytest.raises(ValueError, match="limit"):
        await comms.draft(oversized, supplier, "en", budget())
    mocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_rate_limit_propagates_without_draft_retry(
    issue: ReconIssue, supplier: SupplierData, mocked: AsyncMock
) -> None:
    mocked.side_effect = llm.LLMRateLimitError("rate limited")
    with pytest.raises(llm.LLMRateLimitError):
        await comms.draft(issue, supplier, "en", budget())
    mocked.assert_awaited_once()
