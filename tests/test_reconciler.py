from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from kirana import llm
from kirana.agents import reconciler
from kirana.budget import RequestBudget
from kirana.db import repo
from kirana.db.schema import LedgerEntry, Supplier
from kirana.db.seed import SeedIssue, load_invoices, seed_database
from kirana.domain.models import IssueType
from kirana.domain.rates import load_rates, rate_for_hsn


@pytest.fixture
def seeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Engine, list[SeedIssue]]]:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    issues = seed_database(engine, truth_path=tmp_path / "recon_truth.jsonl")
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(repo, "get_session_factory", lambda: factory)
    yield engine, issues
    engine.dispose()


@pytest.fixture
def explanation(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mocked = AsyncMock(
        return_value=(
            "- Please check the reported ledger differences.",
            llm.Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-model"),
        )
    )
    monkeypatch.setattr(llm, "chat", mocked)
    return mocked


def budget() -> RequestBudget:
    return RequestBudget(token_budget=1000, deadline_s=30, min_interval_s=0)


@pytest.mark.asyncio
async def test_seeded_issues_match_exactly(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    _, expected = seeded
    request_budget = budget()
    report, text = await reconciler.reconcile(load_invoices(), request_budget)
    assert sorted((issue.invoice_no, issue.type) for issue in report.issues) == sorted(
        (issue.invoice_no, issue.type) for issue in expected
    )
    assert Counter(issue.type for issue in report.issues) == {
        "missing_in_ledger": 2,
        "amount_mismatch": 2,
        "duplicate": 1,
        "wrong_tax_slab": 2,
        "gstin_mismatch": 1,
    }
    assert report.checked_count == 20 and report.matched_count == 12
    assert text
    assert all(issue.expected and issue.found for issue in report.issues)
    explanation.assert_awaited_once()
    assert explanation.call_args.kwargs["budget"] is request_budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["missing_in_ledger", "amount_mismatch", "duplicate", "wrong_tax_slab", "gstin_mismatch"],
)
async def test_each_issue_type(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock, kind: IssueType
) -> None:
    issue = next(issue for issue in seeded[1] if issue.type == kind)
    invoice = next(item for item in load_invoices() if item.invoice_no == issue.invoice_no)
    report, _ = await reconciler.reconcile([invoice], budget())
    assert [item.type for item in report.issues] == [kind]
    assert report.checked_count == 1 and report.matched_count == 0
    found = report.issues[0]
    if kind == "wrong_tax_slab":
        assert issue.hsn in found.details
        assert Decimal(found.expected) == issue.expected
        assert Decimal(found.found) == issue.found


@pytest.mark.asyncio
async def test_clean_mixed_rate_invoice_avoids_llm(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoice = load_invoices()[0]
    report, text = await reconciler.reconcile([invoice], budget())
    assert report.issues == []
    assert report.checked_count == report.matched_count == 1
    assert text
    explanation.assert_not_awaited()


@pytest.mark.asyncio
async def test_gstin_mismatch_is_distinct_from_missing_entries(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoices = [
        item for item in load_invoices() if item.invoice_no in {"INV-1002", "INV-1004", "INV-1005"}
    ]
    report, _ = await reconciler.reconcile(invoices, budget())
    assert {issue.invoice_no: issue.type for issue in report.issues} == {
        "INV-1002": "gstin_mismatch",
        "INV-1004": "missing_in_ledger",
        "INV-1005": "missing_in_ledger",
    }
    mismatch = next(issue for issue in report.issues if issue.invoice_no == "INV-1002")
    invoice = next(item for item in invoices if item.invoice_no == "INV-1002")
    ledger = repo.find_ledger_entries_by_invoice_no("INV-1002")[0]
    assert mismatch.expected == invoice.supplier_gstin
    assert mismatch.found == ledger.supplier_gstin


@pytest.mark.asyncio
async def test_exact_gstin_match_takes_priority_over_other_supplier_entries(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoice = load_invoices()[0]
    with Session(seeded[0]) as session, session.begin():
        other = session.scalars(
            select(Supplier).where(Supplier.gstin != invoice.supplier_gstin)
        ).first()
        assert other is not None
        session.add(
            LedgerEntry(
                supplier_id=other.id,
                invoice_no=invoice.invoice_no,
                invoice_date=invoice.invoice_date,
                taxable=invoice.taxable_total,
                cgst=invoice.cgst,
                sgst=invoice.sgst,
                igst=invoice.igst,
                total=invoice.grand_total,
            )
        )
    report, _ = await reconciler.reconcile([invoice], budget())
    assert report.issues == [] and report.matched_count == 1
    explanation.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_input_avoids_llm(explanation: AsyncMock) -> None:
    report, text = await reconciler.reconcile([], budget())
    assert report.checked_count == report.matched_count == 0
    assert report.issues == [] and text
    explanation.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("difference", ["1.00", "-1.00", "1.01", "-1.01"])
async def test_amount_tolerance(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock, difference: str
) -> None:
    invoice = load_invoices()[0]
    with Session(seeded[0]) as session, session.begin():
        entry = session.scalars(
            select(LedgerEntry).where(LedgerEntry.invoice_no == invoice.invoice_no)
        ).one()
        entry.total += Decimal(difference)
    report, _ = await reconciler.reconcile([invoice], budget())
    if abs(Decimal(difference)) <= Decimal("1.00"):
        assert report.issues == [] and report.matched_count == 1
        explanation.assert_not_awaited()
    else:
        assert [issue.type for issue in report.issues] == ["amount_mismatch"]
        assert Decimal(report.issues[0].expected) == invoice.grand_total


@pytest.mark.asyncio
async def test_rate_check_includes_nonfirst_line(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoice = load_invoices()[0]
    expected = rate_for_hsn(invoice.line_items[1].hsn)
    assert expected is not None
    wrong = next(row.rate for row in load_rates() if row.rate != expected.rate)
    with Session(seeded[0]) as session, session.begin():
        entry = session.scalars(
            select(LedgerEntry).where(LedgerEntry.invoice_no == invoice.invoice_no)
        ).one()
        entry.lines[1].recorded_rate = wrong
    report, _ = await reconciler.reconcile([invoice], budget())
    assert len(report.issues) == 1
    issue = report.issues[0]
    assert issue.type == "wrong_tax_slab" and invoice.line_items[1].hsn in issue.details
    assert Decimal(issue.expected) == expected.rate and Decimal(issue.found) == wrong


@pytest.mark.asyncio
async def test_different_valid_supplier_gstin_is_detected(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoice = load_invoices()[0]
    with Session(seeded[0]) as session, session.begin():
        other = session.scalars(
            select(Supplier).where(Supplier.gstin != invoice.supplier_gstin)
        ).first()
        assert other is not None
        entry = session.scalars(
            select(LedgerEntry).where(LedgerEntry.invoice_no == invoice.invoice_no)
        ).one()
        entry.supplier_id = other.id
    report, _ = await reconciler.reconcile([invoice], budget())
    assert [issue.type for issue in report.issues] == ["gstin_mismatch"]
    assert report.issues[0].expected == invoice.supplier_gstin


@pytest.mark.asyncio
async def test_unknown_hsn_cannot_be_reported_as_clean(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    invoice = load_invoices()[0]
    with Session(seeded[0]) as session, session.begin():
        entry = session.scalars(
            select(LedgerEntry).where(LedgerEntry.invoice_no == invoice.invoice_no)
        ).one()
        entry.lines[0].hsn = "9999"
    with pytest.raises(ValueError, match="unknown HSN"):
        await reconciler.reconcile([invoice], budget())
    explanation.assert_not_awaited()


@pytest.mark.asyncio
async def test_language_hint_and_explanation_bullet_bound(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    explanation.return_value = (
        "\n".join(f"{index}. Difference {index}" for index in range(1, 10)),
        llm.Usage(prompt_tokens=10, completion_tokens=5, model="groq/test-model"),
    )
    report, text = await reconciler.reconcile(load_invoices(), budget(), lang="hinglish")
    assert len(report.issues) == 8
    assert len(text.splitlines()) == 6
    assert all(line.startswith("- ") for line in text.splitlines())
    assert "hinglish" in explanation.call_args.args[0][0].content.lower()
    explanation.assert_awaited_once()


@pytest.mark.asyncio
async def test_rate_limit_propagates(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    explanation.side_effect = llm.LLMRateLimitError("rate limited")
    with pytest.raises(llm.LLMRateLimitError):
        await reconciler.reconcile(load_invoices(), budget())
    explanation.assert_awaited_once()


@pytest.mark.asyncio
async def test_reconciliation_executes_only_reads(
    seeded: tuple[Engine, list[SeedIssue]], explanation: AsyncMock
) -> None:
    statements: list[str] = []

    def capture(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(seeded[0], "before_cursor_execute", capture)
    try:
        await reconciler.reconcile(load_invoices(), budget())
    finally:
        event.remove(seeded[0], "before_cursor_execute", capture)
    assert statements
    assert all(statement.lstrip().upper().startswith("SELECT") for statement in statements)
